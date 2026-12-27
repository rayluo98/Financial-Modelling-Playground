import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow.feather as pa_feather

from configLoader import StorageConfig
from ReferentialData.dataLake import DataLake


class TestDataLake(unittest.TestCase):
    def test_storage_config_from_env(self) -> None:
        env = {
            "QUANT_NAS_ROOT": "/mnt/storage_root",
            "QUANT_REPLAY_DIR": "/tmp/replay_cache",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = StorageConfig.from_env()
            self.assertEqual(cfg.nas_root, Path("/mnt/storage_root"))
            self.assertEqual(cfg.datalake_dir, Path("/mnt/storage_root") / "datalake")
            self.assertEqual(cfg.legacy_cache_dir, Path("/mnt/storage_root") / "_Cache")
            self.assertEqual(cfg.logs_dir, Path("/mnt/storage_root") / "_Logs")
            self.assertEqual(cfg.local_replay_dir, Path("/tmp/replay_cache"))

    def test_empty_lake_reads_return_empty_df(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                self.assertTrue(lake.read_bars(["AAPL"], timespan="day").empty)
                self.assertTrue(lake.read_etf_constituents("SPY").empty)
                self.assertTrue(lake.read_etf_nav_flows("SPY").empty)
                self.assertTrue(lake.read_shares_outstanding(["AAPL"]).empty)
                self.assertTrue(lake.read_econ_calendar(["JP"]).empty)
                self.assertTrue(lake.read_security_master(["AAPL"]).empty)

    def test_bars_partitioning_adjusted_isolation_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                daily_raw = pd.DataFrame(
                    [
                        {"ticker": "AAPL", "ts": "2026-01-02T00:00:00Z", "close": 200.0, "volume": 1000},
                        {"ticker": "MSFT", "ts": "2026-01-02T00:00:00Z", "close": 410.0, "volume": 800},
                    ]
                )
                paths_raw = lake.write_bars(daily_raw, timespan="day", adjusted=False)
                self.assertEqual(
                    paths_raw[0],
                    Path(tmpdir)
                    / "market_bars"
                    / "timespan=day"
                    / "adjusted=false"
                    / "year=2026"
                    / "part.parquet",
                )

                # Same (ticker, ts) with adjusted=True must live separately and never collide
                daily_adj = pd.DataFrame(
                    [{"ticker": "AAPL", "ts": "2026-01-02T00:00:00Z", "close": 198.5, "volume": 1000}]
                )
                paths_adj = lake.write_bars(daily_adj, timespan="day", adjusted=True)
                self.assertEqual(
                    paths_adj[0],
                    Path(tmpdir)
                    / "market_bars"
                    / "timespan=day"
                    / "adjusted=true"
                    / "year=2026"
                    / "part.parquet",
                )

                # Re-write overlapping raw AAPL bar with updated close (idempotent dedup)
                update = pd.DataFrame(
                    [{"ticker": "aapl", "ts": "2026-01-02T00:00:00Z", "close": 201.5, "volume": 1200}]
                )
                lake.write_bars(update, timespan="day", adjusted=False)

                # Write minute bars (year/month partition depth)
                minute = pd.DataFrame(
                    [{"ticker": "AAPL", "ts": "2026-01-02T14:30:00Z", "close": 201.0, "volume": 50}]
                )
                paths_min = lake.write_bars(minute, timespan="minute", adjusted=False)
                self.assertEqual(
                    paths_min[0],
                    Path(tmpdir)
                    / "market_bars"
                    / "timespan=minute"
                    / "adjusted=false"
                    / "year=2026"
                    / "month=01"
                    / "part.parquet",
                )

                # Check isolation between adjusted=False and adjusted=True
                out_raw = lake.read_bars(["AAPL", "MSFT"], timespan="day", adjusted=False)
                self.assertEqual(len(out_raw), 2)
                self.assertAlmostEqual(out_raw[out_raw["ticker"] == "AAPL"].iloc[0]["close"], 201.5)

                out_adj = lake.read_bars(["AAPL"], timespan="day", adjusted=True)
                self.assertEqual(len(out_adj), 1)
                self.assertAlmostEqual(out_adj.iloc[0]["close"], 198.5)

                # Verify minute read works independently
                out_min = lake.read_bars(["AAPL"], timespan="minute", adjusted=False)
                self.assertEqual(len(out_min), 1)
                self.assertAlmostEqual(out_min.iloc[0]["close"], 201.0)

    def test_etf_constituents_latest_and_nav_flows_cross_join(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                bars = pd.DataFrame(
                    [
                        {"ticker": "AAPL", "ts": "2026-12-19T21:00:00Z", "close": 250.0},
                        {"ticker": "MSFT", "ts": "2026-12-19T21:00:00Z", "close": 450.0},
                    ]
                )
                lake.write_bars(bars, timespan="day", adjusted=True)

                constituents = pd.DataFrame(
                    [
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-18",
                            "constituent_ticker": "AAPL",
                            "weight": 0.070,
                        },
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-19",
                            "constituent_ticker": "AAPL",
                            "weight": 0.072,
                        },
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-19",
                            "constituent_ticker": "MSFT",
                            "weight": 0.068,
                        },
                    ]
                )
                lake.write_etf_constituents(constituents)

                latest = lake.read_etf_constituents("spy")
                self.assertEqual(len(latest), 2)
                self.assertEqual(set(latest["effective_date"]), {"2026-12-19"})

                prev = lake.read_etf_constituents("SPY", effective_date="2026-12-18")
                self.assertEqual(len(prev), 1)

                nav = pd.DataFrame(
                    [
                        {"composite_ticker": "SPY", "effective_date": "2026-12-18", "nav": 600.0, "fund_flow": 10.0},
                        {"composite_ticker": "SPY", "effective_date": "2026-12-19", "nav": 602.0, "fund_flow": 25.0},
                        {"composite_ticker": "SPY", "effective_date": "2026-12-19", "nav": 602.5, "fund_flow": 30.0},
                    ]
                )
                lake.write_etf_nav_flows(nav)
                nav_out = lake.read_etf_nav_flows("SPY", start="2026-12-19")
                self.assertEqual(len(nav_out), 1)
                self.assertAlmostEqual(nav_out.iloc[0]["nav"], 602.5)

                joined = lake.query(
                    """
                    SELECT c.composite_ticker, c.constituent_ticker, c.weight, b.close
                    FROM etf_constituents c
                    JOIN market_bars b
                      ON c.constituent_ticker = b.ticker
                    WHERE c.effective_date = ?
                      AND b.timespan = 'day'
                    ORDER BY c.constituent_ticker
                    """,
                    ["2026-12-19"],
                )
                self.assertEqual(len(joined), 2)
                self.assertEqual(joined["constituent_ticker"].tolist(), ["AAPL", "MSFT"])
                self.assertAlmostEqual(joined.loc[0, "close"], 250.0)

    def test_shares_outstanding_econ_calendar_and_security_master(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                oa = pd.DataFrame(
                    [
                        {"ticker": "a", "Timestamp": "2019-06-01", "Static": 60400000.0},
                        {"ticker": "A", "Timestamp": "2019-06-01", "Static": 60500000.0},
                        {"ticker": "A", "Timestamp": "2019-06-02", "Static": 60500000.0},
                    ]
                )
                lake.write_shares_outstanding(oa)
                oa_out = lake.read_shares_outstanding(["A"], start="2019-06-01")
                self.assertEqual(len(oa_out), 2)
                self.assertAlmostEqual(oa_out.iloc[0]["shares_outstanding"], 60500000.0)

                econ = pd.DataFrame(
                    [
                        {
                            "event_ts": "2025-02-09T23:50:00Z",
                            "country": "JP",
                            "event_name": "Current Account DEC",
                            "actual": "1077.3B",
                            "previous": "3352.5B",
                        },
                        {
                            "event_ts": "2025-02-09T23:50:00Z",
                            "country": "US",
                            "event_name": "CPI",
                            "actual": "2.9%",
                            "previous": "2.8%",
                        },
                    ]
                )
                lake.write_econ_calendar(econ)
                jp_econ = lake.read_econ_calendar(countries=["JP"])
                self.assertEqual(len(jp_econ), 1)
                self.assertEqual(jp_econ.iloc[0]["event_name"], "Current Account DEC")

                sec = pd.DataFrame(
                    [
                        {"ticker": "aapl", "name": "Apple", "cik": "0000320193"},
                        {"ticker": "AAPL", "name": "Apple Inc.", "cik": "0000320193"},
                        {"ticker": "MSFT", "name": "Microsoft", "cik": "0000789019"},
                    ]
                )
                lake.write_security_master(sec)
                sec_out = lake.read_security_master(["AAPL"])
                self.assertEqual(len(sec_out), 1)
                self.assertEqual(sec_out.iloc[0]["name"], "Apple Inc.")

    def test_export_replay_feather_chronological_sort_and_compression(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                bars = pd.DataFrame(
                    [
                        {"ticker": "MSFT", "ts": "2026-01-02T14:31:00Z", "close": 411.0, "volume": 10},
                        {"ticker": "AAPL", "ts": "2026-01-02T14:31:00Z", "close": 201.0, "volume": 20},
                        {"ticker": "MSFT", "ts": "2026-01-02T14:30:00Z", "close": 410.0, "volume": 15},
                        {"ticker": "AAPL", "ts": "2026-01-02T14:30:00Z", "close": 200.0, "volume": 25},
                    ]
                )
                lake.write_bars(bars, timespan="minute", adjusted=True)

                for comp in ("uncompressed", "lz4"):
                    out_file = Path(tmpdir) / f"replay_{comp}.feather"
                    lake.export_replay_feather(
                        out_file,
                        tickers=["AAPL", "MSFT"],
                        timespan="minute",
                        adjusted=True,
                        columns=["ts", "ticker", "close", "volume"],
                        compression=comp,
                    )
                    self.assertTrue(out_file.is_file())
                    tbl = pa_feather.read_table(out_file)
                    replay_df = tbl.to_pandas()
                    self.assertEqual(list(replay_df.columns), ["ts", "ticker", "close", "volume"])
                    self.assertEqual(
                        replay_df["ticker"].tolist(),
                        ["AAPL", "MSFT", "AAPL", "MSFT"],
                    )
                    self.assertTrue(replay_df["ts"].is_monotonic_increasing)

    def test_etf_constituents_key_hygiene_and_legacy_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Simulate a pre-existing legacy Parquet partition written without constituent_key
            legacy_part = (
                Path(tmpdir)
                / "etf_constituents"
                / "year=2026"
                / "month=12"
                / "part.parquet"
            )
            legacy_part.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {
                        "composite_ticker": "SPY",
                        "effective_date": "2026-12-23",
                        "constituent_ticker": "AAPL",
                        "weight": 0.070,
                        "us_code": "037833100",
                    }
                ]
            ).to_parquet(legacy_part, index=False)

            with DataLake(tmpdir) as lake:
                batch = pd.DataFrame(
                    [
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-23",
                            "constituent_ticker": "aapl",
                            "constituent_name": "APPLE INC",
                            "us_code": "037833100",
                            "asset_class": "Equity",
                            "security_type": "Common Stock",
                            "weight": 0.072,
                        },
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-23",
                            "constituent_ticker": None,
                            "constituent_name": "US DOLLAR",
                            "us_code": "999USDZ92",
                            "asset_class": None,
                            "security_type": "Currency",
                            "weight": 0.0026,
                        },
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-23",
                            "constituent_ticker": float("nan"),
                            "constituent_name": "EUR CASH",
                            "us_code": "999EURZ92",
                            "asset_class": None,
                            "security_type": "Currency",
                            "weight": 0.0010,
                        },
                    ]
                )
                lake.write_etf_constituents(batch)
                # Re-write exact batch to verify idempotent deduplication
                lake.write_etf_constituents(batch)

                out = lake.read_etf_constituents("SPY", effective_date="2026-12-23")
                self.assertEqual(len(out), 3)
                self.assertEqual(set(out["constituent_key"]), {"AAPL", "USCODE:999USDZ92", "USCODE:999EURZ92"})
                # Legacy AAPL row updated to 0.072
                aapl_row = out[out["constituent_ticker"] == "AAPL"].iloc[0]
                self.assertAlmostEqual(aapl_row["weight"], 0.072)
                # Null tickers remain truly null (never literal "NAN")
                cash_rows = out[out["constituent_key"].str.startswith("USCODE:")]
                self.assertEqual(len(cash_rows), 2)
                self.assertTrue(cash_rows["constituent_ticker"].isna().all())

    def test_etf_multi_reads_and_weight_table_lookups(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                # Empty weight table preserves MultiIndex and symbol column name
                empty_w = lake.read_etf_weights(["SPY"])
                self.assertTrue(empty_w.empty)
                self.assertEqual(list(empty_w.index.names), ["composite_ticker", "effective_date"])
                self.assertEqual(empty_w.columns.name, "symbol")

                df = pd.DataFrame(
                    [
                        # SPY 2026-12-22
                        {"composite_ticker": "SPY", "effective_date": "2026-12-22", "constituent_ticker": "AAPL", "asset_class": "Equity", "security_type": "Common Stock", "weight": 0.070},
                        # SPY 2026-12-23 (latest for SPY) incl. REIT, null-meta equity, and Currency row
                        {"composite_ticker": "SPY", "effective_date": "2026-12-23", "constituent_ticker": "AAPL", "asset_class": "Equity", "security_type": "Common Stock", "weight": 0.072},
                        {"composite_ticker": "SPY", "effective_date": "2026-12-23", "constituent_ticker": "PLD", "asset_class": "Real Estate", "security_type": "REIT", "weight": 0.0020},
                        {"composite_ticker": "SPY", "effective_date": "2026-12-23", "constituent_ticker": "SYY", "asset_class": None, "security_type": None, "weight": 0.0006},
                        {"composite_ticker": "SPY", "effective_date": "2026-12-23", "constituent_ticker": None, "constituent_name": "US DOLLAR", "us_code": "999USDZ92", "asset_class": None, "security_type": "Currency", "weight": 0.0026},
                        # QQQ 2026-12-22 (latest for QQQ — earlier than SPY's latest)
                        {"composite_ticker": "QQQ", "effective_date": "2026-12-22", "constituent_ticker": "AAPL", "asset_class": "Equity", "security_type": "Common Stock", "weight": 0.090},
                        {"composite_ticker": "QQQ", "effective_date": "2026-12-22", "constituent_ticker": "MSFT", "asset_class": "Equity", "security_type": "Common Stock", "weight": 0.085},
                    ]
                )
                lake.write_etf_constituents(df)

                # Latest per ETF across multiple ETFs + symbol filter applied after MAX(effective_date)
                latest_multi = lake.read_etf_constituents(
                    composite_tickers=["SPY", "QQQ"],
                    constituent_tickers=["AAPL"],
                )
                self.assertEqual(len(latest_multi), 2)
                pairs = set(zip(latest_multi["composite_ticker"], latest_multi["effective_date"]))
                self.assertEqual(pairs, {("SPY", "2026-12-23"), ("QQQ", "2026-12-22")})

                # Date range read
                ranged = lake.read_etf_constituents(
                    composite_ticker="SPY",
                    start="2026-12-22",
                    end="2026-12-23",
                    constituent_tickers=["AAPL"],
                )
                self.assertEqual(ranged["effective_date"].tolist(), ["2026-12-22", "2026-12-23"])

                # Weight matrix default excludes Currency/null-ticker but retains REIT & null-metadata equity
                w = lake.read_etf_weights(["SPY", "QQQ"], start="2026-12-22", end="2026-12-23", fill_value=0.0)
                self.assertEqual(list(w.index.names), ["composite_ticker", "effective_date"])
                self.assertEqual(w.columns.name, "symbol")
                self.assertAlmostEqual(w.loc[("SPY", "2026-12-23"), "AAPL"], 0.072)
                self.assertAlmostEqual(w.loc[("SPY", "2026-12-23"), "PLD"], 0.0020)
                self.assertAlmostEqual(w.loc[("SPY", "2026-12-23"), "SYY"], 0.0006)
                self.assertAlmostEqual(w.loc[("QQQ", "2026-12-22"), "MSFT"], 0.085)
                self.assertNotIn("USCODE:999USDZ92", w.columns)
                self.assertEqual(w.loc[("SPY", "2026-12-23")]["MSFT"], 0.0)
                self.assertEqual(w.loc["SPY"].shape, (2, 4))

                # include_non_equity=True retains cash line under constituent_key
                w_all = lake.read_etf_weights("SPY", effective_date="2026-12-23", include_non_equity=True)
                self.assertIn("USCODE:999USDZ92", w_all.columns)
                self.assertAlmostEqual(w_all.loc[("SPY", "2026-12-23"), "USCODE:999USDZ92"], 0.0026)

                # symbols filter with include_non_equity=True
                w_sub = lake.read_etf_weights(
                    "SPY",
                    effective_date="2026-12-23",
                    symbols=["AAPL", "USCODE:999USDZ92"],
                    include_non_equity=True,
                )
                self.assertEqual(list(w_sub.columns), ["AAPL", "USCODE:999USDZ92"])
                self.assertEqual(w_sub.columns.name, "symbol")

    def test_write_bars_normalizes_mixed_otc_dtypes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                # Batch 1: no otc column
                lake.write_bars(
                    pd.DataFrame([{"ticker": "A", "ts": "2026-01-02T00:00:00Z", "close": 10.0}]),
                    timespan="day",
                    adjusted=False,
                )
                # Batch 2: float64 otc [1.0, 0.0, nan]
                lake.write_bars(
                    pd.DataFrame(
                        [
                            {"ticker": "B", "ts": "2026-01-02T00:00:00Z", "close": 20.0, "otc": 1.0},
                            {"ticker": "C", "ts": "2026-01-02T00:00:00Z", "close": 30.0, "otc": 0.0},
                            {"ticker": "D", "ts": "2026-01-02T00:00:00Z", "close": 40.0, "otc": float("nan")},
                        ]
                    ),
                    timespan="day",
                    adjusted=False,
                )
                # Batch 3: native bool
                lake.write_bars(
                    pd.DataFrame([{"ticker": "E", "ts": "2026-01-02T00:00:00Z", "close": 50.0, "otc": True}]),
                    timespan="day",
                    adjusted=False,
                )
                # Batch 4: mixed object column
                lake.write_bars(
                    pd.DataFrame(
                        [
                            {"ticker": "F", "ts": "2026-01-02T00:00:00Z", "close": 60.0, "otc": True},
                            {"ticker": "G", "ts": "2026-01-02T00:00:00Z", "close": 70.0, "otc": "false"},
                            {"ticker": "H", "ts": "2026-01-02T00:00:00Z", "close": 80.0, "otc": None},
                        ]
                    ),
                    timespan="day",
                    adjusted=False,
                )

                out = lake.read_bars(timespan="day", adjusted=False).set_index("ticker")
                self.assertEqual(len(out), 8)
                self.assertTrue(pd.isna(out.loc["A", "otc"]))
                self.assertIs(bool(out.loc["B", "otc"]), True)
                self.assertIs(bool(out.loc["C", "otc"]), False)
                self.assertTrue(pd.isna(out.loc["D", "otc"]))
                self.assertIs(bool(out.loc["E", "otc"]), True)
                self.assertIs(bool(out.loc["F", "otc"]), True)
                self.assertIs(bool(out.loc["G", "otc"]), False)
                self.assertTrue(pd.isna(out.loc["H", "otc"]))

    def test_partition_directory_pruning(self) -> None:
        from ReferentialData.dataLake import _collect_pruned_parquet_files

        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                bars = pd.DataFrame(
                    [
                        {"ticker": "SPY", "ts": "2023-12-31T23:55:00Z", "close": 470.0},
                        {"ticker": "SPY", "ts": "2024-01-05T15:00:00Z", "close": 471.0},
                        {"ticker": "SPY", "ts": "2024-02-05T15:00:00Z", "close": 490.0},
                        {"ticker": "SPY", "ts": "2025-01-05T15:00:00Z", "close": 590.0},
                    ]
                )
                lake.write_bars(bars, timespan="minute", adjusted=False)
                base_dir = Path(tmpdir) / "market_bars" / "timespan=minute" / "adjusted=false"

                # Tz-aware range selects ONLY year=2024/month=01
                tz_files = _collect_pruned_parquet_files(
                    base_dir,
                    start="2024-01-01T00:00:00Z",
                    end="2024-01-10T23:59:59Z",
                )
                self.assertEqual(len(tz_files), 1)
                self.assertEqual(tz_files[0].relative_to(base_dir).as_posix(), "year=2024/month=01/part.parquet")

                # Naive range pads ±1 day for TZ safety: includes 2023-12 & 2024-01, excludes 2024-02 & 2025-01
                naive_files = _collect_pruned_parquet_files(
                    base_dir,
                    start="2024-01-01",
                    end="2024-01-10",
                )
                rels = [p.relative_to(base_dir).as_posix() for p in naive_files]
                self.assertEqual(rels, ["year=2023/month=12/part.parquet", "year=2024/month=01/part.parquet"])

                # Out-of-range returns empty list and empty DataFrame cleanly
                self.assertEqual(_collect_pruned_parquet_files(base_dir, start="2030-01-01"), [])
                self.assertTrue(lake.read_bars(["SPY"], timespan="minute", adjusted=False, start="2030-01-01").empty)

                # read_bars still returns exact matching row with pruning enabled
                jan = lake.read_bars(
                    ["SPY"],
                    timespan="minute",
                    adjusted=False,
                    start="2024-01-01T00:00:00Z",
                    end="2024-01-10T23:59:59Z",
                )
                self.assertEqual(len(jan), 1)
                self.assertAlmostEqual(jan.loc[0, "close"], 471.0)

    def test_etf_constituents_monthly_layout_and_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                # Write multi-month constituents and confirm year=YYYY/month=MM/part.parquet layout
                paths = lake.write_etf_constituents(
                    pd.DataFrame(
                        [
                            {"composite_ticker": "SPY", "effective_date": "2026-11-20", "constituent_ticker": "AAPL", "weight": 0.070},
                            {"composite_ticker": "SPY", "effective_date": "2026-12-10", "constituent_ticker": "AAPL", "weight": 0.072},
                            {"composite_ticker": "QQQ", "effective_date": "2026-12-10", "constituent_ticker": "AAPL", "weight": 0.085},
                        ]
                    )
                )
                rels = sorted(p.relative_to(Path(tmpdir)).as_posix() for p in paths)
                self.assertEqual(
                    rels,
                    [
                        "etf_constituents/year=2026/month=11/part.parquet",
                        "etf_constituents/year=2026/month=12/part.parquet",
                    ],
                )

                # Stage shards overlapping 2026-12 (SPY AAPL updated to 0.074, new MSFT row) and compact
                stage_dir = Path(tmpdir) / "stage" / "year=2026" / "month=12"
                stage_dir.mkdir(parents=True)
                pd.DataFrame(
                    [
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-10",
                            "constituent_ticker": "AAPL",
                            "constituent_key": "AAPL",
                            "weight": 0.074,
                        },
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-10",
                            "constituent_ticker": "MSFT",
                            "constituent_key": "MSFT",
                            "weight": 0.068,
                        },
                    ]
                ).to_parquet(stage_dir / "shard_000001.parquet", index=False)

                written = lake.compact_etf_constituent_shards(Path(tmpdir) / "stage")
                self.assertEqual(written, 1)

                # Single-ETF read returns updated SPY AAPL + MSFT (no QQQ bleed)
                spy_dec = lake.read_etf_constituents("SPY", effective_date="2026-12-10")
                self.assertEqual(spy_dec["constituent_ticker"].tolist(), ["AAPL", "MSFT"])
                self.assertAlmostEqual(spy_dec.loc[0, "weight"], 0.074)

                # Reverse lookup across ALL ETFs holding AAPL in Dec 2026
                aapl_holders = lake.read_etf_constituents(
                    effective_date="2026-12-10",
                    constituent_tickers=["AAPL"],
                )
                self.assertEqual(aapl_holders["composite_ticker"].tolist(), ["QQQ", "SPY"])


if __name__ == "__main__":
    unittest.main()
