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


if __name__ == "__main__":
    unittest.main()
