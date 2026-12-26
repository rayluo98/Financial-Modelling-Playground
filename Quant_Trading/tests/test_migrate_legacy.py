import tempfile
import unittest
from pathlib import Path

from ReferentialData.dataLake import DataLake
from ReferentialData.migrateLegacyCache import classify_stock_file, run_migration
from ReferentialData.sqlConnection import SQLConnection


def _build_legacy_cache(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # 1. referential_static.csv
    (root / "referential_static.csv").write_text(
        "ticker,name,primary_exchange,type,currency_name,active,composite_figi,cik,sic_code,sic_description,list_date,delisted_utc\n"
        "AAPL,Apple Inc.,XNAS,CS,usd,true,BBG000B9XRY4,0000320193,3571,ELECTRONIC COMPUTERS,1980-12-12,\n"
        "MSFT,Microsoft Corp.,XNAS,CS,usd,true,BBG000BPH459,0000789019,7372,PREPACKAGED SOFTWARE,1986-03-13,\n",
        encoding="utf-8",
    )

    # 2. Economic_Calendar
    econ_dir = root / "Economic_Calendar"
    econ_dir.mkdir(parents=True)
    (econ_dir / "Economic_Calendar_2025-02-09_scraps.csv").write_text(
        ",Timestamp,Country,Flag,Event,Actual,Previous,Consensus,Forecast\n"
        "0,06:50 PM,JP,JP,Current Account DEC,¥1077.3B,¥3352.5B,¥1362B,¥1840B\n"
        "1,08:30 AM,US,US,CPI YoY JAN,2.9%,2.8%,2.9%,2.9%\n",
        encoding="utf-8",
    )

    # 3. Beta_Callibration (valid OHLCV + malformed ^FTW5000 + derived CSV)
    bc_dir = root / "Beta_Callibration"
    (bc_dir / "AAPL").mkdir(parents=True)
    (bc_dir / "AAPL" / "AAPL_histo.csv").write_text(
        "open,high,low,close,volume,vwap,timestamp,transactions,otc\n"
        "200.0,202.0,199.0,201.0,1000.0,200.5,1735822800000,100,\n",
        encoding="utf-8",
    )
    (bc_dir / "^FTW5000").mkdir(parents=True)
    (bc_dir / "^FTW5000" / "^FTW5000_histo.csv").write_text(
        "^FTW5000,-0.002,0.004\n",
        encoding="utf-8",
    )
    (bc_dir / "^FTW5000_beta.csv").write_text("Ticker,Beta\nAAPL,1.1\n", encoding="utf-8")

    # 4. Stocks (all filename patterns + XML noise)
    stocks_dir = root / "Stocks"
    aapl_dir = stocks_dir / "AAPL"
    msft_dir = stocks_dir / "MSFT"
    err_dir = stocks_dir / "_Errors"
    aapl_dir.mkdir(parents=True)
    msft_dir.mkdir(parents=True)
    err_dir.mkdir(parents=True)
    (stocks_dir / "SPY.xml").write_text("<html>legacy zacks dump</html>", encoding="utf-8")
    (err_dir / "Errors_test.csv").write_text(",Ticker,Logs\n", encoding="utf-8")

    # Overlapping 1-min bars across _histo.csv and _minute.csv
    (aapl_dir / "AAPL_histo.csv").write_text(
        ",open,high,low,close,volume,vwap,timestamp,transactions,otc\n"
        "0,199.0,200.0,198.5,199.5,500.0,199.2,1735828200000,10,\n",
        encoding="utf-8",
    )
    (aapl_dir / "AAPL_20200101_20250101_minute.csv").write_text(
        "open,high,low,close,volume,vwap,timestamp,transactions,otc\n"
        "199.0,200.0,198.5,199.8,510.0,199.3,1735828200000,11,\n"
        "199.8,200.5,199.7,200.2,300.0,200.1,1735828260000,8,\n",
        encoding="utf-8",
    )

    # Hourly raw vs SplitAdjusted (with extra split cols + ISO string timestamp)
    (aapl_dir / "AAPL_20200101_20250101_hour.csv").write_text(
        "open,high,low,close,volume,vwap,timestamp,transactions,otc\n"
        "200.0,201.0,199.0,200.5,10000.0,200.2,1735828200000,200,\n",
        encoding="utf-8",
    )
    (aapl_dir / "AAPL_20200101_20250101_SplitAdjusted.csv").write_text(
        "open,high,low,close,volume,vwap,timestamp,transactions,otc,execution_date,id,split_from,split_to,ticker,ratio\n"
        "50.0,50.25,49.75,50.125,40000.0,50.05,2025-01-02 14:30:00,200,,2020-08-31,abc,1,4,AAPL,0.25\n",
        encoding="utf-8",
    )
    # Extensionless SplitAdjusted file
    (msft_dir / "MSFT_20200101_20250101_SplitAdjusted").write_text(
        ",open,high,low,close,volume,vwap,timestamp,transactions,otc\n"
        "0,400.0,402.0,399.0,401.0,5000.0,400.5,1735828200000,120,\n",
        encoding="utf-8",
    )
    # Shares outstanding & split
    (aapl_dir / "AAPL_oa.csv").write_text(
        ",Timestamp,Static\n0,2024-06-01,15400000000.0\n",
        encoding="utf-8",
    )
    (aapl_dir / "AAPL_split.csv").write_text(
        "execution_date,id,split_from,split_to,ticker\n2020-08-31,abc,1,4,AAPL\n",
        encoding="utf-8",
    )


class TestMigrateLegacyCache(unittest.TestCase):
    def test_classify_stock_file(self) -> None:
        self.assertEqual(classify_stock_file("AAPL", Path("AAPL_split.csv")), "splits")
        self.assertEqual(classify_stock_file("AAPL", Path("AAPL_oa.csv")), "shares_outstanding")
        self.assertEqual(classify_stock_file("AAPL", Path("AAPL_20200101_20250101_SplitAdjusted.csv")), "hour_adjusted")
        self.assertEqual(classify_stock_file("MSFT", Path("MSFT_20200101_20250101_SplitAdjusted")), "hour_adjusted")
        self.assertEqual(classify_stock_file("AAPL", Path("AAPL_histo.csv")), "minute_raw")
        self.assertEqual(classify_stock_file("AAPL", Path("AAPL_20200101_20250101_minute.csv")), "minute_raw")
        self.assertEqual(classify_stock_file("AAPL", Path("AAPL_20200101_20250101_hour.csv")), "hour_raw")
        self.assertIsNone(classify_stock_file("SPY", Path("SPY.xml")))

    def test_dry_run_makes_no_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            cache = base / "_Cache"
            lake = base / "datalake"
            derived = base / "derived"
            logs = base / "_Logs"
            _build_legacy_cache(cache)

            summary = run_migration(
                cache_dir=cache,
                lake_dir=lake,
                derived_dir=derived,
                logs_dir=logs,
                dry_run=True,
            )
            self.assertEqual(summary["security_master"]["rows_read"], 2)
            self.assertEqual(summary["econ_calendar"]["rows_read"], 2)
            self.assertEqual(summary["daily"]["rows_read"], 1)
            self.assertEqual(summary["daily"]["skipped_files"], 1)  # ^FTW5000 malformed file
            self.assertEqual(summary["minute_raw"]["rows_read"], 3)
            self.assertEqual(summary["hour_raw"]["rows_read"], 1)
            self.assertEqual(summary["hour_adjusted"]["rows_read"], 2)
            self.assertEqual(summary["shares_outstanding"]["rows_read"], 1)
            self.assertEqual(summary["splits"]["rows_read"], 1)

            self.assertFalse(lake.exists())
            self.assertFalse(derived.exists())
            self.assertFalse(logs.exists())

    def test_full_migration_preserves_cache_and_writes_lake_and_sql(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            cache = base / "_Cache"
            lake_dir = base / "datalake"
            derived_dir = base / "derived"
            logs_dir = base / "_Logs"
            _build_legacy_cache(cache)

            with SQLConnection(url="sqlite:///:memory:") as db:
                db.ensure_schema()
                summary = run_migration(
                    cache_dir=cache,
                    lake_dir=lake_dir,
                    derived_dir=derived_dir,
                    logs_dir=logs_dir,
                    dry_run=False,
                    db=db,
                )
                self.assertEqual(summary["security_master"]["partitions_written"], 1)
                self.assertEqual(summary["daily"]["skipped_files"], 1)

                # Verify SQL tables populated
                self.assertEqual(len(db.query_df("SELECT * FROM security_master")), 2)
                self.assertEqual(len(db.query_df("SELECT * FROM econ_calendar")), 2)
                splits_df = db.query_df("SELECT * FROM corporate_actions_splits")
                self.assertEqual(len(splits_df), 1)
                self.assertAlmostEqual(splits_df.loc[0, "split_to"], 4.0)

            # Verify DataLake Parquet contents & deduplication
            with DataLake(lake_dir) as lake:
                sec = lake.read_security_master()
                self.assertEqual(len(sec), 2)

                econ = lake.read_econ_calendar(countries=["JP"])
                self.assertEqual(len(econ), 1)
                self.assertEqual(econ.loc[0, "event_name"], "Current Account DEC")

                daily = lake.read_bars(["AAPL"], timespan="day", adjusted=False)
                self.assertEqual(len(daily), 1)
                self.assertAlmostEqual(daily.loc[0, "close"], 201.0)

                # Overlapping _histo + _minute deduped from 3 rows -> 2 rows
                minute = lake.read_bars(["AAPL"], timespan="minute", adjusted=False)
                self.assertEqual(len(minute), 2)

                hour_raw = lake.read_bars(["AAPL"], timespan="hour", adjusted=False)
                self.assertEqual(len(hour_raw), 1)
                self.assertAlmostEqual(hour_raw.loc[0, "close"], 200.5)

                hour_adj = lake.read_bars(["AAPL", "MSFT"], timespan="hour", adjusted=True)
                self.assertEqual(len(hour_adj), 2)
                self.assertNotIn("split_from", hour_adj.columns)
                self.assertNotIn("ratio", hour_adj.columns)

                oa = lake.read_shares_outstanding(["AAPL"])
                self.assertEqual(len(oa), 1)
                self.assertAlmostEqual(oa.loc[0, "shares_outstanding"], 15400000000.0)

            # Derived file copied & migration log written; source _Cache untouched
            self.assertTrue((derived_dir / "beta_calibration" / "^FTW5000_beta.csv").is_file())
            self.assertEqual(len(list(logs_dir.glob("migration_*.log"))), 1)
            self.assertTrue((cache / "Stocks" / "AAPL" / "AAPL_histo.csv").is_file())

    def test_tickers_and_limit_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            cache = base / "_Cache"
            _build_legacy_cache(cache)

            summary = run_migration(
                cache_dir=cache,
                lake_dir=base / "datalake",
                datasets=["intraday"],
                tickers=["MSFT"],
                limit=1,
                dry_run=True,
            )
            self.assertEqual(summary["hour_adjusted"]["files_scanned"], 1)
            self.assertEqual(summary["minute_raw"]["files_scanned"], 0)

    def test_shard_compaction_merges_with_existing_partition_and_dedups(self) -> None:
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            cache = base / "_Cache"
            lake_dir = base / "datalake"
            _build_legacy_cache(cache)

            # Seed an existing minute partition with an overlapping row (older close=111.1) and a unique row (ZZZ)
            with DataLake(lake_dir) as lake:
                lake.write_bars(
                    pd.DataFrame(
                        [
                            {
                                "ticker": "AAPL",
                                "ts": pd.Timestamp(1735828200000, unit="ms", tz="UTC"),
                                "open": 100.0,
                                "high": 101.0,
                                "low": 99.0,
                                "close": 111.1,
                                "volume": 1.0,
                                "vwap": 100.0,
                                "transactions": 1.0,
                                "otc": False,
                            },
                            {
                                "ticker": "ZZZ",
                                "ts": pd.Timestamp(1735828200000, unit="ms", tz="UTC"),
                                "open": 10.0,
                                "high": 10.0,
                                "low": 10.0,
                                "close": 10.0,
                                "volume": 5.0,
                                "vwap": 10.0,
                                "transactions": 1.0,
                                "otc": True,
                            },
                        ]
                    ),
                    timespan="minute",
                    adjusted=False,
                )

            summary = run_migration(
                cache_dir=cache,
                lake_dir=lake_dir,
                datasets=["minute", "hour"],
                dry_run=False,
            )
            self.assertEqual(summary["minute_raw"]["errors"], 0)
            self.assertEqual(summary["hour_raw"]["errors"], 0)
            self.assertEqual(summary["hour_adjusted"]["errors"], 0)
            self.assertEqual(summary["minute_raw"]["partitions_written"], 1)

            with DataLake(lake_dir) as lake:
                minute = lake.read_bars(timespan="minute", adjusted=False)
                # 2 AAPL rows (sorted dir order puts _histo.csv=199.5 after _minute.csv=199.8, both beating existing=111.1) + 1 ZZZ row
                self.assertEqual(len(minute), 3)
                aapl_first = minute[(minute["ticker"] == "AAPL")].iloc[0]
                self.assertAlmostEqual(aapl_first["close"], 199.5)
                self.assertIn("ZZZ", set(minute["ticker"]))
                # Verify sorted by (ticker, ts)
                self.assertEqual(minute["ticker"].tolist(), ["AAPL", "AAPL", "ZZZ"])


if __name__ == "__main__":
    unittest.main()
