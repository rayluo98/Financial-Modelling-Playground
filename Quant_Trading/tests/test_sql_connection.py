import datetime as dt
import os
import unittest
from unittest.mock import patch

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects import mysql
from sqlalchemy.dialects.mysql import mariadbconnector

from ReferentialData.mariaDbConnection import MariaDBConnection, mariaDB
from ReferentialData.sqlConnection import (
    METADATA,
    SECURITY_MASTER,
    DBConfig,
    SQLConnection,
)


class TestSQLConnection(unittest.TestCase):
    def test_db_config_from_env_and_special_chars_in_password(self) -> None:
        env = {
            "MARIADB_HOST": "db.example.internal",
            "MARIADB_PORT": "3306",
            "MARIADB_USER": "quant_user",
            "MARIADB_PASSWORD": "p@ss:w/rd#1",
            "MARIADB_DATABASE": "quant_ref_nas",
        }
        with patch.dict(os.environ, env, clear=True):
            cfg = DBConfig.from_env()
            self.assertEqual(cfg.host, "db.example.internal")
            self.assertEqual(cfg.port, 3306)
            self.assertEqual(cfg.driver, "mariadb+mariadbconnector")
            url = cfg.to_sqlalchemy_url()
            self.assertIsInstance(url, sa.engine.URL)
            self.assertEqual(url.password, "p@ss:w/rd#1")
            self.assertEqual(url.database, "quant_ref_nas")

    def test_ensure_schema_creates_all_five_tables(self) -> None:
        with SQLConnection(url="sqlite:///:memory:") as db:
            db.ensure_schema()
            inspector = sa.inspect(db.engine)
            created = set(inspector.get_table_names())
            expected = {
                "security_master",
                "corporate_actions_splits",
                "econ_calendar",
                "earnings_calendar",
                "ingestion_watermarks",
            }
            self.assertEqual(created, expected)
            self.assertEqual(set(METADATA.tables.keys()), expected)

    def test_upsert_all_domain_tables_and_null_handling(self) -> None:
        with MariaDBConnection(url="sqlite:///:memory:") as db:
            self.assertIsInstance(db, SQLConnection)
            self.assertTrue(mariaDB is MariaDBConnection)
            db.ensure_schema()
            self.assertTrue(db.ping())

            # security_master insert + duplicate-key update + NaN -> NULL + extended static cols
            sec1 = pd.DataFrame(
                [
                    {
                        "ticker": "AAPL",
                        "name": "Apple",
                        "exchange": "XNAS",
                        "active": True,
                        "isin": float("nan"),
                        "cik": "0000320193",
                        "sic_code": "3571",
                        "sic_description": "ELECTRONIC COMPUTERS",
                        "list_date": "1980-12-12",
                        "delisted_utc": None,
                    },
                    {"ticker": "MSFT", "name": "Microsoft", "exchange": "XNAS", "active": True, "isin": "US5949181045"},
                ]
            )
            self.assertEqual(db.upsert_securities(sec1), 2)
            sec2 = pd.DataFrame(
                [{"ticker": "AAPL", "name": "Apple Inc.", "exchange": "XNAS", "active": True, "isin": "US0378331005"}]
            )
            self.assertEqual(db.upsert_securities(sec2), 1)
            aapl = db.query_df(
                "SELECT ticker, name, isin, cik, sic_code, list_date FROM security_master WHERE ticker = :t",
                {"t": "AAPL"},
            )
            self.assertEqual(aapl.loc[0, "name"], "Apple Inc.")
            self.assertEqual(aapl.loc[0, "isin"], "US0378331005")
            self.assertEqual(aapl.loc[0, "cik"], "0000320193")
            self.assertEqual(aapl.loc[0, "sic_code"], "3571")
            self.assertEqual(str(aapl.loc[0, "list_date"]), "1980-12-12")
            with db.engine.connect() as conn:
                typed_row = conn.execute(
                    sa.select(SECURITY_MASTER.c.list_date).where(SECURITY_MASTER.c.ticker == "AAPL")
                ).scalar_one()
            self.assertEqual(typed_row, dt.date(1980, 12, 12))

            # Verify NaN -> NULL specifically
            db.upsert_securities(
                pd.DataFrame([{"ticker": "NVDA", "name": "NVIDIA", "active": True, "isin": float("nan")}])
            )
            nvda = db.query_df("SELECT isin FROM security_master WHERE ticker = :t", {"t": "NVDA"})
            self.assertIsNone(nvda.loc[0, "isin"])

            # corporate_actions_splits
            splits = pd.DataFrame(
                [
                    {"ticker": "NVDA", "execution_date": dt.date(2024, 6, 10), "split_from": 1.0, "split_to": 10.0},
                ]
            )
            self.assertEqual(db.upsert_splits(splits), 1)
            splits_upd = pd.DataFrame(
                [
                    {"ticker": "NVDA", "execution_date": dt.date(2024, 6, 10), "split_from": 1.0, "split_to": 10.0},
                ]
            )
            self.assertEqual(db.upsert_splits(splits_upd), 1)
            self.assertEqual(len(db.query_df("SELECT * FROM corporate_actions_splits")), 1)

            # econ_calendar
            econ = pd.DataFrame(
                [
                    {
                        "event_ts": pd.Timestamp("2026-12-04 08:30:00"),
                        "country": "United States",
                        "event_name": "Non Farm Payrolls",
                        "actual": "200K",
                        "previous": "180K",
                        "consensus": "190K",
                        "forecast": None,
                        "importance": "high",
                    }
                ]
            )
            self.assertEqual(db.upsert_econ_calendar(econ), 1)
            self.assertEqual(len(db.query_df("SELECT * FROM econ_calendar")), 1)

            # earnings_calendar
            earn = pd.DataFrame(
                [
                    {
                        "report_date": dt.date(2026, 10, 30),
                        "ticker": "AAPL",
                        "country": "United States",
                        "company": "Apple Inc.",
                        "eps_actual": "2.10",
                        "eps_consensus": "2.05",
                        "eps_previous": "1.95",
                        "rev_actual": "95B",
                        "rev_consensus": "94B",
                    }
                ]
            )
            self.assertEqual(db.upsert_earnings_calendar(earn), 1)
            self.assertEqual(len(db.query_df("SELECT * FROM earnings_calendar")), 1)

    def test_validation_and_chunked_upsert(self) -> None:
        with SQLConnection(url="sqlite:///:memory:") as db:
            db.ensure_schema()
            with self.assertRaises(ValueError):
                db.upsert_dataframe("nonexistent_table", pd.DataFrame([{"a": 1}]))
            with self.assertRaises(ValueError):
                db.upsert_dataframe("security_master", pd.DataFrame([{"name": "Missing PK"}]))

            rows = pd.DataFrame(
                [
                    {"ticker": f"T{i}", "name": f"Ticker {i}", "active": True}
                    for i in range(5)
                ]
            )
            self.assertEqual(db.upsert_dataframe("security_master", rows, chunk_size=2), 5)
            out = db.query_df("SELECT COUNT(*) AS cnt FROM security_master")
            self.assertEqual(int(out.loc[0, "cnt"]), 5)

    def test_watermarks_insert_and_update(self) -> None:
        with SQLConnection(url="sqlite:///:memory:") as db:
            db.ensure_schema()
            self.assertIsNone(db.get_watermark("etf_constituents", "SPY"))
            db.set_watermark("etf_constituents", "SPY", "2026-12-18", 500, "OK")
            wm1 = db.get_watermark("etf_constituents", "SPY")
            self.assertEqual(wm1["row_count"], 500)
            self.assertEqual(wm1["last_effective_date"], dt.date(2026, 12, 18))

            db.set_watermark("etf_constituents", "SPY", "2026-12-19", 503, "OK")
            wm2 = db.get_watermark("etf_constituents", "SPY")
            self.assertEqual(wm2["row_count"], 503)
            self.assertEqual(wm2["last_effective_date"], dt.date(2026, 12, 19))

    def test_mariadb_dialect_upsert_sql_compilation(self) -> None:
        dialect = mariadbconnector.dialect()
        stmt = mysql.insert(SECURITY_MASTER).values([{"ticker": "AAPL", "name": "Apple", "active": True}])
        compiled = str(
            stmt.on_duplicate_key_update(
                name=stmt.inserted["name"],
                active=stmt.inserted["active"],
            ).compile(dialect=dialect)
        )
        self.assertIn("ON DUPLICATE KEY UPDATE", compiled)
        self.assertIn("name = VALUES(name)", compiled)


if __name__ == "__main__":
    unittest.main()
