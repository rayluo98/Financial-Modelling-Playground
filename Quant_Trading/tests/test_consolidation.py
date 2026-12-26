import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from ReferentialData.dataLake import DataLake
from ReferentialData.massiveData import MassiveAPI
from ReferentialData.sqlConnection import SQLConnection


def _import_databento_module():
    """Import ``ReferentialData.databentoData`` cleanly even if ``databento`` isn't installed."""
    if "databento" not in sys.modules:
        fake_db = types.ModuleType("databento")
        fake_db.Historical = MagicMock()
        fake_db.Live = MagicMock()
        fake_db.Reference = MagicMock()
        fake_db.DBNStore = MagicMock()
        sys.modules["databento"] = fake_db
    import importlib
    import ReferentialData.databentoData as mod

    return importlib.reload(mod)


class TestConsolidation(unittest.TestCase):
    def test_massive_sync_etf_and_bars_to_lake_and_watermarks(self) -> None:
        api = MassiveAPI(api_key="test-key-dummy", session=MagicMock(), client=MagicMock())
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake, SQLConnection(url="sqlite:///:memory:") as db:
                db.ensure_schema()

                const_df = pd.DataFrame(
                    [
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-19",
                            "constituent_ticker": "AAPL",
                            "weight": 0.072,
                        }
                    ]
                )
                nav_df = pd.DataFrame(
                    [
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-12-19",
                            "nav": 602.0,
                            "fund_flow": 50.0,
                        }
                    ]
                )
                with (
                    patch.object(api, "get_etf_constituents", return_value=const_df),
                    patch.object(api, "get_etf_fund_flows_nav", return_value=nav_df),
                ):
                    res = api.sync_etf_to_lake(["SPY"], lake, effective_date="2026-12-19", db=db)

                self.assertEqual(res["SPY"], {"constituents_rows": 1, "nav_rows": 1})
                self.assertEqual(len(lake.read_etf_constituents("SPY")), 1)
                self.assertEqual(len(lake.read_etf_nav_flows("SPY")), 1)
                self.assertEqual(db.get_watermark("etf_constituents", "SPY")["row_count"], 1)
                self.assertEqual(db.get_watermark("etf_nav_flows", "SPY")["row_count"], 1)

                bars_raw = [
                    {"timestamp": 1735828200000, "open": 200.0, "high": 202.0, "low": 199.0, "close": 201.0, "volume": 1000}
                ]
                with patch.object(api, "getData", return_value=bars_raw):
                    counts = api.sync_bars_to_lake(["AAPL"], lake, from_="2025-01-01", to_="2025-01-03", timespan="day", db=db)
                self.assertEqual(counts["AAPL"], 1)
                self.assertEqual(len(lake.read_bars(["AAPL"], timespan="day", adjusted=True)), 1)
                self.assertEqual(db.get_watermark("market_bars_day", "AAPL")["row_count"], 1)

    def test_databento_ingest_dbn_to_lake(self) -> None:
        mod = _import_databento_module()
        fake_store = MagicMock()
        fake_store.to_df.return_value = pd.DataFrame(
            [
                {
                    "ts_event": pd.Timestamp("2026-01-02T14:30:00Z"),
                    "symbol": "AAPL",
                    "open": 200.0,
                    "high": 201.0,
                    "low": 199.5,
                    "close": 200.5,
                    "volume": 500,
                }
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                with patch.object(mod.databentoAPI, "unzipDBN", return_value=fake_store):
                    written = mod.databentoAPI.ingest_dbn_to_lake("sample.dbn.zst", lake, timespan="minute", adjusted=False)
                self.assertEqual(len(written), 1)
                out = lake.read_bars(["AAPL"], timespan="minute", adjusted=False)
                self.assertEqual(len(out), 1)
                self.assertAlmostEqual(out.loc[0, "close"], 200.5)


if __name__ == "__main__":
    unittest.main()
