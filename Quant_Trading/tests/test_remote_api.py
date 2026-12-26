import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow.feather as pa_feather
from fastapi.testclient import TestClient

from ReferentialData.dataLake import DataLake
from ReferentialData.dataServer import create_app
from ReferentialData.dataStore import MarketDataStore, open_data_store
from ReferentialData.remoteClient import RemoteDataClient


class _TestClientSessionAdapter:
    """Adapts FastAPI TestClient to the minimal ``requests.Session.get`` interface."""

    def __init__(self, client: TestClient) -> None:
        self._client = client

    def get(self, url: str, params=None, headers=None, timeout=None, verify=True):
        # Strip base URL prefix so TestClient routes cleanly
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        return self._client.get(path, params=params, headers=headers)

    def close(self) -> None:
        pass


class TestRemoteAPI(unittest.TestCase):
    def _seed_lake(self, lake_dir: Path) -> None:
        with DataLake(lake_dir) as lake:
            lake.write_bars(
                pd.DataFrame(
                    [
                        {"ticker": "MSFT", "ts": "2026-01-02T14:31:00Z", "close": 411.0, "volume": 10},
                        {"ticker": "AAPL", "ts": "2026-01-02T14:31:00Z", "close": 201.0, "volume": 20},
                        {"ticker": "MSFT", "ts": "2026-01-02T14:30:00Z", "close": 410.0, "volume": 15},
                        {"ticker": "AAPL", "ts": "2026-01-02T14:30:00Z", "close": 200.0, "volume": 25},
                    ]
                ),
                timespan="minute",
                adjusted=True,
            )
            lake.write_etf_constituents(
                pd.DataFrame(
                    [
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-01-02",
                            "constituent_ticker": "AAPL",
                            "security_type": "Common Stock",
                            "weight": 0.072,
                        },
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-01-02",
                            "constituent_ticker": None,
                            "constituent_name": "US DOLLAR",
                            "us_code": "999USDZ92",
                            "security_type": "Currency",
                            "weight": 0.0026,
                        },
                        {
                            "composite_ticker": "SPY",
                            "effective_date": "2026-01-03",
                            "constituent_ticker": "AAPL",
                            "security_type": "Common Stock",
                            "weight": 0.073,
                        },
                        {
                            "composite_ticker": "QQQ",
                            "effective_date": "2026-01-02",
                            "constituent_ticker": "MSFT",
                            "security_type": "Common Stock",
                            "weight": 0.088,
                        },
                    ]
                )
            )
            lake.write_etf_nav_flows(
                pd.DataFrame(
                    [{"composite_ticker": "SPY", "effective_date": "2026-01-02", "nav": 600.0, "fund_flow": 50.0}]
                )
            )
            lake.write_shares_outstanding(
                pd.DataFrame(
                    [{"ticker": "AAPL", "effective_date": "2026-01-02", "shares_outstanding": 15400000000.0}]
                )
            )
            lake.write_econ_calendar(
                pd.DataFrame(
                    [{"event_ts": "2026-01-02T13:30:00Z", "country": "US", "event_name": "NFP", "actual": "200K"}]
                )
            )
            lake.write_security_master(
                pd.DataFrame(
                    [{"ticker": "AAPL", "name": "Apple Inc.", "cik": "0000320193"}]
                )
            )

    def test_protocol_and_factory_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                self.assertIsInstance(lake, MarketDataStore)
            with RemoteDataClient(endpoint="https://example.com", api_token="t") as rc:
                self.assertIsInstance(rc, MarketDataStore)

            with patch.dict(os.environ, {"QUANT_DATA_ENDPOINT": "https://example.com", "QUANT_API_TOKEN": "t"}):
                store = open_data_store()
                self.assertIsInstance(store, RemoteDataClient)
                store.close()
                local = open_data_store(root_dir=tmpdir)
                self.assertIsInstance(local, DataLake)
                local.close()

    def test_fail_closed_when_no_tokens_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(lake_dir=tmpdir, token_policies={})
            client = TestClient(app)
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/v1/bars").status_code, 503)

    def test_auth_acl_and_round_trip_arrow_and_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lake_dir = Path(tmpdir) / "datalake"
            self._seed_lake(lake_dir)

            policies = {
                "admin-tok": {"user": "ray", "datasets": ["*"]},
                "bars-only-tok": {"user": "guest", "datasets": ["market_bars"]},
            }
            app = create_app(lake_dir=lake_dir, token_policies=policies)
            http = TestClient(app)
            adapter = _TestClientSessionAdapter(http)

            # Missing / invalid token -> 401
            self.assertEqual(http.get("/v1/bars").status_code, 401)
            bad = RemoteDataClient(endpoint="http://testserver", api_token="wrong", session=adapter)
            with self.assertRaises(PermissionError):
                bad.read_bars(["AAPL"])

            # Restricted user: allowed on bars, 403 on security_master
            guest = RemoteDataClient(endpoint="http://testserver", api_token="bars-only-tok", session=adapter)
            bars_guest = guest.read_bars(["AAPL"], timespan="minute", adjusted=True)
            self.assertEqual(len(bars_guest), 2)
            with self.assertRaises(PermissionError):
                guest.read_security_master()

            # Empty slice round-trip (Arrow IPC empty schema check)
            empty_df = guest.read_bars(["ZZZZ"], timespan="minute", adjusted=True, fmt="arrow")
            self.assertTrue(empty_df.empty)

            # Admin full round-trip in BOTH Arrow IPC and Parquet
            admin = RemoteDataClient(endpoint="http://testserver", api_token="admin-tok", session=adapter)
            for fmt in ("arrow", "parquet"):
                self.assertEqual(len(admin.read_bars(["AAPL", "MSFT"], timespan="minute", adjusted=True, fmt=fmt)), 4)
                self.assertEqual(len(admin.read_etf_constituents("SPY", fmt=fmt)), 1)
                multi_c = admin.read_etf_constituents(
                    composite_tickers=["SPY", "QQQ"],
                    start="2026-01-02",
                    end="2026-01-03",
                    constituent_tickers=["AAPL", "MSFT"],
                    fmt=fmt,
                )
                self.assertEqual(len(multi_c), 3)
                w = admin.read_etf_weights(
                    ["SPY", "QQQ"],
                    start="2026-01-02",
                    end="2026-01-03",
                    fmt=fmt,
                )
                self.assertAlmostEqual(w.loc[("SPY", "2026-01-03"), "AAPL"], 0.073)
                self.assertAlmostEqual(w.loc[("QQQ", "2026-01-02"), "MSFT"], 0.088)
                w_all = admin.read_etf_weights(
                    "SPY",
                    effective_date="2026-01-02",
                    include_non_equity=True,
                    fmt=fmt,
                )
                self.assertIn("USCODE:999USDZ92", w_all.columns)
                self.assertAlmostEqual(w_all.loc[("SPY", "2026-01-02"), "USCODE:999USDZ92"], 0.0026)
                self.assertEqual(len(admin.read_etf_nav_flows("SPY", fmt=fmt)), 1)
                self.assertEqual(len(admin.read_shares_outstanding(["AAPL"], fmt=fmt)), 1)
                self.assertEqual(len(admin.read_econ_calendar(["US"], fmt=fmt)), 1)
                self.assertEqual(len(admin.read_security_master(["AAPL"], fmt=fmt)), 1)

            # Remote Feather replay export sorted strictly by (ts, ticker)
            replay_out = Path(tmpdir) / "remote_replay.feather"
            admin.export_replay_feather(
                replay_out,
                tickers=["AAPL", "MSFT"],
                timespan="minute",
                adjusted=True,
                columns=["ts", "ticker", "close"],
                compression="uncompressed",
            )
            tbl = pa_feather.read_table(replay_out).to_pandas()
            self.assertEqual(tbl["ticker"].tolist(), ["AAPL", "MSFT", "AAPL", "MSFT"])
            self.assertTrue(tbl["ts"].is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
