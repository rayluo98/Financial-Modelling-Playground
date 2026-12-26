import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from ReferentialData.massiveData import (
    CONSTITUENT_COLUMNS,
    FUND_FLOWS_COLUMNS,
    MASSIVE_BASE_URL,
    MassiveAPI,
    MassiveEntitlementError,
    resolve_api_key,
)
from ReferentialData.polygonData import PolygonAPI


def _make_mock_response(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = str(payload)
    return resp


class TestMassiveETFGlobal(unittest.TestCase):
    def setUp(self) -> None:
        self.session = MagicMock()
        self.client_sdk = MagicMock()
        self.api = MassiveAPI(
            api_key="test-key-123",
            session=self.session,
            client=self.client_sdk,
        )

    def test_base_url_and_compat_alias(self) -> None:
        self.assertEqual(self.api.base_url, "https://api.massive.com")
        self.assertEqual(MASSIVE_BASE_URL, "https://api.massive.com")
        compat = PolygonAPI(api_key="test-key-123", session=self.session, client=self.client_sdk)
        self.assertIsInstance(compat, MassiveAPI)

    def test_resolve_api_key_precedence(self) -> None:
        with patch.dict(os.environ, {"MASSIVE_API_KEY": "env-massive", "POLYGON_API_KEY": "env-poly"}):
            self.assertEqual(resolve_api_key("explicit-key"), "explicit-key")
            self.assertEqual(resolve_api_key(), "env-massive")
        with patch.dict(os.environ, {"POLYGON_API_KEY": "env-poly"}, clear=True):
            self.assertEqual(resolve_api_key(), "env-poly")

    def test_get_etf_constituents_pagination_and_parquet_cache(self) -> None:
        page_1 = _make_mock_response(
            200,
            {
                "status": "OK",
                "results": [
                    {
                        "processed_date": "2026-12-20",
                        "effective_date": "2026-12-19",
                        "composite_ticker": "SPY",
                        "constituent_ticker": "AAPL",
                        "constituent_name": "APPLE INC",
                        "weight": 0.0721,
                        "shares_held": 170000000.0,
                        "market_value": 40000000000.0,
                        "constituent_rank": 1,
                        "isin": "US0378331005",
                    }
                ],
                "next_url": "https://api.massive.com/etf-global/v1/constituents?cursor=page2",
            },
        )
        page_2 = _make_mock_response(
            200,
            {
                "status": "OK",
                "results": [
                    {
                        "processed_date": "2026-12-20",
                        "effective_date": "2026-12-19",
                        "composite_ticker": "SPY",
                        "constituent_ticker": "MSFT",
                        "constituent_name": "MICROSOFT CORP",
                        "weight": 0.0685,
                        "shares_held": 90000000.0,
                        "market_value": 38000000000.0,
                        "isin": "US5949181045",
                    }
                ],
            },
        )
        self.session.get.side_effect = [page_1, page_2]

        with tempfile.TemporaryDirectory() as tmpdir:
            df = self.api.get_etf_constituents(
                "spy",
                effective_date="2026-12-19",
                cache_dir=tmpdir,
            )
            self.assertEqual(len(df), 2)
            for col in CONSTITUENT_COLUMNS:
                self.assertIn(col, df.columns)
            self.assertEqual(df["constituent_ticker"].tolist(), ["AAPL", "MSFT"])
            self.assertEqual(df.loc[0, "constituent_rank"], 1)
            self.assertAlmostEqual(df["weight"].sum(), 0.1406, places=4)
            self.assertEqual(self.session.get.call_count, 2)

            # Verify default sort matches live Massive ETF Global API constraint
            first_call_args = self.session.get.call_args_list[0]
            self.assertEqual(first_call_args.kwargs["params"]["sort"], "processed_date.desc")

            # Second call with cache_dir must read from Parquet cache (no HTTP call)
            cached_path = Path(tmpdir) / "etf_constituents" / "SPY" / "SPY_2026-12-19.parquet"
            self.assertTrue(cached_path.is_file())
            df_cached = self.api.get_etf_constituents(
                "SPY",
                effective_date="2026-12-19",
                cache_dir=tmpdir,
            )
            self.assertEqual(len(df_cached), 2)
            self.assertEqual(self.session.get.call_count, 2)

            # Verify next_url call did not re-send initial params
            second_call_args = self.session.get.call_args_list[1]
            self.assertEqual(
                second_call_args.args[0],
                "https://api.massive.com/etf-global/v1/constituents?cursor=page2",
            )
            self.assertIsNone(second_call_args.kwargs["params"])

    def test_get_etf_fund_flows_nav(self) -> None:
        self.session.get.return_value = _make_mock_response(
            200,
            {
                "status": "OK",
                "results": [
                    {
                        "effective_date": "2026-12-19",
                        "processed_date": "2026-12-20",
                        "composite_ticker": "SPY",
                        "nav": 602.044248,
                        "fund_flow": 150000000.0,
                        "shares_outstanding": 1037032116,
                    }
                ],
            },
        )
        df = self.api.get_etf_fund_flows_nav("SPY", effective_date_gte="2026-12-01")
        self.assertEqual(self.session.get.call_args.kwargs["params"]["sort"], "processed_date.desc")
        self.assertEqual(len(df), 1)
        for col in FUND_FLOWS_COLUMNS:
            self.assertIn(col, df.columns)
        self.assertAlmostEqual(df.loc[0, "nav"], 602.044248)
        self.assertEqual(df.loc[0, "shares_outstanding"], 1037032116)

    def test_get_etf_profile(self) -> None:
        self.session.get.return_value = _make_mock_response(
            200,
            {
                "status": "OK",
                "results": [
                    {
                        "composite_ticker": "SPY",
                        "primary_benchmark": "S&P 500 Index",
                        "discount_premium": -0.0002,
                        "weighting_methodology": "Modified Market Cap",
                    }
                ],
            },
        )
        df = self.api.get_etf_profile("spy")
        self.assertEqual(len(df), 1)
        self.assertEqual(df.loc[0, "primary_benchmark"], "S&P 500 Index")

    def test_entitlement_error_on_403_and_not_authorized(self) -> None:
        self.session.get.return_value = _make_mock_response(
            403,
            {"status": "NOT_AUTHORIZED", "message": "Plan does not include ETF Global"},
        )
        with self.assertRaises(MassiveEntitlementError) as ctx:
            self.api.get_etf_constituents("SPY")
        self.assertIn("ETF Global Constituents", str(ctx.exception))

        self.session.get.return_value = _make_mock_response(
            200,
            {"status": "NOT_AUTHORIZED", "message": "Missing entitlement"},
        )
        with self.assertRaises(MassiveEntitlementError) as ctx2:
            self.api.get_etf_fund_flows_nav("SPY")
        self.assertIn("ETF Global Fund Flows", str(ctx2.exception))

        self.session.get.return_value = _make_mock_response(
            404,
            {"status": "ERROR", "error": "Unknown API Key"},
        )
        with self.assertRaises(MassiveEntitlementError) as ctx3:
            self.api.get_etf_profile("SPY")
        self.assertIn("Unknown API Key", str(ctx3.exception))

    def test_save_parquet_writes_real_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
            out = MassiveAPI._saveParquet(df, "AAPL", "test_bars", path=tmpdir, override=True)
            self.assertEqual(out.suffix, ".parquet")
            loaded = pd.read_parquet(out)
            self.assertEqual(loaded["a"].tolist(), [1, 2])

    def test_get_data_forwards_multiplier(self) -> None:
        self.client_sdk.list_aggs.return_value = [{"close": 100.0}]
        rows = self.api.getData("AAPL", multiplier=5, timespan="minute", from_="2026-01-01", to_="2026-01-02")
        self.assertEqual(len(rows), 1)
        self.client_sdk.list_aggs.assert_called_once_with(
            ticker="AAPL",
            multiplier=5,
            timespan="minute",
            from_="2026-01-01",
            to="2026-01-02",
            limit=50000,
            adjusted=True,
        )

    def test_get_prices_sequential_and_parallel(self) -> None:
        self.client_sdk.list_aggs.return_value = [
            {"timestamp": 1700000000000, "close": 100.0},
            {"timestamp": 1700086400000, "close": 101.0},
        ]
        with patch("ReferentialData.massiveData.time.sleep"):
            seq_hist, seq_err = self.api.getPrices(["AAPL"], timespan="day", _parallel=False)
        self.assertIn("AAPL", seq_hist)
        self.assertEqual(seq_err, {})

        par_hist, par_err = self.api.getPrices(["AAPL", "MSFT"], timespan="day", _parallel=True, max_workers=2)
        self.assertEqual(set(par_hist.keys()), {"AAPL", "MSFT"})
        self.assertEqual(par_err, {})


if __name__ == "__main__":
    unittest.main()
