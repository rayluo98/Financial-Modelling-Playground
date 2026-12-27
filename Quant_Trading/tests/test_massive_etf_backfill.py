import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from ReferentialData.dataLake import DataLake
from ReferentialData.massiveEtfBackfill import run_backfill


def _mock_resp(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = json.dumps(payload)
    return resp


class TestMassiveEtfBackfill(unittest.TestCase):
    def test_backfill_streams_shards_mirrors_and_resumes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            lake_dir = base / "datalake"
            mirror_dir = base / "mirror"
            logs_dir = base / "_Logs"
            logs_dir.mkdir()

            # Pre-seed state so 2026-11 is skipped on resume
            state_file = logs_dir / "massive_etf_backfill_state.json"
            state_file.write_text(
                json.dumps(
                    {
                        "nav_years_done": ["2025"],
                        "const_months_done": ["2026-11"],
                        "errors": {},
                    }
                ),
                encoding="utf-8",
            )

            seen_urls: list[str] = []

            def make_session():
                sess = MagicMock()

                def fake_get(url, params=None, timeout=45.0):
                    seen_urls.append(url)
                    if url.endswith("/etf-global/v1/fund-flows"):
                        # First call hits 429 to test backoff retry
                        if sum(1 for u in seen_urls if u.endswith("/fund-flows")) == 1:
                            return _mock_resp(429, {"status": "ERROR", "error": "rate limit"})
                        return _mock_resp(
                            200,
                            {
                                "results": [
                                    {
                                        "effective_date": "2026-12-01",
                                        "processed_date": "2026-12-01",
                                        "composite_ticker": "SPY",
                                        "nav": 700.0,
                                        "fund_flow": 100.0,
                                        "shares_outstanding": 1000000,
                                    }
                                ]
                            },
                        )
                    if url.endswith("/etf-global/v1/constituents"):
                        eff = (params or {}).get("effective_date")
                        if eff == "2026-12-01":
                            return _mock_resp(
                                200,
                                {
                                    "results": [
                                        {
                                            "effective_date": "2026-12-01",
                                            "composite_ticker": "SPY",
                                            "constituent_ticker": "AAPL",
                                            "weight": 0.075,
                                        },
                                        {
                                            "effective_date": "2026-12-01",
                                            "composite_ticker": "SPY",
                                            "constituent_ticker": "MSFT",
                                            "weight": 0.068,
                                        },
                                    ],
                                    "next_url": "https://api.massive.com/etf-global/v1/constituents?page=2",
                                },
                            )
                        return _mock_resp(200, {"results": []})
                    if "page=2" in url:
                        return _mock_resp(
                            200,
                            {
                                "results": [
                                    {
                                        "effective_date": "2026-12-01",
                                        "composite_ticker": "SPY",
                                        "constituent_ticker": None,
                                        "constituent_name": "US DOLLAR",
                                        "us_code": "999USDZ92",
                                        "security_type": "Currency",
                                        "weight": 0.002,
                                    },
                                    {
                                        "effective_date": "2026-12-01",
                                        "composite_ticker": "QQQ",
                                        "constituent_ticker": "AAPL",
                                        "weight": 0.080,
                                    },
                                ]
                            },
                        )
                    raise AssertionError(f"Unexpected URL: {url}")

                sess.get.side_effect = fake_get
                return sess

            summary = run_backfill(
                lake_dir=lake_dir,
                logs_dir=logs_dir,
                mirror_dir=mirror_dir,
                nav_start="2025-01-01",
                const_start="2026-11-01",
                end="2026-12-02",
                workers=2,
                shard_rows=2,  # forces multiple Snappy shards + DuckDB compaction
                session_factory=make_session,
                sleeper=lambda _: None,
            )

            self.assertEqual(summary["nav_years_completed"], ["2026"])
            self.assertEqual(summary["nav_rows_written"], 1)
            self.assertEqual(summary["const_months_completed"], ["2026-12"])
            self.assertEqual(summary["const_rows_read"], 4)
            self.assertEqual(summary["const_errors"], 0)

            # Verify mirrored partitions match primary lake
            nav_part = Path("etf_nav_flows/year=2026/part.parquet")
            const_part = Path("etf_constituents/year=2026/month=12/part.parquet")
            self.assertTrue((lake_dir / nav_part).is_file())
            self.assertTrue((mirror_dir / nav_part).is_file())
            self.assertEqual((lake_dir / nav_part).stat().st_size, (mirror_dir / nav_part).stat().st_size)
            self.assertTrue((lake_dir / const_part).is_file())
            self.assertTrue((mirror_dir / const_part).is_file())
            self.assertEqual((lake_dir / const_part).stat().st_size, (mirror_dir / const_part).stat().st_size)

            # Verify PID removed and state persisted
            self.assertFalse((logs_dir / "massive_etf_backfill.pid").exists())
            saved = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(set(saved["nav_years_done"]), {"2025", "2026"})
            self.assertEqual(set(saved["const_months_done"]), {"2026-11", "2026-12"})

            # Read back via DataLake & mirror
            for root in (lake_dir, mirror_dir):
                with DataLake(root) as lake:
                    w = lake.read_etf_weights(["SPY", "QQQ"], effective_date="2026-12-01")
                    self.assertAlmostEqual(w.loc[("SPY", "2026-12-01"), "AAPL"], 0.075)
                    self.assertAlmostEqual(w.loc[("QQQ", "2026-12-01"), "AAPL"], 0.080)
                    w_all = lake.read_etf_weights("SPY", effective_date="2026-12-01", include_non_equity=True)
                    self.assertIn("USCODE:999USDZ92", w_all.columns)


if __name__ == "__main__":
    unittest.main()
