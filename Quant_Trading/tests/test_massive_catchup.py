import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from ReferentialData.dataLake import DataLake
from ReferentialData.massiveCatchup import (
    BAR_COLUMNS,
    MonotonicPacer,
    aggs_rows_to_df,
    fetch_ticker_aggs,
    run_catchup,
)


def _mock_resp(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = json.dumps(payload)
    return resp


class TestMassiveCatchup(unittest.TestCase):
    def test_pagination_pacing_and_429_backoff(self) -> None:
        fake_now = [0.0]
        sleeps: list[float] = []

        def fake_clock() -> float:
            return fake_now[0]

        def fake_sleep(sec: float) -> None:
            sleeps.append(sec)
            fake_now[0] += sec

        pacer = MonotonicPacer(min_interval_sec=12.6, clock=fake_clock, sleeper=fake_sleep)
        session = MagicMock()
        session.get.side_effect = [
            _mock_resp(429, {"status": "ERROR", "error": "rate limit"}),
            _mock_resp(
                200,
                {
                    "status": "OK",
                    "results": [{"t": 1735794000000, "o": 100.0, "h": 102.0, "l": 99.0, "c": 101.0, "v": 500, "vw": 100.5, "n": 10}],
                    "next_url": "https://api.massive.com/v2/aggs/page2",
                },
            ),
            _mock_resp(
                200,
                {
                    "status": "OK",
                    "results": [{"t": 1735880400000, "o": 101.0, "h": 103.0, "l": 100.0, "c": 102.5, "v": 600, "vw": 101.5, "n": 12}],
                },
            ),
        ]

        df = fetch_ticker_aggs(
            session=session,
            pacer=pacer,
            ticker="spy",
            timespan="day",
            adjusted=False,
            start="2025-01-01",
            end="2025-01-10",
            backoff_429_sec=65.0,
            sleeper=fake_sleep,
        )
        self.assertEqual(list(df.columns), BAR_COLUMNS)
        self.assertEqual(len(df), 2)
        self.assertEqual(df["ticker"].tolist(), ["SPY", "SPY"])
        self.assertEqual(session.get.call_count, 3)
        # First request did not wait; 429 triggered 65s backoff; next_url page waited 12.6s
        self.assertIn(65.0, sleeps)
        self.assertIn(12.6, sleeps)
        # Verify next_url call did not re-send initial query params
        self.assertIsNone(session.get.call_args_list[2].kwargs["params"])

    def test_checkpoint_resume_skips_completed_tickers(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            lake_dir = base / "datalake"
            logs_dir = base / "_Logs"
            logs_dir.mkdir()
            state_file = logs_dir / "massive_catchup_state.json"
            state_file.write_text(json.dumps({"completed": {"day_raw": ["AAPL"]}, "errors": {}}), encoding="utf-8")

            session = MagicMock()
            session.get.return_value = _mock_resp(
                200,
                {
                    "status": "OK",
                    "results": [{"t": 1735794000000, "o": 420.0, "h": 425.0, "l": 419.0, "c": 423.0, "v": 1000, "vw": 422.0, "n": 50}],
                },
            )
            pacer = MonotonicPacer(min_interval_sec=0.0)
            summary = run_catchup(
                lake_dir=lake_dir,
                logs_dir=logs_dir,
                start="2025-01-01",
                end="2025-01-10",
                phases=["day_raw"],
                tickers_override=["AAPL", "MSFT"],
                session=session,
                pacer=pacer,
            )
            self.assertEqual(summary["day_raw"]["done"], 1)
            self.assertEqual(summary["day_raw"]["skipped_existing"], 1)
            self.assertEqual(summary["day_raw"]["rows_written"], 1)
            self.assertEqual(session.get.call_count, 1)
            self.assertIn("/MSFT/", session.get.call_args.args[0])

            # Checkpoint updated and PID file removed on clean exit
            updated = json.loads(state_file.read_text(encoding="utf-8"))
            self.assertEqual(set(updated["completed"]["day_raw"]), {"AAPL", "MSFT"})
            self.assertFalse((logs_dir / "massive_catchup.pid").exists())

            with DataLake(lake_dir) as lake:
                bars = lake.read_bars(["MSFT"], timespan="day", adjusted=False)
                self.assertEqual(len(bars), 1)
                self.assertAlmostEqual(bars.loc[0, "close"], 423.0)

    def test_aggs_rows_to_df_empty_and_otc_dtype(self) -> None:
        self.assertTrue(aggs_rows_to_df("SPY", []).empty)
        df = aggs_rows_to_df(
            "SPY",
            [{"t": 1735794000000, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 10, "otc": 1.0}],
        )
        self.assertEqual(str(df["otc"].dtype), "boolean")
        self.assertIs(bool(df.loc[0, "otc"]), True)

    def test_fetch_recovers_from_transient_network_error(self) -> None:
        import requests

        sleeps: list[float] = []
        session = MagicMock()
        session.get.side_effect = [
            requests.ConnectionError("remote disconnected"),
            _mock_resp(
                200,
                {
                    "status": "OK",
                    "results": [{"t": 1735794000000, "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.5, "v": 200}],
                },
            ),
        ]
        pacer = MonotonicPacer(min_interval_sec=0.0, sleeper=sleeps.append)
        df = fetch_ticker_aggs(
            session=session,
            pacer=pacer,
            ticker="SPY",
            timespan="hour",
            adjusted=False,
            start="2025-01-01",
            end="2025-01-02",
            sleeper=sleeps.append,
        )
        self.assertEqual(len(df), 1)
        self.assertAlmostEqual(df.loc[0, "close"], 100.5)
        self.assertEqual(session.get.call_count, 2)
        self.assertEqual(sleeps, [5.0])

    def test_discover_phase_tickers_scans_all_minute_partitions_and_prioritizes_etfs(self) -> None:
        import pandas as pd
        from ReferentialData.massiveCatchup import discover_phase_tickers

        with tempfile.TemporaryDirectory() as tmpdir:
            with DataLake(tmpdir) as lake:
                lake.write_bars(
                    pd.DataFrame(
                        [
                            {"ticker": "AAPL", "ts": "2024-12-30T15:00:00Z", "close": 250.0},
                            {"ticker": "MSFT", "ts": "2024-12-30T15:00:00Z", "close": 420.0},
                            {"ticker": "SPY", "ts": "2024-12-30T15:00:00Z", "close": 590.0},
                            {"ticker": "ZZZ", "ts": "2025-01-02T15:00:00Z", "close": 10.0},
                        ]
                    ),
                    timespan="minute",
                    adjusted=False,
                )
                tickers = discover_phase_tickers(lake, "minute_raw")
                self.assertEqual(tickers, ["SPY", "AAPL", "MSFT", "ZZZ"])


if __name__ == "__main__":
    unittest.main()
