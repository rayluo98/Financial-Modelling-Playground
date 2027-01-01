"""Resumable, rate-limited free-tier Massive REST catchup worker.

Polls ``https://api.massive.com/v2/aggs/ticker/{ticker}/range/1/{timespan}/{start}/{end}``
with a strict monotonic pacer (default ``12.6s`` per HTTP request, safely under
the 5 requests/minute free tier), follows ``next_url`` pagination, handles HTTP
``429`` with explicit backoff retries, and checkpoints completed tickers
atomically so the process can be safely stopped/killed and resumed anytime.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import signal
import time
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
import requests

try:
    from configLoader import StorageConfig
    from ReferentialData.dataLake import DataLake, _normalize_nullable_bool
    from ReferentialData.massiveData import MASSIVE_BASE_URL, resolve_api_key
except ImportError:
    from configLoader import StorageConfig
    from dataLake import DataLake, _normalize_nullable_bool
    from massiveData import MASSIVE_BASE_URL, resolve_api_key

logger = logging.getLogger(__name__)

BAR_COLUMNS = [
    "ticker",
    "ts",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "vwap",
    "transactions",
    "otc",
]

PRIORITY_ETFS = (
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "TLT",
    "GLD",
    "EFA",
    "EEM",
    "LQD",
    "IUSB",
    "SPYI",
)

PHASE_SPECS: dict[str, dict[str, Any]] = {
    "day_raw": {"timespan": "day", "adjusted": False, "flush_every": 10},
    "day_adj": {"timespan": "day", "adjusted": True, "flush_every": 10},
    "hour_raw": {"timespan": "hour", "adjusted": False, "flush_every": 10},
    "hour_adj": {"timespan": "hour", "adjusted": True, "flush_every": 10},
    "minute_raw": {"timespan": "minute", "adjusted": False, "flush_every": 20},
}


class MonotonicPacer:
    """Rate limiter enforcing a minimum wall-clock gap between consecutive calls."""

    def __init__(
        self,
        min_interval_sec: float = 12.6,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_sec = float(min_interval_sec)
        self._clock = clock
        self._sleeper = sleeper
        self._last_ts: Optional[float] = None

    def wait(self) -> None:
        now = self._clock()
        if self._last_ts is not None and self.min_interval_sec > 0:
            elapsed = now - self._last_ts
            remaining = self.min_interval_sec - elapsed
            if remaining > 0:
                self._sleeper(remaining)
                now = self._clock()
        self._last_ts = now


def _build_session(api_key: str) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }
    )
    return session


def aggs_rows_to_df(ticker: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert Massive ``/v2/aggs`` JSON result rows to canonical ``DataLake`` bar columns."""
    if not rows:
        return pd.DataFrame(columns=BAR_COLUMNS)

    raw = pd.DataFrame(rows)
    if "t" not in raw.columns or "c" not in raw.columns:
        return pd.DataFrame(columns=BAR_COLUMNS)

    out = pd.DataFrame(
        {
            "ticker": ticker.upper(),
            "ts": pd.to_datetime(raw["t"], unit="ms", utc=True, errors="coerce"),
            "open": pd.to_numeric(raw["o"], errors="coerce") if "o" in raw.columns else pd.NA,
            "high": pd.to_numeric(raw["h"], errors="coerce") if "h" in raw.columns else pd.NA,
            "low": pd.to_numeric(raw["l"], errors="coerce") if "l" in raw.columns else pd.NA,
            "close": pd.to_numeric(raw["c"], errors="coerce"),
            "volume": pd.to_numeric(raw["v"], errors="coerce") if "v" in raw.columns else pd.NA,
            "vwap": pd.to_numeric(raw["vw"], errors="coerce") if "vw" in raw.columns else pd.NA,
            "transactions": pd.to_numeric(raw["n"], errors="coerce") if "n" in raw.columns else pd.NA,
            "otc": _normalize_nullable_bool(raw["otc"])
            if "otc" in raw.columns
            else pd.Series(pd.NA, index=raw.index, dtype="boolean"),
        }
    )
    out = out.dropna(subset=["ts"]).reset_index(drop=True)
    return out[BAR_COLUMNS]


def fetch_ticker_aggs(
    session: requests.Session,
    pacer: MonotonicPacer,
    ticker: str,
    timespan: str,
    adjusted: bool,
    start: str,
    end: str,
    base_url: str = MASSIVE_BASE_URL,
    timeout: float = 30.0,
    backoff_429_sec: float = 65.0,
    max_retries: int = 5,
    sleeper: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Fetch paginated Massive ``/v2/aggs`` bars with pacing on every HTTP call and 429 backoff."""
    tkr = ticker.upper()
    url: Optional[str] = f"{base_url.rstrip('/')}/v2/aggs/ticker/{tkr}/range/1/{timespan}/{start}/{end}"
    params: Optional[dict[str, Any]] = {
        "adjusted": "true" if adjusted else "false",
        "sort": "asc",
        "limit": 50000,
    }
    all_rows: list[dict[str, Any]] = []

    while url:
        payload: Optional[dict[str, Any]] = None
        for attempt in range(1, max_retries + 1):
            pacer.wait()
            try:
                resp = session.get(url, params=params, timeout=timeout)
            except requests.RequestException as exc:
                wait_s = min(60.0, 5.0 * (2 ** (attempt - 1)))
                logger.warning(
                    "Network error on %s (%s, attempt %d/%d): %s; sleeping %.1fs",
                    tkr,
                    timespan,
                    attempt,
                    max_retries,
                    exc,
                    wait_s,
                )
                if attempt == max_retries:
                    raise RuntimeError(
                        f"Exhausted retries on network error for {tkr} ({timespan}): {exc}"
                    ) from exc
                sleeper(wait_s)
                continue
            if resp.status_code == 429:
                logger.warning(
                    "HTTP 429 on %s (%s, attempt %d/%d); sleeping %.1fs",
                    tkr,
                    timespan,
                    attempt,
                    max_retries,
                    backoff_429_sec,
                )
                if attempt == max_retries:
                    raise RuntimeError(f"Exhausted retries on HTTP 429 for {tkr} ({timespan})")
                sleeper(backoff_429_sec)
                continue
            if resp.status_code in (500, 502, 503, 504):
                logger.warning(
                    "HTTP %d on %s (%s, attempt %d/%d); sleeping 10.0s",
                    resp.status_code,
                    tkr,
                    timespan,
                    attempt,
                    max_retries,
                )
                if attempt == max_retries:
                    raise RuntimeError(f"Exhausted retries on HTTP {resp.status_code} for {tkr} ({timespan})")
                sleeper(10.0)
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"Massive aggs error for {tkr} [HTTP {resp.status_code}]: {resp.text[:300]}")
            payload = resp.json()
            break

        params = None  # next_url already carries pagination parameters
        if not isinstance(payload, dict):
            break
        all_rows.extend(payload.get("results") or [])
        next_url = payload.get("next_url")
        url = next_url if isinstance(next_url, str) and next_url.strip() else None

    return aggs_rows_to_df(tkr, all_rows)


def discover_phase_tickers(lake: DataLake, phase: str) -> list[str]:
    """Discover existing tickers across all lake partitions for a catchup phase."""
    spec = PHASE_SPECS[phase]
    adj_tag = "true" if spec["adjusted"] else "false"
    base_dir = lake.root / "market_bars" / f"timespan={spec['timespan']}" / f"adjusted={adj_tag}"
    files = sorted(base_dir.rglob("*.parquet")) if base_dir.is_dir() else []
    if not files and phase == "day_adj":
        # Bootstrap day_adj universe from hour_adj or day_raw when initializing
        for fb_ts, fb_adj in (("hour", "true"), ("day", "false")):
            fb_dir = lake.root / "market_bars" / f"timespan={fb_ts}" / f"adjusted={fb_adj}"
            if fb_dir.is_dir():
                files = sorted(fb_dir.rglob("*.parquet"))
                if files:
                    break
    if not files:
        return []

    file_list = lake._sql_file_list(files)
    df = lake.connection.execute(
        f"SELECT DISTINCT ticker FROM read_parquet({file_list}, union_by_name=true) ORDER BY ticker"
    ).df()
    tickers = sorted({str(t).strip().upper() for t in df["ticker"].tolist() if t and str(t).strip()})

    if spec["timespan"] == "minute":
        priority = [t for t in PRIORITY_ETFS if t in set(tickers)]
        priority_set = set(priority)
        return priority + [t for t in tickers if t not in priority_set]
    return tickers


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"completed": {}, "errors": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("completed", {})
            data.setdefault("errors", {})
            return data
    except Exception as exc:
        logger.warning("Could not load state file %s (%s); starting fresh.", state_path, exc)
    return {"completed": {}, "errors": {}}


def save_state(
    state_path: Path,
    state: dict[str, Any],
    retries: int = 3,
    retry_sleep: float = 5.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    tmp_path = state_path.with_suffix(".json.tmp")
    payload = json.dumps(state, indent=2)
    last_err: Optional[OSError] = None
    for attempt in range(1, retries + 1):
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, state_path)
            return
        except OSError as exc:
            last_err = exc
            if attempt == retries:
                break
            logger.warning(
                "SMB/IO error saving state %s (attempt %d/%d): %s; sleeping %.1fs",
                state_path,
                attempt,
                retries,
                exc,
                retry_sleep,
            )
            sleeper(retry_sleep)
    raise RuntimeError(f"Failed saving state {state_path} after {retries} attempts: {last_err}") from last_err


def run_catchup(
    lake_dir: str | Path,
    logs_dir: str | Path,
    start: str = "2025-01-01",
    end: Optional[str] = None,
    phases: Optional[list[str]] = None,
    tickers_override: Optional[list[str]] = None,
    min_interval_sec: float = 12.6,
    backoff_429_sec: float = 65.0,
    max_tickers: Optional[int] = None,
    session: Optional[requests.Session] = None,
    pacer: Optional[MonotonicPacer] = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, dict[str, int]]:
    """Run resumable, rate-limited Massive catchup across one or more bar phases."""
    end_date = end or dt.date.today().strftime("%Y-%m-%d")
    chosen_phases = phases or list(PHASE_SPECS.keys())
    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)
    state_path = logs_path / "massive_catchup_state.json"
    pid_path = logs_path / "massive_catchup.pid"

    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    stop_requested = [False]

    def _handle_stop(signum, frame) -> None:
        logger.info("Received signal %s; flushing current batch and exiting cleanly.", signum)
        stop_requested[0] = True

    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)
    except ValueError:
        pass  # non-main thread in tests

    owns_session = session is None
    http = session or _build_session(resolve_api_key())
    rate_pacer = pacer or MonotonicPacer(min_interval_sec=min_interval_sec, sleeper=sleeper)
    state = load_state(state_path)
    summary: dict[str, dict[str, int]] = {}

    try:
        with DataLake(lake_dir) as lake:
            for phase in chosen_phases:
                if stop_requested[0]:
                    break
                spec = PHASE_SPECS[phase]
                timespan = spec["timespan"]
                adjusted = spec["adjusted"]
                flush_every = spec["flush_every"]

                if tickers_override:
                    phase_tickers = sorted({t.strip().upper() for t in tickers_override if t.strip()})
                else:
                    phase_tickers = discover_phase_tickers(lake, phase)

                done_set = set(state["completed"].get(phase, []))
                pending = [t for t in phase_tickers if t not in done_set]
                if max_tickers is not None:
                    pending = pending[:max_tickers]

                logger.info(
                    "Phase %s (%s, adjusted=%s): %d total, %d done, %d pending (%s..%s)",
                    phase,
                    timespan,
                    adjusted,
                    len(phase_tickers),
                    len(done_set),
                    len(pending),
                    start,
                    end_date,
                )

                stats = {"done": 0, "skipped_existing": len(done_set), "rows_written": 0, "errors": 0}
                buffer: list[pd.DataFrame] = []
                batch_tickers: list[str] = []

                def _flush() -> None:
                    if buffer:
                        combined = pd.concat(buffer, ignore_index=True)
                        if not combined.empty:
                            lake.write_bars(combined, timespan=timespan, adjusted=adjusted)
                            stats["rows_written"] += len(combined)
                        buffer.clear()
                    if batch_tickers:
                        completed_list = state["completed"].setdefault(phase, [])
                        completed_set = set(completed_list)
                        for bt in batch_tickers:
                            if bt not in completed_set:
                                completed_list.append(bt)
                                completed_set.add(bt)
                        save_state(state_path, state)
                        logger.info(
                            "Flushed phase=%s batch=%s (done_in_phase=%d/%d, rows_written=%d)",
                            phase,
                            ",".join(batch_tickers),
                            len(completed_list),
                            len(phase_tickers),
                            stats["rows_written"],
                        )
                        batch_tickers.clear()

                for idx, tkr in enumerate(pending, start=1):
                    if stop_requested[0]:
                        break
                    try:
                        df = fetch_ticker_aggs(
                            session=http,
                            pacer=rate_pacer,
                            ticker=tkr,
                            timespan=timespan,
                            adjusted=adjusted,
                            start=start,
                            end=end_date,
                            backoff_429_sec=backoff_429_sec,
                            sleeper=sleeper,
                        )
                        if not df.empty:
                            buffer.append(df)
                        batch_tickers.append(tkr)
                        stats["done"] += 1
                        logger.info(
                            "[%s %d/%d] %s: %d bars",
                            phase,
                            idx,
                            len(pending),
                            tkr,
                            len(df),
                        )
                    except Exception as exc:
                        stats["errors"] += 1
                        err_map = state["errors"].setdefault(phase, {})
                        err_map[tkr] = str(exc)[:300]
                        save_state(state_path, state)
                        logger.error("[%s %d/%d] %s FAILED: %s", phase, idx, len(pending), tkr, exc)

                    if len(batch_tickers) >= flush_every:
                        _flush()

                _flush()
                summary[phase] = stats
    finally:
        if owns_session:
            http.close()
        pid_path.unlink(missing_ok=True)
        try:
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)
        except ValueError:
            pass

    return summary


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Resumable rate-limited free-tier Massive OHLCV catchup worker."
    )
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Target Parquet DataLake directory")
    parser.add_argument("--logs-dir", default=str(cfg.logs_dir), help="Directory for checkpoint state and PID file")
    parser.add_argument("--start", default="2025-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="End date (YYYY-MM-DD, defaults to today)")
    parser.add_argument(
        "--phases",
        nargs="+",
        default=list(PHASE_SPECS.keys()),
        choices=list(PHASE_SPECS.keys()),
        help="Ordered phases to run",
    )
    parser.add_argument("--tickers", nargs="+", default=None, help="Optional explicit ticker list override")
    parser.add_argument("--min-interval", type=float, default=12.6, help="Minimum seconds between HTTP requests")
    parser.add_argument("--backoff-429", type=float, default=65.0, help="Seconds to sleep after HTTP 429")
    parser.add_argument("--max-tickers", type=int, default=None, help="Optional cap per phase (for testing)")
    args = parser.parse_args()

    summary = run_catchup(
        lake_dir=args.lake_dir,
        logs_dir=args.logs_dir,
        start=args.start,
        end=args.end,
        phases=args.phases,
        tickers_override=args.tickers,
        min_interval_sec=args.min_interval,
        backoff_429_sec=args.backoff_429,
        max_tickers=args.max_tickers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
