"""Resumable full-universe Massive ETF Global backfill worker.

Streams ticker-less date queries from:
- ``GET /etf-global/v1/fund-flows``   (yearly batches, newest year first)
- ``GET /etf-global/v1/constituents`` (monthly DuckDB-compacted batches, newest month first)

Writes canonical ZSTD Parquet partitions into :class:`ReferentialData.dataLake.DataLake`,
optionally mirrors each completed partition atomically to a secondary directory,
and checkpoints progress to ``<logs_dir>/massive_etf_backfill_state.json``.
"""

from __future__ import annotations

import argparse
import calendar
import concurrent.futures
import datetime as dt
import json
import logging
import os
import shutil
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd
import requests

try:
    from configLoader import StorageConfig
    from ReferentialData.dataLake import DataLake, _ensure_constituent_key
    from ReferentialData.massiveData import (
        CONSTITUENT_COLUMNS,
        FUND_FLOWS_COLUMNS,
        MASSIVE_BASE_URL,
        resolve_api_key,
    )
except ImportError:
    from configLoader import StorageConfig
    from dataLake import DataLake, _ensure_constituent_key
    from massiveData import (
        CONSTITUENT_COLUMNS,
        FUND_FLOWS_COLUMNS,
        MASSIVE_BASE_URL,
        resolve_api_key,
    )

logger = logging.getLogger(__name__)

_CONST_NUM_COLS = ("weight", "shares_held", "market_value", "constituent_rank")
_NAV_NUM_COLS = ("nav", "fund_flow", "shares_outstanding")
_RETRY_BACKOFFS = (2.0, 4.0, 8.0, 16.0, 32.0, 32.0)

_thread_local = threading.local()


def _get_thread_session(api_key: str) -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            }
        )
        _thread_local.session = session
    return session


def _http_get_json_with_retry(
    session: requests.Session,
    url: str,
    params: Optional[dict[str, Any]],
    timeout: float = 45.0,
    max_attempts: int = 6,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """GET a Massive JSON endpoint with exponential backoff on 429/5xx/network errors."""
    last_err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            last_err = exc
            if attempt == max_attempts:
                break
            wait_s = _RETRY_BACKOFFS[min(attempt - 1, len(_RETRY_BACKOFFS) - 1)]
            logger.warning("Network error on %s (attempt %d/%d): %s; sleeping %.1fs", url, attempt, max_attempts, exc, wait_s)
            sleeper(wait_s)
            continue

        if resp.status_code == 429 or resp.status_code in (500, 502, 503, 504):
            last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            if attempt == max_attempts:
                break
            wait_s = _RETRY_BACKOFFS[min(attempt - 1, len(_RETRY_BACKOFFS) - 1)]
            logger.warning("HTTP %d on %s (attempt %d/%d); sleeping %.1fs", resp.status_code, url, attempt, max_attempts, wait_s)
            sleeper(wait_s)
            continue

        if resp.status_code >= 400:
            raise RuntimeError(f"Massive ETF Global error on {url} [HTTP {resp.status_code}]: {resp.text[:300]}")

        payload = resp.json()
        if not isinstance(payload, dict):
            raise RuntimeError(f"Unexpected non-object JSON payload from {url}")
        return payload

    raise RuntimeError(f"Exhausted {max_attempts} attempts for {url}: {last_err}")


def _normalize_rows(rows: list[dict[str, Any]], expected_cols: list[str], numeric_cols: tuple[str, ...]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=expected_cols)
    df = pd.DataFrame(rows)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = pd.NA
    out = df[expected_cols].copy()
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _normalize_constituent_shard(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = _normalize_rows(rows, CONSTITUENT_COLUMNS, _CONST_NUM_COLS)
    if df.empty:
        return df
    df["composite_ticker"] = df["composite_ticker"].astype(str).str.strip().str.upper()
    eff_dt = pd.to_datetime(df["effective_date"], errors="coerce")
    df = df.loc[eff_dt.notna()].copy()
    if df.empty:
        return df
    df["effective_date"] = eff_dt.loc[eff_dt.notna()].dt.strftime("%Y-%m-%d")
    return _ensure_constituent_key(df)


def _mirror_file(src_path: Path, lake_root: Path, mirror_root: Optional[Path]) -> None:
    if mirror_root is None or not src_path.is_file():
        return
    rel = src_path.relative_to(lake_root)
    dst_path = mirror_root / rel
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".parquet.tmp")
    shutil.copy2(src_path, tmp_path)
    os.replace(tmp_path, dst_path)


def _iter_year_ranges_desc(start_str: str, end_str: str) -> list[tuple[int, str, str]]:
    start_d = dt.date.fromisoformat(start_str)
    end_d = dt.date.fromisoformat(end_str)
    if start_d > end_d:
        return []
    out: list[tuple[int, str, str]] = []
    for year in range(end_d.year, start_d.year - 1, -1):
        y_start = max(start_d, dt.date(year, 1, 1))
        y_end = min(end_d, dt.date(year, 12, 31))
        out.append((year, y_start.isoformat(), y_end.isoformat()))
    return out


def _iter_month_ranges_desc(start_str: str, end_str: str) -> list[tuple[int, int, str, str]]:
    start_d = dt.date.fromisoformat(start_str)
    end_d = dt.date.fromisoformat(end_str)
    if start_d > end_d:
        return []
    out: list[tuple[int, int, str, str]] = []
    y, m = end_d.year, end_d.month
    while (y, m) >= (start_d.year, start_d.month):
        last_day = calendar.monthrange(y, m)[1]
        m_start = max(start_d, dt.date(y, m, 1))
        m_end = min(end_d, dt.date(y, m, last_day))
        out.append((y, m, m_start.isoformat(), m_end.isoformat()))
        if m == 1:
            y -= 1
            m = 12
        else:
            m -= 1
    return out


def _iter_days_in_range(start_str: str, end_str: str) -> list[str]:
    cur = dt.date.fromisoformat(start_str)
    end_d = dt.date.fromisoformat(end_str)
    days: list[str] = []
    while cur <= end_d:
        days.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return days


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"nav_years_done": [], "const_months_done": [], "errors": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("nav_years_done", [])
            data.setdefault("const_months_done", [])
            data.setdefault("errors", {})
            return data
    except Exception as exc:
        logger.warning("Could not load state file %s (%s); starting fresh.", state_path, exc)
    return {"nav_years_done": [], "const_months_done": [], "errors": {}}


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp_path, state_path)


def fetch_nav_year(
    session: requests.Session,
    start_date: str,
    end_date: str,
    base_url: str = MASSIVE_BASE_URL,
    limit: int = 5000,
    sleeper: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Fetch all fund-flow / NAV rows across the full ETF universe for a date range."""
    url: Optional[str] = f"{base_url.rstrip('/')}/etf-global/v1/fund-flows"
    params: Optional[dict[str, Any]] = {
        "effective_date.gte": start_date,
        "effective_date.lte": end_date,
        "limit": limit,
    }
    rows: list[dict[str, Any]] = []
    while url:
        payload = _http_get_json_with_retry(session, url, params, sleeper=sleeper)
        params = None
        rows.extend(payload.get("results") or [])
        next_url = payload.get("next_url")
        url = next_url if isinstance(next_url, str) and next_url.strip() else None
    return _normalize_rows(rows, FUND_FLOWS_COLUMNS, _NAV_NUM_COLS)


def stream_constituents_day_to_shards(
    day_str: str,
    shard_dir: Path,
    api_key: str,
    base_url: str = MASSIVE_BASE_URL,
    limit: int = 5000,
    shard_rows: int = 50_000,
    session: Optional[requests.Session] = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> tuple[str, int, int]:
    """Stream one calendar day's global ETF constituents directly into Snappy Parquet shards."""
    http = session if session is not None else _get_thread_session(api_key)
    url: Optional[str] = f"{base_url.rstrip('/')}/etf-global/v1/constituents"
    params: Optional[dict[str, Any]] = {
        "effective_date": day_str,
        "limit": limit,
    }

    buffer: list[dict[str, Any]] = []
    total_rows = 0
    shards_written = 0
    shard_dir.mkdir(parents=True, exist_ok=True)

    def _flush() -> None:
        nonlocal total_rows, shards_written
        if not buffer:
            return
        df = _normalize_constituent_shard(buffer)
        buffer.clear()
        if df.empty:
            return
        out_path = shard_dir / f"shard_{day_str}_{shards_written:06d}.parquet"
        df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
        total_rows += len(df)
        shards_written += 1

    while url:
        payload = _http_get_json_with_retry(http, url, params, sleeper=sleeper)
        params = None
        page_rows = payload.get("results") or []
        if page_rows:
            buffer.extend(page_rows)
            if len(buffer) >= shard_rows:
                _flush()
        next_url = payload.get("next_url")
        url = next_url if isinstance(next_url, str) and next_url.strip() else None

    _flush()
    return day_str, total_rows, shards_written


def run_backfill(
    lake_dir: str | Path,
    logs_dir: str | Path,
    mirror_dir: Optional[str | Path] = None,
    nav_start: str = "2017-04-03",
    const_start: str = "2020-01-01",
    end: Optional[str] = None,
    workers: int = 4,
    shard_rows: int = 50_000,
    skip_nav: bool = False,
    skip_constituents: bool = False,
    api_key: Optional[str] = None,
    base_url: str = MASSIVE_BASE_URL,
    session_factory: Optional[Callable[[], requests.Session]] = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run resumable full-universe Massive ETF Global backfill into ``DataLake``."""
    end_date = end or dt.date.today().strftime("%Y-%m-%d")
    resolved_key = "" if session_factory is not None else resolve_api_key(api_key)
    lake_path = Path(lake_dir)
    mirror_path = Path(mirror_dir) if mirror_dir is not None else None
    logs_path = Path(logs_dir)
    logs_path.mkdir(parents=True, exist_ok=True)
    state_path = logs_path / "massive_etf_backfill_state.json"
    pid_path = logs_path / "massive_etf_backfill.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    stop_requested = [False]

    def _handle_stop(signum, frame) -> None:
        logger.info("Received signal %s; stopping cleanly after current unit.", signum)
        stop_requested[0] = True

    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)
    except ValueError:
        pass  # non-main thread in tests

    state = load_state(state_path)
    summary: dict[str, Any] = {
        "nav_years_completed": [],
        "nav_rows_written": 0,
        "const_months_completed": [],
        "const_rows_read": 0,
        "const_errors": 0,
    }

    try:
        with DataLake(lake_path) as lake:
            # Phase 1: Full-universe yearly NAV / fund-flows
            if not skip_nav:
                nav_done = set(state["nav_years_done"])
                nav_session = session_factory() if session_factory is not None else _get_thread_session(resolved_key)
                try:
                    for year, y_start, y_end in _iter_year_ranges_desc(nav_start, end_date):
                        if stop_requested[0]:
                            break
                        if str(year) in nav_done:
                            logger.info("Skipping completed NAV year %d", year)
                            continue
                        t0 = time.perf_counter()
                        df = fetch_nav_year(
                            nav_session,
                            y_start,
                            y_end,
                            base_url=base_url,
                            sleeper=sleeper,
                        )
                        if not df.empty:
                            written = lake.write_etf_nav_flows(df)
                            for part in written:
                                _mirror_file(part, lake.root, mirror_path)
                        elapsed = time.perf_counter() - t0
                        state["nav_years_done"].append(str(year))
                        nav_done.add(str(year))
                        save_state(state_path, state)
                        summary["nav_years_completed"].append(str(year))
                        summary["nav_rows_written"] += len(df)
                        logger.info(
                            "NAV year=%d (%s..%s): %d rows in %.1fs (mirrored=%s)",
                            year,
                            y_start,
                            y_end,
                            len(df),
                            elapsed,
                            mirror_path is not None,
                        )
                finally:
                    if session_factory is not None:
                        nav_session.close()

            # Phase 2: Full-universe monthly constituents (newest month first)
            if not skip_constituents and not stop_requested[0]:
                const_done = set(state["const_months_done"])
                months = _iter_month_ranges_desc(const_start, end_date)
                for year, month, m_start, m_end in months:
                    if stop_requested[0]:
                        break
                    month_tag = f"{year:04d}-{month:02d}"
                    if month_tag in const_done:
                        logger.info("Skipping completed constituents month %s", month_tag)
                        continue

                    t0 = time.perf_counter()
                    days = _iter_days_in_range(m_start, m_end)
                    month_rows = 0
                    month_errors: dict[str, str] = {}

                    with tempfile.TemporaryDirectory(prefix=f"etf_stage_{month_tag}_") as tmpdir:
                        stage_root = Path(tmpdir) / "shards"
                        duckdb_tmp = Path(tmpdir) / "duckdb_tmp"
                        shard_dir = stage_root / f"year={year}" / f"month={month:02d}"

                        def _run_day(d_str: str) -> tuple[str, int, int]:
                            sess = session_factory() if session_factory is not None else None
                            try:
                                return stream_constituents_day_to_shards(
                                    day_str=d_str,
                                    shard_dir=shard_dir,
                                    api_key=resolved_key,
                                    base_url=base_url,
                                    shard_rows=shard_rows,
                                    session=sess,
                                    sleeper=sleeper,
                                )
                            finally:
                                if sess is not None:
                                    sess.close()

                        if workers <= 1:
                            for d_str in days:
                                if stop_requested[0]:
                                    break
                                try:
                                    _, rows_n, _ = _run_day(d_str)
                                    month_rows += rows_n
                                except Exception as exc:
                                    month_errors[d_str] = str(exc)[:300]
                                    logger.error("Constituents day %s FAILED: %s", d_str, exc)
                        else:
                            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                                fut_map = {ex.submit(_run_day, d_str): d_str for d_str in days}
                                for fut in concurrent.futures.as_completed(fut_map):
                                    d_str = fut_map[fut]
                                    try:
                                        _, rows_n, _ = fut.result()
                                        month_rows += rows_n
                                    except Exception as exc:
                                        month_errors[d_str] = str(exc)[:300]
                                        logger.error("Constituents day %s FAILED: %s", d_str, exc)

                        if stop_requested[0]:
                            logger.info("Stopped mid-month %s without committing partial state.", month_tag)
                            break

                        if month_errors:
                            state["errors"][month_tag] = month_errors
                            save_state(state_path, state)
                            summary["const_errors"] += len(month_errors)
                            logger.error(
                                "Month %s had %d failed day(s); NOT marking done so resume retries cleanly.",
                                month_tag,
                                len(month_errors),
                            )
                            continue

                        if month_rows > 0:
                            lake.compact_etf_constituent_shards(stage_root, temp_dir=duckdb_tmp)
                            part_path = lake.root / "etf_constituents" / f"year={year}" / f"month={month:02d}" / "part.parquet"
                            _mirror_file(part_path, lake.root, mirror_path)
                            size_mb = part_path.stat().st_size / (1024 * 1024) if part_path.is_file() else 0.0
                        else:
                            size_mb = 0.0

                    state["errors"].pop(month_tag, None)
                    state["const_months_done"].append(month_tag)
                    const_done.add(month_tag)
                    save_state(state_path, state)
                    elapsed = time.perf_counter() - t0
                    summary["const_months_completed"].append(month_tag)
                    summary["const_rows_read"] += month_rows
                    logger.info(
                        "Constituents month=%s: %d rows -> %.2f MB in %.1fs (done=%d/%d, mirrored=%s)",
                        month_tag,
                        month_rows,
                        size_mb,
                        elapsed,
                        len(const_done),
                        len(months),
                        mirror_path is not None,
                    )
    finally:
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
        description="Resumable full-universe Massive ETF Global backfill worker."
    )
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Target Parquet DataLake directory")
    parser.add_argument("--mirror-dir", default=None, help="Optional secondary directory to mirror completed partitions")
    parser.add_argument("--logs-dir", default=str(cfg.logs_dir), help="Directory for checkpoint state and PID file")
    parser.add_argument("--nav-start", default="2017-04-03", help="Start date for fund-flows/NAV (YYYY-MM-DD)")
    parser.add_argument("--const-start", default="2020-01-01", help="Start date for constituents (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="End date (YYYY-MM-DD, defaults to today)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent day workers for constituents")
    parser.add_argument("--shard-rows", type=int, default=50_000, help="Rows per local Snappy staging shard")
    parser.add_argument("--skip-nav", action="store_true", help="Skip fund-flows/NAV backfill")
    parser.add_argument("--skip-constituents", action="store_true", help="Skip constituents backfill")
    args = parser.parse_args()

    summary = run_backfill(
        lake_dir=args.lake_dir,
        logs_dir=args.logs_dir,
        mirror_dir=args.mirror_dir,
        nav_start=args.nav_start,
        const_start=args.const_start,
        end=args.end,
        workers=args.workers,
        shard_rows=args.shard_rows,
        skip_nav=args.skip_nav,
        skip_constituents=args.skip_constituents,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
