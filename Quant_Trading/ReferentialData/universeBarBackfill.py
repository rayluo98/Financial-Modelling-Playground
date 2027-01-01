"""Broad Point-in-Time U.S. Common Equity Daily Bar Backfill & Incremental Sync Worker.

Expands ``market_bars/timespan=day/adjusted=true`` from the initial ~342 active
equities to ~1,400-1,750+ point-in-time U.S. large/mid-cap common equities sourced
from historical ETF Global constituent snapshots (``IWB``, ``SPY``, ``QQQ``, ``MDY``,
and SPDR Select Sector ETFs ``XLK..XLE``) unioned with existing DataLake equities:

  1. Uses Schwab ``/marketdata/v1/pricehistory`` (10-year split-adjusted daily OHLCV,
     paced safely under Schwab's 120 req/min limit with zero contention against
     free-tier Massive intraday catchup workers).
  2. Normalizes daily bar timestamps strictly to ``00:00:00 America/New_York`` (in UTC)
     so rows deduplicate 1-to-1 against Massive ``timespan=day`` and hourly-derived
     partitions, healing legacy split-ratio artifacts while preserving 100% of
     delisted equities (e.g. ``AGN``, ``ALXN``, ``ETFC``, ``FLIR``) already stored in
     ``DataLake``.
  3. Supports fast ``--incremental`` mode (1-month rolling refresh for backfilled
     tickers + full 10-year pull for newly added index constituents) and automatic
     Massive ``day_adj`` fallback when unattended Schwab 7-day OAuth expires.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import logging
import os
import signal
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import pandas as pd
import requests

from configLoader import StorageConfig
from FactorModeling.universe import SPDR_SECTOR_MAP, is_likely_common_equity_symbol
from ReferentialData.dataLake import DataLake
from ReferentialData.massiveCatchup import BAR_COLUMNS, run_catchup
from ReferentialData.schwabL1Collector import (
    SCHWAB_API_BASE,
    SchwabAuthExpiredError,
    SchwabTokenManager,
    load_schwab_credentials,
    to_schwab_symbol,
)

logger = logging.getLogger(__name__)

BROAD_EQUITY_ETFS: tuple[str, ...] = (
    "IWB",  # Russell 1000
    "SPY",  # S&P 500
    "QQQ",  # Nasdaq 100
    "MDY",  # S&P MidCap 400
    *SPDR_SECTOR_MAP.keys(),
)


class ThreadSafePacer:
    """Thread-safe monotonic rate limiter reserving evenly spaced request slots."""

    def __init__(
        self,
        min_interval_sec: float = 0.58,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_sec = float(min_interval_sec)
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._next_allowed: float = 0.0

    def wait(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with self._lock:
            now = self._clock()
            target = max(now, self._next_allowed)
            self._next_allowed = target + self.min_interval_sec
            sleep_dur = target - now
        if sleep_dur > 0.0:
            self._sleeper(sleep_dur)


def discover_broad_equity_universe(
    lake: DataLake,
    index_etfs: Iterable[str] = BROAD_EQUITY_ETFS,
) -> list[str]:
    """Discover point-in-time U.S. common equities across ETF constituents + DataLake."""
    sm_df = lake.read_security_master()
    sec_types: dict[str, str] = {}
    sm_candidates: set[str] = set()
    if not sm_df.empty and "ticker" in sm_df.columns:
        for row in sm_df.itertuples(index=False):
            tkr = str(getattr(row, "ticker", "")).strip().upper()
            if not tkr:
                continue
            sm_candidates.add(tkr)
            atype = str(getattr(row, "asset_type", "") or "").strip().upper()
            if atype and atype not in ("NAN", "NONE", "<NA>"):
                sec_types[tkr] = atype

    # Existing market_bars tickers
    bar_candidates: set[str] = set()
    for ts, adj in (("day", "true"), ("day", "false"), ("hour", "true")):
        bdir = lake.root / "market_bars" / f"timespan={ts}" / f"adjusted={adj}"
        if not bdir.is_dir():
            continue
        bfiles = [f for f in sorted(bdir.rglob("part.parquet")) if f.stat().st_size > 0]
        if bfiles:
            flist = lake._sql_file_list(bfiles)
            rows = lake.connection.execute(
                f"SELECT DISTINCT UPPER(TRIM(ticker)) FROM read_parquet({flist}, union_by_name=true) WHERE ticker IS NOT NULL"
            ).fetchall()
            bar_candidates.update(str(r[0]) for r in rows if r[0])

    # Quarterly ETF constituent partitions (avoids full 17 GB SMB scan)
    known_etfs: set[str] = set()
    const_candidates: set[str] = set()
    const_dir = lake.root / "etf_constituents"
    if const_dir.is_dir():
        valid_files = [
            f for f in sorted(const_dir.rglob("part.parquet")) if f.is_file() and f.stat().st_size > 0
        ]
        if len(valid_files) > 16:
            sampled = [
                f
                for f in valid_files
                if any(m in f.parent.name for m in ("month=03", "month=06", "month=09", "month=12"))
            ]
            if valid_files[-1] not in sampled:
                sampled.append(valid_files[-1])
            valid_files = sampled or valid_files

        if valid_files:
            flist = lake._sql_file_list(valid_files)
            known_etfs = {
                str(r[0])
                for r in lake.connection.execute(
                    f"SELECT DISTINCT UPPER(TRIM(composite_ticker)) FROM read_parquet({flist}, union_by_name=true) "
                    f"WHERE composite_ticker IS NOT NULL"
                ).fetchall()
                if r[0]
            }
            etf_sql = ", ".join(f"'{str(e).strip().upper()}'" for e in index_etfs if str(e).strip())
            if etf_sql:
                rows = lake.connection.execute(
                    f"""
                    SELECT DISTINCT UPPER(TRIM(constituent_ticker)) AS tkr
                    FROM read_parquet({flist}, union_by_name=true)
                    WHERE UPPER(TRIM(composite_ticker)) IN ({etf_sql})
                      AND constituent_ticker IS NOT NULL
                      AND COALESCE(UPPER(TRIM(country_of_exchange)), 'US') IN ('US', 'USA', 'UNITED STATES', '')
                    """
                ).fetchall()
                const_candidates.update(str(r[0]) for r in rows if r[0])

    all_raw = sm_candidates | bar_candidates | const_candidates
    clean: list[str] = []
    for t in sorted(all_raw):
        if "/" in t or " " in t or "$" in t or ":" in t:
            continue
        if is_likely_common_equity_symbol(t, known_etfs, sec_types):
            clean.append(t)
    return clean


def schwab_candles_to_bars_df(
    canonical_ticker: str,
    candles: list[dict[str, Any]],
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """Normalize Schwab ``/marketdata/v1/pricehistory`` candles into canonical ``BAR_COLUMNS``.

    Maps candle timestamps to their ``America/New_York`` trading date at ``00:00:00 ET``
    converted to UTC so primary keys ``(ticker, ts)`` align identically with Massive
    daily aggregates and ``DataLake.materialize_daily_bars_from_hourly``.
    """
    if not candles:
        return pd.DataFrame(columns=BAR_COLUMNS)

    raw = pd.DataFrame(candles)
    if "datetime" not in raw.columns or "close" not in raw.columns:
        return pd.DataFrame(columns=BAR_COLUMNS)

    # Schwab daily candle epoch timestamps sit at 00:00 America/Chicago (05:00/06:00 UTC)
    # on the exact trading calendar date. Extract calendar date in America/New_York and
    # anchor at 00:00:00 America/New_York -> UTC.
    ny_dates = (
        pd.to_datetime(raw["datetime"], unit="ms", utc=True, errors="coerce")
        .dt.tz_convert("America/New_York")
        .dt.normalize()
    )
    ts_utc = ny_dates.dt.tz_convert("UTC")

    o = pd.to_numeric(raw.get("open"), errors="coerce")
    h = pd.to_numeric(raw.get("high"), errors="coerce")
    l = pd.to_numeric(raw.get("low"), errors="coerce")
    c = pd.to_numeric(raw.get("close"), errors="coerce")
    v = pd.to_numeric(raw.get("volume"), errors="coerce")
    vwap_typ = (o.fillna(c) + h.fillna(c) + l.fillna(c) + c) / 4.0

    out = pd.DataFrame(
        {
            "ticker": canonical_ticker.strip().upper(),
            "ts": ts_utc,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "vwap": vwap_typ,
            "transactions": pd.Series(np.nan, index=raw.index, dtype="float64"),
            "otc": pd.Series(False, index=raw.index, dtype="boolean"),
        }
    )
    out = out.dropna(subset=["ts", "close"])
    if start is not None:
        s_ts = pd.Timestamp(start, tz="America/New_York").tz_convert("UTC")
        out = out[out["ts"] >= s_ts]
    if end is not None:
        e_ts = (pd.Timestamp(end, tz="America/New_York") + pd.Timedelta(hours=23, minutes=59)).tz_convert("UTC")
        out = out[out["ts"] <= e_ts]

    out = out.drop_duplicates(subset=["ticker", "ts"], keep="last").reset_index(drop=True)
    return out[BAR_COLUMNS]


def fetch_schwab_daily_bars(
    canonical_ticker: str,
    session: requests.Session,
    token_mgr: SchwabTokenManager,
    token_lock: threading.Lock,
    pacer: ThreadSafePacer,
    incremental: bool = False,
    start: Optional[str] = "2019-01-01",
    end: Optional[str] = None,
    timeout: float = 20.0,
    max_retries: int = 4,
    sleeper: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Fetch split-adjusted daily candles for ``canonical_ticker`` from Schwab Market Data API."""
    schwab_sym = to_schwab_symbol(canonical_ticker)
    params = (
        {
            "symbol": schwab_sym,
            "periodType": "month",
            "period": 2,
            "frequencyType": "daily",
            "frequency": 1,
            "needExtendedHoursData": "false",
        }
        if incremental
        else {
            "symbol": schwab_sym,
            "periodType": "year",
            "period": 10,
            "frequencyType": "daily",
            "frequency": 1,
            "needExtendedHoursData": "false",
        }
    )

    for attempt in range(1, max_retries + 1):
        pacer.wait()
        with token_lock:
            access_token = token_mgr.ensure_valid_access_token(allow_interactive=False)
        try:
            resp = session.get(
                f"{SCHWAB_API_BASE}/marketdata/v1/pricehistory",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/json",
                },
                params=params,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Network error fetching Schwab daily bars for {canonical_ticker}: {exc}") from exc
            sleeper(min(20.0, 2.0 * attempt))
            continue

        if resp.status_code == 401:
            with token_lock:
                token_mgr.refresh_access_token()
            continue

        if resp.status_code == 429 or resp.status_code in (500, 502, 503, 504):
            if attempt == max_retries:
                raise RuntimeError(
                    f"Schwab HTTP {resp.status_code} on {canonical_ticker} after {max_retries} attempts."
                )
            wait_s = 15.0 if resp.status_code == 429 else 4.0 * attempt
            logger.warning("Schwab HTTP %d on %s (attempt %d/%d); sleeping %.1fs", resp.status_code, canonical_ticker, attempt, max_retries, wait_s)
            sleeper(wait_s)
            continue

        if resp.status_code in (400, 404):
            # Inactive / delisted / unmapped symbol on Schwab -> return empty cleanly
            return pd.DataFrame(columns=BAR_COLUMNS)

        if resp.status_code >= 400:
            raise RuntimeError(f"Schwab pricehistory HTTP {resp.status_code} for {canonical_ticker}: {resp.text[:200]}")

        payload = resp.json()
        candles = payload.get("candles") or [] if isinstance(payload, dict) else []
        return schwab_candles_to_bars_df(canonical_ticker, candles, start=start, end=end)

    return pd.DataFrame(columns=BAR_COLUMNS)


def _load_backfill_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"full_10y_completed": [], "last_incremental_sync": None, "errors": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("full_10y_completed", [])
            data.setdefault("last_incremental_sync", None)
            data.setdefault("errors", {})
            return data
    except Exception as exc:
        logger.warning("Could not parse %s (%s); starting fresh state.", state_path, exc)
    return {"full_10y_completed": [], "last_incremental_sync": None, "errors": {}}


def _save_backfill_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)


def _is_pid_running(pid_path: Path) -> bool:
    if not pid_path.is_file():
        return False
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def run_universe_bar_backfill(
    lake_dir: Optional[str | Path] = None,
    logs_dir: Optional[str | Path] = None,
    start: str = "2019-01-01",
    end: Optional[str] = None,
    incremental: bool = False,
    force_full: bool = False,
    tickers_override: Optional[list[str]] = None,
    workers: int = 4,
    min_interval_sec: float = 0.58,
    flush_every: int = 450,
    allow_massive_fallback: bool = True,
    token_mgr: Optional[SchwabTokenManager] = None,
    session_factory: Optional[Callable[[], requests.Session]] = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Backfill or incrementally update 10-year split-adjusted daily bars across the broad equity universe."""
    t0 = time.perf_counter()
    cfg = StorageConfig.from_env()
    target_lake = Path(lake_dir) if lake_dir is not None else cfg.datalake_dir
    target_logs = Path(logs_dir) if logs_dir is not None else cfg.logs_dir
    target_logs.mkdir(parents=True, exist_ok=True)

    state_path = target_logs / "universe_bar_backfill_state.json"
    pid_path = target_logs / "universe_bar_backfill.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    stop_requested = [False]

    def _on_sig(signum, frame) -> None:
        logger.info("Signal %s received; flushing current shard batch and stopping cleanly.", signum)
        stop_requested[0] = True

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)
    except ValueError:
        pass

    state = _load_backfill_state(state_path)
    full_done: set[str] = set() if force_full else set(state.get("full_10y_completed", []))

    try:
        with DataLake(target_lake) as lake:
            if tickers_override is not None:
                universe = sorted({t.strip().upper() for t in tickers_override if t and t.strip()})
            else:
                universe = discover_broad_equity_universe(lake)

            # Verify Schwab OAuth availability first
            tm = token_mgr
            if tm is None:
                try:
                    tm = SchwabTokenManager(load_schwab_credentials())
                    tm.ensure_valid_access_token(allow_interactive=False)
                except (SchwabAuthExpiredError, ValueError) as auth_exc:
                    if not allow_massive_fallback:
                        raise
                    massive_pid = target_logs / "massive_catchup.pid"
                    if _is_pid_running(massive_pid):
                        logger.warning(
                            "Schwab token unavailable (%s) and massiveCatchup is currently active; deferring Massive fallback.",
                            auth_exc,
                        )
                        return {
                            "provider": "deferred_massive_busy",
                            "universe_discovered": len(universe),
                            "tickers_fetched": 0,
                            "rows_staged": 0,
                            "partitions_compacted": 0,
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        }
                    fb_start = (
                        (dt.date.today() - dt.timedelta(days=14)).isoformat()
                        if incremental
                        else start
                    )
                    fb_logs = target_logs / "universe_massive_fallback"
                    logger.warning(
                        "Schwab token unavailable (%s); falling back to Massive day_adj catchup (%s..present).",
                        auth_exc,
                        fb_start,
                    )
                    m_res = run_catchup(
                        lake_dir=target_lake,
                        logs_dir=fb_logs,
                        start=fb_start,
                        end=end,
                        phases=["day_adj"],
                        tickers_override=universe,
                    )
                    return {
                        "provider": "massive_fallback",
                        "universe_discovered": len(universe),
                        "massive_summary": m_res,
                        "elapsed_sec": round(time.perf_counter() - t0, 2),
                    }
            else:
                tm.ensure_valid_access_token(allow_interactive=False)

            # Partition worklist into full-10y pulls vs fast 2-month incremental pulls
            need_full = [t for t in universe if t not in full_done]
            need_inc = [t for t in universe if t in full_done] if incremental else []
            work_items: list[tuple[str, bool]] = [(t, False) for t in need_full] + [(t, True) for t in need_inc]

            logger.info(
                "Broad equity daily sync: universe=%d | need_full_10y=%d | need_incremental=%d (workers=%d, interval=%.2fs)",
                len(universe),
                len(need_full),
                len(need_inc),
                workers,
                min_interval_sec,
            )

            pacer = ThreadSafePacer(min_interval_sec=min_interval_sec, sleeper=sleeper)
            token_lock = threading.Lock()
            tl = threading.local()

            def _get_sess() -> requests.Session:
                s = getattr(tl, "sess", None)
                if s is None:
                    s = session_factory() if session_factory is not None else requests.Session()
                    tl.sess = s
                return s

            tickers_fetched = 0
            non_empty_tickers = 0
            rows_staged = 0
            partitions_compacted = 0
            errors_count = 0
            shard_seq = 0

            for batch_start in range(0, len(work_items), max(1, flush_every)):
                if stop_requested[0]:
                    break
                batch = work_items[batch_start : batch_start + max(1, flush_every)]
                batch_full_completed: list[str] = []

                with tempfile.TemporaryDirectory(prefix="univ_day_stage_") as tmpdir:
                    stage_root = Path(tmpdir) / "shards"
                    duckdb_tmp = Path(tmpdir) / "duckdb_tmp"
                    batch_frames: list[pd.DataFrame] = []

                    def _task(item: tuple[str, bool]) -> tuple[str, bool, pd.DataFrame]:
                        tkr, is_inc = item
                        if stop_requested[0]:
                            return tkr, is_inc, pd.DataFrame(columns=BAR_COLUMNS)
                        df = fetch_schwab_daily_bars(
                            canonical_ticker=tkr,
                            session=_get_sess(),
                            token_mgr=tm,
                            token_lock=token_lock,
                            pacer=pacer,
                            incremental=is_inc,
                            start=None if is_inc else start,
                            end=end,
                            sleeper=sleeper,
                        )
                        return tkr, is_inc, df

                    if workers <= 1:
                        for it in batch:
                            if stop_requested[0]:
                                break
                            try:
                                tkr, is_inc, df = _task(it)
                                tickers_fetched += 1
                                if not df.empty:
                                    batch_frames.append(df)
                                    non_empty_tickers += 1
                                    rows_staged += len(df)
                                if not is_inc:
                                    batch_full_completed.append(tkr)
                            except Exception as exc:
                                errors_count += 1
                                state["errors"][it[0]] = str(exc)[:250]
                                logger.error("Failed fetching %s: %s", it[0], exc)
                    else:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                            fut_map = {ex.submit(_task, it): it for it in batch}
                            for fut in concurrent.futures.as_completed(fut_map):
                                tkr_in, is_inc_in = fut_map[fut]
                                try:
                                    tkr, is_inc, df = fut.result()
                                    tickers_fetched += 1
                                    if not df.empty:
                                        batch_frames.append(df)
                                        non_empty_tickers += 1
                                        rows_staged += len(df)
                                    if not is_inc:
                                        batch_full_completed.append(tkr)
                                except Exception as exc:
                                    errors_count += 1
                                    state["errors"][tkr_in] = str(exc)[:250]
                                    logger.error("Failed fetching %s: %s", tkr_in, exc)

                    if batch_frames:
                        combined = pd.concat(batch_frames, ignore_index=True)
                        combined["_year"] = combined["ts"].dt.year
                        for yr, grp in combined.groupby("_year", sort=True):
                            sdir = stage_root / f"year={int(yr)}"
                            sdir.mkdir(parents=True, exist_ok=True)
                            grp.drop(columns=["_year"]).to_parquet(
                                sdir / f"shard_{shard_seq:06d}.parquet",
                                engine="pyarrow",
                                compression="snappy",
                                index=False,
                            )
                            shard_seq += 1
                        partitions_compacted += lake.compact_bar_shards(
                            stage_root,
                            timespan="day",
                            adjusted=True,
                            temp_dir=duckdb_tmp,
                        )

                if batch_full_completed:
                    full_done.update(batch_full_completed)
                    state["full_10y_completed"] = sorted(full_done)
                if incremental:
                    state["last_incremental_sync"] = dt.datetime.now(dt.timezone.utc).isoformat()
                _save_backfill_state(state_path, state)
                logger.info(
                    "Flushed batch [%d/%d work items] | non_empty=%d | rows_staged=%d | full_10y_done=%d/%d (%.1fs)",
                    min(batch_start + len(batch), len(work_items)),
                    len(work_items),
                    non_empty_tickers,
                    rows_staged,
                    len(full_done),
                    len(universe),
                    time.perf_counter() - t0,
                )

            return {
                "provider": "schwab_pricehistory",
                "universe_discovered": len(universe),
                "work_items_total": len(work_items),
                "tickers_fetched": tickers_fetched,
                "non_empty_tickers": non_empty_tickers,
                "rows_staged": rows_staged,
                "partitions_compacted": partitions_compacted,
                "full_10y_completed_total": len(full_done),
                "errors": errors_count,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
    finally:
        pid_path.unlink(missing_ok=True)
        try:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)
        except ValueError:
            pass


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Broad point-in-time U.S. common equity split-adjusted daily bar backfill & incremental updater."
    )
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Target Parquet DataLake directory")
    parser.add_argument("--logs-dir", default=str(cfg.logs_dir), help="Logs & checkpoint directory")
    parser.add_argument("--start", default="2019-01-01", help="Earliest start date for full 10y pulls")
    parser.add_argument("--end", default=None, help="Optional end date (YYYY-MM-DD)")
    parser.add_argument("--incremental", action="store_true", help="Refresh 2-month window for completed tickers + 10y for new ones")
    parser.add_argument("--force-full", action="store_true", help="Re-pull full 10-year history even for completed tickers")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent HTTP workers sharing global rate pacer")
    parser.add_argument("--min-interval", type=float, default=0.58, help="Global minimum seconds between Schwab calls (~103 req/min)")
    parser.add_argument("--flush-every", type=int, default=450, help="Tickers per DuckDB ZSTD compaction checkpoint")
    parser.add_argument("--tickers", nargs="+", default=None, help="Optional explicit ticker override")
    args = parser.parse_args()

    summary = run_universe_bar_backfill(
        lake_dir=args.lake_dir,
        logs_dir=args.logs_dir,
        start=args.start,
        end=args.end,
        incremental=args.incremental,
        force_full=args.force_full,
        tickers_override=args.tickers,
        workers=args.workers,
        min_interval_sec=args.min_interval,
        flush_every=args.flush_every,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
