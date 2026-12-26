"""Non-destructive migration from legacy ``_Cache`` CSVs (``QUANT_CACHE_DIR``) to DataLake + MariaDB.

Reads ``_Cache`` strictly **read-only** (never deletes or modifies source files)
and maps all observed legacy directory/filename patterns into our normalized
Parquet lake (and optional MariaDB relational tier):

- ``referential_static.csv`` -> ``security_master``
- ``Economic_Calendar/Economic_Calendar_YYYY-MM-DD_scraps.csv`` -> ``econ_calendar``
- ``Beta_Callibration/{TKR}/{TKR}_histo.csv`` -> ``market_bars`` (``timespan=day, adjusted=false``)
- ``Beta_Callibration/*.csv`` -> copied to ``derived/beta_calibration/``
- ``Stocks/{TKR}/*_histo.csv``, ``*_minute.csv`` -> ``market_bars`` (``timespan=minute, adjusted=false``)
- ``Stocks/{TKR}/*_hour.csv``, ``*_raw.csv``, ``*_.csv`` -> ``market_bars`` (``timespan=hour, adjusted=false``)
- ``Stocks/{TKR}/*_SplitAdjusted[.csv]`` -> ``market_bars`` (``timespan=hour, adjusted=true``)
- ``Stocks/{TKR}/*_oa.csv`` -> ``shares_outstanding``
- ``Stocks/{TKR}/*_split.csv`` -> MariaDB ``corporate_actions_splits`` (when ``--to-db`` is enabled)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

try:
    from configLoader import StorageConfig
    from ReferentialData.dataLake import DataLake, _normalize_nullable_bool
    from ReferentialData.mariaDbConnection import MariaDBConnection
    from ReferentialData.sqlConnection import SQLConnection
except ImportError:
    from configLoader import StorageConfig
    from dataLake import DataLake, _normalize_nullable_bool
    from mariaDbConnection import MariaDBConnection
    from sqlConnection import SQLConnection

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
NUMERIC_BAR_COLS = ("open", "high", "low", "close", "volume", "vwap", "transactions")
DERIVED_BETA_FILES = ("^FTW5000_beta.csv", "pairwise_beta.csv", "pairwise_corr.csv")
ECON_DATE_RE = re.compile(r"Economic_Calendar_(\d{4}-\d{2}-\d{2})_scraps\.csv$", re.IGNORECASE)
IGNORED_EXTENSIONS = {".zip", ".xml", ".sql"}

ALL_DATASETS = (
    "security_master",
    "econ_calendar",
    "daily",
    "shares_outstanding",
    "splits",
    "intraday",
)


@dataclass
class DatasetStats:
    files_scanned: int = 0
    rows_read: int = 0
    partitions_written: int = 0
    skipped_files: int = 0
    errors: int = 0


def parse_bar_timestamp(series: pd.Series) -> pd.Series:
    """Parse numeric ms-epoch or ISO datetime strings into UTC timestamps."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="ms", utc=True, errors="coerce")

    as_str = series.astype(str).str.strip()
    numeric_attempt = pd.to_numeric(as_str, errors="coerce")
    if numeric_attempt.notna().all() and len(as_str) > 0:
        return pd.to_datetime(numeric_attempt, unit="ms", utc=True, errors="coerce")

    return pd.to_datetime(as_str, utc=True, errors="coerce")


def classify_stock_file(ticker: str, path: Path) -> Optional[str]:
    """Classify a file inside ``Stocks/{ticker}/`` into a canonical dataset tag."""
    if path.is_dir():
        return None
    if path.suffix.lower() in IGNORED_EXTENSIONS:
        return None

    name = path.name
    low = name.lower()
    if low.endswith("_split.csv"):
        return "splits"
    if low.endswith("_oa.csv"):
        return "shares_outstanding"
    if low.endswith("_splitadjusted.csv") or low.endswith("_splitadjusted"):
        return "hour_adjusted"
    if low.endswith("_histo.csv") or low.endswith("_minute.csv"):
        return "minute_raw"
    if low.endswith("_hour.csv") or low.endswith("_raw.csv") or low.endswith("_.csv"):
        return "hour_raw"
    return None


def _normalize_bar_df(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize a legacy OHLCV CSV DataFrame into canonical ``BAR_COLUMNS``."""
    work = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")].copy()
    work.columns = [str(c).strip().lower() for c in work.columns]

    if "timestamp" not in work.columns or "close" not in work.columns:
        return pd.DataFrame()

    work["ts"] = parse_bar_timestamp(work["timestamp"])
    work = work.dropna(subset=["ts"])
    if work.empty:
        return pd.DataFrame()

    work["ticker"] = ticker.upper()
    for col in NUMERIC_BAR_COLS:
        if col in work.columns:
            work[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            work[col] = pd.NA

    if "otc" not in work.columns:
        work["otc"] = pd.Series(pd.NA, index=work.index, dtype="boolean")
    else:
        work["otc"] = _normalize_nullable_bool(work["otc"])

    return work[BAR_COLUMNS]


def _filter_ticker_dirs(
    base_dir: Path,
    tickers: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
) -> list[Path]:
    if not base_dir.is_dir():
        return []
    wanted = {t.upper() for t in tickers} if tickers else None
    dirs = sorted(
        d for d in base_dir.iterdir() if d.is_dir() and not d.name.startswith("_")
    )
    if wanted is not None:
        dirs = [d for d in dirs if d.name.upper() in wanted]
    if limit is not None:
        dirs = dirs[:limit]
    return dirs


def _parse_econ_event_ts(date_str: str, time_val: object) -> pd.Timestamp:
    raw = "" if pd.isna(time_val) else str(time_val).strip()
    if raw:
        combined = pd.to_datetime(f"{date_str} {raw}", utc=True, errors="coerce")
        if pd.notna(combined):
            return combined
    return pd.Timestamp(f"{date_str} 00:00:00", tz="UTC")


# ---------------------------------------------------------------------------
# Per-dataset migration routines (read-only on cache_dir)
# ---------------------------------------------------------------------------
def migrate_security_master(
    cache_dir: Path,
    lake: DataLake,
    db: Optional[SQLConnection] = None,
    dry_run: bool = False,
) -> DatasetStats:
    stats = DatasetStats()
    src = cache_dir / "referential_static.csv"
    if not src.is_file():
        logger.warning("referential_static.csv not found at %s", src)
        stats.skipped_files += 1
        return stats

    stats.files_scanned += 1
    try:
        raw = pd.read_csv(src)
    except Exception as exc:
        logger.error("Failed reading %s: %s", src, exc)
        stats.errors += 1
        return stats

    if "ticker" not in raw.columns:
        logger.warning("%s missing 'ticker' column; skipping.", src)
        stats.skipped_files += 1
        return stats

    rename_map = {
        "primary_exchange": "exchange",
        "type": "asset_type",
        "currency_name": "currency",
        "composite_figi": "figi",
    }
    work = raw.rename(columns={k: v for k, v in rename_map.items() if k in raw.columns}).copy()
    work["ticker"] = work["ticker"].astype(str).str.upper()
    if "active" in work.columns:
        work["active"] = work["active"].fillna(True).astype(bool)
    else:
        work["active"] = True
    work["updated_at"] = dt.datetime.fromtimestamp(src.stat().st_mtime, tz=dt.timezone.utc).replace(tzinfo=None)

    keep_cols = [
        "ticker",
        "name",
        "exchange",
        "asset_type",
        "currency",
        "active",
        "isin",
        "figi",
        "cik",
        "sic_code",
        "sic_description",
        "list_date",
        "delisted_utc",
        "updated_at",
    ]
    present = [c for c in keep_cols if c in work.columns]
    cleaned = work[present].drop_duplicates(subset=["ticker"], keep="last").reset_index(drop=True)
    stats.rows_read = len(cleaned)

    if not dry_run and not cleaned.empty:
        lake.write_security_master(cleaned)
        stats.partitions_written += 1
        if db is not None:
            db.upsert_dataframe("security_master", cleaned)
    return stats


def migrate_econ_calendar(
    cache_dir: Path,
    lake: DataLake,
    db: Optional[SQLConnection] = None,
    dry_run: bool = False,
) -> DatasetStats:
    stats = DatasetStats()
    econ_dir = cache_dir / "Economic_Calendar"
    if not econ_dir.is_dir():
        logger.warning("Economic_Calendar directory not found at %s", econ_dir)
        return stats

    files = sorted(econ_dir.glob("Economic_Calendar_*_scraps.csv"))
    year_buffers: dict[str, list[pd.DataFrame]] = {}

    for path in files:
        match = ECON_DATE_RE.search(path.name)
        if not match:
            stats.skipped_files += 1
            continue
        date_str = match.group(1)
        year = date_str[:4]
        stats.files_scanned += 1
        try:
            raw = pd.read_csv(path)
        except Exception as exc:
            logger.error("Failed reading %s: %s", path, exc)
            stats.errors += 1
            continue

        raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed:")].copy()
        if raw.empty or "Event" not in raw.columns or "Country" not in raw.columns:
            stats.skipped_files += 1
            continue

        timestamps = raw["Timestamp"] if "Timestamp" in raw.columns else pd.Series([""] * len(raw))
        out = pd.DataFrame(
            {
                "event_ts": [_parse_econ_event_ts(date_str, tv) for tv in timestamps],
                "country": raw["Country"].astype(str).str.strip(),
                "event_name": raw["Event"].astype(str).str.strip(),
                "actual": raw["Actual"].astype(str) if "Actual" in raw.columns else None,
                "previous": raw["Previous"].astype(str) if "Previous" in raw.columns else None,
                "consensus": raw["Consensus"].astype(str) if "Consensus" in raw.columns else None,
                "forecast": raw["Forecast"].astype(str) if "Forecast" in raw.columns else None,
                "importance": None,
            }
        )
        stats.rows_read += len(out)
        year_buffers.setdefault(year, []).append(out)

    if not dry_run:
        for year, chunks in sorted(year_buffers.items()):
            year_df = pd.concat(chunks, ignore_index=True)
            written = lake.write_econ_calendar(year_df)
            stats.partitions_written += len(written)
            if db is not None:
                db_df = year_df.copy()
                db_df["event_ts"] = pd.to_datetime(db_df["event_ts"], utc=True).dt.tz_localize(None)
                db.upsert_dataframe("econ_calendar", db_df)
            logger.info("Flushed econ_calendar year=%s (%d rows)", year, len(year_df))
    return stats


def migrate_daily_bars(
    cache_dir: Path,
    lake: DataLake,
    derived_dir: Optional[Path] = None,
    tickers: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    batch_size: int = 50,
    dry_run: bool = False,
) -> DatasetStats:
    stats = DatasetStats()
    bc_dir = cache_dir / "Beta_Callibration"
    if not bc_dir.is_dir():
        logger.warning("Beta_Callibration directory not found at %s", bc_dir)
        return stats

    buffer: list[pd.DataFrame] = []
    for tkr_dir in _filter_ticker_dirs(bc_dir, tickers=tickers, limit=limit):
        ticker = tkr_dir.name
        histo_file = tkr_dir / f"{ticker}_histo.csv"
        if not histo_file.is_file():
            continue
        stats.files_scanned += 1
        try:
            raw = pd.read_csv(histo_file)
        except Exception as exc:
            logger.error("Failed reading %s: %s", histo_file, exc)
            stats.errors += 1
            continue

        bar_df = _normalize_bar_df(raw, ticker)
        if bar_df.empty:
            logger.warning("Skipping non-OHLCV file %s (missing timestamp/close).", histo_file)
            stats.skipped_files += 1
            continue

        stats.rows_read += len(bar_df)
        buffer.append(bar_df)
        if len(buffer) >= batch_size:
            if not dry_run:
                batch_df = pd.concat(buffer, ignore_index=True)
                stats.partitions_written += len(
                    lake.write_bars(batch_df, timespan="day", adjusted=False)
                )
            buffer.clear()

    if buffer and not dry_run:
        batch_df = pd.concat(buffer, ignore_index=True)
        stats.partitions_written += len(
            lake.write_bars(batch_df, timespan="day", adjusted=False)
        )

    # Non-destructively copy derived beta/correlation artifacts
    if derived_dir is not None and not dry_run:
        dest_dir = derived_dir / "beta_calibration"
        for fname in DERIVED_BETA_FILES:
            src_file = bc_dir / fname
            if src_file.is_file():
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest_dir / fname)
                logger.info("Copied derived artifact %s -> %s", src_file, dest_dir / fname)

    return stats


def _flush_bars(
    buffer: list[pd.DataFrame],
    lake: DataLake,
    timespan: str,
    adjusted: bool,
    stats: DatasetStats,
    dry_run: bool,
) -> None:
    if not buffer:
        return
    if not dry_run:
        batch_df = pd.concat(buffer, ignore_index=True)
        written = lake.write_bars(batch_df, timespan=timespan, adjusted=adjusted)
        stats.partitions_written += len(written)
    buffer.clear()


def _stage_bars_to_shards(
    buffer: list[pd.DataFrame],
    stage_root: Path,
    timespan: str,
    shard_counter: list[int],
) -> None:
    """Deduplicate a batch buffer and write Snappy Parquet shard(s) to local staging."""
    if not buffer:
        return
    batch_df = pd.concat(buffer, ignore_index=True)
    buffer.clear()
    if batch_df.empty:
        return
    if "otc" in batch_df.columns:
        batch_df["otc"] = _normalize_nullable_bool(batch_df["otc"])
    batch_df = batch_df.drop_duplicates(subset=["ticker", "ts"], keep="last")
    batch_df["_year"] = batch_df["ts"].dt.year
    if timespan == "minute":
        batch_df["_month"] = batch_df["ts"].dt.month
        for (year, month), chunk in batch_df.groupby(["_year", "_month"], sort=True):
            shard_dir = stage_root / f"year={int(year)}" / f"month={int(month):02d}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            seq = shard_counter[0]
            shard_counter[0] += 1
            payload = chunk.drop(columns=["_year", "_month"])
            payload.to_parquet(shard_dir / f"shard_{seq:06d}.parquet", engine="pyarrow", compression="snappy", index=False)
    else:
        for year, chunk in batch_df.groupby("_year", sort=True):
            shard_dir = stage_root / f"year={int(year)}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            seq = shard_counter[0]
            shard_counter[0] += 1
            payload = chunk.drop(columns=["_year"])
            payload.to_parquet(shard_dir / f"shard_{seq:06d}.parquet", engine="pyarrow", compression="snappy", index=False)


def migrate_stocks_folder(
    cache_dir: Path,
    lake: DataLake,
    datasets: set[str],
    db: Optional[SQLConnection] = None,
    tickers: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    batch_size_hour: int = 50,
    batch_size_minute: int = 20,
    dry_run: bool = False,
) -> dict[str, DatasetStats]:
    out_stats: dict[str, DatasetStats] = {}
    want_splits = "splits" in datasets
    want_oa = "shares_outstanding" in datasets
    want_minute = "intraday" in datasets or "minute" in datasets
    want_hour = "intraday" in datasets or "hour" in datasets

    if want_splits:
        out_stats["splits"] = DatasetStats()
    if want_oa:
        out_stats["shares_outstanding"] = DatasetStats()
    if want_minute:
        out_stats["minute_raw"] = DatasetStats()
    if want_hour:
        out_stats["hour_raw"] = DatasetStats()
        out_stats["hour_adjusted"] = DatasetStats()

    stocks_dir = cache_dir / "Stocks"
    if not stocks_dir.is_dir():
        logger.warning("Stocks directory not found at %s", stocks_dir)
        return out_stats

    min_buf: list[pd.DataFrame] = []
    hour_raw_buf: list[pd.DataFrame] = []
    hour_adj_buf: list[pd.DataFrame] = []
    oa_buf: list[pd.DataFrame] = []
    splits_buf: list[pd.DataFrame] = []
    shard_counters = {"minute_raw": [0], "hour_raw": [0], "hour_adjusted": [0]}

    ticker_dirs = _filter_ticker_dirs(stocks_dir, tickers=tickers, limit=limit)
    total_dirs = len(ticker_dirs)

    use_staging = not dry_run and (want_minute or want_hour)
    stage_ctx = tempfile.TemporaryDirectory(prefix="quant_stage_") if use_staging else None
    try:
        stage_base = Path(stage_ctx.name) if stage_ctx is not None else None
        for idx, tkr_dir in enumerate(ticker_dirs, start=1):
            if idx % 100 == 0 or idx == total_dirs:
                logger.info("Scanning Stocks folder %d/%d (%s)", idx, total_dirs, tkr_dir.name)
            ticker = tkr_dir.name
            for path in sorted(tkr_dir.iterdir()):
                if not path.is_file():
                    continue
                kind = classify_stock_file(ticker, path)
                if kind is None:
                    continue

                if kind == "splits" and want_splits:
                    st = out_stats["splits"]
                    st.files_scanned += 1
                    try:
                        raw = pd.read_csv(path)
                    except Exception as exc:
                        logger.error("Failed reading %s: %s", path, exc)
                        st.errors += 1
                        continue
                    if {"execution_date", "split_from", "split_to"}.issubset(raw.columns):
                        part = pd.DataFrame(
                            {
                                "ticker": ticker.upper(),
                                "execution_date": raw["execution_date"],
                                "split_from": pd.to_numeric(raw["split_from"], errors="coerce"),
                                "split_to": pd.to_numeric(raw["split_to"], errors="coerce"),
                            }
                        ).dropna(subset=["execution_date", "split_from", "split_to"])
                        st.rows_read += len(part)
                        splits_buf.append(part)
                    else:
                        st.skipped_files += 1

                elif kind == "shares_outstanding" and want_oa:
                    st = out_stats["shares_outstanding"]
                    st.files_scanned += 1
                    try:
                        raw = pd.read_csv(path)
                    except Exception as exc:
                        logger.error("Failed reading %s: %s", path, exc)
                        st.errors += 1
                        continue
                    raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed:")].copy()
                    if {"Timestamp", "Static"}.issubset(raw.columns):
                        part = pd.DataFrame(
                            {
                                "ticker": ticker.upper(),
                                "effective_date": raw["Timestamp"],
                                "shares_outstanding": pd.to_numeric(raw["Static"], errors="coerce"),
                            }
                        ).dropna(subset=["effective_date", "shares_outstanding"])
                        st.rows_read += len(part)
                        oa_buf.append(part)
                    else:
                        st.skipped_files += 1

                elif kind in ("minute_raw", "hour_raw", "hour_adjusted"):
                    if kind == "minute_raw" and not want_minute:
                        continue
                    if kind in ("hour_raw", "hour_adjusted") and not want_hour:
                        continue

                    st = out_stats[kind]
                    st.files_scanned += 1
                    try:
                        raw = pd.read_csv(path)
                    except Exception as exc:
                        logger.error("Failed reading %s: %s", path, exc)
                        st.errors += 1
                        continue

                    bar_df = _normalize_bar_df(raw, ticker)
                    if bar_df.empty:
                        st.skipped_files += 1
                        continue

                    st.rows_read += len(bar_df)
                    if kind == "minute_raw":
                        min_buf.append(bar_df)
                        if len(min_buf) >= batch_size_minute:
                            if dry_run:
                                min_buf.clear()
                            else:
                                _stage_bars_to_shards(min_buf, stage_base / "minute_raw", "minute", shard_counters["minute_raw"])
                    elif kind == "hour_raw":
                        hour_raw_buf.append(bar_df)
                        if len(hour_raw_buf) >= batch_size_hour:
                            if dry_run:
                                hour_raw_buf.clear()
                            else:
                                _stage_bars_to_shards(hour_raw_buf, stage_base / "hour_raw", "hour", shard_counters["hour_raw"])
                    else:
                        hour_adj_buf.append(bar_df)
                        if len(hour_adj_buf) >= batch_size_hour:
                            if dry_run:
                                hour_adj_buf.clear()
                            else:
                                _stage_bars_to_shards(hour_adj_buf, stage_base / "hour_adjusted", "hour", shard_counters["hour_adjusted"])

        # Flush remaining buffers and compact staged shards into ZSTD lake partitions
        if want_minute:
            if dry_run:
                min_buf.clear()
            else:
                _stage_bars_to_shards(min_buf, stage_base / "minute_raw", "minute", shard_counters["minute_raw"])
                out_stats["minute_raw"].partitions_written += lake.compact_bar_shards(
                    stage_base / "minute_raw",
                    timespan="minute",
                    adjusted=False,
                    temp_dir=stage_base / "duckdb_tmp",
                )
        if want_hour:
            if dry_run:
                hour_raw_buf.clear()
                hour_adj_buf.clear()
            else:
                _stage_bars_to_shards(hour_raw_buf, stage_base / "hour_raw", "hour", shard_counters["hour_raw"])
                out_stats["hour_raw"].partitions_written += lake.compact_bar_shards(
                    stage_base / "hour_raw",
                    timespan="hour",
                    adjusted=False,
                    temp_dir=stage_base / "duckdb_tmp",
                )
                _stage_bars_to_shards(hour_adj_buf, stage_base / "hour_adjusted", "hour", shard_counters["hour_adjusted"])
                out_stats["hour_adjusted"].partitions_written += lake.compact_bar_shards(
                    stage_base / "hour_adjusted",
                    timespan="hour",
                    adjusted=True,
                    temp_dir=stage_base / "duckdb_tmp",
                )
        if want_oa and oa_buf and not dry_run:
            oa_df = pd.concat(oa_buf, ignore_index=True)
            out_stats["shares_outstanding"].partitions_written += len(
                lake.write_shares_outstanding(oa_df)
            )
        if want_splits and splits_buf and not dry_run and db is not None:
            splits_df = pd.concat(splits_buf, ignore_index=True)
            db.upsert_dataframe("corporate_actions_splits", splits_df)
    finally:
        if stage_ctx is not None:
            stage_ctx.cleanup()

    return out_stats


def run_migration(
    cache_dir: str | Path,
    lake_dir: str | Path,
    derived_dir: Optional[str | Path] = None,
    logs_dir: Optional[str | Path] = None,
    datasets: Optional[Iterable[str]] = None,
    tickers: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    db: Optional[SQLConnection] = None,
) -> dict[str, dict[str, int]]:
    """Orchestrate non-destructive migration from legacy ``_Cache`` into ``DataLake``."""
    cache_path = Path(cache_dir)
    derived_path = Path(derived_dir) if derived_dir is not None else None
    requested = set(datasets or ALL_DATASETS)
    if "all" in requested:
        requested = set(ALL_DATASETS)

    results: dict[str, DatasetStats] = {}
    with DataLake(lake_dir) as lake:
        if "security_master" in requested:
            results["security_master"] = migrate_security_master(
                cache_path, lake, db=db, dry_run=dry_run
            )
        if "econ_calendar" in requested:
            results["econ_calendar"] = migrate_econ_calendar(
                cache_path, lake, db=db, dry_run=dry_run
            )
        if "daily" in requested:
            results["daily"] = migrate_daily_bars(
                cache_path,
                lake,
                derived_dir=derived_path,
                tickers=tickers,
                limit=limit,
                dry_run=dry_run,
            )
        stock_keys = requested & {"splits", "shares_outstanding", "intraday", "minute", "hour"}
        if stock_keys:
            results.update(
                migrate_stocks_folder(
                    cache_path,
                    lake,
                    datasets=stock_keys,
                    db=db,
                    tickers=tickers,
                    limit=limit,
                    dry_run=dry_run,
                )
            )

    summary = {name: asdict(st) for name, st in results.items()}
    if not dry_run and logs_dir is not None:
        log_path = Path(logs_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        ts_tag = dt.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        report_file = log_path / f"migration_{ts_tag}.log"
        report_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Wrote migration report to %s", report_file)

    return summary


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )
    cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Read-only migration from legacy _Cache CSVs to Parquet DataLake + optional MariaDB."
    )
    parser.add_argument("--cache-dir", default=str(cfg.legacy_cache_dir), help="Legacy _Cache directory")
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Target Parquet DataLake directory")
    parser.add_argument("--derived-dir", default=str(cfg.derived_dir), help="Target derived artifacts directory")
    parser.add_argument("--logs-dir", default=str(cfg.logs_dir), help="Directory for migration summary logs")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_DATASETS, "hour", "minute"],
        help="Subset of datasets to migrate",
    )
    parser.add_argument("--tickers", nargs="+", default=None, help="Restrict migration to specific tickers")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of ticker folders per source")
    parser.add_argument("--dry-run", action="store_true", help="Scan and report without writing any outputs")
    parser.add_argument("--to-db", action="store_true", help="Also upsert relational tables into MariaDB")
    args = parser.parse_args()

    db_ctx = MariaDBConnection() if (args.to_db and not args.dry_run) else None
    try:
        if db_ctx is not None:
            db_ctx.ensure_schema()
        summary = run_migration(
            cache_dir=args.cache_dir,
            lake_dir=args.lake_dir,
            derived_dir=args.derived_dir,
            logs_dir=args.logs_dir,
            datasets=args.datasets,
            tickers=args.tickers,
            limit=args.limit,
            dry_run=args.dry_run,
            db=db_ctx,
        )
        print(json.dumps(summary, indent=2))
    finally:
        if db_ctx is not None:
            db_ctx.close()


if __name__ == "__main__":
    main()
