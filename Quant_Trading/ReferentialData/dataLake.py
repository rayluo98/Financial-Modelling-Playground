"""DuckDB + Hive-partitioned Parquet analytical data lake.

Layout (coarsely partitioned by time to avoid SMB small-file overhead):
- ``market_bars/timespan={day|hour|minute}/adjusted={true|false}/year={YYYY}/[month={MM}/]part.parquet``
  (monthly sub-partitioning only for ``minute`` bars)
- ``etf_constituents/year={YYYY}/month={MM}/part.parquet``
- ``etf_nav_flows/year={YYYY}/part.parquet``
- ``shares_outstanding/year={YYYY}/part.parquet``
- ``econ_calendar/year={YYYY}/part.parquet``
- ``security_master/part.parquet``

All writes deduplicate on natural keys, sort rows for Parquet row-group pruning,
compress with ZSTD (explicit ``row_group_size=250_000`` for bounded C++ Arrow
streaming), and swap atomically via ``os.replace``.

For low-latency C++ event-driven replay, ``export_replay_feather`` extracts a
slice sorted strictly by ``(ts, ticker)`` into a local SSD Feather v2 (Arrow IPC)
file suitable for zero-copy ``mmap``.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.feather as pa_feather

from ReferentialData.dataStore import pivot_etf_weights

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_LAKE_PATH = Path("./_datalake")
DEFAULT_ROW_GROUP_SIZE = 250_000

DATASETS = (
    "market_bars",
    "l1_quotes",
    "etf_constituents",
    "etf_nav_flows",
    "shares_outstanding",
    "fundamentals_pit",
    "econ_calendar",
    "security_master",
)

FUNDAMENTALS_PIT_COLUMNS = (
    "ticker",
    "cik",
    "filed_date",
    "period_end",
    "form",
    "fp",
    "revenue_qtr",
    "gross_profit_qtr",
    "operating_income_qtr",
    "net_income_qtr",
    "revenue_ann",
    "gross_profit_ann",
    "operating_income_ann",
    "net_income_ann",
    "ocf_ann",
    "capex_ann",
    "total_assets",
    "total_equity",
    "total_debt",
    "cash_and_sti",
    "shares_diluted",
)

L1_QUOTE_COLUMNS = (
    "ticker",
    "ts",
    "quote_ts",
    "bid",
    "ask",
    "bid_size",
    "ask_size",
    "last",
    "last_size",
    "volume",
    "source",
)

_SAFE_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

DERIVED_FACTOR_TABLES: dict[str, dict[str, Any]] = {
    "snapshots": {
        "date_col": "as_of_date",
        "dedup_keys": ["as_of_date"],
        "sort_cols": ["as_of_date"],
    },
    "eigen_spectrum": {
        "date_col": "as_of_date",
        "dedup_keys": ["as_of_date", "rank"],
        "sort_cols": ["as_of_date", "rank"],
    },
    "factor_stability": {
        "date_col": "as_of_date",
        "dedup_keys": ["as_of_date", "factor_name"],
        "sort_cols": ["as_of_date", "factor_name"],
    },
    "factor_loadings": {
        "date_col": "as_of_date",
        "dedup_keys": ["as_of_date", "ticker", "factor_name"],
        "sort_cols": ["as_of_date", "ticker", "factor_name"],
    },
    "asset_diagnostics": {
        "date_col": "as_of_date",
        "dedup_keys": ["as_of_date", "ticker"],
        "sort_cols": ["as_of_date", "ticker"],
    },
    "oos_performance": {
        "date_col": "trade_date",
        "dedup_keys": ["trade_date"],
        "sort_cols": ["trade_date"],
    },
}


def _validate_derived_factor_target(model_id: str, table: str) -> tuple[str, str, dict[str, Any]]:
    mid = str(model_id).strip()
    if not _SAFE_MODEL_ID_RE.match(mid):
        raise ValueError(f"Invalid model_id {model_id!r}; use alphanumeric, '_', '-', or '.'.")
    tbl = str(table).strip().lower()
    if tbl not in DERIVED_FACTOR_TABLES:
        raise ValueError(
            f"Unsupported derived factor table {table!r}. Expected one of {sorted(DERIVED_FACTOR_TABLES)}."
        )
    return mid, tbl, DERIVED_FACTOR_TABLES[tbl]


def resolve_lake_root(root_dir: Optional[str | Path] = None) -> Path:
    """Resolve data lake root: explicit arg -> QUANT_DATA_LAKE_DIR -> QUANT_NAS_ROOT/datalake -> ./_datalake."""
    if root_dir is not None:
        return Path(root_dir)
    env_dir = os.environ.get("QUANT_DATA_LAKE_DIR")
    if env_dir:
        return Path(env_dir)
    for env_var in ("QUANT_NAS_ROOT", "QUANT_STORAGE_ROOT"):
        env_root = os.environ.get(env_var)
        if env_root:
            return Path(env_root) / "datalake"
    return DEFAULT_LOCAL_LAKE_PATH


_NULL_STRINGS = frozenset({"", "NAN", "NONE", "<NA>"})


def _normalize_nullable_upper(series: pd.Series) -> pd.Series:
    """Normalize a string series to stripped uppercase while preserving nulls."""
    norm = series.astype("string").str.strip().str.upper()
    return norm.mask(norm.isin(_NULL_STRINGS), pd.NA)


def _parse_bound_utc(val: Optional[str], is_end: bool) -> Optional[pd.Timestamp]:
    """Parse a date/timestamp bound into UTC; pad naive inputs by 1 day for TZ safety."""
    if val is None:
        return None
    ts = pd.Timestamp(val)
    if ts.tzinfo is not None:
        return ts.tz_convert("UTC")
    utc_ts = ts.tz_localize("UTC")
    return utc_ts + pd.Timedelta(days=1) if is_end else utc_ts - pd.Timedelta(days=1)


def _collect_pruned_parquet_files(
    base_dir: Path,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> list[Path]:
    """Collect ``*.parquet`` files under ``base_dir``, pruning ``year=``/``month=`` subtrees."""
    if not base_dir.is_dir():
        return []
    start_utc = _parse_bound_utc(start, is_end=False)
    end_utc = _parse_bound_utc(end, is_end=True)

    if start_utc is None and end_utc is None:
        return sorted(base_dir.rglob("*.parquet"))

    files: list[Path] = []

    def _walk(cur_dir: Path, current_year: Optional[int]) -> None:
        for entry in sorted(cur_dir.iterdir()):
            if entry.is_file():
                if entry.suffix.lower() == ".parquet":
                    files.append(entry)
                continue
            if not entry.is_dir():
                continue

            name = entry.name
            if name.startswith("year="):
                try:
                    year_val = int(name.split("=", 1)[1])
                except ValueError:
                    _walk(entry, current_year)
                    continue
                if start_utc is not None and year_val < start_utc.year:
                    continue
                if end_utc is not None and year_val > end_utc.year:
                    continue
                _walk(entry, year_val)
            elif name.startswith("month=") and current_year is not None:
                try:
                    month_val = int(name.split("=", 1)[1])
                except ValueError:
                    _walk(entry, current_year)
                    continue
                if start_utc is not None and (current_year, month_val) < (start_utc.year, start_utc.month):
                    continue
                if end_utc is not None and (current_year, month_val) > (end_utc.year, end_utc.month):
                    continue
                _walk(entry, current_year)
            else:
                _walk(entry, current_year)

    _walk(base_dir, None)
    return sorted(files)


def _normalize_nullable_bool(series: pd.Series) -> pd.Series:
    """Vectorized normalization of mixed bool/numeric/string/null values to pandas ``boolean``."""
    if str(series.dtype) == "boolean":
        return series
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")

    out = pd.Series(pd.NA, index=series.index, dtype="boolean")
    if pd.api.types.is_numeric_dtype(series):
        out = out.mask(series == 1, True)
        out = out.mask(series == 0, False)
        return out

    as_str = series.astype("string").str.strip().str.lower()
    out = out.mask(as_str.isin(["true", "1", "1.0", "yes"]), True)
    out = out.mask(as_str.isin(["false", "0", "0.0", "no"]), False)
    return out


def _normalize_bar_types(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure mixed-batch bar columns (e.g. ``otc``) share Arrow-safe dtypes before Parquet write."""
    work = df.copy()
    if "otc" in work.columns:
        work["otc"] = _normalize_nullable_bool(work["otc"])
    return work


def _to_utc_timestamp_series(series: pd.Series) -> pd.Series:
    """Convert ISO strings, datetime objects, or epoch millisecond numbers to UTC timestamps."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="ms", utc=True, errors="coerce")
    return pd.to_datetime(series, utc=True, errors="coerce")


def _normalize_l1_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize L1 bid/ask quote DataFrames into canonical ``L1_QUOTE_COLUMNS`` and Arrow-safe dtypes."""
    work = df.copy()
    alias_map = {
        "symbol": "ticker",
        "timestamp": "ts",
        "quoteTime": "quote_ts",
        "bidPrice": "bid",
        "askPrice": "ask",
        "bidSize": "bid_size",
        "askSize": "ask_size",
        "lastPrice": "last",
        "lastSize": "last_size",
        "totalVolume": "volume",
    }
    for src_col, dst_col in alias_map.items():
        if dst_col not in work.columns and src_col in work.columns:
            work[dst_col] = work[src_col]

    if "ticker" not in work.columns:
        raise ValueError("write_l1_quotes requires a 'ticker' (or 'symbol') column.")
    if "ts" not in work.columns:
        raise ValueError("write_l1_quotes requires a 'ts' (or 'timestamp') column.")

    work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
    work["ts"] = _to_utc_timestamp_series(work["ts"])
    if "quote_ts" in work.columns:
        work["quote_ts"] = _to_utc_timestamp_series(work["quote_ts"])
    else:
        work["quote_ts"] = pd.Series(pd.NaT, index=work.index, dtype="datetime64[ns, UTC]")

    for num_col in ("bid", "ask", "bid_size", "ask_size", "last", "last_size", "volume"):
        if num_col in work.columns:
            work[num_col] = pd.to_numeric(work[num_col], errors="coerce").astype("float64")
        else:
            work[num_col] = pd.Series(float("nan"), index=work.index, dtype="float64")

    if "source" in work.columns:
        src = work["source"].astype("string").str.strip()
        work["source"] = src.fillna("schwab").astype(str)
    else:
        work["source"] = "schwab"

    work = work.dropna(subset=["ts"]).reset_index(drop=True)
    return work[list(L1_QUOTE_COLUMNS)]


def _ensure_constituent_key(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize nullable ``constituent_ticker`` and derive a non-null ``constituent_key``."""
    work = df.copy()
    ticker_norm = _normalize_nullable_upper(work["constituent_ticker"])
    work["constituent_ticker"] = ticker_norm

    key = ticker_norm.copy()
    for col, prefix in (
        ("us_code", "USCODE:"),
        ("isin", "ISIN:"),
        ("figi", "FIGI:"),
        ("constituent_name", "NAME:"),
    ):
        if col in work.columns:
            vals = _normalize_nullable_upper(work[col])
            prefixed = vals.map(lambda v, p=prefix: f"{p}{v}" if pd.notna(v) else pd.NA).astype("string")
            key = key.fillna(prefixed)

    # Preserve any existing non-null constituent_key before falling back to row position.
    if "constituent_key" in work.columns:
        existing = _normalize_nullable_upper(work["constituent_key"])
        key = key.fillna(existing)

    missing_mask = key.isna()
    if missing_mask.any():
        fallback = pd.Series(
            [f"ROW:{pos}" for pos in range(len(work))],
            index=work.index,
            dtype="string",
        )
        key = key.fillna(fallback)

    work["constituent_key"] = key.astype("string")
    return work


def _normalize_etf_list(
    composite_ticker: Optional[str | Iterable[str]] = None,
    composite_tickers: Optional[Iterable[str]] = None,
) -> list[str]:
    """Combine single or list ETF selectors into a sorted unique uppercase list."""
    items: list[str] = []
    if composite_ticker is not None:
        if isinstance(composite_ticker, str):
            items.append(composite_ticker)
        else:
            items.extend(composite_ticker)
    if composite_tickers is not None:
        if isinstance(composite_tickers, str):
            items.append(composite_tickers)
        else:
            items.extend(composite_tickers)
    return sorted({s.strip().upper() for s in items if s and str(s).strip()})


class DataLake:
    """Hybrid analytical tier: Hive-partitioned Parquet queried via DuckDB SQL."""

    def __init__(
        self,
        root_dir: Optional[str | Path] = None,
        row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
    ) -> None:
        self.root = resolve_lake_root(root_dir)
        self.row_group_size = row_group_size
        self._con: Optional[duckdb.DuckDBPyConnection] = None

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            self._con = duckdb.connect(database=":memory:")
        return self._con

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    def __enter__(self) -> "DataLake":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Atomic dedup-on-write helpers
    # ------------------------------------------------------------------
    def _write_partition(
        self,
        target_path: Path,
        new_df: pd.DataFrame,
        dedup_keys: list[str],
        sort_cols: list[str],
        pre_dedup_fn: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
    ) -> Path:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        if target_path.is_file():
            existing_df = pd.read_parquet(target_path)
            combined = pd.concat([existing_df, new_df], ignore_index=True)
        else:
            combined = new_df.copy()

        if pre_dedup_fn is not None:
            combined = pre_dedup_fn(combined)

        combined = combined.drop_duplicates(subset=dedup_keys, keep="last")
        valid_sort_cols = [c for c in sort_cols if c in combined.columns]
        if valid_sort_cols:
            combined = combined.sort_values(valid_sort_cols).reset_index(drop=True)

        tmp_path = target_path.with_suffix(".parquet.tmp")
        combined.to_parquet(
            tmp_path,
            engine="pyarrow",
            compression="zstd",
            row_group_size=self.row_group_size,
            index=False,
        )
        os.replace(tmp_path, target_path)
        logger.info("Wrote partition %s (%d rows)", target_path, len(combined))
        return target_path

    def write_bars(
        self,
        df: pd.DataFrame,
        timespan: str = "day",
        adjusted: bool = False,
    ) -> list[Path]:
        """Write OHLCV bars to ``market_bars/timespan={ts}/adjusted={bool}/year={YYYY}[/month={MM}]/part.parquet``."""
        if df.empty:
            return []
        work = df.copy()
        if "ts" not in work.columns:
            if "timestamp" in work.columns:
                if pd.api.types.is_numeric_dtype(work["timestamp"]):
                    work["ts"] = pd.to_datetime(work["timestamp"], unit="ms", utc=True)
                else:
                    work["ts"] = pd.to_datetime(work["timestamp"], utc=True)
            else:
                raise ValueError("write_bars requires a 'ts' (or 'timestamp') column.")
        else:
            work["ts"] = pd.to_datetime(work["ts"], utc=True)

        if "ticker" not in work.columns:
            raise ValueError("write_bars requires a 'ticker' column.")
        work["ticker"] = work["ticker"].astype(str).str.upper()

        adj_tag = "true" if adjusted else "false"
        base_dir = self.root / "market_bars" / f"timespan={timespan}" / f"adjusted={adj_tag}"

        written: list[Path] = []
        work["_year"] = work["ts"].dt.year
        if timespan == "minute":
            work["_month"] = work["ts"].dt.month
            for (year, month), chunk in work.groupby(["_year", "_month"], sort=True):
                part_path = base_dir / f"year={int(year)}" / f"month={int(month):02d}" / "part.parquet"
                payload = chunk.drop(columns=["_year", "_month"])
                written.append(
                    self._write_partition(
                        part_path,
                        payload,
                        ["ticker", "ts"],
                        ["ticker", "ts"],
                        pre_dedup_fn=_normalize_bar_types,
                    )
                )
        else:
            for year, chunk in work.groupby("_year", sort=True):
                part_path = base_dir / f"year={int(year)}" / "part.parquet"
                payload = chunk.drop(columns=["_year"])
                written.append(
                    self._write_partition(
                        part_path,
                        payload,
                        ["ticker", "ts"],
                        ["ticker", "ts"],
                        pre_dedup_fn=_normalize_bar_types,
                    )
                )
        return written

    def compact_bar_shards(
        self,
        stage_root: str | Path,
        timespan: str,
        adjusted: bool,
        temp_dir: Optional[str | Path] = None,
    ) -> int:
        """Compact local staged ``shard_*.parquet`` files into ZSTD lake partitions in one DuckDB pass."""
        stage_path = Path(stage_root)
        if not stage_path.is_dir():
            return 0

        shard_dirs: dict[Path, list[Path]] = {}
        for shard in sorted(stage_path.rglob("shard_*.parquet")):
            rel_dir = shard.parent.relative_to(stage_path)
            shard_dirs.setdefault(rel_dir, []).append(shard)

        if not shard_dirs:
            return 0

        adj_tag = "true" if adjusted else "false"
        base_dir = self.root / "market_bars" / f"timespan={timespan}" / f"adjusted={adj_tag}"
        con = duckdb.connect(database=":memory:")
        written = 0
        try:
            if temp_dir is not None:
                td = Path(temp_dir)
                td.mkdir(parents=True, exist_ok=True)
                td_sql = td.resolve().as_posix().replace("'", "''")
                con.execute(f"SET temp_directory = '{td_sql}'")

            for rel_dir in sorted(shard_dirs):
                shards = sorted(shard_dirs[rel_dir])
                target_path = base_dir / rel_dir / "part.parquet"
                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = target_path.with_suffix(".parquet.tmp")

                select_parts: list[str] = []
                if target_path.is_file():
                    existing_sql = self._sql_file_list([target_path])
                    select_parts.append(
                        f"SELECT CAST(ticker AS VARCHAR) AS ticker, "
                        f"CAST(ts AS TIMESTAMPTZ) AS ts, "
                        f"CAST(open AS DOUBLE) AS open, "
                        f"CAST(high AS DOUBLE) AS high, "
                        f"CAST(low AS DOUBLE) AS low, "
                        f"CAST(close AS DOUBLE) AS close, "
                        f"CAST(volume AS DOUBLE) AS volume, "
                        f"CAST(vwap AS DOUBLE) AS vwap, "
                        f"CAST(transactions AS DOUBLE) AS transactions, "
                        f"CAST(otc AS BOOLEAN) AS otc, "
                        f"0 AS _prio, '' AS _fname "
                        f"FROM read_parquet({existing_sql}, union_by_name=true)"
                    )

                shard_sql = self._sql_file_list(shards)
                select_parts.append(
                    f"SELECT CAST(ticker AS VARCHAR) AS ticker, "
                    f"CAST(ts AS TIMESTAMPTZ) AS ts, "
                    f"CAST(open AS DOUBLE) AS open, "
                    f"CAST(high AS DOUBLE) AS high, "
                    f"CAST(low AS DOUBLE) AS low, "
                    f"CAST(close AS DOUBLE) AS close, "
                    f"CAST(volume AS DOUBLE) AS volume, "
                    f"CAST(vwap AS DOUBLE) AS vwap, "
                    f"CAST(transactions AS DOUBLE) AS transactions, "
                    f"CAST(otc AS BOOLEAN) AS otc, "
                    f"1 AS _prio, filename AS _fname "
                    f"FROM read_parquet({shard_sql}, union_by_name=true, filename=true)"
                )

                union_sql = " UNION ALL BY NAME ".join(select_parts)
                tmp_sql = tmp_path.resolve().as_posix().replace("'", "''")
                con.execute(
                    f"COPY ("
                    f"  WITH combined AS ({union_sql}) "
                    f"  SELECT ticker, ts, open, high, low, close, volume, vwap, transactions, otc "
                    f"  FROM combined "
                    f"  QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker, ts ORDER BY _prio DESC, _fname DESC) = 1 "
                    f"  ORDER BY ticker, ts"
                    f") TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {self.row_group_size})"
                )
                os.replace(tmp_path, target_path)
                for shard in shards:
                    shard.unlink(missing_ok=True)
                written += 1
                logger.info(
                    "Compacted %d shard(s) -> %s",
                    len(shards),
                    target_path,
                )
        finally:
            con.close()
        return written

    def write_l1_quotes(self, df: pd.DataFrame) -> list[Path]:
        """Write L1 bid/ask quotes to ``l1_quotes/year={YYYY}/month={MM}/part.parquet``."""
        if df.empty:
            return []
        work = _normalize_l1_quotes(df)
        if work.empty:
            return []

        work["_year"] = work["ts"].dt.year
        work["_month"] = work["ts"].dt.month

        written: list[Path] = []
        for (year, month), chunk in work.groupby(["_year", "_month"], sort=True):
            part_path = (
                self.root
                / "l1_quotes"
                / f"year={int(year)}"
                / f"month={int(month):02d}"
                / "part.parquet"
            )
            payload = chunk.drop(columns=["_year", "_month"])
            written.append(
                self._write_partition(
                    part_path,
                    payload,
                    ["ticker", "ts"],
                    ["ticker", "ts"],
                    pre_dedup_fn=_normalize_l1_quotes,
                )
            )
        return written

    def compact_l1_quote_shards(
        self,
        stage_root: str | Path,
        temp_dir: Optional[str | Path] = None,
    ) -> int:
        """Compact staged monthly ``shard_*.parquet`` L1 quote files into ZSTD lake partitions."""
        stage_path = Path(stage_root)
        if not stage_path.is_dir():
            return 0

        shard_dirs: dict[Path, list[Path]] = {}
        for shard in sorted(stage_path.rglob("shard_*.parquet")):
            rel_dir = shard.parent.relative_to(stage_path)
            shard_dirs.setdefault(rel_dir, []).append(shard)

        if not shard_dirs:
            return 0

        proj_sql = (
            "CAST(ticker AS VARCHAR) AS ticker, "
            "CAST(ts AS TIMESTAMPTZ) AS ts, "
            "CAST(quote_ts AS TIMESTAMPTZ) AS quote_ts, "
            "CAST(bid AS DOUBLE) AS bid, "
            "CAST(ask AS DOUBLE) AS ask, "
            "CAST(bid_size AS DOUBLE) AS bid_size, "
            "CAST(ask_size AS DOUBLE) AS ask_size, "
            "CAST(last AS DOUBLE) AS last, "
            "CAST(last_size AS DOUBLE) AS last_size, "
            "CAST(volume AS DOUBLE) AS volume, "
            "CAST(source AS VARCHAR) AS source"
        )
        final_cols = ", ".join(L1_QUOTE_COLUMNS)
        base_dir = self.root / "l1_quotes"
        con = duckdb.connect(database=":memory:")
        written = 0
        try:
            if temp_dir is not None:
                td = Path(temp_dir)
                td.mkdir(parents=True, exist_ok=True)
                td_sql = td.resolve().as_posix().replace("'", "''")
                con.execute(f"SET temp_directory = '{td_sql}'")

            for rel_dir in sorted(shard_dirs):
                shards = sorted(shard_dirs[rel_dir])
                target_path = base_dir / rel_dir / "part.parquet"
                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = target_path.with_suffix(".parquet.tmp")

                select_parts: list[str] = []
                if target_path.is_file():
                    existing_sql = self._sql_file_list([target_path])
                    select_parts.append(
                        f"SELECT {proj_sql}, 0 AS _prio, '' AS _fname "
                        f"FROM read_parquet({existing_sql}, union_by_name=true)"
                    )

                shard_sql = self._sql_file_list(shards)
                select_parts.append(
                    f"SELECT {proj_sql}, 1 AS _prio, filename AS _fname "
                    f"FROM read_parquet({shard_sql}, union_by_name=true, filename=true)"
                )

                union_sql = " UNION ALL BY NAME ".join(select_parts)
                tmp_sql = tmp_path.resolve().as_posix().replace("'", "''")
                con.execute(
                    f"COPY ("
                    f"  WITH combined AS ({union_sql}) "
                    f"  SELECT {final_cols} "
                    f"  FROM combined "
                    f"  QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker, ts ORDER BY _prio DESC, _fname DESC) = 1 "
                    f"  ORDER BY ticker, ts"
                    f") TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {self.row_group_size})"
                )
                os.replace(tmp_path, target_path)
                for shard in shards:
                    shard.unlink(missing_ok=True)
                written += 1
                logger.info("Compacted %d L1 quote shard(s) -> %s", len(shards), target_path)
        finally:
            con.close()
        return written

    def write_etf_constituents(self, df: pd.DataFrame) -> list[Path]:
        """Write ETF holdings to ``etf_constituents/year={YYYY}/month={MM}/part.parquet``."""
        if df.empty:
            return []
        required = ("composite_ticker", "effective_date", "constituent_ticker")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"write_etf_constituents missing required column(s): {missing}")

        work = df.copy()
        work["composite_ticker"] = work["composite_ticker"].astype(str).str.strip().str.upper()
        work = _ensure_constituent_key(work)
        eff_dt = pd.to_datetime(work["effective_date"])
        work["effective_date"] = eff_dt.dt.strftime("%Y-%m-%d")
        work["_year"] = eff_dt.dt.year
        work["_month"] = eff_dt.dt.month

        written: list[Path] = []
        for (year, month), chunk in work.groupby(["_year", "_month"], sort=True):
            part_path = (
                self.root
                / "etf_constituents"
                / f"year={int(year)}"
                / f"month={int(month):02d}"
                / "part.parquet"
            )
            payload = chunk.drop(columns=["_year", "_month"])
            written.append(
                self._write_partition(
                    part_path,
                    payload,
                    ["composite_ticker", "effective_date", "constituent_key"],
                    ["composite_ticker", "effective_date", "constituent_key"],
                    pre_dedup_fn=_ensure_constituent_key,
                )
            )
        return written

    def compact_etf_constituent_shards(
        self,
        stage_root: str | Path,
        temp_dir: Optional[str | Path] = None,
    ) -> int:
        """Compact staged monthly ETF constituent shards into ZSTD lake partitions via DuckDB."""
        stage_path = Path(stage_root)
        if not stage_path.is_dir():
            return 0

        shard_dirs: dict[Path, list[Path]] = {}
        for shard in sorted(stage_path.rglob("shard_*.parquet")):
            rel_dir = shard.parent.relative_to(stage_path)
            shard_dirs.setdefault(rel_dir, []).append(shard)

        if not shard_dirs:
            return 0

        str_cols = (
            "processed_date",
            "effective_date",
            "composite_ticker",
            "constituent_ticker",
            "constituent_name",
            "isin",
            "figi",
            "us_code",
            "sedol",
            "country_of_exchange",
            "asset_class",
            "security_type",
            "currency_traded",
            "constituent_key",
        )
        num_cols = ("weight", "shares_held", "market_value", "constituent_rank")
        proj_sql = ", ".join(
            [f"CAST({c} AS VARCHAR) AS {c}" for c in str_cols]
            + [f"CAST({c} AS DOUBLE) AS {c}" for c in num_cols]
        )
        final_cols_sql = ", ".join([
            "processed_date",
            "effective_date",
            "composite_ticker",
            "constituent_ticker",
            "constituent_name",
            "weight",
            "shares_held",
            "market_value",
            "constituent_rank",
            "isin",
            "figi",
            "us_code",
            "sedol",
            "country_of_exchange",
            "asset_class",
            "security_type",
            "currency_traded",
            "constituent_key",
        ])

        base_dir = self.root / "etf_constituents"
        con = duckdb.connect(database=":memory:")
        written = 0

        def _proj_for(file_list_sql: str) -> str:
            present = {
                row[0]
                for row in con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet({file_list_sql}, union_by_name=true)"
                ).fetchall()
            }
            exprs = [
                f"CAST({c} AS VARCHAR) AS {c}" if c in present else f"CAST(NULL AS VARCHAR) AS {c}"
                for c in str_cols
            ] + [
                f"CAST({c} AS DOUBLE) AS {c}" if c in present else f"CAST(NULL AS DOUBLE) AS {c}"
                for c in num_cols
            ]
            return ", ".join(exprs)

        try:
            if temp_dir is not None:
                td = Path(temp_dir)
                td.mkdir(parents=True, exist_ok=True)
                td_sql = td.resolve().as_posix().replace("'", "''")
                con.execute(f"SET temp_directory = '{td_sql}'")

            for rel_dir in sorted(shard_dirs):
                shards = sorted(shard_dirs[rel_dir])
                target_path = base_dir / rel_dir / "part.parquet"
                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = target_path.with_suffix(".parquet.tmp")

                select_parts: list[str] = []
                if target_path.is_file():
                    existing_sql = self._sql_file_list([target_path])
                    select_parts.append(
                        f"SELECT {_proj_for(existing_sql)}, 0 AS _prio, '' AS _fname "
                        f"FROM read_parquet({existing_sql}, union_by_name=true)"
                    )

                shard_sql = self._sql_file_list(shards)
                select_parts.append(
                    f"SELECT {_proj_for(shard_sql)}, 1 AS _prio, filename AS _fname "
                    f"FROM read_parquet({shard_sql}, union_by_name=true, filename=true)"
                )

                union_sql = " UNION ALL BY NAME ".join(select_parts)
                tmp_sql = tmp_path.resolve().as_posix().replace("'", "''")
                con.execute(
                    f"COPY ("
                    f"  WITH combined AS ({union_sql}) "
                    f"  SELECT {final_cols_sql} "
                    f"  FROM combined "
                    f"  QUALIFY ROW_NUMBER() OVER ("
                    f"      PARTITION BY composite_ticker, effective_date, constituent_key "
                    f"      ORDER BY _prio DESC, _fname DESC"
                    f"  ) = 1 "
                    f"  ORDER BY composite_ticker, effective_date, constituent_key"
                    f") TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {self.row_group_size})"
                )
                os.replace(tmp_path, target_path)
                for shard in shards:
                    shard.unlink(missing_ok=True)
                written += 1
                logger.info("Compacted %d ETF constituent shard(s) -> %s", len(shards), target_path)
        finally:
            con.close()
        return written

    def write_etf_nav_flows(self, df: pd.DataFrame) -> list[Path]:
        """Write daily ETF NAV/flows to ``etf_nav_flows/year={YYYY}/part.parquet``."""
        if df.empty:
            return []
        required = ("composite_ticker", "effective_date")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"write_etf_nav_flows missing required column(s): {missing}")

        work = df.copy()
        work["composite_ticker"] = work["composite_ticker"].astype(str).str.upper()
        eff_dt = pd.to_datetime(work["effective_date"])
        work["effective_date"] = eff_dt.dt.strftime("%Y-%m-%d")
        work["_year"] = eff_dt.dt.year

        written: list[Path] = []
        for year, chunk in work.groupby("_year", sort=True):
            part_path = self.root / "etf_nav_flows" / f"year={int(year)}" / "part.parquet"
            payload = chunk.drop(columns=["_year"])
            written.append(
                self._write_partition(
                    part_path,
                    payload,
                    ["composite_ticker", "effective_date"],
                    ["composite_ticker", "effective_date"],
                )
            )
        return written

    def write_shares_outstanding(self, df: pd.DataFrame) -> list[Path]:
        """Write daily shares outstanding to ``shares_outstanding/year={YYYY}/part.parquet``."""
        if df.empty:
            return []
        work = df.copy()
        if "ticker" not in work.columns:
            raise ValueError("write_shares_outstanding requires a 'ticker' column.")
        if "effective_date" not in work.columns:
            if "Timestamp" in work.columns:
                work = work.rename(columns={"Timestamp": "effective_date"})
            else:
                raise ValueError("write_shares_outstanding requires 'effective_date' (or 'Timestamp').")
        if "shares_outstanding" not in work.columns:
            if "Static" in work.columns:
                work = work.rename(columns={"Static": "shares_outstanding"})
            else:
                raise ValueError("write_shares_outstanding requires 'shares_outstanding' (or 'Static').")

        work["ticker"] = work["ticker"].astype(str).str.upper()
        eff_dt = pd.to_datetime(work["effective_date"])
        work["effective_date"] = eff_dt.dt.strftime("%Y-%m-%d")
        work["shares_outstanding"] = pd.to_numeric(work["shares_outstanding"], errors="coerce")
        work["_year"] = eff_dt.dt.year

        written: list[Path] = []
        for year, chunk in work.groupby("_year", sort=True):
            part_path = self.root / "shares_outstanding" / f"year={int(year)}" / "part.parquet"
            payload = chunk.drop(columns=["_year"])
            written.append(
                self._write_partition(
                    part_path,
                    payload,
                    ["ticker", "effective_date"],
                    ["ticker", "effective_date"],
                )
            )
        return written

    def write_econ_calendar(self, df: pd.DataFrame) -> list[Path]:
        """Write economic calendar events to ``econ_calendar/year={YYYY}/part.parquet``."""
        if df.empty:
            return []
        required = ("event_ts", "country", "event_name")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"write_econ_calendar missing required column(s): {missing}")

        work = df.copy()
        work["event_ts"] = pd.to_datetime(work["event_ts"], utc=True)
        work["country"] = work["country"].astype(str)
        work["event_name"] = work["event_name"].astype(str)
        work["_year"] = work["event_ts"].dt.year

        written: list[Path] = []
        for year, chunk in work.groupby("_year", sort=True):
            part_path = self.root / "econ_calendar" / f"year={int(year)}" / "part.parquet"
            payload = chunk.drop(columns=["_year"])
            written.append(
                self._write_partition(
                    part_path,
                    payload,
                    ["event_ts", "country", "event_name"],
                    ["event_ts", "country", "event_name"],
                )
            )
        return written

    def write_security_master(self, df: pd.DataFrame) -> Path:
        """Write reference security master mirror to ``security_master/part.parquet``."""
        if df.empty:
            raise ValueError("Cannot write empty security_master DataFrame.")
        if "ticker" not in df.columns:
            raise ValueError("write_security_master requires a 'ticker' column.")
        work = df.copy()
        work["ticker"] = work["ticker"].astype(str).str.upper()
        part_path = self.root / "security_master" / "part.parquet"
        return self._write_partition(part_path, work, ["ticker"], ["ticker"])

    def write_fundamentals_pit(self, df: pd.DataFrame) -> list[Path]:
        """Write point-in-time as-reported SEC EDGAR filings to ``fundamentals_pit/year={filed_YYYY}/part.parquet``.

        Keyed strictly on ``(ticker, filed_date, period_end)`` so later restatements
        carry their own ``filed_date`` and never overwrite historical as-reported rows.
        """
        if df.empty:
            return []
        required = ("ticker", "filed_date", "period_end")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"write_fundamentals_pit missing required column(s): {missing}")

        work = df.copy()
        work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
        filed_dt = pd.to_datetime(work["filed_date"], errors="coerce")
        period_dt = pd.to_datetime(work["period_end"], errors="coerce")
        valid = filed_dt.notna() & period_dt.notna()
        work = work.loc[valid].copy()
        if work.empty:
            return []

        work["filed_date"] = filed_dt.loc[valid].dt.strftime("%Y-%m-%d")
        work["period_end"] = period_dt.loc[valid].dt.strftime("%Y-%m-%d")
        for str_col in ("cik", "form", "fp"):
            if str_col in work.columns:
                work[str_col] = work[str_col].fillna("").astype(str).str.strip()
            else:
                work[str_col] = ""

        num_cols = [c for c in FUNDAMENTALS_PIT_COLUMNS if c not in ("ticker", "cik", "filed_date", "period_end", "form", "fp")]
        for nc in num_cols:
            if nc in work.columns:
                work[nc] = pd.to_numeric(work[nc], errors="coerce").astype("float64")
            else:
                work[nc] = float("nan")

        work = work[list(FUNDAMENTALS_PIT_COLUMNS)].copy()
        work["_year"] = pd.to_datetime(work["filed_date"]).dt.year

        written: list[Path] = []
        for year, chunk in work.groupby("_year", sort=True):
            part_path = self.root / "fundamentals_pit" / f"year={int(year)}" / "part.parquet"
            payload = chunk.drop(columns=["_year"])
            written.append(
                self._write_partition(
                    part_path,
                    payload,
                    ["ticker", "filed_date", "period_end"],
                    ["ticker", "filed_date", "period_end"],
                )
            )
        return written

    # ------------------------------------------------------------------
    # C++ Arrow IPC / Feather v2 local replay exporter
    # ------------------------------------------------------------------
    def export_replay_feather(
        self,
        out_path: str | Path,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        timespan: str = "minute",
        adjusted: bool = True,
        columns: Optional[list[str]] = None,
        compression: str = "uncompressed",
    ) -> Path:
        """Export a chronological ``(ts, ticker)``-sorted Feather v2 file for C++ Arrow ``mmap`` replay."""
        df = self.read_bars(
            tickers=tickers,
            start=start,
            end=end,
            timespan=timespan,
            adjusted=adjusted,
        )
        if df.empty:
            raise ValueError("No matching bars found for Feather replay export.")

        sort_cols = [c for c in ("ts", "ticker") if c in df.columns]
        if sort_cols:
            df = df.sort_values(sort_cols).reset_index(drop=True)

        if columns is not None:
            missing = [c for c in columns if c not in df.columns]
            if missing:
                raise ValueError(f"Requested replay column(s) missing from bars: {missing}")
            df = df[columns]

        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_suffix(dest.suffix + ".tmp")
        table = pa.Table.from_pandas(df, preserve_index=False)
        pa_feather.write_feather(table, tmp_path, compression=compression)
        os.replace(tmp_path, dest)
        logger.info("Exported %d replay rows to %s (compression=%s)", len(df), dest, compression)
        return dest

    # ------------------------------------------------------------------
    # DuckDB SQL query helpers
    # ------------------------------------------------------------------
    def _dataset_files(self, dataset: str) -> list[Path]:
        dataset_dir = self.root / dataset
        if not dataset_dir.is_dir():
            return []
        return sorted(dataset_dir.rglob("*.parquet"))

    @staticmethod
    def _sql_file_list(files: list[Path]) -> str:
        quoted = []
        for path in files:
            posix = path.resolve().as_posix().replace("'", "''")
            quoted.append(f"'{posix}'")
        return "[" + ", ".join(quoted) + "]"

    def _register_views(self, datasets: Optional[Iterable[str]] = None) -> set[str]:
        con = self.connection
        available: set[str] = set()
        target_datasets = datasets if datasets is not None else DATASETS
        for dataset in target_datasets:
            dataset_dir = self.root / dataset
            files = self._dataset_files(dataset)
            if not files:
                con.execute(f"DROP VIEW IF EXISTS {dataset}")
                continue
            # Group files by Hive partition key signature so mixed depths
            # (e.g. day/hour without month= vs. minute with month=) union cleanly.
            grouped: dict[tuple[str, ...], list[Path]] = {}
            for path in files:
                rel_parts = path.relative_to(dataset_dir).parts[:-1]
                sig = tuple(p.split("=", 1)[0] for p in rel_parts if "=" in p)
                grouped.setdefault(sig, []).append(path)
            selects = [
                f"SELECT * FROM read_parquet({self._sql_file_list(grouped[sig])}, hive_partitioning=true, union_by_name=true)"
                for sig in sorted(grouped)
            ]
            view_sql = " UNION ALL BY NAME ".join(selects)
            con.execute(f"CREATE OR REPLACE VIEW {dataset} AS {view_sql}")
            available.add(dataset)
        return available

    def query(self, sql: str, params: Optional[list[Any]] = None) -> pd.DataFrame:
        """Execute a parameterized DuckDB SQL query across lake views."""
        self._register_views()
        return self.connection.execute(sql, params or []).df()

    def read_bars(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        timespan: str = "day",
        adjusted: Optional[bool] = None,
    ) -> pd.DataFrame:
        """Query OHLCV bars filtered by timespan, adjusted flag, tickers, and UTC range."""
        ts_dir = self.root / "market_bars" / f"timespan={timespan}"
        if adjusted is not None:
            ts_dir = ts_dir / f"adjusted={'true' if adjusted else 'false'}"
        files = _collect_pruned_parquet_files(ts_dir, start=start, end=end)
        if not files:
            return pd.DataFrame()

        clauses = ["1=1"]
        params: list[Any] = []
        if tickers:
            upper_tickers = [t.upper() for t in tickers]
            placeholders = ", ".join(["?"] * len(upper_tickers))
            clauses.append(f"ticker IN ({placeholders})")
            params.extend(upper_tickers)
        if start is not None:
            clauses.append("ts >= CAST(? AS TIMESTAMPTZ)")
            params.append(start)
        if end is not None:
            clauses.append("ts <= CAST(? AS TIMESTAMPTZ)")
            params.append(end)

        file_list = self._sql_file_list(files)
        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT * FROM read_parquet({file_list}, hive_partitioning=true, union_by_name=true) "
            f"WHERE {where_sql} ORDER BY ticker, ts"
        )
        return self.connection.execute(sql, params).df()

    def read_l1_quotes(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Query L1 bid/ask quotes filtered by tickers and UTC timestamp range."""
        files = _collect_pruned_parquet_files(self.root / "l1_quotes", start=start, end=end)
        if not files:
            return pd.DataFrame()

        clauses = ["1=1"]
        params: list[Any] = []
        if tickers:
            upper_tickers = [t.strip().upper() for t in tickers if t and str(t).strip()]
            if upper_tickers:
                placeholders = ", ".join(["?"] * len(upper_tickers))
                clauses.append(f"ticker IN ({placeholders})")
                params.extend(upper_tickers)
        if start is not None:
            clauses.append("ts >= CAST(? AS TIMESTAMPTZ)")
            params.append(start)
        if end is not None:
            clauses.append("ts <= CAST(? AS TIMESTAMPTZ)")
            params.append(end)

        file_list = self._sql_file_list(files)
        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT * FROM read_parquet({file_list}, hive_partitioning=true, union_by_name=true) "
            f"WHERE {where_sql} ORDER BY ticker, ts"
        )
        return self.connection.execute(sql, params).df()

    def read_etf_constituents(
        self,
        composite_ticker: Optional[str | list[str]] = None,
        effective_date: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        constituent_tickers: Optional[list[str]] = None,
        composite_tickers: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Read ETF constituents across one, many, or all ETFs with optional date/symbol filters."""
        etfs = _normalize_etf_list(composite_ticker, composite_tickers)
        base_dir = self.root / "etf_constituents"
        if not base_dir.is_dir():
            return pd.DataFrame()

        prune_start = effective_date if effective_date is not None else start
        prune_end = effective_date if effective_date is not None else end
        files = _collect_pruned_parquet_files(base_dir, start=prune_start, end=prune_end)
        if not files:
            return pd.DataFrame()

        file_list = self._sql_file_list(files)
        sym_list = [s.strip().upper() for s in constituent_tickers if s and str(s).strip()] if constituent_tickers else []

        if effective_date is None and start is None and end is None:
            src_clauses = ["1=1"]
            params: list[Any] = []
            if etfs:
                placeholders = ", ".join(["?"] * len(etfs))
                src_clauses.append(f"composite_ticker IN ({placeholders})")
                params.extend(etfs)
            src_where = " AND ".join(src_clauses)

            sym_clauses = ["1=1"]
            if sym_list:
                placeholders = ", ".join(["?"] * len(sym_list))
                sym_clauses.append(f"s.constituent_ticker IN ({placeholders})")
                params.extend(sym_list)
            where_sql = " AND ".join(sym_clauses)

            sql = (
                f"WITH src AS (SELECT * FROM read_parquet({file_list}, hive_partitioning=true, union_by_name=true) "
                f"WHERE {src_where}), "
                "latest AS (SELECT composite_ticker, MAX(effective_date) AS max_dt FROM src GROUP BY composite_ticker) "
                "SELECT s.* FROM src s JOIN latest l "
                "ON s.composite_ticker = l.composite_ticker AND s.effective_date = l.max_dt "
                f"WHERE {where_sql} "
                "ORDER BY s.composite_ticker, s.effective_date, s.constituent_ticker NULLS LAST"
            )
            return self.connection.execute(sql, params).df()

        clauses = ["1=1"]
        params = []
        if etfs:
            placeholders = ", ".join(["?"] * len(etfs))
            clauses.append(f"composite_ticker IN ({placeholders})")
            params.extend(etfs)
        if effective_date is not None:
            clauses.append("effective_date = ?")
            params.append(effective_date)
        if start is not None:
            clauses.append("effective_date >= ?")
            params.append(start)
        if end is not None:
            clauses.append("effective_date <= ?")
            params.append(end)
        if sym_list:
            placeholders = ", ".join(["?"] * len(sym_list))
            clauses.append(f"constituent_ticker IN ({placeholders})")
            params.extend(sym_list)

        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT * FROM read_parquet({file_list}, hive_partitioning=true, union_by_name=true) "
            f"WHERE {where_sql} "
            "ORDER BY composite_ticker, effective_date, constituent_ticker NULLS LAST"
        )
        return self.connection.execute(sql, params).df()

    def read_etf_weights(
        self,
        composite_tickers: Optional[str | list[str]] = None,
        effective_date: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        symbols: Optional[list[str]] = None,
        value_col: str = "weight",
        include_non_equity: bool = False,
        fill_value: Optional[float] = None,
    ) -> pd.DataFrame:
        """Read ETF holdings pivoted into an ``((composite_ticker, effective_date), symbol)`` table."""
        df = self.read_etf_constituents(
            composite_ticker=composite_tickers,
            effective_date=effective_date,
            start=start,
            end=end,
            constituent_tickers=symbols if (symbols and not include_non_equity) else None,
        )
        pivoted = pivot_etf_weights(
            df,
            value_col=value_col,
            include_non_equity=include_non_equity,
            fill_value=fill_value,
        )
        if symbols and include_non_equity and not pivoted.empty:
            wanted = [s.strip().upper() for s in symbols if s.strip().upper() in pivoted.columns]
            pivoted = pivoted.loc[:, wanted]
            pivoted.columns.name = "symbol"
        return pivoted

    def read_etf_nav_flows(
        self,
        composite_ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Read daily ETF NAV/flow series for an ETF and optional date window."""
        files = _collect_pruned_parquet_files(self.root / "etf_nav_flows", start=start, end=end)
        if not files:
            return pd.DataFrame()

        clauses = ["composite_ticker = ?"]
        params: list[Any] = [composite_ticker.upper()]
        if start is not None:
            clauses.append("effective_date >= ?")
            params.append(start)
        if end is not None:
            clauses.append("effective_date <= ?")
            params.append(end)

        file_list = self._sql_file_list(files)
        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT * FROM read_parquet({file_list}, hive_partitioning=true, union_by_name=true) "
            f"WHERE {where_sql} ORDER BY effective_date"
        )
        return self.connection.execute(sql, params).df()

    def read_shares_outstanding(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Read daily shares outstanding filtered by ticker and date range."""
        if not self._dataset_files("shares_outstanding"):
            return pd.DataFrame()
        self._register_views(datasets=("shares_outstanding",))

        clauses = ["1=1"]
        params: list[Any] = []
        if tickers:
            upper_tickers = [t.upper() for t in tickers]
            placeholders = ", ".join(["?"] * len(upper_tickers))
            clauses.append(f"ticker IN ({placeholders})")
            params.extend(upper_tickers)
        if start is not None:
            clauses.append("effective_date >= ?")
            params.append(start)
        if end is not None:
            clauses.append("effective_date <= ?")
            params.append(end)

        where_sql = " AND ".join(clauses)
        sql = f"SELECT * FROM shares_outstanding WHERE {where_sql} ORDER BY ticker, effective_date"
        return self.connection.execute(sql, params).df()

    def read_econ_calendar(
        self,
        countries: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Read economic calendar events filtered by country and UTC timestamp range."""
        if not self._dataset_files("econ_calendar"):
            return pd.DataFrame()
        self._register_views(datasets=("econ_calendar",))

        clauses = ["1=1"]
        params: list[Any] = []
        if countries:
            placeholders = ", ".join(["?"] * len(countries))
            clauses.append(f"country IN ({placeholders})")
            params.extend(countries)
        if start is not None:
            clauses.append("event_ts >= CAST(? AS TIMESTAMPTZ)")
            params.append(start)
        if end is not None:
            clauses.append("event_ts <= CAST(? AS TIMESTAMPTZ)")
            params.append(end)

        where_sql = " AND ".join(clauses)
        sql = f"SELECT * FROM econ_calendar WHERE {where_sql} ORDER BY event_ts, country, event_name"
        return self.connection.execute(sql, params).df()

    def read_security_master(
        self,
        tickers: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Read the security master Parquet mirror."""
        if not self._dataset_files("security_master"):
            return pd.DataFrame()
        self._register_views(datasets=("security_master",))

        if tickers:
            upper_tickers = [t.upper() for t in tickers]
            placeholders = ", ".join(["?"] * len(upper_tickers))
            sql = f"SELECT * FROM security_master WHERE ticker IN ({placeholders}) ORDER BY ticker"
            return self.connection.execute(sql, upper_tickers).df()
        return self.connection.execute("SELECT * FROM security_master ORDER BY ticker").df()

    def read_fundamentals_pit(
        self,
        tickers: Optional[list[str]] = None,
        filed_start: Optional[str] = None,
        filed_end: Optional[str] = None,
        as_of_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """Query point-in-time SEC EDGAR fundamentals filtered by ``filed_date``.

        When ``as_of_date`` is supplied, enforces strict ``filed_date < as_of_date``
        (at least T+1 post-filing knowledge lag so after-hours EDGAR acceptances
        never leak into same-day closes).
        """
        upper_bound = filed_end
        if as_of_date is not None:
            upper_bound = min(filed_end, as_of_date) if filed_end is not None else as_of_date

        files = _collect_pruned_parquet_files(
            self.root / "fundamentals_pit", start=filed_start, end=upper_bound
        )
        if not files:
            return pd.DataFrame(columns=list(FUNDAMENTALS_PIT_COLUMNS))

        clauses = ["1=1"]
        params: list[Any] = []
        if tickers:
            up = [t.strip().upper() for t in tickers if t and str(t).strip()]
            if up:
                placeholders = ", ".join(["?"] * len(up))
                clauses.append(f"ticker IN ({placeholders})")
                params.extend(up)
        if filed_start is not None:
            clauses.append("filed_date >= ?")
            params.append(pd.Timestamp(filed_start).strftime("%Y-%m-%d"))
        if filed_end is not None:
            clauses.append("filed_date <= ?")
            params.append(pd.Timestamp(filed_end).strftime("%Y-%m-%d"))
        if as_of_date is not None:
            clauses.append("filed_date < ?")
            params.append(pd.Timestamp(as_of_date).strftime("%Y-%m-%d"))

        file_list = self._sql_file_list(files)
        where_sql = " AND ".join(clauses)
        sql = (
            f"SELECT * FROM read_parquet({file_list}, union_by_name=true) "
            f"WHERE {where_sql} ORDER BY ticker, filed_date, period_end"
        )
        return self.connection.execute(sql, params).df()

    # ------------------------------------------------------------------
    # Derived tier (adjacent to referential data: datalake/derived/...)
    # ------------------------------------------------------------------
    @property
    def derived_root(self) -> Path:
        return self.root / "derived"

    def list_derived_factor_models(self) -> list[str]:
        """Return sorted ``model_id`` names stored under ``datalake/derived/factor_models/``."""
        fm_dir = self.derived_root / "factor_models"
        if not fm_dir.is_dir():
            return []
        models: list[str] = []
        for entry in sorted(fm_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith("model_id="):
                models.append(entry.name.split("=", 1)[1])
        return models

    def write_derived_factor_table(
        self,
        model_id: str,
        table: str,
        df: pd.DataFrame,
    ) -> list[Path]:
        """Atomically write a derived factor table under ``derived/factor_models/model_id={id}/{table}/year={YYYY}/part.parquet``."""
        if df.empty:
            return []
        mid, tbl, spec = _validate_derived_factor_target(model_id, table)
        date_col = spec["date_col"]
        if date_col not in df.columns:
            raise ValueError(f"write_derived_factor_table({tbl!r}) requires column {date_col!r}.")

        work = df.copy()
        work["model_id"] = mid
        dt_series = pd.to_datetime(work[date_col])
        work[date_col] = dt_series.dt.strftime("%Y-%m-%d")
        if "ticker" in work.columns:
            work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
        work["_year"] = dt_series.dt.year

        base_dir = self.derived_root / "factor_models" / f"model_id={mid}" / tbl
        written: list[Path] = []
        for year, chunk in work.groupby("_year", sort=True):
            part_path = base_dir / f"year={int(year)}" / "part.parquet"
            payload = chunk.drop(columns=["_year"])
            written.append(
                self._write_partition(
                    part_path,
                    payload,
                    dedup_keys=["model_id", *spec["dedup_keys"]],
                    sort_cols=spec["sort_cols"],
                )
            )
        return written

    def read_derived_factor_table(
        self,
        model_id: str,
        table: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        tickers: Optional[list[str]] = None,
        factor_names: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """Query a derived factor table with year-partition pruning via DuckDB."""
        mid, tbl, spec = _validate_derived_factor_target(model_id, table)
        date_col = spec["date_col"]
        base_dir = self.derived_root / "factor_models" / f"model_id={mid}" / tbl
        files = _collect_pruned_parquet_files(base_dir, start=start, end=end)
        if not files:
            return pd.DataFrame()

        clauses = ["1=1"]
        params: list[Any] = []
        if start is not None:
            clauses.append(f"{date_col} >= ?")
            params.append(pd.Timestamp(start).strftime("%Y-%m-%d"))
        if end is not None:
            clauses.append(f"{date_col} <= ?")
            params.append(pd.Timestamp(end).strftime("%Y-%m-%d"))
        if tickers and tbl in ("factor_loadings", "asset_diagnostics"):
            up = [t.strip().upper() for t in tickers if t and str(t).strip()]
            if up:
                placeholders = ", ".join(["?"] * len(up))
                clauses.append(f"ticker IN ({placeholders})")
                params.extend(up)
        if factor_names and tbl in ("factor_stability", "factor_loadings"):
            fn = [f.strip() for f in factor_names if f and str(f).strip()]
            if fn:
                placeholders = ", ".join(["?"] * len(fn))
                clauses.append(f"factor_name IN ({placeholders})")
                params.extend(fn)

        file_list = self._sql_file_list(files)
        where_sql = " AND ".join(clauses)
        order_sql = ", ".join(spec["sort_cols"])
        sql = (
            f"SELECT * FROM read_parquet({file_list}, union_by_name=true) "
            f"WHERE {where_sql} ORDER BY {order_sql}"
        )
        return self.connection.execute(sql, params).df()

    def materialize_daily_bars_from_hourly(
        self,
        adjusted: bool = True,
        start_year: Optional[int] = None,
        end_year: Optional[int] = None,
        rth_only: bool = True,
        overwrite_years: bool = False,
    ) -> list[Path]:
        """Derive ``timespan=day`` OHLCV+VWAP partitions from ``timespan=hour`` bars in DuckDB.

        Aggregates regular trading hours (``09:00..15:59 America/New_York`` when
        ``rth_only=True``) so ``open`` reflects the RTH morning auction/first-hour open,
        ``close`` reflects the 16:00 ET regular close, and ``vwap`` reflects true
        volume-weighted intraday RTH execution price (zero API requests required).
        """
        adj_tag = "true" if adjusted else "false"
        hr_base = self.root / "market_bars" / "timespan=hour" / f"adjusted={adj_tag}"
        day_base = self.root / "market_bars" / "timespan=day" / f"adjusted={adj_tag}"
        if not hr_base.is_dir():
            return []

        written: list[Path] = []
        con = duckdb.connect(database=":memory:")
        try:
            con.execute("SET TimeZone = 'America/New_York'")
            for yr_dir in sorted(hr_base.iterdir()):
                if not (yr_dir.is_dir() and yr_dir.name.startswith("year=")):
                    continue
                try:
                    yr = int(yr_dir.name.split("=", 1)[1])
                except ValueError:
                    continue
                if start_year is not None and yr < start_year:
                    continue
                if end_year is not None and yr > end_year:
                    continue

                src_part = yr_dir / "part.parquet"
                if not src_part.is_file():
                    continue
                dst_part = day_base / f"year={yr}" / "part.parquet"
                if dst_part.is_file() and not overwrite_years:
                    continue

                dst_part.parent.mkdir(parents=True, exist_ok=True)
                tmp_part = dst_part.with_suffix(".parquet.tmp")
                src_sql = src_part.resolve().as_posix().replace("'", "''")
                tmp_sql = tmp_part.resolve().as_posix().replace("'", "''")
                rth_clause = (
                    "AND EXTRACT(HOUR FROM timezone('America/New_York', ts)) BETWEEN 9 AND 15"
                    if rth_only
                    else ""
                )
                con.execute(
                    f"""
                    COPY (
                        WITH local_hr AS (
                            SELECT
                                CAST(ticker AS VARCHAR) AS ticker,
                                CAST(ts AS TIMESTAMPTZ) AS ts,
                                CAST(timezone('America/New_York', ts) AS DATE) AS ny_date,
                                CAST(open AS DOUBLE) AS open,
                                CAST(high AS DOUBLE) AS high,
                                CAST(low AS DOUBLE) AS low,
                                CAST(close AS DOUBLE) AS close,
                                CAST(volume AS DOUBLE) AS volume,
                                CAST(vwap AS DOUBLE) AS vwap,
                                CAST(transactions AS DOUBLE) AS transactions,
                                CAST(otc AS BOOLEAN) AS otc
                            FROM read_parquet('{src_sql}', union_by_name=true)
                            WHERE ts IS NOT NULL AND close IS NOT NULL {rth_clause}
                        )
                        SELECT
                            ticker,
                            CAST(ny_date AS TIMESTAMPTZ) AS ts,
                            ARG_MIN(open, ts) AS open,
                            MAX(high) AS high,
                            MIN(low) AS low,
                            ARG_MAX(close, ts) AS close,
                            SUM(COALESCE(volume, 0.0)) AS volume,
                            COALESCE(
                                SUM(COALESCE(vwap, close) * COALESCE(volume, 0.0))
                                / NULLIF(SUM(COALESCE(volume, 0.0)), 0.0),
                                ARG_MAX(close, ts)
                            ) AS vwap,
                            SUM(COALESCE(transactions, 0.0)) AS transactions,
                            BOOL_OR(COALESCE(otc, FALSE)) AS otc
                        FROM local_hr
                        WHERE EXTRACT(YEAR FROM ny_date) = {yr}
                        GROUP BY ticker, ny_date
                        ORDER BY ticker, ts
                    ) TO '{tmp_sql}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE {self.row_group_size})
                    """
                )
                os.replace(tmp_part, dst_part)
                written.append(dst_part)
                logger.info("Materialized adjusted=%s daily bars -> %s", adj_tag, dst_part)
        finally:
            con.close()
        return written


__all__ = [
    "DATASETS",
    "DEFAULT_ROW_GROUP_SIZE",
    "DERIVED_FACTOR_TABLES",
    "FUNDAMENTALS_PIT_COLUMNS",
    "L1_QUOTE_COLUMNS",
    "DataLake",
    "resolve_lake_root",
]
