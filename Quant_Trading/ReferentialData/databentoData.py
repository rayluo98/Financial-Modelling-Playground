"""Databento historical/live/reference API wrapper with DataLake ingestion.

Replaces hardcoded desktop API key paths and the legacy copy-pasted Polygon
``getPrices()`` method with:
- Env-driven key resolution (``DATABENTO_API_KEY`` -> repo-relative key file).
- Fixed metadata export helper (``_getMetaData``).
- Direct ``ingest_dbn_to_lake(...)`` helper writing ``.dbn`` / ``.dbn.zst``
  files into the Hive-partitioned Parquet :class:`ReferentialData.dataLake.DataLake`.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Optional

import databento as db
import pandas as pd

try:
    from ReferentialData.dataLake import DataLake, _normalize_nullable_bool
except ImportError:
    from dataLake import DataLake, _normalize_nullable_bool

logger = logging.getLogger(__name__)

OHLCV_SCHEMA_TO_TIMESPAN = {
    "ohlcv-1d": "day",
    "ohlcv-1h": "hour",
    "ohlcv-1m": "minute",
    "ohlcv-1s": "second",
}

SCHEMA_DICT = {
    "L0": ["status", "statistics", "definition", "ohlcv-1s", "ohlcv-1m", "ohlcv-1h", "ohlcv-1d"],
    "L1": ["tbbo", "mbp-1", "trades", "bbo-1s", "bbo-1m"],
    "L2": ["mbp-10"],
    "L3": ["mbo", "imbalance"],
}

DATA_SETS = [
    "ARCX.PILLAR",
    "DBEQ.BASIC",
    "EPRL.DOM",
    "EQUS.MINI",
    "EQUS.SUMMARY",
    "GLBX.MDP3",
    "IEXG.TOPS",
    "IFEU.IMPACT",
    "NDEX.IMPACT",
    "OPRA.PILLAR",
    "XASE.PILLAR",
    "XBOS.ITCH",
    "XCHI.PILLAR",
    "XCIS.TRADESBBO",
    "XNAS.BASIC",
    "XNAS.ITCH",
    "XNYS.PILLAR",
    "XPSX.ITCH",
]

ENCODING = ["dbn", "csv", "json"]


def resolve_databento_api_key(api_key: Optional[str] = None) -> str:
    """Resolve Databento API key from explicit arg, env var, or repo-relative key file."""
    if api_key and api_key.strip():
        return api_key.strip()

    env_val = os.environ.get("DATABENTO_API_KEY")
    if env_val and env_val.strip():
        return env_val.strip()

    key_path = Path(__file__).resolve().parent / "databentoApiKey.txt"
    if key_path.is_file():
        content = key_path.read_text(encoding="utf-8").strip()
        if content:
            return content

    raise ValueError(
        "No Databento API key found. Set DATABENTO_API_KEY, pass api_key=..., "
        f"or create {key_path}."
    )


def _dbn_df_to_bars(df: pd.DataFrame, symbol_col: str = "symbol") -> pd.DataFrame:
    """Normalize a Databento DBN OHLCV DataFrame into canonical ``DataLake`` bar columns."""
    if df.empty:
        return pd.DataFrame()

    work = df.reset_index() if ("ts_event" not in df.columns and "ts_recv" not in df.columns) else df.copy()
    if "ts_event" in work.columns:
        ts_series = work["ts_event"]
    elif "ts_recv" in work.columns:
        ts_series = work["ts_recv"]
    else:
        raise ValueError(f"DBN DataFrame missing ts_event/ts_recv column. Columns: {list(work.columns)}")

    if symbol_col not in work.columns:
        raise ValueError(f"DBN DataFrame missing symbol column {symbol_col!r}. Columns: {list(work.columns)}")

    normalized = pd.DataFrame(
        {
            "ticker": work[symbol_col].astype(str).str.strip().str.upper(),
            "ts": pd.to_datetime(ts_series, utc=True),
        }
    )
    for col in ("open", "high", "low", "close", "volume", "vwap", "transactions"):
        if col in work.columns:
            normalized[col] = pd.to_numeric(work[col], errors="coerce")
        else:
            normalized[col] = pd.NA

    if "otc" in work.columns:
        normalized["otc"] = _normalize_nullable_bool(work["otc"])
    else:
        normalized["otc"] = pd.Series(pd.NA, index=normalized.index, dtype="boolean")

    return normalized


class databentoAPI:
    """Client wrapper for Databento historical, live, and reference APIs."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        resolved_key = resolve_databento_api_key(api_key)
        self._histoClient = db.Historical(resolved_key)
        self._liveClient = db.Live(resolved_key)
        self._statics = db.Reference(resolved_key)

    def __repr__(self) -> str:
        return "databentoAPI(historical=ready, live=ready, reference=ready)"

    def _getMetaData(
        self,
        dataset: str = "",
        schema: str = "",
        savDir: str | Path = "",
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out_path = Path(savDir) if savDir else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        if dataset:
            if dataset not in DATA_SETS:
                raise ValueError(f"Invalid dataset: {dataset!r}")
            schemas = self._histoClient.metadata.list_schemas(dataset)
            out["schemas"] = schemas
            if out_path is not None:
                (out_path / f"{dataset}_schemas.json").write_text(
                    json.dumps(schemas, indent=4), encoding="utf-8"
                )

        datasets = self._histoClient.metadata.list_datasets()
        out["datasets"] = datasets
        if out_path is not None:
            (out_path / "datasets.json").write_text(
                json.dumps(datasets, indent=4), encoding="utf-8"
            )

        publishers = self._histoClient.metadata.list_publishers()
        out["publishers"] = publishers
        if out_path is not None:
            (out_path / "publishers.json").write_text(
                json.dumps(publishers, indent=4), encoding="utf-8"
            )

        if schema:
            all_schemas = [s for group in SCHEMA_DICT.values() for s in group]
            if schema not in all_schemas:
                raise ValueError(f"Invalid schema: {schema!r}")
            fields = self._histoClient.metadata.list_fields(schema=schema, encoding="dbn")
            out["fields"] = fields
            if out_path is not None:
                (out_path / f"{schema}_fields.json").write_text(
                    json.dumps(fields, indent=4), encoding="utf-8"
                )

        return out

    def requestBatch(
        self,
        dataset: str,
        symbols: str | list[str],
        schema: str,
        start: str | pd.Timestamp | int,
        end: str | pd.Timestamp | int,
        encoding: str = "dbn",
        compression: str = "zstd",
    ) -> Any:
        """Submit a Databento historical batch download job."""
        return self._histoClient.batch.submit_job(
            dataset=dataset,
            symbols=symbols,
            schema=schema,
            start=start,
            end=end,
            encoding=encoding,
            compression=compression,
        )

    def estimate_ohlcv_cost(
        self,
        dataset: str,
        symbols: str | list[str],
        schema: str,
        start: str | pd.Timestamp | int,
        end: str | pd.Timestamp | int,
        stype_in: str = "raw_symbol",
    ) -> float:
        """Estimate USD cost for a Databento OHLCV pull before downloading."""
        if dataset not in DATA_SETS:
            raise ValueError(f"Invalid dataset: {dataset!r}")
        if schema not in OHLCV_SCHEMA_TO_TIMESPAN:
            raise ValueError(
                f"Unsupported OHLCV schema {schema!r}. Expected one of {sorted(OHLCV_SCHEMA_TO_TIMESPAN)}."
            )
        return float(
            self._histoClient.metadata.get_cost(
                dataset=dataset,
                symbols=symbols,
                schema=schema,
                start=start,
                end=end,
                stype_in=stype_in,
            )
        )

    def pull_ohlcv_to_lake(
        self,
        dataset: str,
        symbols: str | list[str],
        schema: str,
        start: str | pd.Timestamp | int,
        end: str | pd.Timestamp | int,
        lake: DataLake,
        adjusted: bool = False,
        stype_in: str = "raw_symbol",
        max_cost_usd: Optional[float] = None,
        save_dbn_path: Optional[str | Path] = None,
        batch_size: int = 200,
    ) -> dict[str, Any]:
        """Cost-check and stream Databento OHLCV bars directly into ``DataLake``."""
        cost = self.estimate_ohlcv_cost(
            dataset=dataset,
            symbols=symbols,
            schema=schema,
            start=start,
            end=end,
            stype_in=stype_in,
        )
        if max_cost_usd is not None and cost > max_cost_usd:
            raise RuntimeError(
                f"Databento estimated cost ${cost:.4f} exceeds max_cost_usd=${max_cost_usd:.4f} "
                f"for {dataset} {schema} ({start}..{end}); aborting before download."
            )

        timespan = OHLCV_SCHEMA_TO_TIMESPAN[schema]
        if isinstance(symbols, str):
            chunks: list[str | list[str]] = [symbols]
        else:
            sym_list = [s.strip().upper() for s in symbols if s and str(s).strip()]
            chunks = [sym_list[i : i + batch_size] for i in range(0, len(sym_list), batch_size)]

        total_rows = 0
        written_paths: list[Path] = []
        for idx, chunk in enumerate(chunks):
            kwargs: dict[str, Any] = {
                "dataset": dataset,
                "symbols": chunk,
                "schema": schema,
                "start": start,
                "end": end,
                "stype_in": stype_in,
            }
            if save_dbn_path is not None and len(chunks) == 1:
                kwargs["path"] = str(save_dbn_path)

            store = self._histoClient.timeseries.get_range(**kwargs)
            bars = _dbn_df_to_bars(store.to_df())
            if not bars.empty:
                written_paths.extend(lake.write_bars(bars, timespan=timespan, adjusted=adjusted))
                total_rows += len(bars)
            logger.info(
                "Databento chunk %d/%d (%s %s): %d rows",
                idx + 1,
                len(chunks),
                dataset,
                schema,
                len(bars),
            )

        return {
            "dataset": dataset,
            "schema": schema,
            "timespan": timespan,
            "estimated_cost_usd": cost,
            "rows_written": total_rows,
            "partitions_written": len(written_paths),
        }

    @staticmethod
    def unzipDBN(path: str | Path) -> db.DBNStore:
        """Load a saved ``.dbn`` or ``.dbn.zst`` file."""
        return db.DBNStore.from_file(str(path))

    @classmethod
    def ingest_dbn_to_lake(
        cls,
        dbn_path: str | Path,
        lake: DataLake,
        timespan: str = "minute",
        adjusted: bool = False,
        symbol_col: str = "symbol",
    ) -> list[Path]:
        """Convert a ``.dbn`` / ``.dbn.zst`` OHLCV file and write it into ``DataLake``."""
        store = cls.unzipDBN(dbn_path)
        normalized = _dbn_df_to_bars(store.to_df(), symbol_col=symbol_col)
        if normalized.empty:
            logger.info("DBN file %s produced 0 rows.", dbn_path)
            return []
        return lake.write_bars(normalized, timespan=timespan, adjusted=adjusted)

    @classmethod
    def sync_dbn_dir_to_lake(
        cls,
        dbn_dir: str | Path,
        lake: DataLake,
        timespan: str = "minute",
        adjusted: bool = False,
        pattern: str = "*.dbn*",
        symbol_col: str = "symbol",
    ) -> dict[str, int]:
        """Ingest a directory of ``.dbn``/``.dbn.zst`` files via local shard staging + DuckDB compaction."""
        src_dir = Path(dbn_dir)
        files = sorted(p for p in src_dir.glob(pattern) if p.is_file()) if src_dir.is_dir() else []
        stats = {"files_scanned": 0, "rows_read": 0, "partitions_written": 0, "errors": 0}
        if not files:
            return stats

        seq = 0
        with tempfile.TemporaryDirectory(prefix="dbn_stage_") as tmpdir:
            stage_root = Path(tmpdir) / "shards"
            duckdb_tmp = Path(tmpdir) / "duckdb_tmp"
            for path in files:
                stats["files_scanned"] += 1
                try:
                    store = cls.unzipDBN(path)
                    bars = _dbn_df_to_bars(store.to_df(), symbol_col=symbol_col)
                except Exception as exc:
                    logger.error("Failed reading DBN file %s: %s", path, exc)
                    stats["errors"] += 1
                    continue

                if bars.empty:
                    continue
                stats["rows_read"] += len(bars)
                bars = bars.drop_duplicates(subset=["ticker", "ts"], keep="last")
                bars["_year"] = bars["ts"].dt.year
                if timespan == "minute":
                    bars["_month"] = bars["ts"].dt.month
                    for (year, month), chunk in bars.groupby(["_year", "_month"], sort=True):
                        shard_dir = stage_root / f"year={int(year)}" / f"month={int(month):02d}"
                        shard_dir.mkdir(parents=True, exist_ok=True)
                        chunk.drop(columns=["_year", "_month"]).to_parquet(
                            shard_dir / f"shard_{seq:06d}.parquet",
                            engine="pyarrow",
                            compression="snappy",
                            index=False,
                        )
                        seq += 1
                else:
                    for year, chunk in bars.groupby("_year", sort=True):
                        shard_dir = stage_root / f"year={int(year)}"
                        shard_dir.mkdir(parents=True, exist_ok=True)
                        chunk.drop(columns=["_year"]).to_parquet(
                            shard_dir / f"shard_{seq:06d}.parquet",
                            engine="pyarrow",
                            compression="snappy",
                            index=False,
                        )
                        seq += 1

            stats["partitions_written"] = lake.compact_bar_shards(
                stage_root,
                timespan=timespan,
                adjusted=adjusted,
                temp_dir=duckdb_tmp,
            )
        return stats


__all__ = [
    "DATA_SETS",
    "ENCODING",
    "OHLCV_SCHEMA_TO_TIMESPAN",
    "SCHEMA_DICT",
    "databentoAPI",
    "resolve_databento_api_key",
]
