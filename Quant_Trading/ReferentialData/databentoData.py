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
from pathlib import Path
from typing import Any, Optional

import databento as db
import pandas as pd

try:
    from ReferentialData.dataLake import DataLake
except ImportError:
    from dataLake import DataLake

logger = logging.getLogger(__name__)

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
        df = store.to_df().reset_index()
        if df.empty:
            logger.info("DBN file %s produced 0 rows.", dbn_path)
            return []

        if "ts_event" in df.columns:
            ts_series = df["ts_event"]
        elif "ts_recv" in df.columns:
            ts_series = df["ts_recv"]
        else:
            raise ValueError(f"DBN DataFrame missing ts_event/ts_recv column. Columns: {list(df.columns)}")

        if symbol_col not in df.columns:
            raise ValueError(f"DBN DataFrame missing symbol column {symbol_col!r}. Columns: {list(df.columns)}")

        normalized = pd.DataFrame(
            {
                "ticker": df[symbol_col].astype(str).str.upper(),
                "ts": pd.to_datetime(ts_series, utc=True),
            }
        )
        for col in ("open", "high", "low", "close", "volume", "vwap", "transactions"):
            if col in df.columns:
                normalized[col] = pd.to_numeric(df[col], errors="coerce")

        return lake.write_bars(normalized, timespan=timespan, adjusted=adjusted)


__all__ = [
    "DATA_SETS",
    "ENCODING",
    "SCHEMA_DICT",
    "databentoAPI",
    "resolve_databento_api_key",
]
