"""SQLAlchemy 2.0 Core wrapper for relational/metadata storage.

Replaces the legacy table-per-ticker, row-by-row ``iterrows()`` wrapper with:
- Environment-driven connection config (no hardcoded credentials).
- Connection pooling tuned for TCP/NAS MariaDB (``pool_pre_ping``, ``pool_recycle``).
- Normalized schema with composite primary keys (``METADATA``).
- Batched dialect-aware upserts (MariaDB/MySQL ``ON DUPLICATE KEY UPDATE``,
  SQLite ``ON CONFLICT DO UPDATE`` for local unit testing).
- Parameterized read helper (``query_df``) and ingestion watermark tracking.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects import mysql as mysql_dialect
from sqlalchemy.dialects import sqlite as sqlite_dialect
from sqlalchemy.engine import URL

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DBConfig:
    """Connection configuration loaded from environment variables.

    Configure ``MARIADB_HOST``, ``MARIADB_PORT``, ``MARIADB_USER``,
    ``MARIADB_PASSWORD``, ``MARIADB_DATABASE``, and ``MARIADB_DRIVER``
    (or pass ``QUANT_DB_URL`` to override the full SQLAlchemy URL).
    """

    host: str = "localhost"
    port: int = 3306
    user: str = "root"
    password: str = ""
    database: str = "quant_ref"
    driver: str = "mariadb+mariadbconnector"
    url_override: Optional[str] = None

    @classmethod
    def from_env(cls) -> "DBConfig":
        raw_port = os.environ.get("MARIADB_PORT", "3306")
        return cls(
            host=os.environ.get("MARIADB_HOST", "localhost"),
            port=int(raw_port),
            user=os.environ.get("MARIADB_USER", "root"),
            password=os.environ.get("MARIADB_PASSWORD", ""),
            database=os.environ.get("MARIADB_DATABASE", "quant_ref"),
            driver=os.environ.get("MARIADB_DRIVER", "mariadb+mariadbconnector"),
            url_override=os.environ.get("QUANT_DB_URL") or None,
        )

    def to_sqlalchemy_url(self) -> URL | str:
        if self.url_override:
            return self.url_override
        return URL.create(
            drivername=self.driver,
            username=self.user,
            password=self.password or None,
            host=self.host,
            port=self.port,
            database=self.database,
        )


# ---------------------------------------------------------------------------
# Normalized SQLAlchemy Core Schema (relational/metadata tier)
# ---------------------------------------------------------------------------
METADATA = sa.MetaData()

SECURITY_MASTER = sa.Table(
    "security_master",
    METADATA,
    sa.Column("ticker", sa.String(32), primary_key=True),
    sa.Column("name", sa.String(255), nullable=True),
    sa.Column("exchange", sa.String(32), nullable=True, index=True),
    sa.Column("asset_type", sa.String(32), nullable=True, index=True),
    sa.Column("currency", sa.String(16), nullable=True),
    sa.Column("active", sa.Boolean, nullable=False, default=True),
    sa.Column("isin", sa.String(32), nullable=True, index=True),
    sa.Column("figi", sa.String(32), nullable=True),
    sa.Column("cik", sa.String(32), nullable=True),
    sa.Column("sic_code", sa.String(16), nullable=True),
    sa.Column("sic_description", sa.String(255), nullable=True),
    sa.Column("list_date", sa.Date, nullable=True),
    sa.Column("delisted_utc", sa.String(64), nullable=True),
    sa.Column("updated_at", sa.DateTime, nullable=True),
)

CORPORATE_ACTIONS_SPLITS = sa.Table(
    "corporate_actions_splits",
    METADATA,
    sa.Column("ticker", sa.String(32), primary_key=True),
    sa.Column("execution_date", sa.Date, primary_key=True),
    sa.Column("split_from", sa.Float, nullable=False),
    sa.Column("split_to", sa.Float, nullable=False),
)
sa.Index("ix_splits_execution_date", CORPORATE_ACTIONS_SPLITS.c.execution_date)

ECON_CALENDAR = sa.Table(
    "econ_calendar",
    METADATA,
    sa.Column("event_ts", sa.DateTime, primary_key=True),
    sa.Column("country", sa.String(64), primary_key=True),
    sa.Column("event_name", sa.String(255), primary_key=True),
    sa.Column("actual", sa.String(64), nullable=True),
    sa.Column("previous", sa.String(64), nullable=True),
    sa.Column("consensus", sa.String(64), nullable=True),
    sa.Column("forecast", sa.String(64), nullable=True),
    sa.Column("importance", sa.String(32), nullable=True),
)
sa.Index("ix_econ_calendar_country_ts", ECON_CALENDAR.c.country, ECON_CALENDAR.c.event_ts)

EARNINGS_CALENDAR = sa.Table(
    "earnings_calendar",
    METADATA,
    sa.Column("report_date", sa.Date, primary_key=True),
    sa.Column("ticker", sa.String(32), primary_key=True),
    sa.Column("country", sa.String(64), nullable=True),
    sa.Column("company", sa.String(255), nullable=True),
    sa.Column("eps_actual", sa.String(64), nullable=True),
    sa.Column("eps_consensus", sa.String(64), nullable=True),
    sa.Column("eps_previous", sa.String(64), nullable=True),
    sa.Column("rev_actual", sa.String(64), nullable=True),
    sa.Column("rev_consensus", sa.String(64), nullable=True),
)
sa.Index("ix_earnings_calendar_ticker", EARNINGS_CALENDAR.c.ticker)

INGESTION_WATERMARKS = sa.Table(
    "ingestion_watermarks",
    METADATA,
    sa.Column("dataset", sa.String(64), primary_key=True),
    sa.Column("scope_key", sa.String(64), primary_key=True),
    sa.Column("last_effective_date", sa.Date, nullable=True),
    sa.Column("last_run_at", sa.DateTime, nullable=False),
    sa.Column("row_count", sa.Integer, nullable=False, default=0),
    sa.Column("status", sa.String(32), nullable=False, default="OK"),
)


def _clean_records(
    df: pd.DataFrame,
    columns: list[str],
    table: Optional[sa.Table] = None,
) -> list[dict[str, Any]]:
    """Convert DataFrame rows into SQL-safe dicts (NaN/NaT -> None, coerce dates)."""
    subset = df[columns].copy()
    subset = subset.astype(object).where(pd.notna(subset), None)
    date_cols: set[str] = set()
    dt_cols: set[str] = set()
    if table is not None:
        for col in table.columns:
            if isinstance(col.type, sa.DateTime):
                dt_cols.add(col.name)
            elif isinstance(col.type, sa.Date):
                date_cols.add(col.name)

    records = subset.to_dict(orient="records")
    for row in records:
        for key, val in row.items():
            if val is None:
                continue
            if key in date_cols:
                row[key] = _coerce_date(val)
            elif key in dt_cols:
                if isinstance(val, pd.Timestamp):
                    row[key] = val.to_pydatetime()
                elif isinstance(val, str):
                    row[key] = pd.Timestamp(val).to_pydatetime()
            elif isinstance(val, pd.Timestamp):
                row[key] = val.to_pydatetime()
    return records


def _coerce_date(value: dt.date | dt.datetime | str | None) -> Optional[dt.date]:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value))


class SQLConnection:
    """SQLAlchemy 2.0 Core wrapper for relational/reference tables."""

    def __init__(
        self,
        config: Optional[DBConfig] = None,
        url: Optional[str | URL] = None,
        echo: bool = False,
        pool_pre_ping: bool = True,
        pool_recycle: int = 1800,
    ) -> None:
        self.config = config or DBConfig.from_env()
        target_url = url if url is not None else self.config.to_sqlalchemy_url()
        engine_kwargs: dict[str, Any] = {
            "echo": echo,
            "future": True,
            "pool_pre_ping": pool_pre_ping,
        }
        url_str = str(target_url)
        if not url_str.startswith("sqlite"):
            engine_kwargs["pool_recycle"] = pool_recycle
        self.engine = sa.create_engine(target_url, **engine_kwargs)

    @property
    def dialect_name(self) -> str:
        return self.engine.dialect.name

    def ensure_schema(self) -> None:
        """Create all normalized tables and indexes if they do not exist."""
        METADATA.create_all(self.engine)
        logger.info("Ensured relational schema (%d tables).", len(METADATA.tables))

    def query_df(self, sql: str, params: Optional[dict[str, Any]] = None) -> pd.DataFrame:
        """Execute a parameterized SELECT query and return results as a DataFrame."""
        with self.engine.connect() as conn:
            result = conn.execute(sa.text(sql), params or {})
            rows = result.fetchall()
            return pd.DataFrame(rows, columns=list(result.keys()))

    def _build_upsert_stmt(
        self,
        table: sa.Table,
        batch: list[dict[str, Any]],
        present_cols: list[str],
    ) -> sa.sql.Executable:
        pk_cols = [col.name for col in table.primary_key.columns]
        update_cols = [col for col in present_cols if col not in pk_cols]
        dialect = self.dialect_name

        if dialect in ("mysql", "mariadb"):
            stmt = mysql_dialect.insert(table).values(batch)
            if update_cols:
                return stmt.on_duplicate_key_update(**{c: stmt.inserted[c] for c in update_cols})
            return stmt.prefix_with("IGNORE")

        if dialect == "sqlite":
            stmt = sqlite_dialect.insert(table).values(batch)
            if update_cols:
                return stmt.on_conflict_do_update(
                    index_elements=pk_cols,
                    set_={c: stmt.excluded[c] for c in update_cols},
                )
            return stmt.on_conflict_do_nothing(index_elements=pk_cols)

        raise NotImplementedError(f"Upsert is not implemented for SQL dialect: {dialect!r}")

    def upsert_dataframe(
        self,
        table_name: str,
        df: pd.DataFrame,
        chunk_size: int = 1000,
    ) -> int:
        """Atomically batch-upsert DataFrame rows into a normalized table.

        Returns the number of input rows processed.
        """
        if table_name not in METADATA.tables:
            valid = ", ".join(sorted(METADATA.tables))
            raise ValueError(f"Unknown table {table_name!r}. Valid tables: {valid}")
        if df.empty:
            return 0
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")

        table = METADATA.tables[table_name]
        table_cols = [col.name for col in table.columns]
        pk_cols = [col.name for col in table.primary_key.columns]

        missing_pk = [c for c in pk_cols if c not in df.columns]
        if missing_pk:
            raise ValueError(f"Missing primary key column(s) for {table_name}: {missing_pk}")

        present_cols = [c for c in table_cols if c in df.columns]
        records = _clean_records(df, present_cols, table=table)

        with self.engine.begin() as conn:
            for start in range(0, len(records), chunk_size):
                batch = records[start : start + chunk_size]
                stmt = self._build_upsert_stmt(table, batch, present_cols)
                conn.execute(stmt)

        logger.info("Upserted %d row(s) into %s.", len(records), table_name)
        return len(records)

    def get_watermark(self, dataset: str, scope_key: str) -> Optional[dict[str, Any]]:
        """Fetch the latest ingestion watermark for ``(dataset, scope_key)``."""
        stmt = sa.select(INGESTION_WATERMARKS).where(
            sa.and_(
                INGESTION_WATERMARKS.c.dataset == dataset,
                INGESTION_WATERMARKS.c.scope_key == scope_key,
            )
        )
        with self.engine.connect() as conn:
            row = conn.execute(stmt).mappings().first()
            return dict(row) if row is not None else None

    def set_watermark(
        self,
        dataset: str,
        scope_key: str,
        last_effective_date: dt.date | dt.datetime | str | None,
        row_count: int,
        status: str = "OK",
        last_run_at: Optional[dt.datetime] = None,
    ) -> None:
        """Record or update an ingestion watermark atomically."""
        df = pd.DataFrame(
            [
                {
                    "dataset": dataset,
                    "scope_key": scope_key,
                    "last_effective_date": _coerce_date(last_effective_date),
                    "last_run_at": last_run_at or dt.datetime.utcnow(),
                    "row_count": int(row_count),
                    "status": status,
                }
            ]
        )
        self.upsert_dataframe("ingestion_watermarks", df)

    def close(self) -> None:
        """Dispose of the underlying SQLAlchemy connection pool."""
        self.engine.dispose()

    def __enter__(self) -> "SQLConnection":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# Backward-compatible class name alias
sqlConnection = SQLConnection


__all__ = [
    "CORPORATE_ACTIONS_SPLITS",
    "DBConfig",
    "EARNINGS_CALENDAR",
    "ECON_CALENDAR",
    "INGESTION_WATERMARKS",
    "METADATA",
    "SECURITY_MASTER",
    "SQLConnection",
    "sqlConnection",
]
