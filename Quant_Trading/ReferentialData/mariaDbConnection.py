"""MariaDB wrapper built on :class:`ReferentialData.sqlConnection.SQLConnection`.

Uses environment-driven configuration (``MARIADB_HOST``, ``MARIADB_PORT``,
``MARIADB_USER``, ``MARIADB_PASSWORD``, ``MARIADB_DATABASE``, ``MARIADB_DRIVER``)
so switching from ``localhost`` to a NAS MariaDB instance (e.g., ``<NAS_IP>``)
requires only an environment variable change.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
from typing import Optional

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.exc import SQLAlchemyError

try:
    from ReferentialData.sqlConnection import DBConfig, SQLConnection
except ImportError:
    from sqlConnection import DBConfig, SQLConnection

logger = logging.getLogger(__name__)


class MariaDBConnection(SQLConnection):
    """Domain-specific MariaDB connection for relational/reference tables."""

    def __init__(
        self,
        database: Optional[str] = None,
        config: Optional[DBConfig] = None,
        url: Optional[str | sa.engine.URL] = None,
        **kwargs,
    ) -> None:
        if url is not None:
            super().__init__(config=config, url=url, **kwargs)
            return

        resolved_config = config or DBConfig.from_env()
        if database is not None:
            resolved_config = dataclasses.replace(resolved_config, database=database)
        super().__init__(config=resolved_config, **kwargs)

    def ping(self) -> bool:
        """Return True if the database responds to ``SELECT 1``."""
        try:
            with self.engine.connect() as conn:
                conn.execute(sa.text("SELECT 1"))
            return True
        except SQLAlchemyError as exc:
            logger.warning("MariaDB ping failed (%s): %s", self.config.host, exc)
            return False

    def upsert_securities(self, df: pd.DataFrame, chunk_size: int = 1000) -> int:
        return self.upsert_dataframe("security_master", df, chunk_size=chunk_size)

    def upsert_splits(self, df: pd.DataFrame, chunk_size: int = 1000) -> int:
        return self.upsert_dataframe("corporate_actions_splits", df, chunk_size=chunk_size)

    def upsert_econ_calendar(self, df: pd.DataFrame, chunk_size: int = 1000) -> int:
        return self.upsert_dataframe("econ_calendar", df, chunk_size=chunk_size)

    def upsert_earnings_calendar(self, df: pd.DataFrame, chunk_size: int = 1000) -> int:
        return self.upsert_dataframe("earnings_calendar", df, chunk_size=chunk_size)


# Backward-compatible class name alias
mariaDB = MariaDBConnection


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="MariaDB connection utility for quant_ref.")
    parser.add_argument("--database", default=None, help="Override MARIADB_DATABASE")
    parser.add_argument("--ping", action="store_true", help="Check connectivity with SELECT 1")
    parser.add_argument("--init-schema", action="store_true", help="Create normalized tables if missing")
    args = parser.parse_args()

    with MariaDBConnection(database=args.database) as db:
        if args.ping or not args.init_schema:
            ok = db.ping()
            logger.info("MariaDB ping (%s:%s/%s): %s", db.config.host, db.config.port, db.config.database, "OK" if ok else "FAILED")
            if not ok and args.init_schema:
                raise SystemExit(1)
        if args.init_schema:
            db.ensure_schema()


if __name__ == "__main__":
    main()
