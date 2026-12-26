"""Unified ``MarketDataStore`` protocol shared by local ``DataLake`` and ``RemoteDataClient``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class MarketDataStore(Protocol):
    """Common read/export interface across local NAS Parquet and remote HTTP/TCP API."""

    def read_bars(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        timespan: str = "day",
        adjusted: Optional[bool] = None,
    ) -> pd.DataFrame: ...

    def read_etf_constituents(
        self,
        composite_ticker: str,
        effective_date: Optional[str] = None,
    ) -> pd.DataFrame: ...

    def read_etf_nav_flows(
        self,
        composite_ticker: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame: ...

    def read_shares_outstanding(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame: ...

    def read_econ_calendar(
        self,
        countries: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame: ...

    def read_security_master(
        self,
        tickers: Optional[list[str]] = None,
    ) -> pd.DataFrame: ...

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
    ) -> Path: ...

    def close(self) -> None: ...

    def __enter__(self) -> "MarketDataStore": ...

    def __exit__(self, exc_type, exc, tb) -> None: ...


def open_data_store(
    root_dir: Optional[str | Path] = None,
    endpoint: Optional[str] = None,
    api_token: Optional[str] = None,
    timeout: float = 30.0,
) -> MarketDataStore:
    """Return a ``RemoteDataClient`` when an endpoint is configured, else local ``DataLake``."""
    resolved_endpoint = endpoint if endpoint is not None else os.environ.get("QUANT_DATA_ENDPOINT")
    if root_dir is None and resolved_endpoint:
        from ReferentialData.remoteClient import RemoteDataClient

        return RemoteDataClient(
            endpoint=resolved_endpoint,
            api_token=api_token,
            timeout=timeout,
        )

    from ReferentialData.dataLake import DataLake

    return DataLake(root_dir=root_dir)


__all__ = ["MarketDataStore", "open_data_store"]
