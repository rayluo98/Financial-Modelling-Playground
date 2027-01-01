"""Unified ``MarketDataStore`` protocol shared by local ``DataLake`` and ``RemoteDataClient``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import pandas as pd


_NON_EQUITY_SECURITY_TYPES = frozenset(
    {
        "currency",
        "cash",
        "cash & equivalents",
        "money market",
        "futures",
        "forward",
        "swap",
    }
)

_NULL_STRINGS = frozenset({"", "NAN", "NONE", "<NA>"})


def _normalize_nullable_upper(series: pd.Series) -> pd.Series:
    """Normalize a string series to stripped uppercase while preserving nulls."""
    norm = series.astype("string").str.strip().str.upper()
    return norm.mask(norm.isin(_NULL_STRINGS), pd.NA)


def _empty_weights_frame() -> pd.DataFrame:
    index = pd.MultiIndex.from_arrays([[], []], names=["composite_ticker", "effective_date"])
    columns = pd.Index([], name="symbol")
    return pd.DataFrame(index=index, columns=columns)


def pivot_etf_weights(
    df: pd.DataFrame,
    value_col: str = "weight",
    include_non_equity: bool = False,
    fill_value: Optional[float] = None,
) -> pd.DataFrame:
    """Pivot constituent rows into an ``((composite_ticker, effective_date), symbol)`` matrix."""
    if df.empty:
        return _empty_weights_frame()
    if value_col not in df.columns:
        raise ValueError(f"pivot_etf_weights missing value column {value_col!r}.")

    work = df.copy()
    work["composite_ticker"] = work["composite_ticker"].astype(str).str.strip().str.upper()
    work["effective_date"] = pd.to_datetime(work["effective_date"]).dt.strftime("%Y-%m-%d")
    work["constituent_ticker"] = _normalize_nullable_upper(work["constituent_ticker"])

    if not include_non_equity:
        mask = work["constituent_ticker"].notna()
        if "security_type" in work.columns:
            sec_type = work["security_type"].astype("string").str.strip().str.lower()
            mask &= ~sec_type.isin(_NON_EQUITY_SECURITY_TYPES).fillna(False)
        work = work.loc[mask].copy()
        work["_symbol"] = work["constituent_ticker"]
    else:
        sym = work["constituent_ticker"].copy()
        if "constituent_key" in work.columns:
            fallback = _normalize_nullable_upper(work["constituent_key"])
            sym = sym.fillna(fallback)
        for col, prefix in (
            ("us_code", "USCODE:"),
            ("isin", "ISIN:"),
            ("figi", "FIGI:"),
            ("constituent_name", "NAME:"),
        ):
            if col in work.columns:
                vals = _normalize_nullable_upper(work[col])
                sym = sym.fillna(vals.map(lambda v, p=prefix: f"{p}{v}" if pd.notna(v) else pd.NA))
        work["_symbol"] = sym
        work = work.loc[work["_symbol"].notna()].copy()

    if work.empty:
        return _empty_weights_frame()

    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    pivoted = work.pivot_table(
        index=["composite_ticker", "effective_date"],
        columns="_symbol",
        values=value_col,
        aggfunc="sum",
    )
    pivoted = pivoted.sort_index(axis=0).sort_index(axis=1)
    pivoted.index.names = ["composite_ticker", "effective_date"]
    pivoted.columns.name = "symbol"
    if fill_value is not None:
        pivoted = pivoted.fillna(fill_value)
    return pivoted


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

    def read_l1_quotes(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame: ...

    def read_etf_constituents(
        self,
        composite_ticker: Optional[str | list[str]] = None,
        effective_date: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        constituent_tickers: Optional[list[str]] = None,
        composite_tickers: Optional[list[str]] = None,
    ) -> pd.DataFrame: ...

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

    def read_derived_factor_table(
        self,
        model_id: str,
        table: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        tickers: Optional[list[str]] = None,
        factor_names: Optional[list[str]] = None,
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


__all__ = ["MarketDataStore", "open_data_store", "pivot_etf_weights"]
