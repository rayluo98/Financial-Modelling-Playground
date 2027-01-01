"""HTTP/TCP client implementing ``MarketDataStore`` against ``dataServer.py``.

No SSH required: connects over HTTPS or an encrypted VPN TCP tunnel using a
per-user Bearer token and reads Arrow IPC streams or ZSTD Parquet directly into
pandas/PyArrow.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.feather as pa_feather
import pyarrow.parquet as pq
import requests

from ReferentialData.dataStore import pivot_etf_weights

logger = logging.getLogger(__name__)


class RemoteDataClient:
    """Read-only remote client matching the local ``DataLake`` API."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        api_token: Optional[str] = None,
        timeout: float = 30.0,
        default_format: str = "arrow",
        verify_ssl: bool = True,
        session: Optional[Any] = None,
    ) -> None:
        raw_endpoint = endpoint or os.environ.get("QUANT_DATA_ENDPOINT")
        if not raw_endpoint:
            raise ValueError("RemoteDataClient requires endpoint or QUANT_DATA_ENDPOINT env var.")
        self.endpoint = raw_endpoint.rstrip("/")
        self._api_token = api_token if api_token is not None else os.environ.get("QUANT_API_TOKEN", "")
        self.timeout = timeout
        self.default_format = default_format.lower()
        self.verify_ssl = verify_ssl
        self._owns_session = session is None
        self._session = session or requests.Session()

    def close(self) -> None:
        if self._owns_session and hasattr(self._session, "close"):
            self._session.close()

    def __enter__(self) -> "RemoteDataClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/vnd.apache.arrow.stream, application/vnd.apache.parquet"}
        if self._api_token:
            headers["Authorization"] = f"Bearer {self._api_token}"
        return headers

    def _get_table(
        self,
        path: str,
        params: dict[str, Any],
        fmt: Optional[str] = None,
    ) -> pa.Table:
        chosen_fmt = (fmt or self.default_format).lower()
        query = {k: v for k, v in params.items() if v is not None}
        query["format"] = chosen_fmt
        url = f"{self.endpoint}{path}"

        resp = self._session.get(
            url,
            params=query,
            headers=self._headers(),
            timeout=self.timeout,
            verify=self.verify_ssl,
        )
        if resp.status_code in (401, 403):
            raise PermissionError(f"Access denied on {path} [HTTP {resp.status_code}]: {resp.text[:200]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"Remote data API error on {path} [HTTP {resp.status_code}]: {resp.text[:300]}")

        buf = pa.BufferReader(resp.content)
        if chosen_fmt == "arrow":
            return pa.ipc.open_stream(buf).read_all()
        if chosen_fmt == "parquet":
            return pq.read_table(buf)
        raise ValueError(f"Unsupported format {chosen_fmt!r}. Use 'arrow' or 'parquet'.")

    def read_bars(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        timespan: str = "day",
        adjusted: Optional[bool] = None,
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        params = {
            "tickers": ",".join(t.upper() for t in tickers) if tickers else None,
            "start": start,
            "end": end,
            "timespan": timespan,
            "adjusted": None if adjusted is None else str(adjusted).lower(),
        }
        return self._get_table("/v1/bars", params, fmt=fmt).to_pandas()

    def read_l1_quotes(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        params = {
            "tickers": ",".join(t.strip().upper() for t in tickers if t and str(t).strip()) if tickers else None,
            "start": start,
            "end": end,
        }
        return self._get_table("/v1/l1-quotes", params, fmt=fmt).to_pandas()

    def read_etf_constituents(
        self,
        composite_ticker: Optional[str | list[str]] = None,
        effective_date: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        constituent_tickers: Optional[list[str]] = None,
        composite_tickers: Optional[list[str]] = None,
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        etfs: list[str] = []
        if composite_ticker is not None:
            if isinstance(composite_ticker, str):
                etfs.append(composite_ticker)
            else:
                etfs.extend(composite_ticker)
        if composite_tickers is not None:
            etfs.extend(composite_tickers)
        norm_etfs = sorted({s.strip().upper() for s in etfs if s and str(s).strip()})

        params: dict[str, Any] = {
            "composite_ticker": norm_etfs[0] if len(norm_etfs) == 1 else None,
            "composite_tickers": ",".join(norm_etfs) if len(norm_etfs) > 1 else None,
            "effective_date": effective_date,
            "start": start,
            "end": end,
            "constituent_tickers": (
                ",".join(s.strip().upper() for s in constituent_tickers if s and str(s).strip())
                if constituent_tickers
                else None
            ),
        }
        return self._get_table("/v1/etf-constituents", params, fmt=fmt).to_pandas()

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
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        df = self.read_etf_constituents(
            composite_ticker=composite_tickers,
            effective_date=effective_date,
            start=start,
            end=end,
            constituent_tickers=symbols if (symbols and not include_non_equity) else None,
            fmt=fmt,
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
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        params = {
            "composite_ticker": composite_ticker.upper(),
            "start": start,
            "end": end,
        }
        return self._get_table("/v1/etf-nav-flows", params, fmt=fmt).to_pandas()

    def read_shares_outstanding(
        self,
        tickers: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        params = {
            "tickers": ",".join(t.upper() for t in tickers) if tickers else None,
            "start": start,
            "end": end,
        }
        return self._get_table("/v1/shares-outstanding", params, fmt=fmt).to_pandas()

    def read_econ_calendar(
        self,
        countries: Optional[list[str]] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        params = {
            "countries": ",".join(countries) if countries else None,
            "start": start,
            "end": end,
        }
        return self._get_table("/v1/econ-calendar", params, fmt=fmt).to_pandas()

    def read_security_master(
        self,
        tickers: Optional[list[str]] = None,
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        params = {
            "tickers": ",".join(t.upper() for t in tickers) if tickers else None,
        }
        return self._get_table("/v1/security-master", params, fmt=fmt).to_pandas()

    def read_derived_factor_table(
        self,
        model_id: str,
        table: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        tickers: Optional[list[str]] = None,
        factor_names: Optional[list[str]] = None,
        fmt: Optional[str] = None,
    ) -> pd.DataFrame:
        params = {
            "start": start,
            "end": end,
            "tickers": ",".join(t.strip().upper() for t in tickers if t and str(t).strip()) if tickers else None,
            "factor_names": ",".join(f.strip() for f in factor_names if f and str(f).strip()) if factor_names else None,
        }
        return self._get_table(f"/v1/derived/factors/{model_id}/{table}", params, fmt=fmt).to_pandas()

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
        params = {
            "tickers": ",".join(t.upper() for t in tickers) if tickers else None,
            "start": start,
            "end": end,
            "timespan": timespan,
            "adjusted": str(adjusted).lower(),
            "sort_for_replay": "true",
        }
        df = self._get_table("/v1/bars", params, fmt="arrow").to_pandas()
        if df.empty:
            raise ValueError("No matching bars found for Feather replay export.")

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
        logger.info("Exported %d remote replay rows to %s (compression=%s)", len(df), dest, compression)
        return dest


__all__ = ["RemoteDataClient"]
