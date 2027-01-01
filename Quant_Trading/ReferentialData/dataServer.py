"""Read-only HTTP/TCP FastAPI data server over the Parquet ``DataLake``.

Designed for zero-SSH programmatic access behind a VPN or TLS reverse proxy:
- Strictly read-only: no write, delete, arbitrary SQL, or filesystem path routes.
- Fail-closed Bearer token auth with constant-time comparison (``hmac.compare_digest``).
- Per-user dataset ACLs loaded from ``QUANT_API_TOKENS_JSON``.
- Streams Apache Arrow IPC (``?format=arrow``, default) or ZSTD Parquet
  (``?format=parquet``) directly for Python and C++ Apache Arrow consumers.
"""

from __future__ import annotations

import hmac
import io
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response

try:
    from ReferentialData.dataLake import DataLake, resolve_lake_root
except ImportError:
    from dataLake import DataLake, resolve_lake_root

logger = logging.getLogger(__name__)

ARROW_IPC_MEDIA_TYPE = "application/vnd.apache.arrow.stream"
PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"


def _load_token_policies(
    token_policies: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, dict[str, Any]]:
    if token_policies is not None:
        return token_policies
    raw = os.environ.get("QUANT_API_TOKENS_JSON", "").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("QUANT_API_TOKENS_JSON must be a JSON object mapping token -> policy.")
    return parsed


def _split_csv_param(value: Optional[str]) -> Optional[list[str]]:
    if not value:
        return None
    items = [part.strip() for part in value.split(",") if part.strip()]
    return items or None


def _serialize_df(df: pd.DataFrame, fmt: str) -> Response:
    fmt_low = fmt.lower()
    table = pa.Table.from_pandas(df, preserve_index=False)
    sink = io.BytesIO()

    if fmt_low == "arrow":
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return Response(content=sink.getvalue(), media_type=ARROW_IPC_MEDIA_TYPE)

    if fmt_low == "parquet":
        pq.write_table(table, sink, compression="zstd")
        return Response(content=sink.getvalue(), media_type=PARQUET_MEDIA_TYPE)

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported format {fmt!r}. Use 'arrow' or 'parquet'.",
    )


def create_app(
    lake_dir: Optional[str | Path] = None,
    token_policies: Optional[dict[str, dict[str, Any]]] = None,
) -> FastAPI:
    """Create the read-only FastAPI application bound to ``lake_dir``."""
    resolved_root = resolve_lake_root(lake_dir)
    policies = _load_token_policies(token_policies)

    app = FastAPI(
        title="Quant_Trading Read-Only Data API",
        version="1.0.0",
        description="Read-only DuckDB + Parquet API streaming Arrow IPC and ZSTD Parquet.",
    )

    def authenticate(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
        if not policies:
            raise HTTPException(
                status_code=503,
                detail="Server has no API tokens configured (fail-closed).",
            )
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token.")

        presented = authorization[len("Bearer ") :].strip()
        if not presented:
            raise HTTPException(status_code=401, detail="Empty Bearer token.")

        matched_policy: Optional[dict[str, Any]] = None
        for expected_token, policy in policies.items():
            if hmac.compare_digest(presented, expected_token):
                matched_policy = policy
        if matched_policy is None:
            raise HTTPException(status_code=401, detail="Invalid Bearer token.")
        return matched_policy

    def authorize_dataset(policy: dict[str, Any], dataset: str) -> str:
        allowed = policy.get("datasets") or []
        if "*" not in allowed and dataset not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Token is not authorized for dataset {dataset!r}.",
            )
        return str(policy.get("user", "unknown"))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/bars")
    def get_bars(
        tickers: Optional[str] = Query(default=None, description="Comma-separated ticker list"),
        start: Optional[str] = Query(default=None, description="Inclusive UTC start timestamp/date"),
        end: Optional[str] = Query(default=None, description="Inclusive UTC end timestamp/date"),
        timespan: str = Query(default="day", description="Bar timespan: day, hour, or minute"),
        adjusted: Optional[bool] = Query(default=None, description="Filter raw vs split-adjusted bars"),
        sort_for_replay: bool = Query(default=False, description="Sort strictly by (ts, ticker)"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "market_bars")
        with DataLake(resolved_root) as lake:
            df = lake.read_bars(
                tickers=_split_csv_param(tickers),
                start=start,
                end=end,
                timespan=timespan,
                adjusted=adjusted,
            )
        if sort_for_replay and not df.empty:
            sort_cols = [c for c in ("ts", "ticker") if c in df.columns]
            if sort_cols:
                df = df.sort_values(sort_cols).reset_index(drop=True)
        logger.info("user=%s dataset=market_bars timespan=%s rows=%d", user, timespan, len(df))
        return _serialize_df(df, format)

    @app.get("/v1/l1-quotes")
    def get_l1_quotes(
        tickers: Optional[str] = Query(default=None, description="Comma-separated ticker list"),
        start: Optional[str] = Query(default=None, description="Inclusive UTC start timestamp/date"),
        end: Optional[str] = Query(default=None, description="Inclusive UTC end timestamp/date"),
        sort_for_replay: bool = Query(default=False, description="Sort strictly by (ts, ticker)"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "l1_quotes")
        with DataLake(resolved_root) as lake:
            df = lake.read_l1_quotes(
                tickers=_split_csv_param(tickers),
                start=start,
                end=end,
            )
        if sort_for_replay and not df.empty:
            sort_cols = [c for c in ("ts", "ticker") if c in df.columns]
            if sort_cols:
                df = df.sort_values(sort_cols).reset_index(drop=True)
        logger.info("user=%s dataset=l1_quotes rows=%d", user, len(df))
        return _serialize_df(df, format)

    @app.get("/v1/etf-constituents")
    def get_etf_constituents(
        composite_ticker: Optional[str] = Query(default=None, description="Single ETF ticker symbol"),
        composite_tickers: Optional[str] = Query(default=None, description="Comma-separated ETF ticker list"),
        effective_date: Optional[str] = Query(default=None, description="YYYY-MM-DD (defaults to latest per ETF)"),
        start: Optional[str] = Query(default=None, description="Inclusive start effective_date"),
        end: Optional[str] = Query(default=None, description="Inclusive end effective_date"),
        constituent_tickers: Optional[str] = Query(default=None, description="Comma-separated constituent ticker filter"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "etf_constituents")
        etf_list = _split_csv_param(composite_tickers)
        sym_list = _split_csv_param(constituent_tickers)
        with DataLake(resolved_root) as lake:
            df = lake.read_etf_constituents(
                composite_ticker=composite_ticker,
                composite_tickers=etf_list,
                effective_date=effective_date,
                start=start,
                end=end,
                constituent_tickers=sym_list,
            )
        etf_label = composite_ticker.upper() if composite_ticker else (",".join(etf_list) if etf_list else "*")
        logger.info("user=%s dataset=etf_constituents etf=%s rows=%d", user, etf_label, len(df))
        return _serialize_df(df, format)

    @app.get("/v1/etf-nav-flows")
    def get_etf_nav_flows(
        composite_ticker: str = Query(..., description="ETF ticker symbol"),
        start: Optional[str] = Query(default=None, description="Inclusive start effective_date"),
        end: Optional[str] = Query(default=None, description="Inclusive end effective_date"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "etf_nav_flows")
        with DataLake(resolved_root) as lake:
            df = lake.read_etf_nav_flows(
                composite_ticker=composite_ticker,
                start=start,
                end=end,
            )
        logger.info("user=%s dataset=etf_nav_flows etf=%s rows=%d", user, composite_ticker.upper(), len(df))
        return _serialize_df(df, format)

    @app.get("/v1/shares-outstanding")
    def get_shares_outstanding(
        tickers: Optional[str] = Query(default=None, description="Comma-separated ticker list"),
        start: Optional[str] = Query(default=None, description="Inclusive start effective_date"),
        end: Optional[str] = Query(default=None, description="Inclusive end effective_date"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "shares_outstanding")
        with DataLake(resolved_root) as lake:
            df = lake.read_shares_outstanding(
                tickers=_split_csv_param(tickers),
                start=start,
                end=end,
            )
        logger.info("user=%s dataset=shares_outstanding rows=%d", user, len(df))
        return _serialize_df(df, format)

    @app.get("/v1/econ-calendar")
    def get_econ_calendar(
        countries: Optional[str] = Query(default=None, description="Comma-separated country codes/names"),
        start: Optional[str] = Query(default=None, description="Inclusive UTC start timestamp/date"),
        end: Optional[str] = Query(default=None, description="Inclusive UTC end timestamp/date"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "econ_calendar")
        with DataLake(resolved_root) as lake:
            df = lake.read_econ_calendar(
                countries=_split_csv_param(countries),
                start=start,
                end=end,
            )
        logger.info("user=%s dataset=econ_calendar rows=%d", user, len(df))
        return _serialize_df(df, format)

    @app.get("/v1/security-master")
    def get_security_master(
        tickers: Optional[str] = Query(default=None, description="Comma-separated ticker list"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "security_master")
        with DataLake(resolved_root) as lake:
            df = lake.read_security_master(tickers=_split_csv_param(tickers))
        logger.info("user=%s dataset=security_master rows=%d", user, len(df))
        return _serialize_df(df, format)

    @app.get("/v1/derived/factors/{model_id}/{table}")
    def get_derived_factor_table(
        model_id: str,
        table: str,
        start: Optional[str] = Query(default=None, description="Inclusive start date (YYYY-MM-DD)"),
        end: Optional[str] = Query(default=None, description="Inclusive end date (YYYY-MM-DD)"),
        tickers: Optional[str] = Query(default=None, description="Comma-separated ticker filter"),
        factor_names: Optional[str] = Query(default=None, description="Comma-separated factor filter"),
        format: str = Query(default="arrow", description="Output format: arrow or parquet"),
        policy: dict[str, Any] = Depends(authenticate),
    ) -> Response:
        user = authorize_dataset(policy, "derived_factors")
        try:
            with DataLake(resolved_root) as lake:
                df = lake.read_derived_factor_table(
                    model_id=model_id,
                    table=table,
                    start=start,
                    end=end,
                    tickers=_split_csv_param(tickers),
                    factor_names=_split_csv_param(factor_names),
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        logger.info("user=%s dataset=derived_factors model=%s table=%s rows=%d", user, model_id, table, len(df))
        return _serialize_df(df, format)

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )
    host = os.environ.get("QUANT_SERVER_HOST", "0.0.0.0")
    port = int(os.environ.get("QUANT_SERVER_PORT", "8000"))
    app = create_app()
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
