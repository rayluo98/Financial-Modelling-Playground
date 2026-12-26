"""Massive (formerly Polygon.io) market data and ETF Global client.

Polygon.io rebranded to Massive.com on Oct 30, 2025:
- REST base URL: ``https://api.massive.com``
- Official SDK: ``pip install massive`` (falls back to ``polygon-api-client`` if absent)
- Environment variable: ``MASSIVE_API_KEY`` (falls back to ``POLYGON_API_KEY``)

ETF Global v1 add-on endpoints implemented ahead of subscription:
- ``GET /etf-global/v1/constituents`` (holdings, weights, shares held, market value)
- ``GET /etf-global/v1/fund-flows``   (daily NAV, fund flows, shares outstanding)
- ``GET /etf-global/v1/profiles``     (benchmark, discount/premium, methodology)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import glob
import json
import logging
import os
import time
from pathlib import Path
from threading import RLock
from typing import Any, Optional

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)

MASSIVE_BASE_URL = "https://api.massive.com"

try:
    from massive import RESTClient as _RESTClient

    SDK_BACKEND = "massive"
except ImportError:
    try:
        from polygon import RESTClient as _RESTClient

        SDK_BACKEND = "polygon"
    except ImportError:
        _RESTClient = None
        SDK_BACKEND = "none"

CONSTITUENT_COLUMNS = [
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
]

FUND_FLOWS_COLUMNS = [
    "effective_date",
    "processed_date",
    "composite_ticker",
    "nav",
    "fund_flow",
    "shares_outstanding",
]

_ADDON_HINTS = {
    "/etf-global/v1/constituents": "ETF Global Constituents",
    "/etf-global/v1/fund-flows": "ETF Global Fund Flows",
    "/etf-global/v1/profiles": "ETF Global Profiles & Exposure",
}


class MassiveEntitlementError(PermissionError):
    """Raised when the API key is missing entitlement for a Massive add-on dataset."""


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve Massive/Polygon API key from arg, env vars, or repo-relative key files."""
    if api_key and api_key.strip():
        return api_key.strip()

    for env_var in ("MASSIVE_API_KEY", "POLYGON_API_KEY"):
        val = os.environ.get(env_var)
        if val and val.strip():
            return val.strip()

    module_dir = Path(__file__).resolve().parent
    for filename in ("massiveApiKey.txt", "polygonApiKey.txt"):
        key_path = module_dir / filename
        if key_path.is_file():
            content = key_path.read_text(encoding="utf-8").strip()
            if content:
                return content

    raise ValueError(
        "No Massive/Polygon API key found. Set MASSIVE_API_KEY (or POLYGON_API_KEY), "
        f"pass api_key=..., or create {module_dir / 'massiveApiKey.txt'}."
    )


def _build_http_session(api_key: str, max_retries: int = 3) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        backoff_factor=0.75,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }
    )
    return session


class MassiveAPI:
    """Client for Massive (formerly Polygon.io) REST and ETF Global APIs."""

    BASE_URL = MASSIVE_BASE_URL

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = MASSIVE_BASE_URL,
        timeout: float = 30.0,
        session: Optional[requests.Session] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._api_key = resolve_api_key(api_key)
        self.sdk_backend = SDK_BACKEND
        self._session = session or _build_http_session(self._api_key)
        if client is not None:
            self._client = client
        elif _RESTClient is not None:
            self._client = _RESTClient(api_key=self._api_key)
        else:
            self._client = None

    def __repr__(self) -> str:
        return f"MassiveAPI(base_url={self.base_url!r}, sdk_backend={self.sdk_backend!r})"

    # ------------------------------------------------------------------
    # Unified REST helper with entitlement detection & next_url paging
    # ------------------------------------------------------------------
    def _raise_if_unauthorized(
        self,
        endpoint: str,
        status_code: Optional[int],
        payload: Optional[dict[str, Any]],
    ) -> None:
        addon = _ADDON_HINTS.get(endpoint, "the required Massive dataset")
        payload_status = (payload or {}).get("status", "")
        msg = (payload or {}).get("message") or (payload or {}).get("error") or ""
        msg_lower = str(msg).lower()
        is_unknown_key = status_code is not None and status_code >= 400 and "unknown api key" in msg_lower

        if status_code in (401, 403) or str(payload_status).upper() == "NOT_AUTHORIZED" or is_unknown_key:
            detail = f" ({msg})" if msg else ""
            raise MassiveEntitlementError(
                f"Access denied for {endpoint} [HTTP {status_code}]{detail}. "
                f"Ensure MASSIVE_API_KEY is valid and the '{addon}' add-on is enabled on your Massive account."
            )

    def _paginate_rest(
        self,
        endpoint: str,
        params: dict[str, Any],
        max_pages: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Fetch all pages from a Massive REST endpoint following ``next_url``."""
        url: Optional[str] = f"{self.base_url}{endpoint}"
        query: Optional[dict[str, Any]] = {k: v for k, v in params.items() if v is not None}
        results: list[dict[str, Any]] = []
        pages = 0

        while url:
            resp = self._session.get(url, params=query, timeout=self.timeout)
            query = None  # next_url already embeds pagination parameters

            payload: Optional[dict[str, Any]] = None
            try:
                payload = resp.json()
            except ValueError:
                payload = None

            self._raise_if_unauthorized(endpoint, resp.status_code, payload)

            if resp.status_code >= 400:
                msg = (payload or {}).get("message") or resp.text[:300]
                raise RuntimeError(f"Massive API error on {endpoint} [HTTP {resp.status_code}]: {msg}")

            if not isinstance(payload, dict):
                raise RuntimeError(f"Unexpected non-JSON response from {endpoint}")

            page_rows = payload.get("results") or []
            results.extend(page_rows)
            pages += 1

            if max_pages is not None and pages >= max_pages:
                break

            next_url = payload.get("next_url")
            url = next_url if isinstance(next_url, str) and next_url.strip() else None

        return results

    @staticmethod
    def _normalize_df(rows: list[dict[str, Any]], expected_cols: list[str]) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=expected_cols)
        df = pd.DataFrame(rows)
        for col in expected_cols:
            if col not in df.columns:
                df[col] = pd.NA
        extra_cols = [c for c in df.columns if c not in expected_cols]
        return df[expected_cols + extra_cols]

    @staticmethod
    def _parquet_cache_path(cache_dir: str | Path, subdir: str, filename: str) -> Path:
        return Path(cache_dir) / subdir / f"{filename}.parquet"

    # ------------------------------------------------------------------
    # Massive ETF Global v1 endpoints (constituents, fund flows/NAV, profiles)
    # ------------------------------------------------------------------
    def get_etf_constituents(
        self,
        composite_ticker: str,
        effective_date: Optional[str] = None,
        effective_date_gte: Optional[str] = None,
        effective_date_lte: Optional[str] = None,
        processed_date: Optional[str] = None,
        limit: int = 1000,
        sort: str = "processed_date.desc",
        cache_dir: Optional[str | Path] = None,
        override: bool = False,
        max_pages: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch ETF holdings and constituent weights from ``/etf-global/v1/constituents``."""
        ticker = composite_ticker.upper()
        tag = effective_date or f"{effective_date_gte or 'start'}_{effective_date_lte or 'latest'}"
        cache_path = (
            self._parquet_cache_path(cache_dir, f"etf_constituents/{ticker}", f"{ticker}_{tag}")
            if cache_dir is not None
            else None
        )
        if cache_path is not None and not override and cache_path.is_file():
            logger.info("Loaded cached ETF constituents from %s", cache_path)
            return pd.read_parquet(cache_path)

        params = {
            "composite_ticker": ticker,
            "effective_date": effective_date,
            "effective_date.gte": effective_date_gte,
            "effective_date.lte": effective_date_lte,
            "processed_date": processed_date,
            "limit": limit,
            "sort": sort,
        }
        rows = self._paginate_rest("/etf-global/v1/constituents", params, max_pages=max_pages)
        df = self._normalize_df(rows, CONSTITUENT_COLUMNS)

        if not df.empty:
            for num_col in ("weight", "shares_held", "market_value", "constituent_rank"):
                df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

        if cache_path is not None and not df.empty:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path, index=False)
            logger.info("Cached %d ETF constituent rows to %s", len(df), cache_path)

        return df

    def get_etf_fund_flows_nav(
        self,
        composite_ticker: str,
        effective_date: Optional[str] = None,
        effective_date_gte: Optional[str] = None,
        effective_date_lte: Optional[str] = None,
        processed_date: Optional[str] = None,
        limit: int = 1000,
        sort: str = "processed_date.desc",
        cache_dir: Optional[str | Path] = None,
        override: bool = False,
        max_pages: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch daily ETF NAV, fund flows, and shares outstanding from ``/etf-global/v1/fund-flows``."""
        ticker = composite_ticker.upper()
        tag = effective_date or f"{effective_date_gte or 'start'}_{effective_date_lte or 'latest'}"
        cache_path = (
            self._parquet_cache_path(cache_dir, f"etf_fund_flows/{ticker}", f"{ticker}_{tag}")
            if cache_dir is not None
            else None
        )
        if cache_path is not None and not override and cache_path.is_file():
            logger.info("Loaded cached ETF fund flows/NAV from %s", cache_path)
            return pd.read_parquet(cache_path)

        params = {
            "composite_ticker": ticker,
            "effective_date": effective_date,
            "effective_date.gte": effective_date_gte,
            "effective_date.lte": effective_date_lte,
            "processed_date": processed_date,
            "limit": limit,
            "sort": sort,
        }
        rows = self._paginate_rest("/etf-global/v1/fund-flows", params, max_pages=max_pages)
        df = self._normalize_df(rows, FUND_FLOWS_COLUMNS)

        if not df.empty:
            for num_col in ("nav", "fund_flow", "shares_outstanding"):
                df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

        if cache_path is not None and not df.empty:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(cache_path, index=False)
            logger.info("Cached %d ETF fund flow/NAV rows to %s", len(df), cache_path)

        return df

    def get_etf_profile(
        self,
        composite_ticker: str,
        limit: int = 100,
    ) -> pd.DataFrame:
        """Fetch ETF metadata and exposure profile from ``/etf-global/v1/profiles``."""
        params = {
            "composite_ticker": composite_ticker.upper(),
            "limit": limit,
        }
        rows = self._paginate_rest("/etf-global/v1/profiles", params)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Legacy Polygon methods (migrated & bug-fixed)
    # ------------------------------------------------------------------
    def _require_sdk_client(self) -> Any:
        if self._client is None:
            raise RuntimeError(
                "No RESTClient SDK installed. Install `massive` (`pip install massive`) "
                "or `polygon-api-client`."
            )
        return self._client

    def getUniverse(
        self,
        type: str,
        exchange: str = "",
        market: str = "stocks",
        active: bool = True,
        date: str = "2020-01-01",
    ) -> list[Any]:
        client = self._require_sdk_client()
        tickers: list[Any] = []
        payload_limit = 1000
        kwargs: dict[str, Any] = {
            "market": market,
            "active": active,
            "limit": payload_limit,
            "date": date,
            "type": type,
            "ticker_gte": "",
            "sort": "ticker",
        }
        if exchange:
            kwargs["exchange"] = exchange
        for t in client.list_tickers(**kwargs):
            tickers.append(t)
        return tickers

    def getFundamentals(
        self,
        ticker: str,
        from_: str = "2023-01-01",
        to_: str = "2023-06-13",
        limit: int = 100,
        field_: Optional[str] = None,
    ) -> str:
        client = self._require_sdk_client()
        start_dt = pd.Timestamp(from_)
        end_dt = pd.Timestamp(to_)
        res: dict[Any, Any] = {}
        stock_financials = client.vx.list_stock_financials(
            ticker,
            filing_date_gte=start_dt,
            filing_date_lte=end_dt,
            limit=limit,
            include_sources=True,
        )
        for idx, financial in enumerate(stock_financials):
            key = financial.get("count", idx) if isinstance(financial, dict) else idx
            res[key] = financial
            if isinstance(financial, dict) and financial.get("status") not in (None, "OK"):
                logger.info("%s_%s: financials not loaded...", ticker, key)
        return json.dumps(res, default=str)

    def loadStaticReference(
        self,
        tickers: list[str],
        dt_str: Optional[str] = None,
        override: bool = False,
        logDir: Optional[str | Path] = None,
    ) -> pd.DataFrame:
        target_dt = dt_str or dt.date.today().strftime("%Y-%m-%d")
        static_res: list[dict[str, Any]] = []
        found_any_cache = False
        for ticker in tickers:
            found_cache = False
            if not override and logDir is not None:
                files = glob.glob(os.path.join(str(logDir), ticker, "*_static.csv"))
                if files:
                    found_cache = True
                    found_any_cache = True
                    static_res.extend(pd.read_csv(files[0]).to_dict(orient="records"))
            if not found_cache:
                static_load, _err = self.getStatic(ticker, target_dt, target_dt)
                if len(static_load) != 0:
                    val = static_load.Static.values[0]
                    static_res.append(dict(val.__dict__) if hasattr(val, "__dict__") else {"value": val})
        result_df = pd.DataFrame(static_res)
        if logDir is not None and not found_any_cache and len(result_df) >= 1:
            self._saveData(result_df, "", "referential_static", logDir, override)
        return result_df

    def getStatic(
        self,
        ticker: str,
        from_: str = "2023-01-01",
        to_: str = "2023-06-13",
        field_: Optional[str] = None,
    ) -> tuple[pd.DataFrame, list[str]]:
        client = self._require_sdk_client()
        statics: dict[str, Any] = {}
        errors: list[str] = []
        start_dt = pd.Timestamp(from_)
        end_dt = pd.Timestamp(to_)
        while start_dt <= end_dt:
            date_str = start_dt.strftime("%Y-%m-%d")
            try:
                res = client.get_ticker_details(ticker, date_str)
                statics[date_str] = res if field_ is None else getattr(res, field_)
            except AttributeError:
                err = f"{field_} does not exist in statics for {ticker}!"
                logger.info(err)
                errors.append(err)
            except Exception as exc:
                err = f"Ticker {ticker} statics unable to be loaded for {date_str}: {exc}"
                logger.info(err)
                errors.append(err)
            start_dt += pd.offsets.BusinessDay(1)
        return pd.DataFrame(statics.items(), columns=["Timestamp", "Static"]), errors

    def getData(
        self,
        ticker: str,
        multiplier: int = 1,
        timespan: str = "minute",
        from_: str = "2023-01-01",
        to_: str = "2023-06-13",
        limit: int = 50000,
        include_splits: bool = True,
        attemptNo: int = 0,
    ) -> list[Any]:
        client = self._require_sdk_client()
        aggs: list[Any] = []
        try:
            for a in client.list_aggs(
                ticker=ticker,
                multiplier=multiplier,
                timespan=timespan,
                from_=from_,
                to=to_,
                limit=limit,
                adjusted=include_splits,
            ):
                aggs.append(a)
            if not aggs:
                if attemptNo >= 2:
                    logger.info("No data loaded for ticker %s", ticker)
                else:
                    time.sleep(5)
                    logger.info("Retrying for ticker %s... Attempt %d", ticker, attemptNo + 2)
                    return self.getData(
                        ticker,
                        multiplier=multiplier,
                        timespan=timespan,
                        from_=from_,
                        to_=to_,
                        limit=limit,
                        include_splits=include_splits,
                        attemptNo=attemptNo + 1,
                    )
        except Exception as exc:
            if attemptNo >= 2:
                logger.warning("Failed to load data for ticker %s: %s", ticker, exc)
            else:
                time.sleep(5)
                logger.info("Retrying for ticker %s after error (%s)... Attempt %d", ticker, exc, attemptNo + 2)
                return self.getData(
                    ticker,
                    multiplier=multiplier,
                    timespan=timespan,
                    from_=from_,
                    to_=to_,
                    limit=limit,
                    include_splits=include_splits,
                    attemptNo=attemptNo + 1,
                )
        return aggs

    def getPrices(
        self,
        tickers: list[str],
        multiplier: int = 1,
        timespan: str = "minute",
        from_: str = "2015-05-18",
        to_: str = "2025-05-18",
        include_splits: bool = True,
        limit: int = 50000,
        logDir: Optional[str | Path] = None,
        _parallel: bool = False,
        override: bool = False,
        max_workers: int = 8,
    ) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        le_histo: dict[str, pd.DataFrame] = {}
        errors: dict[str, str] = {}
        start_dt_obj = dt.datetime.strptime(from_, "%Y-%m-%d")
        end_dt_obj = dt.datetime.strptime(to_, "%Y-%m-%d")
        lock = RLock()

        def load_history(ticker: str) -> pd.DataFrame:
            start_date = from_
            end_date = to_
            found_cache = False
            found_partial = False
            old_hist = pd.DataFrame()
            hist = pd.DataFrame()

            if not override and logDir is not None:
                files = sorted(glob.glob(os.path.join(str(logDir), ticker, "*.csv")), reverse=True)
                for _file in files:
                    file_traits = Path(_file).stem.split("_")
                    if len(file_traits) != 4:
                        continue
                    file_start, file_end, file_freq = file_traits[1], file_traits[2], file_traits[3]
                    if file_freq != timespan:
                        continue
                    found_partial = True
                    f_start_dt = dt.datetime.strptime(file_start, "%Y%m%d")
                    f_end_dt = dt.datetime.strptime(file_end, "%Y%m%d")
                    if f_start_dt <= start_dt_obj and f_end_dt >= end_dt_obj:
                        found_cache = True
                        hist = pd.read_csv(_file)
                        break
                    if (f_start_dt > start_dt_obj) ^ (f_end_dt < end_dt_obj):
                        if f_start_dt < start_dt_obj:
                            start_date = file_start
                        if f_end_dt > end_dt_obj:
                            end_date = file_end
                        old_hist = pd.read_csv(_file)
                        break

            # Network I/O stays outside the lock for true concurrency
            if not found_cache:
                raw_bars = self.getData(
                    ticker,
                    multiplier=multiplier,
                    timespan=timespan,
                    from_=from_,
                    to_=to_,
                    limit=limit,
                    include_splits=include_splits,
                    attemptNo=0,
                )
                hist = pd.DataFrame(raw_bars)
                if not hist.empty and "timestamp" in hist.columns:
                    hist["ID"] = f"{ticker}_" + hist["timestamp"].astype(str) + f"_{timespan}"
                if found_partial and not old_hist.empty and not hist.empty:
                    old_dates = set(old_hist["timestamp"])
                    new_rows = hist[~hist["timestamp"].isin(old_dates)]
                    hist = pd.concat([old_hist, new_rows], ignore_index=True)
                    hist.sort_values(by="timestamp", inplace=True)

            if logDir is not None and not found_cache and len(hist) > 1:
                save_name = f"{ticker}_{start_date.replace('-', '')}_{end_date.replace('-', '')}_{timespan}"
                self._saveData(hist, ticker, save_name, logDir, override)

            with lock:
                if len(hist) > 1:
                    le_histo[ticker] = hist
                else:
                    errors[ticker] = f"Failed to load data for {ticker}"
            return hist

        if _parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                list(executor.map(load_history, tickers))
        else:
            for ticker in tickers:
                load_history(ticker)
                time.sleep(12)  # polite default for free-tier 5 req/min limits

        return le_histo, errors

    def getSplitTs(
        self,
        tickers: list[str],
        logDir: Optional[str | Path] = None,
        _parallel: bool = False,
        override: bool = False,
        max_workers: int = 8,
    ) -> dict[str, pd.DataFrame]:
        client = self._require_sdk_client()
        le_splits: dict[str, pd.DataFrame] = {}
        lock = RLock()

        def get_split(ticker: str) -> pd.DataFrame:
            found_cache = False
            split = pd.DataFrame()
            if not override and logDir is not None:
                files = glob.glob(os.path.join(str(logDir), ticker, "*_split.csv"))
                if files:
                    found_cache = True
                    split = pd.read_csv(files[0])
            if not found_cache:
                raw = client.list_splits(ticker, raw=True)
                data = json.loads(raw.data)
                split = pd.DataFrame(data.get("results", []))
            if logDir is not None and not found_cache and len(split) > 1:
                self._saveData(split, ticker, f"{ticker}_split", logDir, override)
            with lock:
                if len(split) > 0:
                    le_splits[ticker] = split
            return split

        if _parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                list(executor.map(get_split, tickers))
        else:
            for ticker in tickers:
                get_split(ticker)
        return le_splits

    def getOutstandingTs(
        self,
        tickers: list[str],
        from_: str = "2023-01-01",
        to_: str = "2023-06-13",
        logDir: Optional[str | Path] = None,
        _parallel: bool = False,
        override: bool = False,
        max_workers: int = 16,
    ) -> dict[str, pd.DataFrame]:
        le_static: dict[str, pd.DataFrame] = {}
        lock = RLock()
        key = "share_class_shares_outstanding"

        def get_outstandings(ticker: str) -> pd.DataFrame:
            found_cache = False
            static = pd.DataFrame()
            if not override and logDir is not None:
                files = glob.glob(os.path.join(str(logDir), ticker, "*_oa.csv"))
                if files:
                    found_cache = True
                    static = pd.read_csv(files[0])
            if not found_cache:
                static, _err = self.getStatic(ticker, from_, to_, key)
            if logDir is not None and not found_cache and len(static) > 1:
                self._saveData(static, ticker, f"{ticker}_oa", logDir, override)
            with lock:
                if len(static) > 0:
                    le_static[ticker] = static
            return static

        if _parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                list(executor.map(get_outstandings, tickers))
        else:
            for ticker in tickers:
                get_outstandings(ticker)
        return le_static

    def getLastTrade(self, ticker: str) -> Any:
        return self._require_sdk_client().get_last_trade(ticker=ticker)

    def getListTrades(self, ticker: str, timestamp: str = "2022-01-04") -> list[Any]:
        return list(self._require_sdk_client().list_trades(ticker=ticker, timestamp=timestamp))

    def getLastQuote(self, ticker: str) -> Any:
        return self._require_sdk_client().get_last_quote(ticker=ticker)

    def listQuotes(self, ticker: str, timestamp: str = "2022-01-04") -> list[Any]:
        return list(self._require_sdk_client().list_quotes(ticker=ticker, timestamp=timestamp))

    # ------------------------------------------------------------------
    # DataLake & MariaDB sink helpers (updates ingestion watermarks)
    # ------------------------------------------------------------------
    def sync_etf_to_lake(
        self,
        tickers: list[str],
        lake: Any,
        effective_date: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        db: Optional[Any] = None,
    ) -> dict[str, dict[str, int]]:
        """Pull ETF Global constituents + NAV/flows into ``DataLake`` (and optional DB watermarks)."""
        results: dict[str, dict[str, int]] = {}
        for ticker in tickers:
            tkr = ticker.upper()
            const_df = self.get_etf_constituents(
                tkr,
                effective_date=effective_date,
                effective_date_gte=start,
                effective_date_lte=end,
            )
            nav_df = self.get_etf_fund_flows_nav(
                tkr,
                effective_date=effective_date,
                effective_date_gte=start,
                effective_date_lte=end,
            )
            if not const_df.empty:
                lake.write_etf_constituents(const_df)
                if db is not None:
                    last_dt = const_df["effective_date"].dropna().max()
                    db.set_watermark("etf_constituents", tkr, last_dt, len(const_df), "OK")
            if not nav_df.empty:
                lake.write_etf_nav_flows(nav_df)
                if db is not None:
                    last_dt = nav_df["effective_date"].dropna().max()
                    db.set_watermark("etf_nav_flows", tkr, last_dt, len(nav_df), "OK")

            results[tkr] = {"constituents_rows": len(const_df), "nav_rows": len(nav_df)}
        return results

    def sync_bars_to_lake(
        self,
        tickers: list[str],
        lake: Any,
        from_: str,
        to_: str,
        timespan: str = "day",
        multiplier: int = 1,
        adjusted: bool = True,
        db: Optional[Any] = None,
    ) -> dict[str, int]:
        """Pull OHLCV bars from Massive and write directly into ``DataLake``."""
        counts: dict[str, int] = {}
        frames: list[pd.DataFrame] = []
        for ticker in tickers:
            tkr = ticker.upper()
            raw_bars = self.getData(
                tkr,
                multiplier=multiplier,
                timespan=timespan,
                from_=from_,
                to_=to_,
                include_splits=adjusted,
                attemptNo=0,
            )
            if not raw_bars:
                counts[tkr] = 0
                continue
            bar_df = pd.DataFrame(raw_bars)
            bar_df["ticker"] = tkr
            frames.append(bar_df)
            counts[tkr] = len(bar_df)

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            lake.write_bars(combined, timespan=timespan, adjusted=adjusted)
            if db is not None:
                for tkr, row_count in counts.items():
                    if row_count > 0:
                        db.set_watermark(f"market_bars_{timespan}", tkr, to_, row_count, "OK")
        return counts

    def sync_static_to_store(
        self,
        tickers: list[str],
        lake: Any,
        dt_str: Optional[str] = None,
        db: Optional[Any] = None,
    ) -> int:
        """Pull static ticker metadata into ``DataLake`` security master (and optional MariaDB)."""
        raw_df = self.loadStaticReference(tickers, dt_str=dt_str)
        if raw_df.empty:
            return 0
        rename_map = {
            "primary_exchange": "exchange",
            "type": "asset_type",
            "currency_name": "currency",
            "composite_figi": "figi",
        }
        cleaned = raw_df.rename(columns={k: v for k, v in rename_map.items() if k in raw_df.columns}).copy()
        cleaned["ticker"] = cleaned["ticker"].astype(str).str.upper()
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
        ]
        present = [c for c in keep_cols if c in cleaned.columns]
        out_df = cleaned[present].drop_duplicates(subset=["ticker"], keep="last").reset_index(drop=True)
        lake.write_security_master(out_df)
        if db is not None:
            db.upsert_dataframe("security_master", out_df)
        return len(out_df)

    # ------------------------------------------------------------------
    # Storage & utility helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _saveErrors(path: str | Path, _errors: dict[str, Any], valueDate: str) -> Path:
        error_path = Path(path) / "_Errors"
        error_path.mkdir(parents=True, exist_ok=True)
        out_file = error_path / f"Errors_{valueDate}.csv"
        pd.DataFrame(_errors.items(), columns=["Ticker", "Logs"]).to_csv(out_file, index=False)
        return out_file

    @staticmethod
    def _jsonToDf(data: dict[str, Any]) -> pd.DataFrame:
        return pd.DataFrame(data.get("results") or data.get("result") or [])

    @staticmethod
    def _saveData(
        df: pd.DataFrame,
        ticker: str,
        file_name: str,
        path: str | Path | None = None,
        override: bool = False,
    ) -> Path:
        base = Path(path) if path is not None else Path(os.environ.get("QUANT_CACHE_DIR", "./_cache"))
        loc_dir = base if ticker == "" else base / ticker
        loc_dir.mkdir(parents=True, exist_ok=True)
        out_file = loc_dir / f"{file_name}.csv"
        if out_file.exists() and not override:
            logger.info("Skipping existing file %s (override=False)", out_file)
            return out_file
        df.to_csv(out_file, index=False)
        logger.info("Finished saving %s", out_file)
        return out_file

    @staticmethod
    def _saveParquet(
        df: pd.DataFrame,
        ticker: str,
        file_name: str,
        path: str | Path | None = None,
        override: bool = False,
    ) -> Path:
        base = Path(path) if path is not None else Path(os.environ.get("QUANT_CACHE_DIR", "./_cache"))
        loc_dir = base if ticker == "" else base / ticker
        loc_dir.mkdir(parents=True, exist_ok=True)
        out_file = loc_dir / f"{file_name}.parquet"
        if out_file.exists() and not override:
            logger.info("Skipping existing file %s (override=False)", out_file)
            return out_file
        df.to_parquet(out_file, index=False)
        logger.info("Finished saving %s", out_file)
        return out_file


def applySplitPricing(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    splits = splits.loc[:, ~splits.columns.str.contains("^Unnamed")].copy()
    splits["execution_date"] = pd.to_datetime(splits["execution_date"])
    dummy_row = {col: "DUMMY" for col in splits.columns}
    dummy_row["execution_date"] = pd.to_datetime("1990-01-01")
    dummy_row["split_from"] = 1
    dummy_row["split_to"] = 1
    splits = pd.concat([splits, pd.DataFrame([dummy_row])], ignore_index=True)
    splits = splits.sort_values("execution_date")
    splits["ratio"] = (splits["split_from"] / splits["split_to"]).cumprod()

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], unit="ms")
    out = out.sort_values("timestamp")
    out = pd.merge_asof(out, splits, right_on="execution_date", left_on="timestamp")
    for col in ("open", "close", "high", "low", "vwap"):
        if col in out.columns:
            out[col] = out[col] * out["ratio"]
    return out


def adjust_histo_to_splits(histo: dict[str, pd.DataFrame], splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {
        ticker: applySplitPricing(histo[ticker], splits[ticker])
        for ticker in histo
        if ticker in splits
    }


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Massive (formerly Polygon.io) data loader.")
    parser.add_argument(
        "mode",
        choices=["etf-constituents", "etf-nav", "etf-profile", "prices", "static"],
        help="Dataset to pull",
    )
    parser.add_argument("--tickers", nargs="+", required=True, help="Ticker symbol(s)")
    parser.add_argument("--start", default=None, help="Start / effective_date.gte (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="End / effective_date.lte (YYYY-MM-DD)")
    parser.add_argument("--date", default=None, help="Exact effective_date (YYYY-MM-DD)")
    parser.add_argument("--timespan", default="day", help="Bar timespan for prices mode")
    parser.add_argument("--cache-dir", default=os.environ.get("QUANT_CACHE_DIR", "./_cache"))
    parser.add_argument("--override", action="store_true")
    args = parser.parse_args()

    client = MassiveAPI()
    if args.mode == "etf-constituents":
        for tkr in args.tickers:
            df = client.get_etf_constituents(
                tkr,
                effective_date=args.date,
                effective_date_gte=args.start,
                effective_date_lte=args.end,
                cache_dir=args.cache_dir,
                override=args.override,
            )
            logger.info("%s constituents: %d rows", tkr, len(df))
    elif args.mode == "etf-nav":
        for tkr in args.tickers:
            df = client.get_etf_fund_flows_nav(
                tkr,
                effective_date=args.date,
                effective_date_gte=args.start,
                effective_date_lte=args.end,
                cache_dir=args.cache_dir,
                override=args.override,
            )
            logger.info("%s fund flows/NAV: %d rows", tkr, len(df))
    elif args.mode == "etf-profile":
        for tkr in args.tickers:
            df = client.get_etf_profile(tkr)
            logger.info("%s profile: %d rows", tkr, len(df))
    elif args.mode == "static":
        df = client.loadStaticReference(args.tickers, dt_str=args.date, override=args.override, logDir=args.cache_dir)
        logger.info("Static reference loaded: %d rows", len(df))
    else:
        prices, errors = client.getPrices(
            tickers=args.tickers,
            from_=args.start or "2020-01-01",
            to_=args.end or dt.date.today().strftime("%Y-%m-%d"),
            timespan=args.timespan,
            _parallel=True,
            override=args.override,
            logDir=args.cache_dir,
        )
        logger.info("Loaded prices for %d tickers (%d errors)", len(prices), len(errors))
        if errors:
            client._saveErrors(args.cache_dir, errors, args.start or "latest")


if __name__ == "__main__":
    main()
