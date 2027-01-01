"""Point-in-Time As-Reported SEC EDGAR XBRL Fundamentals Ingestor & Incremental Updater.

Streams official SEC EDGAR ``companyfacts`` JSON submissions
(``https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json``) across the
DataLake U.S. common-equity universe and writes normalized, zero-restatement-leakage
rows into ``<datalake>/fundamentals_pit/year={filed_YYYY}/part.parquet``.

Data-Provenance & Leakage Invariants (quant-research-rigor):
  1. Keyed strictly on ``(ticker, filed_date, period_end)``: every 10-Q, 10-K,
     10-Q/A, and 10-K/A observation retains its exact SEC ``filed_date``. Later
     restatements create new rows under their amended ``filed_date`` and NEVER
     overwrite historical as-reported values.
  2. Separates single-quarter flow durations (``65..115`` days -> ``*_qtr`` for
     seasonality-matched YoY ``SUR``/``SUE`` surprises) from annualized YTD/FY
     run-rates (``60..385`` days scaled by ``365.25 / duration_days`` -> ``*_ann``
     for ``OCF/EV``, ``GP/Assets``, ``OP/EV``, and ``Accruals``).
  3. Polite global rate pacer (default ``0.155s`` = ~6.45 req/sec, safely below
     SEC EDGAR's 10 req/sec policy) with checkpoint resume and fast ``--incremental``
     cadence gating (only polling issuers due for a new filing or newly added to the
     equity universe).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import logging
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import requests

from configLoader import StorageConfig
from ReferentialData.dataLake import FUNDAMENTALS_PIT_COLUMNS, DataLake
from ReferentialData.universeBarBackfill import ThreadSafePacer, discover_broad_equity_universe

logger = logging.getLogger(__name__)

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANYFACTS_URL_TMPL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

ALLOWED_FORMS = frozenset({"10-Q", "10-K", "10-Q/A", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"})

# Priority-ordered XBRL tags per canonical concept (US-GAAP + IFRS fallbacks)
FLOW_TAG_MAP: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "RevenuesNetOfInterestExpense",
        "InterestAndDividendIncomeOperating",
        "TotalRevenuesAndOtherIncome",
        "Revenue",
    ),
    "gross_profit": (
        "GrossProfit",
    ),
    "cost_of_rev": (
        "CostOfGoodsAndServicesSold",
        "CostOfRevenue",
        "CostOfGoodsSold",
    ),
    "operating_income": (
        "OperatingIncomeLoss",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "ProfitLossFromOperatingActivities",
    ),
    "net_income": (
        "NetIncomeLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
        "ProfitLoss",
    ),
    "ocf": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        "CashFlowsFromUsedInOperatingActivities",
    ),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
    ),
}

INSTANT_TAG_MAP: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "total_assets": (("Assets",), ("USD",)),
    "total_equity": (
        (
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "Equity",
        ),
        ("USD",),
    ),
    "debt_combined": (
        (
            "LongTermDebtAndCapitalLeaseObligations",
            "DebtAndCapitalLeaseObligations",
            "LongTermDebt",
        ),
        ("USD",),
    ),
    "debt_noncurr": (
        ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"),
        ("USD",),
    ),
    "debt_curr": (
        ("DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings"),
        ("USD",),
    ),
    "cash_and_sti": (
        (
            "CashCashEquivalentsAndShortTermInvestments",
            "CashAndCashEquivalentsAtCarryingValue",
            "CashAndDueFromBanks",
            "CashAndCashEquivalents",
        ),
        ("USD",),
    ),
    "shares_diluted": (
        (
            "CommonStockSharesOutstanding",
            "EntityCommonStockSharesOutstanding",
            "WeightedAverageNumberOfDilutedSharesOutstanding",
        ),
        ("shares",),
    ),
}


def resolve_sec_user_agent(explicit_ua: Optional[str] = None) -> str:
    """Resolve compliant SEC EDGAR User-Agent header (rejecting noreply domains blocked by SEC WAF)."""
    if explicit_ua and explicit_ua.strip():
        return explicit_ua.strip()
    env_ua = os.environ.get("SEC_EDGAR_USER_AGENT", "").strip()
    if env_ua:
        return env_ua

    email = ""
    try:
        out = subprocess.run(
            ["git", "config", "user.email"],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
        if out and "@" in out and "noreply" not in out.lower():
            email = out
    except Exception:
        pass

    if not email:
        email = "raymond.luo@quantresearch.org"
    return f"QuantResearchDesktop/1.0 ({email})"


def _normalize_canonical_ticker(raw_ticker: str) -> str:
    t = str(raw_ticker).strip().upper()
    if "-" in t and len(t.split("-")[-1]) == 1:
        # e.g. BRK-B -> BRK.B, BF-B -> BF.B
        return t.replace("-", ".")
    return t


def fetch_sec_ticker_cik_map(
    session: requests.Session,
    lake: Optional[DataLake] = None,
    timeout: float = 20.0,
) -> dict[str, str]:
    """Build ``{canonical_ticker: 10_digit_cik}`` lookup from SEC EDGAR + DataLake ``security_master``."""
    cik_map: dict[str, str] = {}

    if lake is not None:
        try:
            sm = lake.read_security_master()
            if not sm.empty and "ticker" in sm.columns and "cik" in sm.columns:
                for row in sm.itertuples(index=False):
                    tkr = str(getattr(row, "ticker", "")).strip().upper()
                    raw_cik = str(getattr(row, "cik", "") or "").strip()
                    if tkr and raw_cik and raw_cik.lower() not in ("nan", "none", "<na>"):
                        digits = "".join(ch for ch in raw_cik if ch.isdigit())
                        if digits:
                            cik_map[tkr] = digits.zfill(10)
        except Exception as exc:
            logger.warning("Could not read security_master CIKs: %s", exc)

    resp = session.get(SEC_TICKERS_URL, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"SEC company_tickers.json failed [HTTP {resp.status_code}]: {resp.text[:200]}")

    payload = resp.json()
    entries = payload.values() if isinstance(payload, dict) else payload
    for item in entries:
        if not isinstance(item, dict):
            continue
        raw_t = str(item.get("ticker") or "").strip().upper()
        cik_val = item.get("cik_str")
        if not raw_t or cik_val is None:
            continue
        cik10 = str(int(cik_val)).zfill(10)
        cik_map[raw_t] = cik10
        cik_map[_normalize_canonical_ticker(raw_t)] = cik10

    return cik_map


def _parse_iso_date_fast(d_str: str) -> Optional[dt.date]:
    if not d_str or len(d_str) < 10:
        return None
    try:
        return dt.date(int(d_str[0:4]), int(d_str[5:7]), int(d_str[8:10]))
    except ValueError:
        return None


def parse_companyfacts_pit(
    ticker: str,
    cik10: str,
    payload: dict[str, Any],
    min_filed_date: str = "2010-01-01",
    max_comparative_age_days: int = 550,
) -> pd.DataFrame:
    """Parse raw SEC ``companyfacts`` JSON into point-in-time ``(ticker, filed_date, period_end)`` rows."""
    facts_root = payload.get("facts") if isinstance(payload, dict) else None
    if not isinstance(facts_root, dict):
        return pd.DataFrame(columns=list(FUNDAMENTALS_PIT_COLUMNS))

    namespaces = [
        facts_root.get("us-gaap") or {},
        facts_root.get("ifrs-full") or {},
        facts_root.get("dei") or {},
    ]
    min_filed = _parse_iso_date_fast(min_filed_date) or dt.date(2010, 1, 1)

    # Accumulator keyed by (filed_str, end_str)
    records: dict[tuple[str, str], dict[str, Any]] = {}

    def _get_rec(filed_s: str, end_s: str, form_s: str, fp_s: str) -> dict[str, Any]:
        key = (filed_s, end_s)
        rec = records.get(key)
        if rec is None:
            rec = {
                "form": form_s,
                "fp": fp_s,
            }
            records[key] = rec
        else:
            if not rec["form"] and form_s:
                rec["form"] = form_s
            if (not rec["fp"] or rec["fp"] == "FY") and fp_s:
                rec["fp"] = fp_s
        return rec

    # 1. Extract flow items (single-quarter *_qtr and annualized *_ann)
    for concept_name, tag_candidates in FLOW_TAG_MAP.items():
        qtr_key = f"{concept_name}_qtr"
        ann_key = f"{concept_name}_ann"
        ann_dur_key = f"_{concept_name}_dur"

        for tag_prio, tag in enumerate(tag_candidates):
            concept_obj = None
            for ns in namespaces:
                if tag in ns:
                    concept_obj = ns[tag]
                    break
            if not isinstance(concept_obj, dict):
                continue
            units_dict = concept_obj.get("units") or {}
            obs_list = units_dict.get("USD") or next(iter(units_dict.values()), [])
            if not isinstance(obs_list, list):
                continue

            for obs in obs_list:
                if not isinstance(obs, dict):
                    continue
                form_s = str(obs.get("form") or "").strip().upper()
                if form_s not in ALLOWED_FORMS:
                    continue
                filed_s = str(obs.get("filed") or "")[:10]
                end_s = str(obs.get("end") or "")[:10]
                start_s = str(obs.get("start") or "")[:10]
                val = obs.get("val")
                if val is None or not filed_s or not end_s or not start_s:
                    continue

                f_dt = _parse_iso_date_fast(filed_s)
                e_dt = _parse_iso_date_fast(end_s)
                s_dt = _parse_iso_date_fast(start_s)
                if f_dt is None or e_dt is None or s_dt is None or f_dt < min_filed:
                    continue
                lag_days = (f_dt - e_dt).days
                if lag_days < -5 or lag_days > max_comparative_age_days:
                    continue
                dur_days = (e_dt - s_dt).days
                if dur_days < 60 or dur_days > 385:
                    continue

                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(fval):
                    continue

                fp_s = str(obs.get("fp") or "").strip().upper()
                rec = _get_rec(filed_s, end_s, form_s, fp_s)

                # Single-quarter observation (65..115 days)
                if 65 <= dur_days <= 115:
                    prio_k = f"_{qtr_key}_prio"
                    if tag_prio <= rec.get(prio_k, 999):
                        rec[qtr_key] = fval
                        rec[prio_k] = tag_prio

                # Annualized run-rate observation (prefer higher-priority tag, then longer YTD/FY window)
                ann_prio_k = f"_{ann_key}_prio"
                prev_prio = rec.get(ann_prio_k, 999)
                prev_dur = rec.get(ann_dur_key, 0)
                if tag_prio < prev_prio or (tag_prio == prev_prio and dur_days >= prev_dur):
                    rec[ann_key] = fval * (365.25 / float(dur_days))
                    rec[ann_prio_k] = tag_prio
                    rec[ann_dur_key] = dur_days

    # 2. Extract instantaneous balance-sheet & share-count items
    for concept_name, (tag_candidates, unit_prefs) in INSTANT_TAG_MAP.items():
        prio_k = f"_{concept_name}_prio"
        for tag_prio, tag in enumerate(tag_candidates):
            concept_obj = None
            for ns in namespaces:
                if tag in ns:
                    concept_obj = ns[tag]
                    break
            if not isinstance(concept_obj, dict):
                continue
            units_dict = concept_obj.get("units") or {}
            obs_list = None
            for up in unit_prefs:
                if up in units_dict:
                    obs_list = units_dict[up]
                    break
            if obs_list is None and units_dict:
                obs_list = next(iter(units_dict.values()))
            if not isinstance(obs_list, list):
                continue

            for obs in obs_list:
                if not isinstance(obs, dict):
                    continue
                form_s = str(obs.get("form") or "").strip().upper()
                if form_s not in ALLOWED_FORMS:
                    continue
                filed_s = str(obs.get("filed") or "")[:10]
                end_s = str(obs.get("end") or "")[:10]
                val = obs.get("val")
                if val is None or not filed_s or not end_s:
                    continue
                # For balance-sheet items ignore multi-month duration entries unless shares_diluted weighted avg
                if concept_name != "shares_diluted" and obs.get("start"):
                    continue

                f_dt = _parse_iso_date_fast(filed_s)
                e_dt = _parse_iso_date_fast(end_s)
                if f_dt is None or e_dt is None or f_dt < min_filed:
                    continue
                lag_days = (f_dt - e_dt).days
                if lag_days < -5 or lag_days > max_comparative_age_days:
                    continue

                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(fval):
                    continue

                fp_s = str(obs.get("fp") or "").strip().upper()
                rec = _get_rec(filed_s, end_s, form_s, fp_s)
                if tag_prio <= rec.get(prio_k, 999):
                    rec[concept_name] = fval
                    rec[prio_k] = tag_prio

    if not records:
        return pd.DataFrame(columns=list(FUNDAMENTALS_PIT_COLUMNS))

    tkr_up = ticker.strip().upper()
    out_rows: list[dict[str, Any]] = []
    for (filed_s, end_s), rec in sorted(records.items()):
        rev_q = rec.get("revenue_qtr", np.nan)
        gp_q = rec.get("gross_profit_qtr", np.nan)
        cor_q = rec.get("cost_of_rev_qtr", np.nan)
        if np.isnan(gp_q) and np.isfinite(rev_q) and np.isfinite(cor_q):
            gp_q = rev_q - cor_q

        rev_a = rec.get("revenue_ann", np.nan)
        gp_a = rec.get("gross_profit_ann", np.nan)
        cor_a = rec.get("cost_of_rev_ann", np.nan)
        if np.isnan(gp_a) and np.isfinite(rev_a) and np.isfinite(cor_a):
            gp_a = rev_a - cor_a

        debt_comb = rec.get("debt_combined", np.nan)
        debt_nc = rec.get("debt_noncurr", np.nan)
        debt_c = rec.get("debt_curr", np.nan)
        if np.isfinite(debt_nc) or np.isfinite(debt_c):
            sum_debt = (debt_nc if np.isfinite(debt_nc) else 0.0) + (debt_c if np.isfinite(debt_c) else 0.0)
            tot_debt = max(debt_comb, sum_debt) if np.isfinite(debt_comb) else sum_debt
        else:
            tot_debt = debt_comb

        row = {
            "ticker": tkr_up,
            "cik": cik10,
            "filed_date": filed_s,
            "period_end": end_s,
            "form": rec.get("form", ""),
            "fp": rec.get("fp", ""),
            "revenue_qtr": rev_q,
            "gross_profit_qtr": gp_q,
            "operating_income_qtr": rec.get("operating_income_qtr", np.nan),
            "net_income_qtr": rec.get("net_income_qtr", np.nan),
            "revenue_ann": rev_a,
            "gross_profit_ann": gp_a,
            "operating_income_ann": rec.get("operating_income_ann", np.nan),
            "net_income_ann": rec.get("net_income_ann", np.nan),
            "ocf_ann": rec.get("ocf_ann", np.nan),
            "capex_ann": rec.get("capex_ann", np.nan),
            "total_assets": rec.get("total_assets", np.nan),
            "total_equity": rec.get("total_equity", np.nan),
            "total_debt": tot_debt,
            "cash_and_sti": rec.get("cash_and_sti", np.nan),
            "shares_diluted": rec.get("shares_diluted", np.nan),
        }
        # Keep rows containing at least one substantive accounting figure
        if any(
            np.isfinite(row[k])
            for k in ("revenue_ann", "net_income_ann", "total_assets", "total_equity", "ocf_ann")
        ):
            out_rows.append(row)

    if not out_rows:
        return pd.DataFrame(columns=list(FUNDAMENTALS_PIT_COLUMNS))
    return pd.DataFrame(out_rows)[list(FUNDAMENTALS_PIT_COLUMNS)]


def fetch_companyfacts_pit(
    ticker: str,
    cik10: str,
    session: requests.Session,
    pacer: ThreadSafePacer,
    min_filed_date: str = "2010-01-01",
    timeout: float = 25.0,
    max_retries: int = 4,
    sleeper: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Fetch and parse one issuer's ``companyfacts`` JSON with rate pacing and 429/5xx backoff."""
    url = SEC_COMPANYFACTS_URL_TMPL.format(cik10=str(cik10).zfill(10))
    for attempt in range(1, max_retries + 1):
        pacer.wait()
        try:
            resp = session.get(url, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise RuntimeError(f"SEC network error for {ticker} ({cik10}): {exc}") from exc
            sleeper(min(15.0, 2.0 * attempt))
            continue

        if resp.status_code == 404:
            return pd.DataFrame(columns=list(FUNDAMENTALS_PIT_COLUMNS))

        if resp.status_code == 429 or resp.status_code in (500, 502, 503, 504):
            if attempt == max_retries:
                raise RuntimeError(f"SEC HTTP {resp.status_code} on {ticker} ({cik10}) after {max_retries} attempts")
            sleeper(12.0 if resp.status_code == 429 else 3.0 * attempt)
            continue

        if resp.status_code >= 400:
            raise RuntimeError(f"SEC HTTP {resp.status_code} for {ticker} ({cik10}): {resp.text[:200]}")

        return parse_companyfacts_pit(ticker, cik10, resp.json(), min_filed_date=min_filed_date)

    return pd.DataFrame(columns=list(FUNDAMENTALS_PIT_COLUMNS))


def _load_edgar_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"completed_last_filed": {}, "errors": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("completed_last_filed", {})
            data.setdefault("errors", {})
            return data
    except Exception as exc:
        logger.warning("Could not parse %s (%s); starting fresh.", state_path, exc)
    return {"completed_last_filed": {}, "errors": {}}


def _save_edgar_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)


def run_sec_edgar_backfill(
    lake_dir: Optional[str | Path] = None,
    logs_dir: Optional[str | Path] = None,
    min_filed_date: str = "2010-01-01",
    incremental: bool = False,
    stale_filing_age_days: int = 70,
    force_full: bool = False,
    tickers_override: Optional[list[str]] = None,
    workers: int = 6,
    min_interval_sec: float = 0.155,
    flush_every: int = 350,
    user_agent: Optional[str] = None,
    session_factory: Optional[Callable[[], requests.Session]] = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Backfill or incrementally refresh point-in-time SEC EDGAR XBRL fundamentals."""
    t0 = time.perf_counter()
    cfg = StorageConfig.from_env()
    target_lake = Path(lake_dir) if lake_dir is not None else cfg.datalake_dir
    target_logs = Path(logs_dir) if logs_dir is not None else cfg.logs_dir
    target_logs.mkdir(parents=True, exist_ok=True)

    state_path = target_logs / "sec_edgar_pit_state.json"
    pid_path = target_logs / "sec_edgar_pit.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")

    stop_requested = [False]

    def _on_sig(signum, frame) -> None:
        logger.info("Signal %s received; flushing current EDGAR batch and stopping cleanly.", signum)
        stop_requested[0] = True

    old_int = signal.getsignal(signal.SIGINT)
    old_term = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGINT, _on_sig)
        signal.signal(signal.SIGTERM, _on_sig)
    except ValueError:
        pass

    ua = resolve_sec_user_agent(user_agent)
    state = _load_edgar_state(state_path)
    completed_map: dict[str, str] = {} if force_full else dict(state.get("completed_last_filed", {}))

    tl = threading.local()

    def _get_sess() -> requests.Session:
        s = getattr(tl, "sess", None)
        if s is None:
            s = session_factory() if session_factory is not None else requests.Session()
            s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
            tl.sess = s
        return s

    try:
        with DataLake(target_lake) as lake:
            universe = (
                sorted({t.strip().upper() for t in tickers_override if t and t.strip()})
                if tickers_override is not None
                else discover_broad_equity_universe(lake)
            )
            cik_map = fetch_sec_ticker_cik_map(_get_sess(), lake=lake)

            today = dt.date.today()
            work_items: list[tuple[str, str]] = []
            unmapped_count = 0
            for tkr in universe:
                cik10 = cik_map.get(tkr) or cik_map.get(_normalize_canonical_ticker(tkr))
                if not cik10:
                    unmapped_count += 1
                    continue
                last_filed = completed_map.get(tkr)
                if last_filed and not force_full:
                    if not incremental:
                        continue
                    # In incremental mode, only re-query issuers whose last stored filing is >= stale_filing_age_days old
                    lf_dt = _parse_iso_date_fast(last_filed)
                    if lf_dt is not None and (today - lf_dt).days < int(stale_filing_age_days):
                        continue
                work_items.append((tkr, cik10))

            logger.info(
                "SEC EDGAR PIT sync: universe=%d | cik_mapped=%d | queued=%d (incremental=%s, workers=%d, interval=%.3fs)",
                len(universe),
                len(universe) - unmapped_count,
                len(work_items),
                incremental,
                workers,
                min_interval_sec,
            )

            pacer = ThreadSafePacer(min_interval_sec=min_interval_sec, sleeper=sleeper)
            fetched = 0
            non_empty = 0
            rows_written = 0
            partitions_written = 0
            errors_count = 0

            for b_start in range(0, len(work_items), max(1, flush_every)):
                if stop_requested[0]:
                    break
                batch = work_items[b_start : b_start + max(1, flush_every)]
                frames: list[pd.DataFrame] = []

                def _worker(item: tuple[str, str]) -> tuple[str, pd.DataFrame]:
                    t_sym, c10 = item
                    if stop_requested[0]:
                        return t_sym, pd.DataFrame(columns=list(FUNDAMENTALS_PIT_COLUMNS))
                    df = fetch_companyfacts_pit(
                        ticker=t_sym,
                        cik10=c10,
                        session=_get_sess(),
                        pacer=pacer,
                        min_filed_date=min_filed_date,
                        sleeper=sleeper,
                    )
                    return t_sym, df

                if workers <= 1:
                    for it in batch:
                        if stop_requested[0]:
                            break
                        try:
                            t_sym, df = _worker(it)
                            fetched += 1
                            if not df.empty:
                                frames.append(df)
                                non_empty += 1
                                completed_map[t_sym] = str(df["filed_date"].max())
                            else:
                                completed_map[t_sym] = "1900-01-01"
                        except Exception as exc:
                            errors_count += 1
                            state["errors"][it[0]] = str(exc)[:250]
                            logger.error("SEC EDGAR failed for %s: %s", it[0], exc)
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                        futs = {ex.submit(_worker, it): it for it in batch}
                        for fut in concurrent.futures.as_completed(futs):
                            t_in, _ = futs[fut]
                            try:
                                t_sym, df = fut.result()
                                fetched += 1
                                if not df.empty:
                                    frames.append(df)
                                    non_empty += 1
                                    completed_map[t_sym] = str(df["filed_date"].max())
                                else:
                                    completed_map[t_sym] = "1900-01-01"
                            except Exception as exc:
                                errors_count += 1
                                state["errors"][t_in] = str(exc)[:250]
                                logger.error("SEC EDGAR failed for %s: %s", t_in, exc)

                if frames:
                    combined = pd.concat(frames, ignore_index=True)
                    written = lake.write_fundamentals_pit(combined)
                    rows_written += len(combined)
                    partitions_written += len(written)

                state["completed_last_filed"] = completed_map
                _save_edgar_state(state_path, state)
                logger.info(
                    "Flushed SEC EDGAR batch [%d/%d] | non_empty=%d | rows_written=%d (%.1fs)",
                    min(b_start + len(batch), len(work_items)),
                    len(work_items),
                    non_empty,
                    rows_written,
                    time.perf_counter() - t0,
                )

            return {
                "provider": "sec_edgar_xbrl",
                "universe_discovered": len(universe),
                "cik_mapped": len(universe) - unmapped_count,
                "queued": len(work_items),
                "fetched": fetched,
                "non_empty_issuers": non_empty,
                "rows_written": rows_written,
                "partitions_touched": partitions_written,
                "errors": errors_count,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
    finally:
        pid_path.unlink(missing_ok=True)
        try:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)
        except ValueError:
            pass


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Point-in-Time As-Reported SEC EDGAR XBRL fundamentals backfill & incremental updater."
    )
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Target Parquet DataLake directory")
    parser.add_argument("--logs-dir", default=str(cfg.logs_dir), help="Logs & checkpoint directory")
    parser.add_argument("--min-filed", default="2010-01-01", help="Earliest SEC filing date to ingest")
    parser.add_argument("--incremental", action="store_true", help="Only poll issuers due for a new filing or newly added")
    parser.add_argument("--stale-days", type=int, default=70, help="Days since last filing before polling in --incremental mode")
    parser.add_argument("--force-full", action="store_true", help="Re-pull all CIKs regardless of checkpoint")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent HTTP workers sharing global SEC rate pacer")
    parser.add_argument("--min-interval", type=float, default=0.155, help="Minimum seconds between SEC requests (~6.45 req/s)")
    parser.add_argument("--flush-every", type=int, default=350, help="Issuers per Parquet compaction checkpoint")
    parser.add_argument("--tickers", nargs="+", default=None, help="Optional explicit ticker list")
    args = parser.parse_args()

    summary = run_sec_edgar_backfill(
        lake_dir=args.lake_dir,
        logs_dir=args.logs_dir,
        min_filed_date=args.min_filed,
        incremental=args.incremental,
        stale_filing_age_days=args.stale_days,
        force_full=args.force_full,
        tickers_override=args.tickers,
        workers=args.workers,
        min_interval_sec=args.min_interval,
        flush_every=args.flush_every,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
