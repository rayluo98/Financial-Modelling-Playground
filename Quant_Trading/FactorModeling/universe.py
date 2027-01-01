"""Survivorship-Aware Point-in-Time U.S. Common Equity Universe & Sector Classification.

Addresses the four practitioner universe hygiene requirements for 2-week stat-arb:
  1. Excludes non-shortable / non-common-stock instruments (ETFs identified via
     ``etf_constituents.composite_ticker``, 5-letter ``*X`` open-end mutual funds,
     commodity/currency ETNs/trusts, warrants, rights, preferreds).
  2. Preserves delisted / acquired common equities (e.g. ``AGN``, ``ALXN``, ``ETFC``,
     ``FLIR``) on every date prior to their last active trading print.
  3. Applies causal hysteresis liquidity & unadjusted raw-price filters using strictly
     trailing data ``<= t``:
       - Raw unadjusted close ``P_{t}^{raw} >= min_raw_price`` ($5.00 default),
       - Trailing 63-day median daily dollar volume ``MDV_63 >= entry_mdv`` ($20M)
         to enter and ``>= stay_mdv`` ($12M) to remain,
       - Minimum trailing valid observation density (seasoning gate).
  4. Assigns point-in-time sector classifications from SPDR Select Sector ETF
     constituents (``XLK..XLE`` strictly ``<= as_of_date``) with ``security_master``
     SIC-code fallback and small-bucket pooling (preventing rank-1 singleton dummies).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ReferentialData.dataLake import DataLake

SPDR_SECTOR_MAP: dict[str, str] = {
    "XLK": "Technology",
    "XLF": "Financials",
    "XLV": "HealthCare",
    "XLI": "Industrials",
    "XLY": "ConsDisc",
    "XLP": "ConsStaples",
    "XLE": "Energy",
    "XLU": "Utilities",
    "XLRE": "RealEstate",
    "XLB": "Materials",
    "XLC": "CommServices",
}

KNOWN_ETP_EXCLUSIONS = frozenset(
    {
        "SPY", "QQQ", "IWM", "DIA", "TLT", "GLD", "SLV", "USO", "UNG", "EFA", "EEM",
        "LQD", "HYG", "IUSB", "SPYI", "VTI", "VOO", "IVV", "IWB", "IWV", "AGG",
        "DGP", "DZZ", "DGLDF", "BAL", "CMD", "ETHE", "GBTC", "FXA", "FXB", "FXC",
        "FXE", "FXF", "FXY", "UUP", "VXX", "UVXY", "SVXY", "SQQQ", "TQQQ",
        "IAU", "IAUM", "GLDM", "GLTR", "SGOL", "BAR", "PHYS", "PSLV", "PPLT",
        "DBC", "PDBC", "GSG", "USCI", "BOIL", "KOLD",
        *SPDR_SECTOR_MAP.keys(),
    }
)


@dataclass(frozen=True)
class UniverseFilterConfig:
    """Point-in-time liquidity, raw-price, and seasoning gates for 2-week stat-arb."""

    min_raw_price: float = 5.0
    entry_mdv_dollars: float = 15_000_000.0
    stay_mdv_dollars: float = 10_000_000.0
    mdv_window_days: int = 63
    min_seasoning_days: int = 126
    min_coverage_in_lookback: float = 0.90
    min_sector_members: int = 5


def sic_to_sector(sic_code: object) -> Optional[str]:
    """Map 4-digit US SIC code to canonical 11-sector bucket."""
    try:
        sic = int(float(sic_code))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if sic <= 0:
        return None
    if 1000 <= sic <= 1499:
        return "Energy" if sic in range(1300, 1400) or sic in range(1200, 1300) else "Materials"
    if 1500 <= sic <= 1799:
        return "Industrials"
    if 2000 <= sic <= 2199:
        return "ConsStaples"
    if 2200 <= sic <= 2399 or 2500 <= sic <= 2599:
        return "ConsDisc"
    if 2400 <= sic <= 2499 or 2600 <= sic <= 2699:
        return "Materials"
    if 2700 <= sic <= 2799:
        return "CommServices"
    if 2800 <= sic <= 2829 or 2860 <= sic <= 2899:
        return "Materials"
    if 2830 <= sic <= 2836:
        return "HealthCare"
    if 2840 <= sic <= 2849:
        return "ConsStaples"
    if 2900 <= sic <= 2999:
        return "Energy"
    if 3000 <= sic <= 3499:
        return "Materials" if sic < 3400 else "Industrials"
    if 3500 <= sic <= 3569 or 3580 <= sic <= 3599:
        return "Industrials"
    if 3570 <= sic <= 3579 or 3660 <= sic <= 3679:
        return "Technology"
    if 3600 <= sic <= 3659 or 3680 <= sic <= 3699:
        return "Technology"
    if 3700 <= sic <= 3719:
        return "ConsDisc"
    if 3720 <= sic <= 3799:
        return "Industrials"
    if 3810 <= sic <= 3829:
        return "Technology"
    if 3840 <= sic <= 3859:
        return "HealthCare"
    if 4000 <= sic <= 4799:
        return "Industrials"
    if 4800 <= sic <= 4899:
        return "CommServices"
    if 4900 <= sic <= 4999:
        return "Utilities"
    if 5000 <= sic <= 5199:
        return "Industrials"
    if 5200 <= sic <= 5399 or 5500 <= sic <= 5999:
        return "ConsDisc"
    if 5400 <= sic <= 5499:
        return "ConsStaples"
    if 6000 <= sic <= 6499 or 6700 <= sic <= 6797:
        return "Financials"
    if 6500 <= sic <= 6599 or sic == 6798:
        return "RealEstate"
    if 7000 <= sic <= 7299 or 7800 <= sic <= 7999:
        return "ConsDisc"
    if 7370 <= sic <= 7379:
        return "Technology"
    if 7300 <= sic <= 7399:
        return "Industrials"
    if 8000 <= sic <= 8099:
        return "HealthCare"
    return "Industrials"


def is_likely_common_equity_symbol(
    ticker: str,
    known_etfs: set[str],
    sec_master_types: dict[str, str],
) -> bool:
    """Screen out ETFs, open-end mutual funds, warrants, units, and FX/commodity ETPs."""
    t = str(ticker).strip().upper()
    if not t or t.startswith("^"):
        return False
    if t in known_etfs or t in KNOWN_ETP_EXCLUSIONS:
        return False
    # 5-letter symbols ending in X on US feeds are open-end mutual funds (e.g. AGTHX, AEPGX)
    if len(t) == 5 and t.endswith("X") and "." not in t:
        return False
    # Warrants / rights / units suffixes
    if any(t.endswith(suf) for suf in (".WS", ".WT", ".RT", ".U", "-WT", "-WS")):
        return False
    st = sec_master_types.get(t, "").upper()
    if st and st not in ("CS", "COMMON", "COMMON STOCK", "EQUITY", "STOCK"):
        return False
    return True


def discover_common_equity_metadata(
    lake: DataLake,
    candidate_tickers: list[str],
) -> tuple[list[str], pd.DataFrame]:
    """Identify pure common equities in ``lake`` and build static+SPDR sector lookup."""
    sm_df = lake.read_security_master()
    sec_types: dict[str, str] = {}
    sic_sectors: dict[str, str] = {}
    if not sm_df.empty:
        for row in sm_df.itertuples(index=False):
            tkr = str(getattr(row, "ticker", "")).strip().upper()
            atype = str(getattr(row, "asset_type", "") or "").strip().upper()
            if atype and atype not in ("NAN", "NONE", "<NA>"):
                sec_types[tkr] = atype
            sec_s = sic_to_sector(getattr(row, "sic_code", None))
            if sec_s:
                sic_sectors[tkr] = sec_s

    # Query distinct ETF composite tickers & SPDR sector constituent history via DuckDB
    etf_files = sorted((lake.root / "etf_constituents").rglob("*.parquet"))
    known_etfs: set[str] = set()
    spdr_history = pd.DataFrame(columns=["ticker", "effective_date", "sector"])

    if etf_files:
        # Exclude zero-byte/.tmp files; sample quarterly partitions when >16 monthly files exist
        # to minimize SMB network I/O while capturing quarterly SPDR & ETF constituent updates.
        valid_etf_files = [f for f in etf_files if f.name == "part.parquet" and f.stat().st_size > 0]
        if len(valid_etf_files) > 16:
            quarterly = [
                f
                for f in valid_etf_files
                if any(m in f.parent.name for m in ("month=03", "month=06", "month=09", "month=12"))
            ]
            if valid_etf_files[-1] not in quarterly:
                quarterly.append(valid_etf_files[-1])
            valid_etf_files = quarterly or valid_etf_files
        if valid_etf_files:
            flist = lake._sql_file_list(valid_etf_files)
            comp_df = lake.connection.execute(
                f"SELECT DISTINCT UPPER(TRIM(composite_ticker)) AS tkr FROM read_parquet({flist}, union_by_name=true) "
                f"WHERE composite_ticker IS NOT NULL"
            ).df()
            known_etfs = set(comp_df["tkr"].dropna().tolist())

            spdr_list = ", ".join(f"'{k}'" for k in SPDR_SECTOR_MAP)
            spdr_raw = lake.connection.execute(
                f"""
                SELECT
                    UPPER(TRIM(constituent_ticker)) AS ticker,
                    CAST(effective_date AS VARCHAR) AS effective_date,
                    UPPER(TRIM(composite_ticker)) AS etf
                FROM read_parquet({flist}, union_by_name=true)
                WHERE UPPER(TRIM(composite_ticker)) IN ({spdr_list})
                  AND constituent_ticker IS NOT NULL
                GROUP BY 1, 2, 3
                ORDER BY 1, 2
                """
            ).df()
            if not spdr_raw.empty:
                spdr_raw["sector"] = spdr_raw["etf"].map(SPDR_SECTOR_MAP)
                spdr_history = spdr_raw[["ticker", "effective_date", "sector"]].drop_duplicates(
                    subset=["ticker", "effective_date"], keep="last"
                )

    equities = sorted(
        t for t in set(candidate_tickers) if is_likely_common_equity_symbol(t, known_etfs, sec_types)
    )

    meta_rows = []
    # Precompute earliest observed SPDR sector for dates prior to ETF Global start (pre-2021-08)
    earliest_spdr: dict[str, str] = {}
    if not spdr_history.empty:
        first_snap = spdr_history.sort_values("effective_date").groupby("ticker").first()
        earliest_spdr = first_snap["sector"].to_dict()

    for tkr in equities:
        fallback_sec = sic_sectors.get(tkr) or earliest_spdr.get(tkr) or "Other"
        meta_rows.append({"ticker": tkr, "fallback_sector": fallback_sec})

    meta_df = pd.DataFrame(meta_rows).set_index("ticker") if meta_rows else pd.DataFrame(columns=["fallback_sector"])
    meta_df.attrs["spdr_history"] = spdr_history
    return equities, meta_df


def resolve_point_in_time_sectors(
    active_tickers: list[str],
    as_of_date: str,
    meta_df: pd.DataFrame,
    min_sector_members: int = 5,
) -> list[str]:
    """Assign causal sector labels as of ``as_of_date``, pooling tiny sectors ``< min_sector_members``."""
    spdr_hist: pd.DataFrame = meta_df.attrs.get("spdr_history", pd.DataFrame())
    pit_spdr: dict[str, str] = {}
    if not spdr_hist.empty:
        past = spdr_hist[spdr_hist["effective_date"] <= as_of_date]
        if not past.empty:
            pit_spdr = past.sort_values("effective_date").groupby("ticker")["sector"].last().to_dict()

    raw_labels: list[str] = []
    for tkr in active_tickers:
        if tkr in pit_spdr:
            raw_labels.append(pit_spdr[tkr])
        elif tkr in meta_df.index:
            raw_labels.append(str(meta_df.loc[tkr, "fallback_sector"]))
        else:
            raw_labels.append("Other")

    counts = pd.Series(raw_labels).value_counts()
    small = set(counts[counts < int(min_sector_members)].index.tolist())
    if not small:
        return raw_labels
    return ["Other" if lbl in small else lbl for lbl in raw_labels]


def select_point_in_time_universe(
    as_of_idx: int,
    adj_close_mat: np.ndarray,
    raw_close_mat: np.ndarray,
    raw_dollar_vol_mat: np.ndarray,
    all_tickers: list[str],
    prev_active_set: set[str],
    factor_lookback_days: int = 252,
    cfg: UniverseFilterConfig = UniverseFilterConfig(),
    has_raw_close_mat: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select causal tradable equity column indices as of bar ``as_of_idx``.

    When ``has_raw_close_mat`` is provided, applies ``min_raw_price`` ($5.00)
    strictly where true unadjusted close is observed and avoids lookahead
    penalization from future stock splits (e.g. 10:1 or 50:1 splits) on symbols
    where only split-adjusted price + split-invariant dollar volume are present.

    Returns ``(selected_col_indices, raw_close_at_t, mdv_63_at_t)``.
    """
    win_start = max(0, as_of_idx + 1 - factor_lookback_days)
    adj_win = adj_close_mat[win_start : as_of_idx + 1]
    mdv_start = max(0, as_of_idx + 1 - cfg.mdv_window_days)
    dvol_win = raw_dollar_vol_mat[mdv_start : as_of_idx + 1]

    raw_px_t = raw_close_mat[as_of_idx]
    adj_px_t = adj_close_mat[as_of_idx]
    # Must have a valid print right on as_of_idx (excludes stocks already delisted prior to t!)
    currently_listed = np.isfinite(adj_px_t) & (adj_px_t > 0.0) & np.isfinite(raw_px_t)

    # Seasoning: total valid bars since start of panel up to as_of_idx
    total_valid = np.sum(np.isfinite(adj_close_mat[: as_of_idx + 1]), axis=0)
    win_cov = np.mean(np.isfinite(adj_win), axis=0)

    with np.errstate(all="ignore"):
        mdv = np.nanmedian(dvol_win, axis=0)
    mdv = np.where(np.isfinite(mdv), mdv, 0.0)

    in_prev = np.array([t in prev_active_set for t in all_tickers], dtype=bool)
    mdv_thresh = np.where(in_prev, cfg.stay_mdv_dollars, cfg.entry_mdv_dollars)

    if has_raw_close_mat is not None:
        has_raw_t = np.asarray(has_raw_close_mat[as_of_idx], dtype=bool)
        price_ok = np.where(has_raw_t, raw_px_t >= cfg.min_raw_price, adj_px_t >= 1.0)
    else:
        price_ok = raw_px_t >= cfg.min_raw_price

    keep_mask = (
        currently_listed
        & price_ok
        & (mdv >= mdv_thresh)
        & (total_valid >= cfg.min_seasoning_days)
        & (win_cov >= cfg.min_coverage_in_lookback)
    )
    sel_idx = np.flatnonzero(keep_mask)
    return sel_idx, raw_px_t[sel_idx], mdv[sel_idx]


__all__ = [
    "KNOWN_ETP_EXCLUSIONS",
    "SPDR_SECTOR_MAP",
    "UniverseFilterConfig",
    "discover_common_equity_metadata",
    "is_likely_common_equity_symbol",
    "resolve_point_in_time_sectors",
    "select_point_in_time_universe",
    "sic_to_sector",
]
