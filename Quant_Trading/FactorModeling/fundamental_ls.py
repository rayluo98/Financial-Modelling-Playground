"""Fundamental Long/Short & Quantitative Dynamic-Beta Active-Extension Engine.

Implements the three-stage institutional fundamental L/S & personal-account active-extension
architecture layered onto the HRT + Silverstein-Choi RMT factor spine:

  1. **Point-in-Time As-Reported SEC EDGAR Feature Spine (``PitFundamentalsIndex``)**:
       Reconstructs each issuer's causal accounting state strictly from filings satisfying
       ``filed_date < as_of_date`` (at least ``T+1`` post-filing knowledge lag, zero
       restatement overwrite), separating seasonality-matched single-quarter YoY surprises
       (``SUE``, ``SUR``) from annualized cash-flow / profitability / accrual ratios and
       within-SIC2/sector peer standardization.

  2. **Stage-1 Accounting Style Promotion & Soft-RMT Woodbury Active-Extension Solver**:
       Promotes ``MARKET_BETA``, ``STYLE_VALUE``, ``STYLE_PROFITABILITY``,
       ``STYLE_LEVERAGE``, and ``STYLE_ASSET_GROWTH`` (alongside Sectors, Size, Vol,
       Momentum, and 2W Reversal) into Stage-1 ``B_fund`` while keeping Stage-2 ``RMT_STAT``
       and accounting style covariances inside ``Sigma_r`` as a **soft Woodbury quadratic
       risk penalty** rather than hard-eliminating fundamental catalyst alpha.
       Via ``LinearFactorRiskModel.optimal_active_extension_step`` (Lean Theorem 7a),
       decomposes target weights into a 100% long-only, zero-short-borrow Dynamic Beta Core
       ``w_beta = beta_t^* w_mkt`` plus an exact ``Sigma_r``-orthogonal, dollar/beta/sector/
       size/vol-neutral Fundamental L/S Overlay ``w_perp`` (``w_beta^T Sigma_r w_perp = 0``).

  3. **Quantitative Dynamic Beta Lean Controller + 4 Tactical Fundamental Catalysts**:
       - Dynamic Beta Lean ``beta_t^* in [0.25, 1.15]`` combining Moreira-Muir (2017)
         volatility-managed fractional-Kelly sizing, multi-horizon (63d + 252d) time-series
         trend confirmation, and RMT Absorption-Ratio / Grassmannian subspace stress damping.
       - 4 Pre-Committed Fundamental L/S Sleeves (``N_trials = 6`` recorded upfront for DSR):
           * ``sue_pead``: Fresh YoY single-quarter ``SUE + SUR`` + 3d post-filing drift
           * ``quality_value``: Within-SIC2/sector ``OCF/EV + OP/EV + GP/Assets - NetDebt/Assets``
           * ``earnings_peer_lead_lag``: Early-reporter ``SUE/SUR`` diffusion across loading-cosine peers
           * ``accrual_conservatism``: Operating cash conversion ``(OCF - NI)/Assets`` minus asset bloat

Evaluates geometric compounding (``$1.00`` wealth curves, CAGR, Sharpe, Sortino, Max Drawdown),
explicit ``VWAP_{t+1}`` spread costs (``3 bps`` half-spread), ``150 bps/yr`` short-borrow drag on
net short notional, historical T-bill cash / broker margin financing, CPCV ``PBO`` on the
``2020-2024`` development sample, and untouched ``2025-2026`` vaulted final holdout diagnostics.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as sstats

from configLoader import StorageConfig
from FactorModeling.backfill import _load_aligned_panels
from FactorModeling.estimators import (
    HybridStatArbFactorEstimator,
    cross_sectional_standardize,
    ewma_observation_weights,
)
from FactorModeling.hrt_linear_model import LinearFactorRiskModel
from FactorModeling.stability import align_and_score_factors
from FactorModeling.universe import (
    UniverseFilterConfig,
    resolve_point_in_time_sectors,
    select_point_in_time_universe,
)
from FactorModeling.validation import (
    CombinatorialPurgedKFold,
    deflated_sharpe_ratio,
    estimate_pbo,
    ic_decay_profile,
    newey_west_tstat,
)
from ReferentialData.dataLake import FUNDAMENTALS_PIT_COLUMNS, DataLake

logger = logging.getLogger(__name__)

FUND_SLEEVE_NAMES: tuple[str, ...] = (
    "sue_pead",
    "quality_value",
    "earnings_peer_lead_lag",
    "accrual_conservatism",
)

_EPOCH_DATE = dt.date(1970, 1, 1)


def _iso_to_epoch_day(d_str: str) -> int:
    try:
        d = dt.date(int(d_str[0:4]), int(d_str[5:7]), int(d_str[8:10]))
        return (d - _EPOCH_DATE).days
    except Exception:
        return -999_999


def historical_risk_free_rate_annual(trade_date_str: str) -> float:
    """Causal historical U.S. 3M T-Bill / Fed Funds annualized yield schedule (2018-2026)."""
    d = str(trade_date_str)[:10]
    if d < "2020-01-01":
        return 0.0215
    if d < "2020-03-15":
        return 0.0155
    if d < "2022-03-16":
        return 0.0010
    if d < "2022-06-15":
        return 0.0085
    if d < "2022-11-01":
        return 0.0275
    if d < "2023-03-01":
        return 0.0430
    if d < "2024-09-18":
        return 0.0520
    if d < "2025-01-01":
        return 0.0460
    return 0.0410


@dataclass(frozen=True)
class FundamentalActiveExtConfig:
    """Pre-committed configuration for Fundamental L/S + Quantitative Dynamic-Beta Active Extension."""

    model_id: str = "hrt_fundamental_ls_ext"
    bar_load_start_date: str = "2019-01-01"
    oos_start_date: str = "2020-01-01"
    holdout_split_date: str = "2025-01-01"
    end_date: str = "2026-12-31"
    rebalance_every_days: int = 5
    holding_horizon_days: int = 10
    factor_lookback_days: int = 252
    factor_cov_half_life: float = 126.0
    idio_var_half_life: float = 42.0
    half_spread_bps: float = 3.0
    short_borrow_bps_annual: float = 150.0
    margin_spread_bps_annual: float = 75.0
    overlay_gross_leverage: float = 0.80  # 140/40 active extension overlay (+40% long / -40% short)
    overlay_max_single_weight: float = 0.025
    core_max_single_weight: float = 0.055
    core_cap_power: float = 0.75
    overlay_step_eta: float = 0.25  # 2-3 week effective fundamental holding horizon
    beta_min: float = 0.25
    beta_max: float = 1.15
    beta_target_vol_annual: float = 0.16
    beta_smooth_eta: float = 0.65
    conviction_deadzone_z: float = 0.35
    expected_return_ic_scale: float = 0.075
    combiner_half_life_snaps: float = 26.0
    combiner_prior_pseudocount: float = 16.0
    combiner_prior_ir: float = 0.30
    n_precommitted_trials: int = 6  # 4 sleeves + equal-weight composite + purged EB shrinkage active extension
    top_spectrum_ranks: int = 40
    corporate_action_jump_cap: float = 0.65
    min_universe_size: int = 15
    store_loadings: bool = True


@dataclass(frozen=True)
class DynamicBetaDecision:
    """Causal diagnostics of the Quantitative Dynamic Beta Lean Controller at rebalance ``t``."""

    beta_target: float
    beta_raw: float
    vol_scale: float
    trend_mult: float
    rmt_stress_damper: float
    mkt_vol_21d_ann: float
    mkt_vol_63d_ann: float
    trend_zscore: float


@dataclass
class PitAccountingCrossSection:
    """Point-in-time cross-sectional accounting state strictly from ``filed_date < as_of_date``."""

    has_filing: np.ndarray
    filing_epoch_day: np.ndarray
    days_since_filing: np.ndarray
    book_to_market: np.ndarray
    ocf_to_ev: np.ndarray
    op_inc_to_ev: np.ndarray
    gp_to_assets: np.ndarray
    op_inc_to_assets: np.ndarray
    net_debt_to_assets: np.ndarray
    accruals_cash_conv: np.ndarray  # (OCF_ann - NetIncome_ann) / TotalAssets
    asset_growth_yoy: np.ndarray
    sue_score: np.ndarray
    sur_score: np.ndarray
    shares_diluted: np.ndarray


@dataclass
class _TickerFilingTimeline:
    """Precomputed causal accounting snapshots at each distinct ``filed_date`` of a single issuer."""

    filing_days: np.ndarray  # shape (M,), strictly ascending int32 epoch days
    state_mat: np.ndarray  # shape (M, 15) float64 causal accounting state after each filing_day


# Column indices in _TickerFilingTimeline.state_mat:
# 0: rev_ann, 1: gp_ann, 2: op_ann, 3: ni_ann, 4: ocf_ann, 5: capex_ann,
# 6: total_assets, 7: total_equity, 8: total_debt, 9: cash_and_sti, 10: shares_diluted,
# 11: asset_growth_yoy, 12: delta_ni, 13: std_delta_ni, 14: delta_rev_norm


class PitFundamentalsIndex:
    """High-speed zero-leakage point-in-time SEC EDGAR accounting state index.

    Precomputes each issuer's cumulative as-reported state across its distinct
    ``filed_date`` milestones. Querying ``extract_cross_section(as_of_date, ...)`` uses
    ``np.searchsorted(filing_days, as_of_day, side='left') - 1``, guaranteeing that ONLY
    filings strictly satisfying ``filed_date < as_of_date`` (at least T+1 post-filing
    knowledge lag) are ever observable.
    """

    def __init__(self, pit_df: pd.DataFrame, max_filing_staleness_days: int = 420) -> None:
        self.max_filing_staleness_days = int(max_filing_staleness_days)
        self._timelines: dict[str, _TickerFilingTimeline] = {}
        if pit_df is not None and not pit_df.empty:
            self._build(pit_df)

    @property
    def n_issuers(self) -> int:
        return len(self._timelines)

    def _build(self, pit_df: pd.DataFrame) -> None:
        req_cols = [
            "ticker",
            "filed_date",
            "period_end",
            "revenue_qtr",
            "gross_profit_qtr",
            "operating_income_qtr",
            "net_income_qtr",
            "revenue_ann",
            "gross_profit_ann",
            "operating_income_ann",
            "net_income_ann",
            "ocf_ann",
            "capex_ann",
            "total_assets",
            "total_equity",
            "total_debt",
            "cash_and_sti",
            "shares_diluted",
        ]
        work = pit_df.copy()
        for col in req_cols:
            if col not in work.columns:
                work[col] = np.nan

        work["ticker"] = work["ticker"].astype(str).str.strip().str.upper()
        work = work.sort_values(["ticker", "filed_date", "period_end"], kind="mergesort")

        num_cols = req_cols[3:]
        num_mat_all = work[num_cols].to_numpy(dtype=np.float64)
        f_strs = work["filed_date"].astype(str).tolist()
        e_strs = work["period_end"].astype(str).tolist()
        f_days_all = np.array([_iso_to_epoch_day(s) for s in f_strs], dtype=np.int32)
        e_days_all = np.array([_iso_to_epoch_day(s) for s in e_strs], dtype=np.int32)
        t_arr = work["ticker"].to_numpy(dtype=object)

        if len(t_arr) == 0:
            return

        # Group contiguous ticker slices
        change_pos = np.flatnonzero(np.r_[True, t_arr[1:] != t_arr[:-1], True])
        for g_idx in range(len(change_pos) - 1):
            lo = int(change_pos[g_idx])
            hi = int(change_pos[g_idx + 1])
            tkr = str(t_arr[lo])
            tl = self._build_single_ticker(
                f_days=f_days_all[lo:hi],
                e_days=e_days_all[lo:hi],
                vals=num_mat_all[lo:hi],
            )
            if tl is not None:
                self._timelines[tkr] = tl

    @staticmethod
    def _build_single_ticker(
        f_days: np.ndarray,
        e_days: np.ndarray,
        vals: np.ndarray,
    ) -> Optional[_TickerFilingTimeline]:
        valid = (f_days > -900_000) & (e_days > -900_000)
        if not np.any(valid):
            return None
        f_d = f_days[valid]
        e_d = e_days[valid]
        v_m = vals[valid]

        # Boundaries of distinct filed_date milestones
        f_bounds = np.flatnonzero(np.r_[True, f_d[1:] != f_d[:-1], True])
        m_filings = len(f_bounds) - 1
        out_f_days: list[int] = []
        out_states: list[np.ndarray] = []

        # Cumulative causal map: period_end_day -> float64[15]
        # [0..3]: rev_q, gp_q, op_q, ni_q
        # [4..9]: rev_a, gp_a, op_a, ni_a, ocf_a, capex_a
        # [10..14]: assets, equity, debt, cash, shares
        period_map: dict[int, np.ndarray] = {}

        for k in range(m_filings):
            s0 = int(f_bounds[k])
            s1 = int(f_bounds[k + 1])
            cur_f_day = int(f_d[s0])

            for r_i in range(s0, s1):
                ed = int(e_d[r_i])
                row_v = v_m[r_i]
                prev_v = period_map.get(ed)
                if prev_v is None:
                    period_map[ed] = row_v.copy()
                else:
                    fin = np.isfinite(row_v)
                    prev_v[fin] = row_v[fin]

            sorted_ends = sorted(period_map.keys())
            # Identify latest substantive period_end (must not post-date cur_f_day + 10)
            substantive_ends = [
                ed
                for ed in sorted_ends
                if ed <= cur_f_day + 10
                and (
                    np.isfinite(period_map[ed][10])  # assets
                    or np.isfinite(period_map[ed][11])  # equity
                    or np.isfinite(period_map[ed][4])  # rev_ann
                    or np.isfinite(period_map[ed][8])  # ocf_ann
                )
            ]
            if not substantive_ends:
                continue

            latest_end = substantive_ends[-1]
            latest_vec = period_map[latest_end].copy()
            # Allow 1-quarter carry-forward (<= 120d) for optional sub-tags omitted on a 10-Q
            if len(substantive_ends) >= 2:
                prev_end = substantive_ends[-2]
                if 0 < (latest_end - prev_end) <= 125:
                    prev_vec = period_map[prev_end]
                    miss = ~np.isfinite(latest_vec[4:])
                    if np.any(miss):
                        latest_vec[4:][miss] = prev_vec[4:][miss]

            # YoY Asset Growth: match period_end closest to latest_end - 365 in [300, 430]d
            assets_now = latest_vec[10]
            ag_yoy = np.nan
            if np.isfinite(assets_now) and assets_now > 0.0:
                best_gap = 9999
                assets_yoy_base = np.nan
                for ed in substantive_ends[:-1]:
                    diff_d = latest_end - ed
                    if 300 <= diff_d <= 430 and np.isfinite(period_map[ed][10]) and period_map[ed][10] > 0.0:
                        gap = abs(diff_d - 365)
                        if gap < best_gap:
                            best_gap = gap
                            assets_yoy_base = float(period_map[ed][10])
                if np.isfinite(assets_yoy_base) and assets_yoy_base > 0.0:
                    ag_yoy = (float(assets_now) - assets_yoy_base) / assets_yoy_base

            # Seasonality-matched YoY single-quarter SUE & SUR differences
            # Use single-quarter ni_qtr (col 3) / rev_qtr (col 0), falling back to YoY *_ann / 4 if needed
            ni_diffs: list[tuple[int, float]] = []
            rev_diffs: list[tuple[int, float]] = []
            for idx_e, ed in enumerate(sorted_ends):
                if ed > latest_end:
                    break
                vec_e = period_map[ed]
                ni_q = vec_e[3] if np.isfinite(vec_e[3]) else (0.25 * vec_e[7] if np.isfinite(vec_e[7]) else np.nan)
                rv_q = vec_e[0] if np.isfinite(vec_e[0]) else (0.25 * vec_e[4] if np.isfinite(vec_e[4]) else np.nan)
                if not (np.isfinite(ni_q) or np.isfinite(rv_q)):
                    continue
                # Find year-ago quarter in [330, 400] days
                best_q4_ed: Optional[int] = None
                best_q4_gap = 9999
                for prev_ed in sorted_ends[:idx_e]:
                    dd = ed - prev_ed
                    if 330 <= dd <= 400:
                        gp = abs(dd - 365)
                        if gp < best_q4_gap:
                            best_q4_gap = gp
                            best_q4_ed = prev_ed
                if best_q4_ed is None:
                    continue
                vec_p = period_map[best_q4_ed]
                ni_pq = vec_p[3] if np.isfinite(vec_p[3]) else (0.25 * vec_p[7] if np.isfinite(vec_p[7]) else np.nan)
                rv_pq = vec_p[0] if np.isfinite(vec_p[0]) else (0.25 * vec_p[4] if np.isfinite(vec_p[4]) else np.nan)
                if np.isfinite(ni_q) and np.isfinite(ni_pq):
                    ni_diffs.append((ed, float(ni_q - ni_pq)))
                if np.isfinite(rv_q) and np.isfinite(rv_pq):
                    rev_diffs.append((ed, float(rv_q - rv_pq)))

            delta_ni = np.nan
            std_ni = np.nan
            if ni_diffs and (latest_end - ni_diffs[-1][0]) <= 115:
                delta_ni = ni_diffs[-1][1]
                recent_ni = [v for _, v in ni_diffs[-8:]]
                if len(recent_ni) >= 3:
                    std_ni = float(np.std(recent_ni, ddof=1))

            delta_rev_norm = np.nan
            if rev_diffs and (latest_end - rev_diffs[-1][0]) <= 115:
                d_rv = rev_diffs[-1][1]
                recent_rv = [v for _, v in rev_diffs[-8:]]
                std_rv = float(np.std(recent_rv, ddof=1)) if len(recent_rv) >= 3 else 0.0
                base_scale = max(
                    std_rv,
                    0.015 * float(assets_now) if (np.isfinite(assets_now) and assets_now > 0.0) else 0.0,
                    0.02 * abs(float(latest_vec[4])) if np.isfinite(latest_vec[4]) else 1.0,
                )
                delta_rev_norm = d_rv / max(base_scale, 1.0)

            state = np.array(
                [
                    latest_vec[4],   # 0: rev_ann
                    latest_vec[5],   # 1: gp_ann
                    latest_vec[6],   # 2: op_ann
                    latest_vec[7],   # 3: ni_ann
                    latest_vec[8],   # 4: ocf_ann
                    latest_vec[9],   # 5: capex_ann
                    latest_vec[10],  # 6: total_assets
                    latest_vec[11],  # 7: total_equity
                    latest_vec[12],  # 8: total_debt
                    latest_vec[13],  # 9: cash_and_sti
                    latest_vec[14],  # 10: shares_diluted
                    ag_yoy,          # 11: asset_growth_yoy
                    delta_ni,        # 12: delta_ni
                    std_ni,          # 13: std_delta_ni
                    delta_rev_norm,  # 14: delta_rev_norm
                ],
                dtype=np.float64,
            )
            out_f_days.append(cur_f_day)
            out_states.append(state)

        if not out_f_days:
            return None
        return _TickerFilingTimeline(
            filing_days=np.asarray(out_f_days, dtype=np.int32),
            state_mat=np.vstack(out_states),
        )

    def extract_cross_section(
        self,
        as_of_date: str,
        tickers: list[str],
        market_caps: np.ndarray,
    ) -> PitAccountingCrossSection:
        """Extract causal cross-sectional accounting features strictly satisfying ``filed_date < as_of_date``."""
        n = len(tickers)
        as_of_day = _iso_to_epoch_day(as_of_date)
        mc = np.maximum(np.asarray(market_caps, dtype=np.float64), 1.0)

        has_f = np.zeros(n, dtype=bool)
        f_epoch = np.full(n, -1, dtype=np.int32)
        age_days = np.full(n, np.nan, dtype=np.float64)
        bm = np.full(n, np.nan, dtype=np.float64)
        ocf_ev = np.full(n, np.nan, dtype=np.float64)
        op_ev = np.full(n, np.nan, dtype=np.float64)
        gp_a = np.full(n, np.nan, dtype=np.float64)
        op_a = np.full(n, np.nan, dtype=np.float64)
        nd_a = np.full(n, np.nan, dtype=np.float64)
        accr = np.full(n, np.nan, dtype=np.float64)
        ag = np.full(n, np.nan, dtype=np.float64)
        sue = np.full(n, np.nan, dtype=np.float64)
        sur = np.full(n, np.nan, dtype=np.float64)
        sh_dil = np.full(n, np.nan, dtype=np.float64)

        for i, tkr in enumerate(tickers):
            tl = self._timelines.get(tkr)
            if tl is None:
                continue
            # STRICT < as_of_day (side="left") guarantees T+1 post-filing causality!
            pos = int(np.searchsorted(tl.filing_days, as_of_day, side="left")) - 1
            if pos < 0:
                continue
            f_day = int(tl.filing_days[pos])
            lag = as_of_day - f_day
            if lag > self.max_filing_staleness_days:
                continue

            st = tl.state_mat[pos]
            has_f[i] = True
            f_epoch[i] = f_day
            age_days[i] = float(lag)
            sh_dil[i] = st[10]

            assets = st[6]
            equity = st[7]
            debt = st[8] if np.isfinite(st[8]) else (0.0 if np.isfinite(assets) else np.nan)
            cash = st[9] if np.isfinite(st[9]) else (0.0 if np.isfinite(assets) else np.nan)
            mcap_i = float(mc[i])
            ev_i = max(
                mcap_i + (float(debt) if np.isfinite(debt) else 0.0) - (float(cash) if np.isfinite(cash) else 0.0),
                0.25 * mcap_i,
            )

            if np.isfinite(equity):
                bm[i] = float(equity) / mcap_i
            if np.isfinite(st[4]):
                ocf_ev[i] = float(st[4]) / ev_i
            if np.isfinite(st[2]):
                op_ev[i] = float(st[2]) / ev_i

            if np.isfinite(assets) and assets > 0.0:
                inv_a = 1.0 / float(assets)
                if np.isfinite(st[1]):
                    gp_a[i] = float(st[1]) * inv_a
                elif np.isfinite(st[2]):
                    # Financial / service issuers without explicit CostOfRevenue tag
                    gp_a[i] = float(st[2]) * inv_a
                if np.isfinite(st[2]):
                    op_a[i] = float(st[2]) * inv_a
                if np.isfinite(debt) and np.isfinite(cash):
                    nd_a[i] = (float(debt) - float(cash)) * inv_a
                if np.isfinite(st[4]) and np.isfinite(st[3]):
                    # Cash conversion minus accounting accruals: (OCF - NetIncome) / Assets
                    accr[i] = (float(st[4]) - float(st[3])) * inv_a

            ag[i] = st[11]

            if np.isfinite(st[12]):
                std_hist = float(st[13]) if np.isfinite(st[13]) else 0.0
                asset_floor = 0.005 * float(assets) if (np.isfinite(assets) and assets > 0.0) else 0.0
                denom_ni = max(std_hist, 0.0075 * mcap_i, asset_floor, 1.0)
                sue[i] = float(st[12]) / denom_ni

            if np.isfinite(st[14]):
                sur[i] = float(st[14])

        return PitAccountingCrossSection(
            has_filing=has_f,
            filing_epoch_day=f_epoch,
            days_since_filing=age_days,
            book_to_market=bm,
            ocf_to_ev=ocf_ev,
            op_inc_to_ev=op_ev,
            gp_to_assets=gp_a,
            op_inc_to_assets=op_a,
            net_debt_to_assets=nd_a,
            accruals_cash_conv=accr,
            asset_growth_yoy=ag,
            sue_score=sue,
            sur_score=sur,
            shares_diluted=sh_dil,
        )


def within_group_standardize(
    raw_values: np.ndarray,
    primary_groups: list[str],
    fallback_groups: list[str],
    min_group_size: int = 8,
    cap_z: float = 3.5,
) -> np.ndarray:
    """Winsorized MAD z-score within 2-digit SIC peer buckets, falling back to Sector then Universe."""
    x = np.asarray(raw_values, dtype=np.float64)
    n = x.size
    if n == 0 or np.sum(np.isfinite(x)) < 5:
        return np.zeros(n, dtype=np.float64)

    # Determine effective group label per stock (use primary_group if >= min_group_size finite members)
    prim_counts: dict[str, int] = {}
    for idx, g in enumerate(primary_groups):
        if g and np.isfinite(x[idx]):
            prim_counts[g] = prim_counts.get(g, 0) + 1

    eff_groups = [
        primary_groups[i] if (primary_groups[i] and prim_counts.get(primary_groups[i], 0) >= min_group_size)
        else fallback_groups[i]
        for i in range(n)
    ]

    z_out = np.zeros(n, dtype=np.float64)
    buckets: dict[str, list[int]] = {}
    for i, g in enumerate(eff_groups):
        buckets.setdefault(g, []).append(i)

    global_z = cross_sectional_standardize(x, cap_z=cap_z)
    for g, idxs in buckets.items():
        arr_idx = np.asarray(idxs, dtype=np.int64)
        vals_g = x[arr_idx]
        fin_g = np.isfinite(vals_g)
        if int(np.sum(fin_g)) < 4:
            z_out[arr_idx] = np.where(fin_g, global_z[arr_idx], 0.0)
            continue
        med = float(np.nanmedian(vals_g))
        mad = float(np.nanmedian(np.abs(vals_g - med)))
        scale = 1.4826 * mad if mad > 1e-12 else float(np.nanstd(vals_g))
        if not np.isfinite(scale) or scale <= 1e-12:
            z_out[arr_idx] = 0.0
            continue
        zg = np.where(fin_g, (vals_g - med) / scale, 0.0)
        z_out[arr_idx] = np.clip(zg, -cap_z, cap_z)

    return cross_sectional_standardize(z_out, cap_z=cap_z)


def build_damped_market_weights(
    market_caps: np.ndarray,
    cap_power: float = 0.75,
    max_weight: float = 0.055,
) -> np.ndarray:
    """Build 100% long-only, concentration-capped market core weights ``sum(w) = 1, w >= 0``."""
    mc = np.maximum(np.where(np.isfinite(market_caps), market_caps, 1e6), 1e6)
    raw = np.power(mc, float(cap_power))
    w = raw / float(np.sum(raw))
    cap = max(float(max_weight), 1.5 / max(1, mc.size))
    for _ in range(6):
        over = w > cap
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - cap))
        w[over] = cap
        under = ~over
        if not np.any(under) or float(np.sum(w[under])) <= 1e-15:
            break
        w[under] += excess * (w[under] / float(np.sum(w[under])))
    return w / max(float(np.sum(w)), 1e-15)


def estimate_vasicek_market_betas(
    returns_window: np.ndarray,
    mkt_weights: np.ndarray,
    half_life_days: float = 63.0,
    prior_shrinkage: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate causal EWMA market betas (Vasicek-shrunk toward 1.0) and market return series."""
    r_clean = np.where(np.isfinite(returns_window), returns_window, 0.0)
    t_obs, n_assets = r_clean.shape
    r_mkt = r_clean @ mkt_weights  # (T,)
    w = ewma_observation_weights(t_obs, half_life_days)
    mu_m = float(np.sum(w * r_mkt))
    dm = r_mkt - mu_m
    var_m = float(np.sum(w * dm * dm))
    if var_m <= 1e-14:
        return np.ones(n_assets, dtype=np.float64), r_mkt

    mu_i = np.sum(r_clean * w[:, None], axis=0)
    cov_im = np.sum((r_clean - mu_i[None, :]) * (w * dm)[:, None], axis=0)
    beta_raw = cov_im / var_m
    beta_shrunk = (1.0 - float(prior_shrinkage)) * beta_raw + float(prior_shrinkage) * 1.0
    beta_clipped = np.clip(beta_shrunk, 0.25, 2.50)
    # Normalize weighted average beta wrt mkt_weights to exact 1.0
    port_b = float(np.dot(mkt_weights, beta_clipped))
    if port_b > 1e-8:
        beta_clipped = beta_clipped / port_b
    return beta_clipped, r_mkt


def build_fundamental_stage1_loadings(
    returns_window: np.ndarray,
    market_caps: np.ndarray,
    sector_labels: list[str],
    sic2_labels: list[str],
    acct: PitAccountingCrossSection,
    market_betas: np.ndarray,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build Stage-1 Fundamental + Accounting Style loadings ``B_fund`` AND hard overlay constraints ``C_hard``.

    Stage-1 ``B_fund`` includes:
      - One-hot Sectors ``SEC_*`` (spanning ``1_N``)
      - ``STYLE_BETA``, ``STYLE_LOG_SIZE``, ``STYLE_VOL_21D``, ``STYLE_MOM_MED``, ``STYLE_REV_2W``
      - Promoted SEC EDGAR Accounting Styles:
          ``STYLE_VALUE``, ``STYLE_PROFITABILITY``, ``STYLE_LEVERAGE``, ``STYLE_ASSET_GROWTH``

    ``C_hard`` (used for active-extension overlay neutrality ``C_hard^T w_perp = 0``) enforces
    exact zero net dollar exposure, zero economic market beta, zero sector drift, and zero
    size/volatility drift, while leaving the 4 accounting styles and Stage-2 ``RMT_STAT`` inside
    ``Sigma_r`` as soft Woodbury covariance risk penalties!
    """
    r_clean = np.where(np.isfinite(returns_window), returns_window, 0.0)
    t_obs, n_assets = r_clean.shape

    cols: list[np.ndarray] = []
    names: list[str] = []
    hard_cols: list[np.ndarray] = [
        np.ones(n_assets, dtype=np.float64),
        np.asarray(market_betas, dtype=np.float64),
    ]

    unique_secs = sorted(set(sector_labels))
    for sec in unique_secs:
        sec_col = np.array([1.0 if s == sec else 0.0 for s in sector_labels], dtype=np.float64)
        cols.append(sec_col)
        names.append(f"SEC_{sec}")
        hard_cols.append(sec_col)

    z_beta = cross_sectional_standardize(market_betas)
    cols.append(z_beta)
    names.append("STYLE_BETA")

    z_size = cross_sectional_standardize(np.log(np.maximum(market_caps, 1.0)))
    cols.append(z_size)
    names.append("STYLE_LOG_SIZE")
    hard_cols.append(z_size)

    z_vol = cross_sectional_standardize(np.std(r_clean[-min(21, t_obs) :], axis=0))
    cols.append(z_vol)
    names.append("STYLE_VOL_21D")
    hard_cols.append(z_vol)

    if t_obs >= 30:
        mom_start = max(0, t_obs - 126)
        z_mom = cross_sectional_standardize(np.sum(r_clean[mom_start : t_obs - 10], axis=0))
        cols.append(z_mom)
        names.append("STYLE_MOM_MED")

    z_rev = cross_sectional_standardize(np.sum(r_clean[-min(10, t_obs) :], axis=0))
    cols.append(z_rev)
    names.append("STYLE_REV_2W")

    # Promoted Point-in-Time SEC EDGAR Accounting Style Loadings (omit degenerate zero-variance columns)
    z_bm = within_group_standardize(acct.book_to_market, sic2_labels, sector_labels)
    z_ocf_ev = within_group_standardize(acct.ocf_to_ev, sic2_labels, sector_labels)
    z_op_ev = within_group_standardize(acct.op_inc_to_ev, sic2_labels, sector_labels)
    z_val = cross_sectional_standardize(0.30 * z_bm + 0.40 * z_ocf_ev + 0.30 * z_op_ev)
    if float(np.std(z_val)) > 1e-6:
        cols.append(z_val)
        names.append("STYLE_VALUE")

    z_gp_a = within_group_standardize(acct.gp_to_assets, sic2_labels, sector_labels)
    z_op_a = within_group_standardize(acct.op_inc_to_assets, sic2_labels, sector_labels)
    z_prof = cross_sectional_standardize(0.60 * z_gp_a + 0.40 * z_op_a)
    if float(np.std(z_prof)) > 1e-6:
        cols.append(z_prof)
        names.append("STYLE_PROFITABILITY")

    z_lev = within_group_standardize(acct.net_debt_to_assets, sic2_labels, sector_labels)
    if float(np.std(z_lev)) > 1e-6:
        cols.append(z_lev)
        names.append("STYLE_LEVERAGE")

    z_ag = within_group_standardize(acct.asset_growth_yoy, sic2_labels, sector_labels)
    if float(np.std(z_ag)) > 1e-6:
        cols.append(z_ag)
        names.append("STYLE_ASSET_GROWTH")

    return np.column_stack(cols), names, np.column_stack(hard_cols)


def compute_dynamic_beta_target(
    mkt_returns_window: np.ndarray,
    rf_annual: float,
    top1_var_share: float,
    subspace_min_cosine: float,
    prev_beta_target: float,
    cfg: FundamentalActiveExtConfig,
) -> DynamicBetaDecision:
    """Quantitative Dynamic Beta Lean Controller ``beta_t^* in [cfg.beta_min, cfg.beta_max]``.

    Combines three causal risk-adjusted state variables:
      1. Moreira & Muir (JF 2017) inverse-volatility fractional-Kelly scaling around ``16%`` target vol.
      2. Multi-horizon (63d + 252d) volatility-normalized excess market trend logistic confirmation.
      3. RMT Absorption Ratio (``top1_var_share``) & Grassmannian subspace break stress damper.
    """
    r_m = np.asarray(mkt_returns_window, dtype=np.float64)
    r_m = r_m[np.isfinite(r_m)]
    if r_m.size < 25:
        return DynamicBetaDecision(
            beta_target=1.0,
            beta_raw=1.0,
            vol_scale=1.0,
            trend_mult=1.0,
            rmt_stress_damper=1.0,
            mkt_vol_21d_ann=cfg.beta_target_vol_annual,
            mkt_vol_63d_ann=cfg.beta_target_vol_annual,
            trend_zscore=0.0,
        )

    vol_21 = float(np.std(r_m[-21:], ddof=1) * np.sqrt(252.0))
    vol_63 = float(np.std(r_m[-min(63, r_m.size) :], ddof=1) * np.sqrt(252.0))
    vol_252 = float(np.std(r_m[-min(252, r_m.size) :], ddof=1) * np.sqrt(252.0))
    vol_blend = max(0.08, 0.65 * vol_21 + 0.35 * vol_63)
    vol_scale = float(np.clip(cfg.beta_target_vol_annual / vol_blend, 0.35, 1.25))

    rf_daily = float(rf_annual) / 252.0
    ex_m = r_m - rf_daily
    n252 = min(252, ex_m.size)
    n63 = min(63, ex_m.size)
    z_252 = float(np.sum(ex_m[-n252:])) / max(vol_252 * np.sqrt(n252 / 252.0), 0.04)
    z_63 = float(np.sum(ex_m[-n63:])) / max(vol_63 * np.sqrt(n63 / 252.0), 0.03)
    trend_z = float(np.clip(0.55 * z_252 + 0.45 * z_63, -3.5, 3.5))
    # Smooth logistic modulation in (0.42, 1.15); equals ~0.86 at z=0.4 (normal positive ERP)
    trend_mult = float(0.42 + 0.73 / (1.0 + np.exp(-1.10 * trend_z)))

    rmt_excess = max(0.0, float(top1_var_share) - 0.36) if np.isfinite(top1_var_share) else 0.0
    subspace_break = (
        max(0.0, 0.38 - float(subspace_min_cosine))
        if np.isfinite(subspace_min_cosine)
        else 0.0
    )
    rmt_damper = float(np.clip(1.0 - 0.90 * rmt_excess - 0.35 * subspace_break, 0.58, 1.00))

    beta_raw = float(np.clip(vol_scale * trend_mult * rmt_damper, cfg.beta_min, cfg.beta_max))
    eta = float(np.clip(cfg.beta_smooth_eta, 0.05, 1.0))
    beta_smoothed = float(
        np.clip(eta * beta_raw + (1.0 - eta) * float(prev_beta_target), cfg.beta_min, cfg.beta_max)
    )

    return DynamicBetaDecision(
        beta_target=beta_smoothed,
        beta_raw=beta_raw,
        vol_scale=vol_scale,
        trend_mult=trend_mult,
        rmt_stress_damper=rmt_damper,
        mkt_vol_21d_ann=vol_21,
        mkt_vol_63d_ann=vol_63,
        trend_zscore=trend_z,
    )


def _neutralize_signal_to_hard_controls(
    raw_score: np.ndarray,
    hard_controls_c: np.ndarray,
    inv_idio_var: np.ndarray,
    deadzone_z: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """Winsorize, GLS-orthogonalize against hard neutral controls (1, Beta, Sectors, Size, Vol), and unit-scale."""
    s = np.asarray(raw_score, dtype=np.float64)
    fin = np.isfinite(s)
    if int(np.sum(fin)) < 8 or float(np.nanstd(s[fin])) <= 1e-12:
        return np.zeros(s.size, dtype=np.float64), False

    z = cross_sectional_standardize(np.where(fin, s, 0.0), cap_z=3.5)
    # Precision-weighted projection orthogonal to hard_controls_c
    u_svd, s_svd, _ = np.linalg.svd(hard_controls_c, full_matrices=False)
    keep = s_svd > (1e-10 * max(1.0, float(np.max(s_svd))))
    if np.any(keep):
        q_c = u_svd[:, keep]
        wq = q_c * inv_idio_var[:, None]
        gram = q_c.T @ wq + 1e-12 * np.eye(q_c.shape[1])
        coef = np.linalg.solve(gram, wq.T @ z)
        z = z - q_c @ coef

    std_pre = float(np.std(z))
    if std_pre <= 1e-12:
        return np.zeros(s.size, dtype=np.float64), False
    z = z / std_pre
    if deadzone_z > 0.0:
        z = np.sign(z) * np.maximum(0.0, np.abs(z) - float(deadzone_z))
    std_post = float(np.std(z))
    if std_post <= 1e-12:
        return np.zeros(s.size, dtype=np.float64), False
    return z / std_post, True


def compute_tactical_fundamental_sleeves(
    as_of_date: str,
    returns_window: np.ndarray,
    model: LinearFactorRiskModel,
    acct: PitAccountingCrossSection,
    sector_labels: list[str],
    sic2_labels: list[str],
    hard_controls_c: np.ndarray,
    deadzone_z: float = 0.35,
    peer_top_k: int = 15,
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """Compute the 4 pre-committed tactical fundamental L/S sleeves."""
    n = model.n_assets
    r_clean = np.where(np.isfinite(returns_window), returns_window, 0.0)
    t_obs = r_clean.shape[0]
    as_of_day = _iso_to_epoch_day(as_of_date)

    # 1. SUE / SUR Post-Earnings Announcement Drift (fresh filings 1..60 calendar days old)
    z_sue = within_group_standardize(acct.sue_score, sic2_labels, sector_labels)
    z_sur = within_group_standardize(acct.sur_score, sic2_labels, sector_labels)
    age = acct.days_since_filing
    fresh_mask = acct.has_filing & np.isfinite(age) & (age >= 1.0) & (age <= 65.0)
    fresh_decay = np.where(fresh_mask, np.exp(-np.maximum(age, 1.0) / 28.0), 0.0)

    # Post-filing 3-day announcement reaction confirmation (strictly <= t)
    ann_drift = np.zeros(n, dtype=np.float64)
    idio_vol = np.sqrt(np.maximum(model.idio_var, 1e-10))
    for i in np.flatnonzero(fresh_mask):
        cal_lag = int(as_of_day - int(acct.filing_epoch_day[i]))
        approx_bday_lag = max(1, min(t_obs - 1, int(round(cal_lag * 5.0 / 7.0))))
        lo_b = max(0, t_obs - approx_bday_lag)
        hi_b = min(t_obs, lo_b + 3)
        if hi_b > lo_b:
            ann_drift[i] = float(np.sum(r_clean[lo_b:hi_b, i])) / idio_vol[i]
    z_ann = cross_sectional_standardize(ann_drift)
    raw_pead = fresh_decay * (0.50 * z_sue + 0.35 * z_sur + 0.15 * z_ann)

    # 2. Intra-Industry Cash-Flow Quality-Value
    z_ocf_ev = within_group_standardize(acct.ocf_to_ev, sic2_labels, sector_labels)
    z_op_ev = within_group_standardize(acct.op_inc_to_ev, sic2_labels, sector_labels)
    z_bm = within_group_standardize(acct.book_to_market, sic2_labels, sector_labels)
    z_gp_a = within_group_standardize(acct.gp_to_assets, sic2_labels, sector_labels)
    z_nd_a = within_group_standardize(acct.net_debt_to_assets, sic2_labels, sector_labels)
    raw_qv = np.where(
        acct.has_filing,
        0.32 * z_ocf_ev + 0.18 * z_op_ev + 0.10 * z_bm + 0.40 * z_gp_a - 0.15 * z_nd_a,
        np.nan,
    )

    # 3. Early-Reporter Intra-Cluster Earnings Spillover (zero-diagonal loading-cosine graph)
    raw_peer_earn = np.zeros(n, dtype=np.float64)
    if n >= 8 and model.n_factors >= 2:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (model.factor_cov + model.factor_cov.T))
        sqrt_cov = (eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]) @ eigvecs.T
        b_risk = model.loadings @ sqrt_cov
        norms = np.linalg.norm(b_risk, axis=1, keepdims=True)
        v_rows = norms[:, 0] > 1e-12
        if int(np.sum(v_rows)) >= 8:
            b_unit = np.zeros_like(b_risk)
            b_unit[v_rows] = b_risk[v_rows] / norms[v_rows]
            cos_mat = b_unit @ b_unit.T
            np.fill_diagonal(cos_mat, -1.0)
            k_eff = min(int(peer_top_k), max(3, n // 10), n - 1)
            part_idx = np.argpartition(cos_mat, -k_eff, axis=1)[:, -k_eff:]
            rows_idx = np.arange(n)[:, None]
            top_c = np.maximum(0.0, cos_mat[rows_idx, part_idx])
            w_top = top_c * top_c
            adj = np.zeros((n, n), dtype=np.float64)
            adj[rows_idx, part_idx] = w_top
            r_sums = np.sum(adj, axis=1, keepdims=True)
            has_p = r_sums[:, 0] > 1e-12
            adj[has_p] = adj[has_p] / r_sums[has_p]

            early_fresh = np.where(
                acct.has_filing & np.isfinite(age) & (age >= 1.0) & (age <= 35.0),
                np.exp(-np.maximum(age, 1.0) / 18.0) * (0.55 * z_sue + 0.45 * z_sur),
                0.0,
            )
            # Attenuate on stocks that JUST reported themselves; emphasize pre-announcement followers
            pre_ann_mult = np.where(
                acct.has_filing & np.isfinite(age),
                1.0 - 0.65 * np.exp(-np.maximum(age, 0.0) / 16.0),
                1.0,
            )
            raw_peer_earn = (adj @ early_fresh) * pre_ann_mult

    # 4. Operating Cash Conversion vs. Accounting Accruals & Asset Bloat
    z_accr = within_group_standardize(acct.accruals_cash_conv, sic2_labels, sector_labels)
    z_ag = within_group_standardize(acct.asset_growth_yoy, sic2_labels, sector_labels)
    raw_accr = np.where(acct.has_filing, 0.65 * z_accr - 0.35 * z_ag, np.nan)

    raw_map = {
        "sue_pead": raw_pead,
        "quality_value": raw_qv,
        "earnings_peer_lead_lag": raw_peer_earn,
        "accrual_conservatism": raw_accr,
    }
    orth_z: dict[str, np.ndarray] = {}
    active_map: dict[str, bool] = {}
    for s_name in FUND_SLEEVE_NAMES:
        dz = deadzone_z * 0.5 if s_name == "sue_pead" else deadzone_z
        z_s, ok_s = _neutralize_signal_to_hard_controls(
            raw_map[s_name], hard_controls_c, model.inv_idio_var, deadzone_z=dz
        )
        orth_z[s_name] = z_s
        active_map[s_name] = ok_s

    return orth_z, active_map


@dataclass
class _PendingFundForecast:
    as_of_idx: int
    eval_entry_idx: int
    eval_exit_idx: int
    sel_idx: np.ndarray
    sleeve_z: dict[str, np.ndarray]
    sleeve_active: dict[str, bool]


class PurgedFundamentalCombiner:
    """Strictly causal Purged Empirical-Bayes Rank-IC-IR combiner for the 4 fundamental sleeves."""

    def __init__(self, cfg: FundamentalActiveExtConfig) -> None:
        self.cfg = cfg
        self._pending: list[_PendingFundForecast] = []
        self._ic_history: dict[str, list[float]] = {s: [] for s in FUND_SLEEVE_NAMES}

    def ingest_matured(self, current_idx: int, exec_prices_mat: np.ndarray) -> None:
        still_waiting: list[_PendingFundForecast] = []
        t_max = exec_prices_mat.shape[0]
        for item in self._pending:
            if item.eval_exit_idx <= current_idx and item.eval_exit_idx < t_max:
                p_in = exec_prices_mat[item.eval_entry_idx, item.sel_idx]
                p_out = exec_prices_mat[item.eval_exit_idx, item.sel_idx]
                valid_px = np.isfinite(p_in) & np.isfinite(p_out) & (p_in > 0.0)
                if int(np.sum(valid_px)) >= 12:
                    fwd_ret = np.zeros_like(p_in, dtype=np.float64)
                    fwd_ret[valid_px] = (p_out[valid_px] / p_in[valid_px]) - 1.0
                    # Demean cross-sectionally so pure market moves don't distort L/S Rank-IC
                    r_eval = fwd_ret[valid_px] - float(np.mean(fwd_ret[valid_px]))
                    if float(np.std(r_eval)) > 1e-12:
                        for s_name in FUND_SLEEVE_NAMES:
                            if not item.sleeve_active[s_name]:
                                continue
                            z_sub = item.sleeve_z[s_name][valid_px]
                            if float(np.std(z_sub)) <= 1e-12:
                                continue
                            rk, _ = sstats.spearmanr(z_sub, r_eval)
                            if np.isfinite(rk):
                                self._ic_history[s_name].append(float(rk))
            else:
                still_waiting.append(item)
        self._pending = still_waiting

    def compute_weights(self, active_flags: dict[str, bool]) -> tuple[dict[str, float], dict[str, float]]:
        hl = self.cfg.combiner_half_life_snaps
        n0 = self.cfg.combiner_prior_pseudocount
        ir0 = self.cfg.combiner_prior_ir

        raw_scores: dict[str, float] = {}
        ewma_ics: dict[str, float] = {}
        for s_name in FUND_SLEEVE_NAMES:
            hist = self._ic_history[s_name]
            n_obs = len(hist)
            if n_obs == 0:
                ewma_ics[s_name] = 0.0
                post_ir = ir0
            else:
                arr = np.asarray(hist, dtype=np.float64)
                w = ewma_observation_weights(n_obs, hl)
                mu = float(np.sum(w * arr))
                ewma_ics[s_name] = mu
                if n_obs < 4:
                    emp_ir = np.sign(mu) * min(0.6, abs(mu) / 0.04)
                else:
                    var = float(np.sum(w * ((arr - mu) ** 2)))
                    emp_ir = mu / max(np.sqrt(var), 0.015)
                post_ir = (n_obs * emp_ir + n0 * ir0) / float(n_obs + n0)
            raw_scores[s_name] = max(0.0, post_ir) if active_flags.get(s_name, False) else 0.0

        tot = sum(raw_scores.values())
        if tot <= 1e-12:
            act_names = [s for s in FUND_SLEEVE_NAMES if active_flags.get(s, False)]
            if not act_names:
                return ({s: 0.0 for s in FUND_SLEEVE_NAMES}, ewma_ics)
            eq = 1.0 / float(len(act_names))
            return ({s: (eq if s in act_names else 0.0) for s in FUND_SLEEVE_NAMES}, ewma_ics)
        return ({s: raw_scores[s] / tot for s in FUND_SLEEVE_NAMES}, ewma_ics)

    def queue(
        self,
        as_of_idx: int,
        sel_idx: np.ndarray,
        sleeve_z: dict[str, np.ndarray],
        sleeve_active: dict[str, bool],
    ) -> None:
        self._pending.append(
            _PendingFundForecast(
                as_of_idx=as_of_idx,
                eval_entry_idx=as_of_idx + 1,
                eval_exit_idx=as_of_idx + 1 + self.cfg.holding_horizon_days,
                sel_idx=sel_idx.copy(),
                sleeve_z={k: v.copy() for k, v in sleeve_z.items()},
                sleeve_active=dict(sleeve_active),
            )
        )


def _solve_smoothed_overlay_step(
    model: LinearFactorRiskModel,
    alpha_vec: np.ndarray,
    core_weights: np.ndarray,
    hard_controls_c: np.ndarray,
    prev_overlay_sel: np.ndarray,
    cfg: FundamentalActiveExtConfig,
) -> tuple[np.ndarray, float]:
    """Solve Woodbury KKT active-extension overlay + 2-week partial adjustment & exact re-orthogonalization."""
    if np.all(np.abs(alpha_vec) <= 1e-14):
        target_ov = np.zeros(model.n_assets, dtype=np.float64)
    else:
        ext_res = model.optimal_active_extension_step(
            alpha=alpha_vec,
            core_weights=core_weights,
            overlay_neutral_c=hard_controls_c,
            risk_aversion=1.0,
            overlay_target_gross=cfg.overlay_gross_leverage,
            overlay_max_single_weight=cfg.overlay_max_single_weight,
        )
        target_ov = ext_res.w_overlay

    if float(np.sum(np.abs(prev_overlay_sel))) <= 1e-12:
        blended = target_ov
    else:
        delta = target_ov - prev_overlay_sel
        step_d = np.where(np.abs(delta) >= 1.5e-4, cfg.overlay_step_eta * delta, 0.0)
        blended = prev_overlay_sel + step_d

    # Exact minimum-Sigma_r-variance re-projection onto (Sigma_r w_core, C_hard)^T w_perp = 0
    if float(np.sum(np.abs(blended))) <= 1e-14:
        return np.zeros(model.n_assets, dtype=np.float64), 0.0

    reproj = model.optimal_active_extension_step(
        alpha=model.multiply_covariance(blended),
        core_weights=core_weights,
        overlay_neutral_c=hard_controls_c,
        risk_aversion=1.0,
        overlay_target_gross=min(
            cfg.overlay_gross_leverage,
            max(float(np.sum(np.abs(blended))), 1e-6),
        ),
        overlay_max_single_weight=cfg.overlay_max_single_weight,
    )
    return reproj.w_overlay, reproj.core_overlay_covariance


def compute_compounding_metrics(
    daily_returns: np.ndarray | pd.Series,
    rf_daily_series: Optional[np.ndarray | pd.Series] = None,
) -> dict[str, float]:
    """Compute geometric compounding metrics ($1.00 terminal wealth, CAGR, Vol, Sharpe, Sortino, MaxDD)."""
    r = np.asarray(daily_returns, dtype=np.float64)
    valid = np.isfinite(r)
    r = np.clip(r[valid], -0.95, 5.0)
    n = r.size
    if n < 5:
        return {
            "terminal_wealth": 1.0,
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe_excess": 0.0,
            "sharpe_raw": 0.0,
            "sortino_excess": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar": 0.0,
            "n_days": int(n),
        }

    if rf_daily_series is not None:
        rf = np.asarray(rf_daily_series, dtype=np.float64)[valid]
        rf = np.where(np.isfinite(rf), rf, 0.0)
    else:
        rf = np.zeros_like(r)

    wealth = np.cumprod(1.0 + r)
    term_w = float(wealth[-1])
    years = float(n) / 252.0
    cagr = (term_w ** (1.0 / max(years, 1e-6))) - 1.0 if term_w > 0.0 else -1.0

    std_r = float(np.std(r, ddof=1))
    ann_vol = std_r * float(np.sqrt(252.0))
    ex = r - rf
    std_ex = float(np.std(ex, ddof=1))
    sr_ex = float(np.sqrt(252.0) * np.mean(ex) / std_ex) if std_ex > 1e-16 else 0.0
    sr_raw = float(np.sqrt(252.0) * np.mean(r) / std_r) if std_r > 1e-16 else 0.0

    downside = np.minimum(ex, 0.0)
    dd_dev = float(np.sqrt(np.mean(downside * downside)))
    sortino = float(np.sqrt(252.0) * np.mean(ex) / dd_dev) if dd_dev > 1e-16 else 0.0

    peaks = np.maximum.accumulate(np.r_[1.0, wealth])
    drawdowns = (np.r_[1.0, wealth] / peaks) - 1.0
    max_dd = float(np.min(drawdowns))
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    return {
        "terminal_wealth": round(term_w, 4),
        "total_return_pct": round((term_w - 1.0) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_excess": round(sr_ex, 3),
        "sharpe_raw": round(sr_raw, 3),
        "sortino_excess": round(sortino, 3),
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "n_days": int(n),
    }


def _load_sic2_lookup(lake: DataLake) -> dict[str, str]:
    sm = lake.read_security_master()
    out: dict[str, str] = {}
    if sm.empty or "ticker" not in sm.columns or "sic_code" not in sm.columns:
        return out
    for row in sm.itertuples(index=False):
        tkr = str(getattr(row, "ticker", "")).strip().upper()
        raw_s = getattr(row, "sic_code", None)
        try:
            sic_int = int(float(raw_s))  # type: ignore[arg-type]
            if sic_int >= 100:
                out[tkr] = f"SIC2_{sic_int // 100:02d}"
        except (TypeError, ValueError):
            continue
    return out


def run_fundamental_active_extension_backfill(
    lake_dir: Optional[str | Path] = None,
    cfg: FundamentalActiveExtConfig = FundamentalActiveExtConfig(),
    uni_cfg: UniverseFilterConfig = UniverseFilterConfig(),
    incremental: bool = False,
    clear_existing: bool = False,
) -> dict[str, Any]:
    """Execute causal 2020-2026 Fundamental L/S + Dynamic-Beta Active-Extension backfill."""
    t0 = time.perf_counter()

    with DataLake(lake_dir) as lake:
        effective_bar_start = cfg.bar_load_start_date
        write_cutoff_date: Optional[str] = None
        last_existing_oos_date: Optional[str] = None

        if incremental:
            prev_snaps = lake.read_derived_factor_table(cfg.model_id, "snapshots")
            prev_oos = lake.read_derived_factor_table(cfg.model_id, "oos_performance")
            if not prev_snaps.empty and "as_of_date" in prev_snaps.columns:
                max_snap_str = str(prev_snaps["as_of_date"].max())
                write_cutoff_date = max_snap_str
                warm_dt = pd.Timestamp(max_snap_str) - pd.Timedelta(days=680)
                effective_bar_start = max(cfg.bar_load_start_date, warm_dt.strftime("%Y-%m-%d"))
            if not prev_oos.empty and "trade_date" in prev_oos.columns:
                last_existing_oos_date = str(prev_oos["trade_date"].max())
                lake.materialize_daily_bars_from_hourly(adjusted=True, rth_only=True, overwrite_years=False)
                day_adj_dir = lake.root / "market_bars" / "timespan=day" / "adjusted=true"
                day_files = sorted(day_adj_dir.rglob("part.parquet")) if day_adj_dir.is_dir() else []
                if day_files:
                    last_f_sql = lake._sql_file_list([day_files[-1]])
                    max_ts_row = lake.connection.execute(
                        f"SELECT MAX(ts) FROM read_parquet({last_f_sql}, union_by_name=true) WHERE ts <= CAST(? AS TIMESTAMPTZ)",
                        [f"{cfg.end_date} 23:59:59Z"],
                    ).fetchone()
                    if max_ts_row and max_ts_row[0] is not None:
                        fast_max_dt = (
                            pd.Timestamp(max_ts_row[0])
                            .tz_convert("America/New_York")
                            .strftime("%Y-%m-%d")
                        )
                        if fast_max_dt <= last_existing_oos_date:
                            return {
                                "model_id": cfg.model_id,
                                "mode": "incremental_noop",
                                "status": "up_to_date",
                                "latest_bar_date": fast_max_dt,
                                "last_existing_oos_date": last_existing_oos_date,
                                "elapsed_sec": round(time.perf_counter() - t0, 2),
                            }

        (
            dates,
            equities,
            meta_df,
            adj_open,
            adj_close,
            adj_vwap,
            raw_close,
            has_raw_close,
            raw_dvol,
            mcap_mat,
            _etf_flow_unused,
        ) = _load_aligned_panels(lake, effective_bar_start, cfg.end_date)

        latest_bar_date = dates[-1].strftime("%Y-%m-%d")
        if incremental and last_existing_oos_date is not None and latest_bar_date <= last_existing_oos_date:
            return {
                "model_id": cfg.model_id,
                "mode": "incremental_noop",
                "status": "up_to_date",
                "latest_bar_date": latest_bar_date,
                "last_existing_oos_date": last_existing_oos_date,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

        pit_raw_df = lake.read_fundamentals_pit(tickers=equities, filed_end=cfg.end_date)
        pit_index = PitFundamentalsIndex(pit_raw_df)
        sic2_map = _load_sic2_lookup(lake)
        logger.info(
            "Loaded PIT SEC EDGAR index: %d rows across %d equity issuers (bars: %d dates x %d tickers).",
            len(pit_raw_df),
            pit_index.n_issuers,
            len(dates),
            len(equities),
        )

        # Backfill missing early shares_outstanding market caps using PIT SEC shares_diluted * raw_close
        t_total, n_all = adj_close.shape
        warmup = max(cfg.factor_lookback_days, uni_cfg.min_seasoning_days)
        if t_total <= warmup + 2:
            raise ValueError(f"Insufficient trading dates ({t_total}) for warmup={warmup}.")

        cc_ret = np.zeros((t_total, n_all), dtype=np.float64)
        c_to_vwap = np.zeros((t_total, n_all), dtype=np.float64)
        vwap_to_c = np.zeros((t_total, n_all), dtype=np.float64)

        cap = cfg.corporate_action_jump_cap
        with np.errstate(divide="ignore", invalid="ignore"):
            r_cc = (adj_close[1:] / adj_close[:-1]) - 1.0
            r_cv = (adj_vwap[1:] / adj_close[:-1]) - 1.0
            r_vc = (adj_close[1:] / adj_vwap[1:]) - 1.0

        cc_ret[1:] = np.where(np.isfinite(r_cc) & (np.abs(r_cc) <= cap), r_cc, 0.0)
        c_to_vwap[1:] = np.where(np.isfinite(r_cv) & (np.abs(r_cv) <= cap), r_cv, 0.0)
        vwap_to_c[1:] = np.where(np.isfinite(r_vc) & (np.abs(r_vc) <= cap), r_vc, 0.0)

        snapshot_rows: list[dict[str, Any]] = []
        spectrum_rows: list[dict[str, Any]] = []
        stability_frames: list[pd.DataFrame] = []
        loading_frames: list[pd.DataFrame] = []
        asset_frames: list[pd.DataFrame] = []
        oos_rows: list[dict[str, Any]] = []

        # Store weekly composite signals on dev sample for IC decay & CPCV PBO audit
        dev_signal_records: dict[pd.Timestamp, pd.Series] = {}

        model_history: list[LinearFactorRiskModel] = []
        prev_active_set: set[str] = set()
        combiner = PurgedFundamentalCombiner(cfg)

        # Four parallel portfolios executed at identical VWAP_{t+1} fills:
        #   1. w_mkt_1x: Static 1.0x Market Benchmark
        #   2. w_beta_core: Quantitative Dynamic Beta Core (beta_t^* * w_mkt)
        #   3. w_ls_perp: Zero-Beta Pure Fundamental L/S Overlay
        #   4. w_ext_total: Combined Personal-Account Active Extension (w_beta_core + w_ls_perp)
        w_mkt_1x = np.zeros(n_all, dtype=np.float64)
        w_beta_core = np.zeros(n_all, dtype=np.float64)
        w_ls_perp = np.zeros(n_all, dtype=np.float64)
        w_ext_total = np.zeros(n_all, dtype=np.float64)

        pend_mkt_1x: Optional[np.ndarray] = None
        pend_beta_core: Optional[np.ndarray] = None
        pend_ls_perp: Optional[np.ndarray] = None
        pend_ext_total: Optional[np.ndarray] = None

        w_sleeves: dict[str, np.ndarray] = {s: np.zeros(n_all, dtype=np.float64) for s in FUND_SLEEVE_NAMES}
        pend_sleeves: dict[str, Optional[np.ndarray]] = {s: None for s in FUND_SLEEVE_NAMES}

        current_model: Optional[LinearFactorRiskModel] = None
        current_sel_idx: Optional[np.ndarray] = None
        current_alpha_total_sel: Optional[np.ndarray] = None
        current_as_of_str = ""
        current_beta_dec = DynamicBetaDecision(1.0, 1.0, 1.0, 1.0, 1.0, 0.16, 0.16, 0.0)
        current_cov_orth = 0.0
        current_active_filers = 0
        prev_beta_target = 0.90

        reb_step = max(1, int(cfg.rebalance_every_days))
        lag_4w_steps = max(1, round(20 / reb_step))
        lag_12w_steps = max(2, round(60 / reb_step))
        lag_26w_steps = max(3, round(130 / reb_step))

        tc_rate = cfg.half_spread_bps * 1e-4
        borrow_daily_rate = (cfg.short_borrow_bps_annual * 1e-4) / 252.0
        margin_spread_daily = (cfg.margin_spread_bps_annual * 1e-4) / 252.0

        # Start index: ensure warmup >= 252d AND trade_date >= oos_start_date when full backfill
        start_idx = warmup
        if not incremental:
            oos_ts = pd.Timestamp(cfg.oos_start_date)
            # Step back 1 bar before oos_start_date so the initial rebalance at Close_{t0} executes on VWAP of first OOS day!
            cand = int(np.searchsorted(dates, oos_ts, side="left")) - 1
            start_idx = max(warmup, cand)

        for step_i, t in enumerate(range(start_idx, t_total)):
            date_str = dates[t].strftime("%Y-%m-%d")
            rf_ann = historical_risk_free_rate_annual(date_str)
            rf_daily = rf_ann / 252.0
            should_record = (
                ((write_cutoff_date is None) and (date_str >= cfg.oos_start_date))
                or ((write_cutoff_date is not None) and (date_str > (last_existing_oos_date or write_cutoff_date)))
            )
            should_record_snap = (
                ((write_cutoff_date is None) and (date_str >= cfg.oos_start_date))
                or ((write_cutoff_date is not None) and (date_str > write_cutoff_date))
            )

            # ------------------------------------------------------------------
            # 1. Realize Day-t OOS Returns at VWAP_t (if rebalanced at Close_{t-1})
            # ------------------------------------------------------------------
            if step_i > 0 and current_model is not None and current_sel_idx is not None:
                sleeve_net_today: dict[str, float] = {}
                if pend_ext_total is not None:
                    assert pend_mkt_1x is not None and pend_beta_core is not None and pend_ls_perp is not None

                    def _exec_vwap(w_old: np.ndarray, w_new: np.ndarray) -> tuple[float, float, float]:
                        pre = float(np.dot(w_old, c_to_vwap[t]))
                        to = float(np.sum(np.abs(w_new - w_old)))
                        post = float(np.dot(w_new, vwap_to_c[t]))
                        return pre + post, to, to * tc_rate

                    gross_mkt, to_mkt, tc_mkt = _exec_vwap(w_mkt_1x, pend_mkt_1x)
                    gross_beta, to_beta, tc_beta = _exec_vwap(w_beta_core, pend_beta_core)
                    gross_ls, to_ls, tc_ls = _exec_vwap(w_ls_perp, pend_ls_perp)
                    gross_ext, to_ext, tc_ext = _exec_vwap(w_ext_total, pend_ext_total)

                    w_mkt_1x = pend_mkt_1x
                    w_beta_core = pend_beta_core
                    w_ls_perp = pend_ls_perp
                    w_ext_total = pend_ext_total
                    pend_mkt_1x = pend_beta_core = pend_ls_perp = pend_ext_total = None

                    realized_vec_sel = c_to_vwap[t, current_sel_idx] + vwap_to_c[t, current_sel_idx]

                    for s_name in FUND_SLEEVE_NAMES:
                        pw_s = pend_sleeves[s_name]
                        w_s = w_sleeves[s_name]
                        if pw_s is not None:
                            g_s, _to_s, c_s = _exec_vwap(w_s, pw_s)
                            w_sleeves[s_name] = pw_s
                            pend_sleeves[s_name] = None
                            sh_s = float(np.sum(np.maximum(0.0, -pw_s)))
                            sleeve_net_today[s_name] = g_s - c_s - sh_s * borrow_daily_rate
                        else:
                            sh_s = float(np.sum(np.maximum(0.0, -w_s)))
                            sleeve_net_today[s_name] = float(np.dot(w_s, cc_ret[t])) - sh_s * borrow_daily_rate
                else:
                    to_mkt = to_beta = to_ls = to_ext = 0.0
                    tc_mkt = tc_beta = tc_ls = tc_ext = 0.0
                    gross_mkt = float(np.dot(w_mkt_1x, cc_ret[t]))
                    gross_beta = float(np.dot(w_beta_core, cc_ret[t]))
                    gross_ls = float(np.dot(w_ls_perp, cc_ret[t]))
                    gross_ext = float(np.dot(w_ext_total, cc_ret[t]))
                    realized_vec_sel = cc_ret[t, current_sel_idx]
                    for s_name in FUND_SLEEVE_NAMES:
                        w_s = w_sleeves[s_name]
                        sh_s = float(np.sum(np.maximum(0.0, -w_s)))
                        sleeve_net_today[s_name] = float(np.dot(w_s, cc_ret[t])) - sh_s * borrow_daily_rate

                # Financing & Short-Borrow Accounting
                net_exp_beta = float(np.sum(w_beta_core))
                cash_w_beta = 1.0 - net_exp_beta
                cash_ret_beta = (
                    cash_w_beta * rf_daily
                    if cash_w_beta >= 0.0
                    else cash_w_beta * (rf_daily + margin_spread_daily)
                )

                short_notional_ls = float(np.sum(np.maximum(0.0, -w_ls_perp)))
                borrow_cost_ls = short_notional_ls * borrow_daily_rate

                net_exp_ext = float(np.sum(w_ext_total))
                cash_w_ext = 1.0 - net_exp_ext
                cash_ret_ext = (
                    cash_w_ext * rf_daily
                    if cash_w_ext >= 0.0
                    else cash_w_ext * (rf_daily + margin_spread_daily)
                )
                short_notional_ext = float(np.sum(np.maximum(0.0, -w_ext_total)))
                borrow_cost_ext = short_notional_ext * borrow_daily_rate
                gross_lev_ext = float(np.sum(np.abs(w_ext_total)))
                long_notional_ext = float(np.sum(np.maximum(0.0, w_ext_total)))

                net_ret_mkt_1x = gross_mkt - tc_mkt
                net_ret_beta_core = gross_beta + cash_ret_beta - tc_beta
                net_excess_ls = gross_ls - tc_ls - borrow_cost_ls
                net_funded_ls = rf_daily + net_excess_ls
                net_ret_active_ext = gross_ext + cash_ret_ext - tc_ext - borrow_cost_ext

                if should_record:
                    w_sel_now = w_ext_total[current_sel_idx]
                    a_sel_now = (
                        current_alpha_total_sel
                        if current_alpha_total_sel is not None
                        else np.zeros(current_sel_idx.size, dtype=np.float64)
                    )
                    a_sel_1d = a_sel_now / max(1.0, float(cfg.holding_horizon_days))
                    attr_1d = current_model.attribute_pnl_ex_post(
                        weights_panel=w_sel_now[None, :],
                        returns_panel=realized_vec_sel[None, :],
                        alpha_panel=a_sel_1d[None, :],
                        mode="gls",
                    )
                    attr_gap = gross_ext - attr_1d.total_pnl
                    oos_rows.append(
                        {
                            "trade_date": date_str,
                            "rebalance_as_of": current_as_of_str,
                            "sample_split": "holdout_2025_2026" if date_str >= cfg.holdout_split_date else "dev_2020_2024",
                            "rf_daily": rf_daily,
                            "beta_target": current_beta_dec.beta_target,
                            "gross_leverage": gross_lev_ext,
                            "long_notional": long_notional_ext,
                            "short_notional": short_notional_ext,
                            "short_notional_pure_ls": short_notional_ls,
                            "gross_pnl": gross_ext + cash_ret_ext,
                            "tc_cost": tc_ext,
                            "borrow_cost": borrow_cost_ext,
                            "cash_financing_pnl": cash_ret_ext,
                            "net_pnl": net_ret_active_ext,
                            "net_pnl_mkt_1x": net_ret_mkt_1x,
                            "net_pnl_beta_core": net_ret_beta_core,
                            "net_pnl_ls_excess": net_excess_ls,
                            "net_pnl_ls_funded": net_funded_ls,
                            "turnover": to_ext,
                            "turnover_ls_only": to_ls,
                            "active_assets": int(current_active_filers),
                            "n_universe": int(current_sel_idx.size),
                            "n_factors": int(current_model.n_factors),
                            "factor_tilt_pnl": attr_1d.factor_tilt_pnl,
                            "idio_tilt_pnl": attr_1d.idio_tilt_pnl,
                            "factor_timing_pnl": attr_1d.factor_timing_pnl,
                            "idio_timing_pnl": attr_1d.idio_timing_pnl + attr_gap,
                            "net_pnl_sue_pead": sleeve_net_today["sue_pead"],
                            "net_pnl_quality_value": sleeve_net_today["quality_value"],
                            "net_pnl_earnings_peer_lead_lag": sleeve_net_today["earnings_peer_lead_lag"],
                            "net_pnl_accrual_conservatism": sleeve_net_today["accrual_conservatism"],
                        }
                    )

            # ------------------------------------------------------------------
            # 2. Scheduled Weekly Rebalance at Close_t -> Queues VWAP_{t+1}
            # ------------------------------------------------------------------
            if step_i % reb_step != 0:
                continue

            sel_idx, raw_px_sel, mdv_sel = select_point_in_time_universe(
                as_of_idx=t,
                adj_close_mat=adj_close,
                raw_close_mat=raw_close,
                raw_dollar_vol_mat=raw_dvol,
                all_tickers=equities,
                prev_active_set=prev_active_set,
                factor_lookback_days=cfg.factor_lookback_days,
                cfg=uni_cfg,
                has_raw_close_mat=has_raw_close,
            )
            if sel_idx.size < cfg.min_universe_size:
                continue

            sel_tickers = [equities[i] for i in sel_idx]
            prev_active_set = set(sel_tickers)
            sectors_pit = resolve_point_in_time_sectors(
                sel_tickers, date_str, meta_df, min_sector_members=uni_cfg.min_sector_members
            )
            sic2_pit = [sic2_map.get(tk, "") for tk in sel_tickers]

            # Enhance market cap with PIT SEC diluted shares when referential shares_outstanding pre-dates 2021
            mcap_base = mcap_mat[t, sel_idx].copy()
            acct_pre = pit_index.extract_cross_section(date_str, sel_tickers, mcap_base)
            sec_mcap = raw_px_sel * acct_pre.shares_diluted
            use_sec_mc = has_raw_close[t, sel_idx] & np.isfinite(sec_mcap) & (sec_mcap > 1e7)
            mcap_sel = np.where(use_sec_mc, sec_mcap, mcap_base)
            acct = pit_index.extract_cross_section(date_str, sel_tickers, mcap_sel)

            win_start = max(1, t + 1 - cfg.factor_lookback_days)
            ret_win = cc_ret[win_start : t + 1, :][:, sel_idx]

            w_mkt_sel = build_damped_market_weights(
                mcap_sel, cap_power=cfg.core_cap_power, max_weight=cfg.core_max_single_weight
            )
            mkt_betas_sel, mkt_ret_win = estimate_vasicek_market_betas(ret_win, w_mkt_sel)

            b_fund, f_names_stage1, hard_controls_c = build_fundamental_stage1_loadings(
                returns_window=ret_win,
                market_caps=mcap_sel,
                sector_labels=sectors_pit,
                sic2_labels=sic2_pit,
                acct=acct,
                market_betas=mkt_betas_sel,
            )

            est = HybridStatArbFactorEstimator(
                factor_cov_half_life=cfg.factor_cov_half_life,
                idio_var_half_life=cfg.idio_var_half_life,
                holding_horizon=cfg.holding_horizon_days,
                newey_west_lags=min(4, max(1, cfg.holding_horizon_days // 2)),
                tracy_widom_sigma=2.0,
                filter_localized_glitches=True,
                idio_shrinkage=0.10,
                max_stat_factors=15,
            )
            raw_model = est.fit(
                ret_win,
                fundamental_loadings=b_fund,
                tickers=sel_tickers,
                fundamental_names=f_names_stage1,
            )
            diag = est.diagnostics_
            assert diag is not None

            prev_m = model_history[-1] if len(model_history) >= 1 else None
            lag4_m = model_history[-lag_4w_steps] if len(model_history) >= lag_4w_steps else None
            lag12_m = model_history[-lag_12w_steps] if len(model_history) >= lag_12w_steps else None
            lag26_m = model_history[-lag_26w_steps] if len(model_history) >= lag_26w_steps else None

            aligned_model, stab_rep = align_and_score_factors(
                curr_model=raw_model,
                prev_model=prev_m,
                as_of_date=date_str,
                lag_4w_model=lag4_m,
                lag_12w_model=lag12_m,
                lag_26w_model=lag26_m,
            )
            model_history.append(aligned_model)

            # Full correlation spectrum for MP visualization & Absorption Ratio top1_var_share
            z_std = ret_win - np.mean(ret_win, axis=0, keepdims=True)
            vols_raw = np.maximum(np.std(z_std, axis=0), 1e-8)
            z_norm = z_std / vols_raw[None, :]
            corr_full = 0.5 * ((z_norm.T @ z_norm) / float(ret_win.shape[0]))
            corr_full = corr_full + corr_full.T
            np.fill_diagonal(corr_full, 1.0)
            eigs_asc, vecs_asc = np.linalg.eigh(corr_full)
            ord_desc = np.argsort(eigs_asc)[::-1]
            full_eigs = np.maximum(eigs_asc[ord_desc], 0.0)
            full_vecs = vecs_asc[:, ord_desc]
            full_ipr = np.maximum(np.sum(full_vecs ** 4, axis=0), 1e-18)
            full_neff = 1.0 / full_ipr
            total_eig_sum = max(1e-12, float(np.sum(full_eigs)))
            top1_share = float(full_eigs[0] / total_eig_sum)

            # Quantitative Dynamic Beta Lean Controller
            beta_dec = compute_dynamic_beta_target(
                mkt_returns_window=mkt_ret_win,
                rf_annual=rf_ann,
                top1_var_share=top1_share,
                subspace_min_cosine=stab_rep.subspace_min_cosine,
                prev_beta_target=prev_beta_target,
                cfg=cfg,
            )
            prev_beta_target = beta_dec.beta_target
            w_core_sel = beta_dec.beta_target * w_mkt_sel

            # Ingest matured purged sleeves, compute 4 fundamental sleeves, and combine causally
            combiner.ingest_matured(current_idx=t, exec_prices_mat=adj_vwap)
            sleeve_z, sleeve_act = compute_tactical_fundamental_sleeves(
                as_of_date=date_str,
                returns_window=ret_win,
                model=aligned_model,
                acct=acct,
                sector_labels=sectors_pit,
                sic2_labels=sic2_pit,
                hard_controls_c=hard_controls_c,
                deadzone_z=cfg.conviction_deadzone_z,
            )
            sleeve_w, sleeve_ic = combiner.compute_weights(sleeve_act)
            combiner.queue(as_of_idx=t, sel_idx=sel_idx, sleeve_z=sleeve_z, sleeve_active=sleeve_act)

            comp_raw = np.zeros(sel_idx.size, dtype=np.float64)
            for s_name in FUND_SLEEVE_NAMES:
                if sleeve_w[s_name] > 0.0:
                    comp_raw += sleeve_w[s_name] * sleeve_z[s_name]
            comp_std = float(np.std(comp_raw))
            comp_z = (comp_raw / comp_std) if comp_std > 1e-12 else np.zeros(sel_idx.size, dtype=np.float64)

            idio_vol = np.sqrt(np.maximum(aligned_model.idio_var, 1e-12))
            scale_2w = cfg.expected_return_ic_scale * idio_vol * np.sqrt(float(cfg.holding_horizon_days))
            alpha_tactical_2w = scale_2w * comp_z

            # Record development-period composite signal for IC decay audit
            if cfg.oos_start_date <= date_str < cfg.holdout_split_date and t + 1 < t_total:
                dev_signal_records[dates[t + 1]] = pd.Series(comp_z, index=sel_tickers)

            # Solve standalone fundamental L/S sleeves
            for s_name in FUND_SLEEVE_NAMES:
                prev_ws = w_sleeves[s_name][sel_idx]
                a_s = scale_2w * sleeve_z[s_name] if sleeve_act[s_name] else np.zeros(sel_idx.size)
                ws_ov, _ = _solve_smoothed_overlay_step(
                    model=aligned_model,
                    alpha_vec=a_s,
                    core_weights=w_core_sel,
                    hard_controls_c=hard_controls_c,
                    prev_overlay_sel=prev_ws,
                    cfg=cfg,
                )
                next_ws = np.zeros(n_all, dtype=np.float64)
                next_ws[sel_idx] = ws_ov
                pend_sleeves[s_name] = next_ws

            # Solve primary KKT Active-Extension Overlay w_perp (Sigma_r-orthogonal to w_core_sel!)
            prev_ov_sel = w_ls_perp[sel_idx]
            w_overlay_sel, cov_orth_val = _solve_smoothed_overlay_step(
                model=aligned_model,
                alpha_vec=alpha_tactical_2w,
                core_weights=w_core_sel,
                hard_controls_c=hard_controls_c,
                prev_overlay_sel=prev_ov_sel,
                cfg=cfg,
            )
            w_total_sel = w_core_sel + w_overlay_sel

            # Implied Black-Litterman equilibrium alpha of w_core_sel + tactical alpha for 4-way HRT attribution
            bl_core_alpha_2w = (0.07 * float(cfg.holding_horizon_days) / 252.0) * mkt_betas_sel * beta_dec.beta_target
            alpha_total_2w = bl_core_alpha_2w + alpha_tactical_2w

            next_mkt = np.zeros(n_all, dtype=np.float64)
            next_beta = np.zeros(n_all, dtype=np.float64)
            next_ls = np.zeros(n_all, dtype=np.float64)
            next_ext = np.zeros(n_all, dtype=np.float64)
            next_mkt[sel_idx] = w_mkt_sel
            next_beta[sel_idx] = w_core_sel
            next_ls[sel_idx] = w_overlay_sel
            next_ext[sel_idx] = w_total_sel

            pend_mkt_1x = next_mkt
            pend_beta_core = next_beta
            pend_ls_perp = next_ls
            pend_ext_total = next_ext

            current_model = aligned_model
            current_sel_idx = sel_idx
            current_alpha_total_sel = alpha_total_2w
            current_as_of_str = date_str
            current_beta_dec = beta_dec
            current_cov_orth = cov_orth_val
            current_active_filers = int(np.sum(acct.has_filing))

            if not should_record_snap:
                continue

            stability_frames.append(stab_rep.per_factor_df)

            k_tot = aligned_model.n_factors
            explained_share = float(np.sum(full_eigs[: min(k_tot, full_eigs.size)]) / total_eig_sum)
            top_m = min(int(cfg.top_spectrum_ranks), full_eigs.size)
            part_floor = max(2.25, 0.02 * sel_idx.size)
            for rk in range(top_m):
                ev = float(full_eigs[rk])
                ne = float(full_neff[rk])
                if ev > diag.mp_threshold:
                    rclass = "rmt_glitch" if ne < part_floor else "rmt_signal"
                else:
                    rclass = "rmt_bulk"
                spectrum_rows.append(
                    {
                        "as_of_date": date_str,
                        "rank": rk + 1,
                        "raw_eigenvalue": ev,
                        "variance_share": ev / total_eig_sum,
                        "ipr": float(full_ipr[rk]),
                        "effective_participation": ne,
                        "mp_threshold": float(diag.mp_threshold),
                        "regime_class": rclass,
                    }
                )

            snapshot_rows.append(
                {
                    "as_of_date": date_str,
                    "sample_split": "holdout_2025_2026" if date_str >= cfg.holdout_split_date else "dev_2020_2024",
                    "n_universe": int(sel_idx.size),
                    "n_edgar_filers": int(current_active_filers),
                    "edgar_coverage_ratio": float(current_active_filers) / float(max(1, sel_idx.size)),
                    "n_factors_total": int(aligned_model.n_factors),
                    "n_factors_fund": int(diag.n_fundamental_factors),
                    "n_factors_rmt": int(diag.n_statistical_factors),
                    "n_glitches_filtered": int(diag.n_localized_glitches_filtered),
                    "t_raw": int(ret_win.shape[0]),
                    "q_eff_residual": float(diag.q_eff_residual),
                    "mp_sigma_noise_sq": float(diag.sigma_noise_sq),
                    "mp_threshold": float(diag.mp_threshold),
                    "top1_eigenvalue": float(full_eigs[0]),
                    "top1_var_share": top1_share,
                    "explained_var_share": explained_share,
                    "mean_fund_cosine": stab_rep.mean_fund_cosine,
                    "min_fund_cosine": stab_rep.min_fund_cosine,
                    "mean_rmt_matched_cosine": stab_rep.mean_rmt_matched_cosine,
                    "min_rmt_matched_cosine": stab_rep.min_rmt_matched_cosine,
                    "subspace_mean_cosine": stab_rep.subspace_mean_cosine,
                    "subspace_min_cosine": stab_rep.subspace_min_cosine,
                    "universe_jaccard": stab_rep.universe_jaccard,
                    "active_ou_names": int(current_active_filers),
                    "beta_target": beta_dec.beta_target,
                    "beta_raw": beta_dec.beta_raw,
                    "beta_vol_scale": beta_dec.vol_scale,
                    "beta_trend_mult": beta_dec.trend_mult,
                    "beta_rmt_damper": beta_dec.rmt_stress_damper,
                    "mkt_vol_21d_ann": beta_dec.mkt_vol_21d_ann,
                    "mkt_trend_zscore": beta_dec.trend_zscore,
                    "core_overlay_cov": float(cov_orth_val),
                    "ext_gross_leverage": float(np.sum(np.abs(w_total_sel))),
                    "ext_net_beta": float(np.dot(mkt_betas_sel, w_total_sel)),
                    "overlay_net_beta": float(np.dot(mkt_betas_sel, w_overlay_sel)),
                    "w_sleeve_sue_pead": sleeve_w["sue_pead"],
                    "w_sleeve_quality_value": sleeve_w["quality_value"],
                    "w_sleeve_earnings_peer_lead_lag": sleeve_w["earnings_peer_lead_lag"],
                    "w_sleeve_accrual_conservatism": sleeve_w["accrual_conservatism"],
                    "ic_sleeve_sue_pead": sleeve_ic["sue_pead"],
                    "ic_sleeve_quality_value": sleeve_ic["quality_value"],
                    "ic_sleeve_earnings_peer_lead_lag": sleeve_ic["earnings_peer_lead_lag"],
                    "ic_sleeve_accrual_conservatism": sleeve_ic["accrual_conservatism"],
                }
            )

            tot_asset_var = (
                np.sum((aligned_model.loadings @ aligned_model.factor_cov) * aligned_model.loadings, axis=1)
                + aligned_model.idio_var
            )
            asset_frames.append(
                pd.DataFrame(
                    {
                        "as_of_date": date_str,
                        "ticker": sel_tickers,
                        "sector": sectors_pit,
                        "raw_close": raw_px_sel,
                        "mdv_63": mdv_sel,
                        "market_cap": mcap_sel,
                        "market_beta": mkt_betas_sel,
                        "idio_vol_daily": idio_vol,
                        "total_vol_daily": np.sqrt(np.maximum(tot_asset_var, 0.0)),
                        "has_edgar_filing": acct.has_filing,
                        "days_since_filing": acct.days_since_filing,
                        "book_to_market": acct.book_to_market,
                        "ocf_to_ev": acct.ocf_to_ev,
                        "gp_to_assets": acct.gp_to_assets,
                        "net_debt_to_assets": acct.net_debt_to_assets,
                        "accruals_cash_conv": acct.accruals_cash_conv,
                        "asset_growth_yoy": acct.asset_growth_yoy,
                        "sue_score": acct.sue_score,
                        "sur_score": acct.sur_score,
                        "z_sue_pead": sleeve_z["sue_pead"],
                        "z_quality_value": sleeve_z["quality_value"],
                        "z_earnings_peer_lead_lag": sleeve_z["earnings_peer_lead_lag"],
                        "z_accrual_conservatism": sleeve_z["accrual_conservatism"],
                        "z_composite": comp_z,
                        "alpha_orth_2w": alpha_tactical_2w,
                        "core_weight": w_core_sel,
                        "overlay_weight": w_overlay_sel,
                        "target_weight": w_total_sel,
                    }
                )
            )

            if cfg.store_loadings:
                n_s, k_f = aligned_model.loadings.shape
                loading_frames.append(
                    pd.DataFrame(
                        {
                            "as_of_date": date_str,
                            "ticker": np.repeat(np.asarray(sel_tickers, dtype=object), k_f),
                            "factor_name": np.tile(np.asarray(aligned_model.factor_names, dtype=object), n_s),
                            "loading": aligned_model.loadings.reshape(-1),
                        }
                    )
                )

        if clear_existing and not incremental:
            model_dir = lake.derived_root / "factor_models" / f"model_id={cfg.model_id}"
            if model_dir.is_dir():
                for old_pq in sorted(model_dir.rglob("*.parquet")):
                    old_pq.unlink(missing_ok=True)

        snap_df = pd.DataFrame(snapshot_rows)
        spec_df = pd.DataFrame(spectrum_rows)
        stab_df = pd.concat(stability_frames, ignore_index=True) if stability_frames else pd.DataFrame()
        load_df = pd.concat(loading_frames, ignore_index=True) if loading_frames else pd.DataFrame()
        asset_df = pd.concat(asset_frames, ignore_index=True) if asset_frames else pd.DataFrame()
        oos_df = pd.DataFrame(oos_rows)

        if not snap_df.empty:
            lake.write_derived_factor_table(cfg.model_id, "snapshots", snap_df)
        if not spec_df.empty:
            lake.write_derived_factor_table(cfg.model_id, "eigen_spectrum", spec_df)
        if not stab_df.empty:
            lake.write_derived_factor_table(cfg.model_id, "factor_stability", stab_df)
        if not load_df.empty:
            lake.write_derived_factor_table(cfg.model_id, "factor_loadings", load_df)
        if not asset_df.empty:
            lake.write_derived_factor_table(cfg.model_id, "asset_diagnostics", asset_df)
        if not oos_df.empty:
            lake.write_derived_factor_table(cfg.model_id, "oos_performance", oos_df)

        full_snap_df = lake.read_derived_factor_table(cfg.model_id, "snapshots")
        full_oos_df = lake.read_derived_factor_table(cfg.model_id, "oos_performance")

        summary: dict[str, Any] = {
            "model_id": cfg.model_id,
            "mode": "incremental_append" if (incremental and write_cutoff_date is not None) else "full_backfill",
            "lake_root": str(lake.root),
            "derived_path": str(lake.derived_root / "factor_models" / f"model_id={cfg.model_id}"),
            "n_snapshots_written": int(len(snap_df)),
            "n_snapshots": int(len(full_snap_df)),
            "n_oos_days": int(len(full_oos_df)),
            "first_oos_date": str(full_oos_df["trade_date"].min()) if not full_oos_df.empty else None,
            "last_oos_date": str(full_oos_df["trade_date"].max()) if not full_oos_df.empty else None,
            "mean_universe_size": round(float(full_snap_df["n_universe"].mean()), 1) if not full_snap_df.empty else 0.0,
            "mean_edgar_coverage_pct": round(float(full_snap_df["edgar_coverage_ratio"].mean() * 100.0), 2)
            if ("edgar_coverage_ratio" in full_snap_df.columns and not full_snap_df.empty)
            else 0.0,
            "mean_beta_target": round(float(full_snap_df["beta_target"].mean()), 3)
            if ("beta_target" in full_snap_df.columns and not full_snap_df.empty)
            else 1.0,
            "max_abs_core_overlay_cov": float(np.max(np.abs(full_snap_df["core_overlay_cov"])))
            if ("core_overlay_cov" in full_snap_df.columns and not full_snap_df.empty)
            else 0.0,
            "mean_fund_cosine": round(float(full_snap_df["mean_fund_cosine"].dropna().mean()), 4)
            if not full_snap_df.empty
            else np.nan,
            "mean_rmt_matched_cosine": round(float(full_snap_df["mean_rmt_matched_cosine"].dropna().mean()), 4)
            if not full_snap_df.empty
            else np.nan,
            "mean_subspace_cosine": round(float(full_snap_df["subspace_mean_cosine"].dropna().mean()), 4)
            if not full_snap_df.empty
            else np.nan,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

        if len(full_oos_df) >= 20:
            rf_arr = full_oos_df["rf_daily"].to_numpy(dtype=np.float64)
            benchmarks = {
                "static_market_1x": full_oos_df["net_pnl_mkt_1x"].to_numpy(dtype=np.float64),
                "quant_beta_core": full_oos_df["net_pnl_beta_core"].to_numpy(dtype=np.float64),
                "zero_beta_fundamental_ls_funded": full_oos_df["net_pnl_ls_funded"].to_numpy(dtype=np.float64),
                "active_extension_combined": full_oos_df["net_pnl"].to_numpy(dtype=np.float64),
            }
            summary["full_2020_2026_compounding"] = {
                k: compute_compounding_metrics(v, rf_arr) for k, v in benchmarks.items()
            }

            dev_mask = (full_oos_df["trade_date"] < cfg.holdout_split_date).to_numpy(dtype=bool)
            hold_mask = ~dev_mask
            if int(np.sum(dev_mask)) >= 20:
                summary["dev_2020_2024_compounding"] = {
                    k: compute_compounding_metrics(v[dev_mask], rf_arr[dev_mask]) for k, v in benchmarks.items()
                }
            if int(np.sum(hold_mask)) >= 20:
                summary["vaulted_holdout_2025_2026_compounding"] = {
                    k: compute_compounding_metrics(v[hold_mask], rf_arr[hold_mask]) for k, v in benchmarks.items()
                }

            # Pure Zero-Beta L/S Overlay statistical validation (HAC, DSR, Breakeven Spread, CPCV PBO)
            ls_ex = full_oos_df["net_pnl_ls_excess"].to_numpy(dtype=np.float64)
            ls_hac = newey_west_tstat(ls_ex, holding_horizon_bars=cfg.holding_horizon_days)
            ls_dsr = deflated_sharpe_ratio(ls_ex, n_trials=cfg.n_precommitted_trials)

            ext_ex = full_oos_df["net_pnl"].to_numpy(dtype=np.float64) - rf_arr
            ext_hac = newey_west_tstat(ext_ex, holding_horizon_bars=cfg.holding_horizon_days)
            ext_dsr = deflated_sharpe_ratio(ext_ex, n_trials=cfg.n_precommitted_trials)

            sleeve_sharpes: dict[str, float] = {}
            sleeve_cols: list[np.ndarray] = []
            for s_name in FUND_SLEEVE_NAMES:
                col_s = f"net_pnl_{s_name}"
                if col_s in full_oos_df.columns:
                    arr_s = full_oos_df[col_s].fillna(0.0).to_numpy(dtype=np.float64)
                    sleeve_cols.append(arr_s)
                    if arr_s.size >= 20 and float(np.std(arr_s, ddof=1)) > 1e-16:
                        sleeve_sharpes[s_name] = round(
                            float(np.sqrt(252.0) * np.mean(arr_s) / np.std(arr_s, ddof=1)), 3
                        )

            # CPCV Probability of Backtest Overfitting (PBO) on Development Sample (2020-2024)
            pbo_val: Optional[float] = None
            if len(sleeve_cols) >= 2 and int(np.sum(dev_mask)) >= 120:
                cand_mat = np.column_stack([*[c[dev_mask] for c in sleeve_cols], ls_ex[dev_mask]])
                cpcv = CombinatorialPurgedKFold(
                    n_groups=6,
                    n_test_groups=2,
                    label_horizon_bars=cfg.holding_horizon_days,
                    embargo_bars=cfg.rebalance_every_days,
                )
                is_scores: list[list[float]] = []
                oos_scores: list[list[float]] = []
                for tr_idx, te_idx in cpcv.split(cand_mat):
                    tr_sub = cand_mat[tr_idx]
                    te_sub = cand_mat[te_idx]
                    tr_sr = [
                        float(np.sqrt(252.0) * np.mean(tr_sub[:, j]) / max(np.std(tr_sub[:, j], ddof=1), 1e-12))
                        for j in range(cand_mat.shape[1])
                    ]
                    te_sr = [
                        float(np.sqrt(252.0) * np.mean(te_sub[:, j]) / max(np.std(te_sub[:, j], ddof=1), 1e-12))
                        for j in range(cand_mat.shape[1])
                    ]
                    is_scores.append(tr_sr)
                    oos_scores.append(te_sr)
                pbo_val = round(estimate_pbo(np.asarray(is_scores), np.asarray(oos_scores)), 4)

            # IC Decay Profile across 1..60 trading days on Development Sample
            ic_decay_rows: list[dict[str, Any]] = []
            if len(dev_signal_records) >= 15:
                sig_df_dev = pd.DataFrame.from_dict(dev_signal_records, orient="index").sort_index()
                ret_df_all = pd.DataFrame(cc_ret, index=dates, columns=equities)
                ret_df_dev = ret_df_all.loc[
                    (ret_df_all.index >= pd.Timestamp(cfg.oos_start_date))
                    & (ret_df_all.index < pd.Timestamp(cfg.holdout_split_date))
                ]
                # Cross-sectionally demean daily returns so IC reflects cross-sectional L/S decay
                ret_cs_df = ret_df_dev.sub(ret_df_dev.mean(axis=1), axis=0)
                ic_prof = ic_decay_profile(sig_df_dev, ret_cs_df, horizons=(1, 2, 5, 10, 15, 20, 40, 60))
                if not ic_prof.empty:
                    ic_decay_rows = ic_prof.round(4).to_dict(orient="records")

            summary.update(
                {
                    "pure_ls_excess_sharpe_full": round(
                        float(np.sqrt(252.0) * np.mean(ls_ex) / max(np.std(ls_ex, ddof=1), 1e-16)), 3
                    ),
                    "pure_ls_nw_hac_tstat": round(ls_hac.t_stat, 3),
                    "pure_ls_nw_hac_pvalue": round(ls_hac.p_value_two_sided, 4),
                    "pure_ls_deflated_sharpe_prob": round(ls_dsr.deflated_sharpe_prob, 4),
                    "active_ext_excess_nw_hac_tstat": round(ext_hac.t_stat, 3),
                    "active_ext_deflated_sharpe_prob": round(ext_dsr.deflated_sharpe_prob, 4),
                    "n_trials_dsr": int(cfg.n_precommitted_trials),
                    "cpcv_pbo_dev_2020_2024": pbo_val,
                    "sleeve_net_sharpes_vwap_t1": sleeve_sharpes,
                    "ic_decay_profile_dev": ic_decay_rows,
                    "total_tc_cost_pct": round(float(full_oos_df["tc_cost"].sum() * 100.0), 2),
                    "total_borrow_cost_pct": round(float(full_oos_df["borrow_cost"].sum() * 100.0), 2),
                    "borrow_saved_vs_standalone_pct": round(
                        float(
                            (
                                full_oos_df["short_notional_pure_ls"].sum()
                                - full_oos_df["short_notional"].sum()
                            )
                            * borrow_daily_rate
                            * 100.0
                        ),
                        2,
                    ),
                    "cum_factor_tilt_pnl": round(float(full_oos_df["factor_tilt_pnl"].sum()), 4),
                    "cum_idio_tilt_pnl": round(float(full_oos_df["idio_tilt_pnl"].sum()), 4),
                    "cum_factor_timing_pnl": round(float(full_oos_df["factor_timing_pnl"].sum()), 4),
                    "cum_idio_timing_pnl": round(float(full_oos_df["idio_timing_pnl"].sum()), 4),
                }
            )

            # Persist summary JSON adjacent to derived Parquet partitions for dashboard consumption
            meta_json_path = (
                lake.derived_root / "factor_models" / f"model_id={cfg.model_id}" / "run_summary.json"
            )
            meta_json_path.parent.mkdir(parents=True, exist_ok=True)
            meta_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        return summary


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    storage_cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Run causal Fundamental L/S + Quantitative Dynamic-Beta Active-Extension backfill."
    )
    parser.add_argument("--lake-dir", default=str(storage_cfg.datalake_dir), help="Parquet DataLake root")
    parser.add_argument("--model-id", default="hrt_fundamental_ls_ext", help="Derived model_id")
    parser.add_argument("--oos-start", default="2020-01-01", help="OOS start date (YYYY-MM-DD)")
    parser.add_argument("--holdout-split", default="2025-01-01", help="Vaulted final holdout split date")
    parser.add_argument("--end", default="2026-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--overlay-gross", type=float, default=0.80, help="Zero-beta L/S overlay gross leverage (0.80 = 140/40)")
    parser.add_argument("--borrow-bps", type=float, default=150.0, help="Annualized short-borrow cost (bps/yr)")
    parser.add_argument("--spread-bps", type=float, default=3.0, help="One-way execution half-spread (bps)")
    parser.add_argument("--incremental", action="store_true", help="Warm-start and append only newly realized dates")
    parser.add_argument("--clear-existing", action="store_true", help="Purge existing model_id Parquet partitions before full rebuild")
    args = parser.parse_args()

    ext_cfg = FundamentalActiveExtConfig(
        model_id=args.model_id,
        oos_start_date=args.oos_start,
        holdout_split_date=args.holdout_split,
        end_date=args.end,
        overlay_gross_leverage=args.overlay_gross,
        short_borrow_bps_annual=args.borrow_bps,
        half_spread_bps=args.spread_bps,
    )
    summary = run_fundamental_active_extension_backfill(
        lake_dir=args.lake_dir,
        cfg=ext_cfg,
        incremental=args.incremental,
        clear_existing=args.clear_existing,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
