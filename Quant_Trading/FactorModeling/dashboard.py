"""Interactive HTML Dashboard Generator (& Optional Local Server) for Derived Factor Models.

Reads ``datalake/derived/factor_models/model_id={model_id}/`` Parquet tables via
``DataLake`` and compiles a self-contained, zero-CDN (Antigravity CSP-compliant
Tailwind + HiDPI Canvas) interactive research dashboard visualizing:
  1. RMT Eigenvalue Spectrum vs. Silverstein-Choi / Tracy-Widom Bulk Edge & IPR
     Localization across every historical rebalance snapshot (time-scrubbable),
  2. Factor Stability & Cosine Similarity Dynamics (Fundamental Signed Cosine,
     RMT Hungarian-Matched Cosine, Grassmannian Principal-Angle Subspace Cosine,
     and Multi-Lag 1w / 4w / 12w / 26w Cosine Decay),
  3. Multi-Signal Mid-Frequency Alpha Suite (Composite vs. OU Reversal, Overnight/
     Intraday Tug-of-War, Knowledge-Time ETF Flow Pressure, Subspace Peer Lead-Lag),
     Causal Purged Shrinkage Weights, Next-Day ``VWAP_{t+1}`` PnL, and HRT 4-Way Attribution,
  4. Point-in-Time Cross-Sectional OU Stationarity Gate (``tau_{1/2}`` vs. Dickey-Fuller
     ``t_DF``) and Searchable Multi-Sleeve Holdings Explorer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from configLoader import StorageConfig
from FactorModeling.validation import deflated_sharpe_ratio, newey_west_tstat
from ReferentialData.dataLake import DataLake


def _clean_float(val: object, digits: int = 4) -> Optional[float]:
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, digits)


def build_dashboard_payload(
    lake_dir: Optional[str | Path] = None,
    model_id: str = "hrt_hybrid_2w",
    max_assets_per_snapshot: int = 60,
    snapshot_stride: int = 1,
) -> dict[str, Any]:
    """Extract compact JSON payload from ``datalake/derived/factor_models/model_id={model_id}``."""
    with DataLake(lake_dir) as lake:
        snap_df = lake.read_derived_factor_table(model_id, "snapshots")
        spec_df = lake.read_derived_factor_table(model_id, "eigen_spectrum")
        stab_df = lake.read_derived_factor_table(model_id, "factor_stability")
        asset_df = lake.read_derived_factor_table(model_id, "asset_diagnostics")
        oos_df = lake.read_derived_factor_table(model_id, "oos_performance")
        lake_root_str = str(lake.root)

    if snap_df.empty:
        raise RuntimeError(f"No derived snapshots found for model_id={model_id!r} in {lake_root_str}.")

    snap_df = snap_df.sort_values("as_of_date").reset_index(drop=True)
    total_snaps_full = len(snap_df)
    if snapshot_stride > 1 and len(snap_df) > 4:
        keep_idx = sorted(set(list(range(0, len(snap_df), snapshot_stride)) + [len(snap_df) - 1]))
        snap_df = snap_df.iloc[keep_idx].reset_index(drop=True)

    dates = snap_df["as_of_date"].astype(str).tolist()
    date_set = set(dates)

    # Group spectrum by as_of_date
    spec_by_date: dict[str, list[dict[str, Any]]] = {}
    if not spec_df.empty:
        spec_sub = spec_df[spec_df["as_of_date"].astype(str).isin(date_set)]
        for dt_key, grp in spec_sub.groupby("as_of_date", sort=False):
            g_sorted = grp.sort_values("rank")
            spec_by_date[str(dt_key)] = [
                {
                    "r": int(row.rank),
                    "ev": _clean_float(row.raw_eigenvalue, 4),
                    "vs": _clean_float(row.variance_share, 4),
                    "ne": _clean_float(row.effective_participation, 1),
                    "cls": str(row.regime_class),
                }
                for row in g_sorted.itertuples(index=False)
            ]

    # Group stability per date
    stab_by_date: dict[str, list[dict[str, Any]]] = {}
    if not stab_df.empty:
        stab_sub = stab_df[stab_df["as_of_date"].astype(str).isin(date_set)]
        for dt_key, grp in stab_sub.groupby("as_of_date", sort=False):
            stab_by_date[str(dt_key)] = [
                {
                    "f": str(row.factor_name),
                    "k": "RMT" if "rmt" in str(row.factor_kind) else "FUND",
                    "vol": _clean_float(getattr(row, "factor_vol_daily", np.nan), 5),
                    "c1": _clean_float(getattr(row, "signed_cosine_prev", np.nan), 4),
                    "cm": _clean_float(getattr(row, "matched_abs_cosine_prev", np.nan), 4),
                    "mp": str(getattr(row, "matched_prev_factor", "") or ""),
                    "c4": _clean_float(getattr(row, "cosine_lag_4w", np.nan), 4),
                    "c12": _clean_float(getattr(row, "cosine_lag_12w", np.nan), 4),
                    "c26": _clean_float(getattr(row, "cosine_lag_26w", np.nan), 4),
                    "to": _clean_float(getattr(row, "loading_turnover_l2", np.nan), 4),
                }
                for row in grp.itertuples(index=False)
            ]

    # Group top active long/short + representative assets per snapshot
    assets_by_date: dict[str, dict[str, Any]] = {}
    is_fundamental_ext = "beta_target" in snap_df.columns
    if not asset_df.empty:
        asset_sub = asset_df[asset_df["as_of_date"].astype(str).isin(date_set)]
        has_z_cols = "z_tug_of_war" in asset_sub.columns
        has_fund_cols = "z_sue_pead" in asset_sub.columns
        has_ou_cols = "ou_s_score" in asset_sub.columns
        for dt_key, grp in asset_sub.groupby("as_of_date", sort=False):
            work = grp.copy()
            tie_col = work["ou_s_score"].abs() if has_ou_cols else work["z_composite"].abs() if "z_composite" in work.columns else 0.0
            work["_abs_w"] = work["target_weight"].abs() + 1e-4 * tie_col
            top_g = work.sort_values("_abs_w", ascending=False).head(max_assets_per_snapshot)

            if has_ou_cols:
                valid_ou = work.dropna(subset=["ou_half_life_days", "ou_dickey_fuller_tstat"])
                valid_ou = valid_ou[valid_ou["ou_half_life_days"] <= 80.0]
                if len(valid_ou) > 180:
                    valid_ou = valid_ou.iloc[:: max(1, len(valid_ou) // 180)]
                scatter_pts = [
                    [
                        _clean_float(r.ou_half_life_days, 2),
                        _clean_float(r.ou_dickey_fuller_tstat, 2),
                        1 if bool(r.ou_active) else 0,
                        str(r.ticker),
                    ]
                    for r in valid_ou.itertuples(index=False)
                ]
            else:
                valid_f = work.dropna(subset=["market_beta", "z_composite"]) if "market_beta" in work.columns else work.head(0)
                if len(valid_f) > 180:
                    valid_f = valid_f.iloc[:: max(1, len(valid_f) // 180)]
                scatter_pts = [
                    [
                        _clean_float(r.market_beta, 2),
                        _clean_float(r.z_composite, 2),
                        1 if bool(getattr(r, "has_edgar_filing", False)) else 0,
                        str(r.ticker),
                    ]
                    for r in valid_f.itertuples(index=False)
                ]

            assets_by_date[str(dt_key)] = {
                "scatter": scatter_pts,
                "rows": [
                    {
                        "t": str(r.ticker),
                        "sec": str(r.sector),
                        "px": _clean_float(r.raw_close, 2),
                        "mdv": _clean_float(float(r.mdv_63) / 1e6, 1),
                        "iv": _clean_float(float(r.idio_vol_daily) * np.sqrt(252.0) * 100.0, 1),
                        "hl": _clean_float(getattr(r, "ou_half_life_days", getattr(r, "days_since_filing", np.nan)), 1),
                        "df": _clean_float(getattr(r, "ou_dickey_fuller_tstat", getattr(r, "market_beta", np.nan)), 2),
                        "s": _clean_float(getattr(r, "ou_s_score", getattr(r, "z_composite", np.nan)), 2),
                        "act": bool(getattr(r, "ou_active", getattr(r, "has_edgar_filing", False))),
                        "zou": _clean_float(getattr(r, "z_ou_rev", getattr(r, "z_sue_pead", np.nan)), 2) if (has_z_cols or has_fund_cols) else None,
                        "ztow": _clean_float(getattr(r, "z_tug_of_war", getattr(r, "z_quality_value", np.nan)), 2) if (has_z_cols or has_fund_cols) else None,
                        "zfl": _clean_float(getattr(r, "z_etf_flow", getattr(r, "z_earnings_peer_lead_lag", np.nan)), 2) if (has_z_cols or has_fund_cols) else None,
                        "zpr": _clean_float(getattr(r, "z_peer_lead_lag", getattr(r, "z_accrual_conservatism", np.nan)), 2) if (has_z_cols or has_fund_cols) else None,
                        "a2w": _clean_float(float(r.alpha_orth_2w) * 1e4, 1),
                        "w": _clean_float(float(r.target_weight) * 100.0, 2),
                    }
                    for r in top_g.itertuples(index=False)
                ],
            }

    has_sleeve_snap = "w_sleeve_tug_of_war" in snap_df.columns or "w_sleeve_sue_pead" in snap_df.columns
    snapshots_list = []
    for row in snap_df.itertuples(index=False):
        d = str(row.as_of_date)
        snapshots_list.append(
            {
                "d": d,
                "n": int(row.n_universe),
                "kt": int(row.n_factors_total),
                "kf": int(row.n_factors_fund),
                "kr": int(row.n_factors_rmt),
                "kg": int(row.n_glitches_filtered),
                "q": _clean_float(row.q_eff_residual, 3),
                "s2": _clean_float(row.mp_sigma_noise_sq, 3),
                "mpt": _clean_float(row.mp_threshold, 3),
                "e1": _clean_float(row.top1_eigenvalue, 2),
                "e1s": _clean_float(row.top1_var_share, 4),
                "exs": _clean_float(row.explained_var_share, 4),
                "cf": _clean_float(row.mean_fund_cosine, 4),
                "cfm": _clean_float(row.min_fund_cosine, 4),
                "cr": _clean_float(row.mean_rmt_matched_cosine, 4),
                "crm": _clean_float(row.min_rmt_matched_cosine, 4),
                "cs": _clean_float(row.subspace_mean_cosine, 4),
                "csm": _clean_float(row.subspace_min_cosine, 4),
                "jac": _clean_float(row.universe_jaccard, 4),
                "ou_n": int(getattr(row, "active_ou_names", 0)),
                "beta": _clean_float(getattr(row, "beta_target", np.nan), 3) if is_fundamental_ext else None,
                "w_ou": _clean_float(getattr(row, "w_sleeve_ou_rev", getattr(row, "w_sleeve_sue_pead", np.nan)), 3) if has_sleeve_snap else None,
                "w_tow": _clean_float(getattr(row, "w_sleeve_tug_of_war", getattr(row, "w_sleeve_quality_value", np.nan)), 3) if has_sleeve_snap else None,
                "w_fl": _clean_float(getattr(row, "w_sleeve_etf_flow", getattr(row, "w_sleeve_earnings_peer_lead_lag", np.nan)), 3) if has_sleeve_snap else None,
                "w_pr": _clean_float(getattr(row, "w_sleeve_peer_lead_lag", getattr(row, "w_sleeve_accrual_conservatism", np.nan)), 3) if has_sleeve_snap else None,
            }
        )

    # OOS daily backtest, sleeve comparison & attribution curves
    oos_payload: dict[str, Any] = {"dates": [], "kpis": {}, "sleeves": {}}
    if not oos_df.empty:
        oos_df = oos_df.sort_values("trade_date").reset_index(drop=True)
        g = oos_df["gross_pnl"].to_numpy(dtype=np.float64)
        n = oos_df["net_pnl"].to_numpy(dtype=np.float64)
        cum_g = np.cumsum(g)
        cum_n = np.cumsum(n)
        running_peak = np.maximum.accumulate(np.maximum(0.0, cum_n))
        dd_n = cum_n - running_peak

        has_sleeves = "net_pnl_tug_of_war" in oos_df.columns
        has_fund_sleeves = "net_pnl_sue_pead" in oos_df.columns
        n_trials = 6 if (has_sleeves or has_fund_sleeves) else 1
        g_sr = float(np.sqrt(252.0) * np.mean(g) / max(np.std(g, ddof=1), 1e-16))
        n_sr = float(np.sqrt(252.0) * np.mean(n) / max(np.std(n, ddof=1), 1e-16))
        hac = newey_west_tstat(n, holding_horizon_bars=10) if len(n) >= 10 else None
        dsr = deflated_sharpe_ratio(n, n_trials=n_trials) if len(n) >= 15 else None
        mean_to = float(np.mean(oos_df["turnover"]))
        eff_hold = (4.0 / mean_to) if mean_to > 1e-12 else 0.0
        tot_to = float(np.sum(oos_df["turnover"]))
        be_bps = (float(np.sum(g)) / tot_to * 1e4) if tot_to > 1e-12 else 0.0

        sleeves_dict: dict[str, Any] = {}
        sleeve_sr_dict: dict[str, float] = {}
        sleeve_pairs = (
            (
                ("ou_rev", "net_pnl_ou_rev"),
                ("tug_of_war", "net_pnl_tug_of_war"),
                ("etf_flow", "net_pnl_etf_flow"),
                ("peer_lead_lag", "net_pnl_peer_lead_lag"),
            )
            if has_sleeves
            else (
                ("ou_rev", "net_pnl_sue_pead"),
                ("tug_of_war", "net_pnl_quality_value"),
                ("etf_flow", "net_pnl_earnings_peer_lead_lag"),
                ("peer_lead_lag", "net_pnl_accrual_conservatism"),
            )
            if has_fund_sleeves
            else ()
        )
        for key, col in sleeve_pairs:
            if col in oos_df.columns:
                arr_s = np.nan_to_num(oos_df[col].to_numpy(dtype=np.float64), nan=0.0)
                sleeves_dict[key] = [round(float(x), 5) for x in np.cumsum(arr_s)]
                sd_s = float(np.std(arr_s, ddof=1))
                sleeve_sr_dict[key] = round(float(np.sqrt(252.0) * np.mean(arr_s) / sd_s), 2) if sd_s > 1e-16 else 0.0

        oos_payload = {
            "dates": oos_df["trade_date"].astype(str).tolist(),
            "cum_gross": [round(float(x), 5) for x in cum_g],
            "cum_net": [round(float(x), 5) for x in cum_n],
            "drawdown_net": [round(float(x), 5) for x in dd_n],
            "cum_fac_tilt": [round(float(x), 5) for x in np.cumsum(oos_df["factor_tilt_pnl"].to_numpy())],
            "cum_idio_tilt": [round(float(x), 5) for x in np.cumsum(oos_df["idio_tilt_pnl"].to_numpy())],
            "cum_fac_timing": [round(float(x), 5) for x in np.cumsum(oos_df["factor_timing_pnl"].to_numpy())],
            "cum_idio_timing": [round(float(x), 5) for x in np.cumsum(oos_df["idio_timing_pnl"].to_numpy())],
            "turnover": [round(float(x), 4) for x in oos_df["turnover"].to_numpy()],
            "sleeves": sleeves_dict,
            "sleeve_sharpes": sleeve_sr_dict,
            "kpis": {
                "gross_sharpe": round(g_sr, 2),
                "net_sharpe": round(n_sr, 2),
                "breakeven_bps": round(be_bps, 2),
                "max_drawdown": round(float(np.min(dd_n)), 4),
                "cum_net_pnl": round(float(cum_n[-1]), 4),
                "cum_gross_pnl": round(float(cum_g[-1]), 4),
                "nw_tstat": round(hac.t_stat, 2) if hac else 0.0,
                "nw_pval": round(hac.p_value_two_sided, 4) if hac else 1.0,
                "dsr_prob": round(dsr.deflated_sharpe_prob, 3) if dsr else 0.0,
                "n_trials": int(n_trials),
                "eff_hold_days": round(eff_hold, 1),
                "n_oos_days": int(len(oos_df)),
            },
        }

    mean_cf = float(snap_df["mean_fund_cosine"].dropna().mean()) if snap_df["mean_fund_cosine"].notna().any() else 0.0
    mean_cr = float(snap_df["mean_rmt_matched_cosine"].dropna().mean()) if snap_df["mean_rmt_matched_cosine"].notna().any() else 0.0
    mean_cs = float(snap_df["subspace_mean_cosine"].dropna().mean()) if snap_df["subspace_mean_cosine"].notna().any() else 0.0

    return {
        "model_id": model_id,
        "lake_root": lake_root_str,
        "summary": {
            "first_date": dates[0],
            "last_date": dates[-1],
            "n_snapshots": len(dates),
            "n_snapshots_total": int(total_snaps_full),
            "avg_universe": round(float(snap_df["n_universe"].mean()), 1),
            "max_universe": int(snap_df["n_universe"].max()),
            "avg_factors": round(float(snap_df["n_factors_total"].mean()), 1),
            "avg_rmt_factors": round(float(snap_df["n_factors_rmt"].mean()), 1),
            "mean_fund_cosine": round(mean_cf, 4),
            "mean_rmt_cosine": round(mean_cr, 4),
            "mean_subspace_cosine": round(mean_cs, 4),
        },
        "snapshots": snapshots_list,
        "spectra": spec_by_date,
        "stability": stab_by_date,
        "assets": assets_by_date,
        "oos": oos_payload,
    }


DASHBOARD_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HRT + RMT Linear Factor, Stability &amp; Multi-Signal Observatory</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased min-h-full p-3 sm:p-5">
  <div class="max-w-7xl mx-auto space-y-4 min-w-0">

    <!-- Header & Global Snapshot Scrubber -->
    <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 sm:p-4 space-y-3">
      <div class="flex flex-wrap items-start justify-between gap-3">
        <div class="min-w-0">
          <div class="flex items-center gap-2 flex-wrap">
            <h1 class="text-base sm:text-lg font-semibold tracking-tight">HRT Linear Factor, RMT Spectrum &amp; Mid-Frequency Alpha Observatory</h1>
            <span id="badge-model" class="text-xs font-mono px-2 py-0.5 rounded border border-[var(--border)] text-[var(--muted-foreground)]"></span>
          </div>
          <p id="subtitle-meta" class="text-xs text-[var(--muted-foreground)] mt-0.5"></p>
        </div>
        <div class="flex items-center gap-2 text-xs font-mono">
          <span class="text-[var(--muted-foreground)]">Snapshot:</span>
          <button id="btn-prev" class="px-2 py-1 rounded border border-[var(--border)] hover:bg-[var(--secondary)]">&larr;</button>
          <span id="lbl-active-date" class="px-2.5 py-1 rounded bg-[var(--secondary)] font-semibold tabular-nums"></span>
          <button id="btn-next" class="px-2 py-1 rounded border border-[var(--border)] hover:bg-[var(--secondary)]">&rarr;</button>
        </div>
      </div>

      <div class="flex items-center gap-3 pt-1">
        <span id="lbl-start-date" class="text-xs font-mono text-[var(--muted-foreground)] tabular-nums"></span>
        <input id="date-slider" type="range" min="0" max="0" value="0" class="w-full accent-[var(--primary)] cursor-pointer" />
        <span id="lbl-end-date" class="text-xs font-mono text-[var(--muted-foreground)] tabular-nums"></span>
      </div>
    </div>

    <!-- KPI Strip -->
    <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3">
        <div class="text-xs text-[var(--muted-foreground)]">PIT Equity Universe</div>
        <div id="kpi-universe" class="text-base sm:text-lg font-mono font-semibold tabular-nums mt-0.5">-</div>
        <div id="kpi-universe-sub" class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums mt-0.5"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3">
        <div class="text-xs text-[var(--muted-foreground)]">Retained Factors (Fund + RMT)</div>
        <div id="kpi-factors" class="text-base sm:text-lg font-mono font-semibold tabular-nums mt-0.5">-</div>
        <div id="kpi-factors-sub" class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums mt-0.5"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3">
        <div class="text-xs text-[var(--muted-foreground)]">Fund. Signed Cosine</div>
        <div id="kpi-cos-fund" class="text-base sm:text-lg font-mono font-semibold tabular-nums mt-0.5">-</div>
        <div id="kpi-cos-fund-sub" class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums mt-0.5"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3">
        <div class="text-xs text-[var(--muted-foreground)]">RMT Matched |Cosine|</div>
        <div id="kpi-cos-rmt" class="text-base sm:text-lg font-mono font-semibold tabular-nums mt-0.5">-</div>
        <div id="kpi-cos-rmt-sub" class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums mt-0.5"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3">
        <div class="text-xs text-[var(--muted-foreground)]">Subspace Grassmann Cos</div>
        <div id="kpi-cos-sub" class="text-base sm:text-lg font-mono font-semibold tabular-nums mt-0.5">-</div>
        <div id="kpi-cos-sub-min" class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums mt-0.5"></div>
      </div>
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3">
        <div class="text-xs text-[var(--muted-foreground)]">OOS Sharpe (VWAP t+1)</div>
        <div id="kpi-sharpe" class="text-base sm:text-lg font-mono font-semibold tabular-nums mt-0.5">-</div>
        <div id="kpi-sharpe-sub" class="text-xs text-[var(--muted-foreground)] font-mono tabular-nums mt-0.5"></div>
      </div>
    </div>

    <!-- Navigation Tabs -->
    <div class="flex overflow-x-auto whitespace-nowrap gap-1.5 border-b border-[var(--border)] pb-2 text-xs font-medium">
      <button data-tab="rmt" class="tab-btn px-3 py-1.5 rounded border border-[var(--border)]">1. RMT Eigen-Spectrum &amp; IPR</button>
      <button data-tab="stability" class="tab-btn px-3 py-1.5 rounded border border-[var(--border)]">2. Factor Cosine &amp; Subspace Stability</button>
      <button data-tab="pnl" class="tab-btn px-3 py-1.5 rounded border border-[var(--border)]">3. Multi-Signal Sleeves, VWAP PnL &amp; Attribution</button>
      <button data-tab="assets" class="tab-btn px-3 py-1.5 rounded border border-[var(--border)]">4. OU 2-Week Gate &amp; Cross-Sectional Explorer</button>
    </div>

    <!-- TAB 1: RMT SPECTRUM & IPR -->
    <section id="panel-rmt" class="space-y-3">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <div>
              <h2 class="text-sm font-semibold">Empirical Eigenvalues vs. Silverstein-Choi + Tracy-Widom Edge</h2>
              <p id="rmt-spec-caption" class="text-xs text-[var(--muted-foreground)]"></p>
            </div>
            <label class="text-xs flex items-center gap-1.5 text-[var(--muted-foreground)] cursor-pointer">
              <input id="chk-log-eig" type="checkbox" checked class="accent-[var(--primary)]" />
              Log10 y-axis
            </label>
          </div>
          <canvas id="cv-spectrum" class="w-full h-64 block"></canvas>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div>
            <h2 class="text-sm font-semibold">Eigenportfolio Effective Participation (N_eff = 1 / IPR)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Modes below the 2% localization floor are quarantined as single/pair-stock glitches rather than market risk factors.</p>
          </div>
          <canvas id="cv-ipr" class="w-full h-64 block"></canvas>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
        <div>
          <h2 class="text-sm font-semibold">Historical Market Mode Concentration &amp; Retained Variance Share</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Top-1 eigenvalue share (lambda_1 / N, macro correlation stress indicator) and retained factor variance across time.</p>
        </div>
        <canvas id="cv-rmt-history" class="w-full h-52 block"></canvas>
      </div>
    </section>

    <!-- TAB 2: COSINE STABILITY -->
    <section id="panel-stability" class="hidden space-y-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
        <div>
          <h2 class="text-sm font-semibold">Factor Loading &amp; Subspace Cosine Similarity Trajectory</h2>
          <p class="text-xs text-[var(--muted-foreground)]">High Grassmannian subspace cosine paired with a dip in RMT vector cosine indicates benign within-subspace eigen-rotation; simultaneous drops flag structural covariance breaks.</p>
        </div>
        <canvas id="cv-cosine-ts" class="w-full h-64 block"></canvas>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div>
            <h2 class="text-sm font-semibold">Multi-Lag Cosine Decay Curve</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Mean loading persistence across 1w, 4w, 12w, and 26w horizons at selected snapshot.</p>
          </div>
          <canvas id="cv-cosine-decay" class="w-full h-56 block"></canvas>
        </div>

        <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2 min-w-0">
          <div class="flex items-center justify-between">
            <h2 class="text-sm font-semibold">Per-Factor Cosine Stability &amp; L2 Turnover Breakdown</h2>
            <span id="stab-table-date" class="text-xs font-mono text-[var(--muted-foreground)]"></span>
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs font-mono border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">
                  <th class="py-1.5 pr-3">Factor</th>
                  <th class="py-1.5 px-2">Type</th>
                  <th class="py-1.5 px-2 text-right">Ann.Vol</th>
                  <th class="py-1.5 px-2 text-right">Cos(t,t-1)</th>
                  <th class="py-1.5 px-2 text-right">|Cos| Match</th>
                  <th class="py-1.5 px-2">Matched Prev</th>
                  <th class="py-1.5 px-2 text-right">Cos 4w</th>
                  <th class="py-1.5 px-2 text-right">Cos 12w</th>
                  <th class="py-1.5 px-2 text-right">Cos 26w</th>
                  <th class="py-1.5 pl-2 text-right">L2 Turn</th>
                </tr>
              </thead>
              <tbody id="tbody-stability"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 3: MULTI-SIGNAL SLEEVES, OOS PNL & HRT 4-WAY ATTRIBUTION -->
    <section id="panel-pnl" class="hidden space-y-3">
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div>
            <h2 class="text-sm font-semibold">Composite Gross vs. Net Performance (Next-Day VWAP_t+1)</h2>
            <p id="pnl-caption" class="text-xs text-[var(--muted-foreground)]"></p>
          </div>
          <canvas id="cv-pnl" class="w-full h-60 block"></canvas>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div>
            <h2 class="text-sm font-semibold">Orthogonal Alpha Sleeves Comparison (Net of 3 bps @ VWAP_t+1)</h2>
            <p id="sleeves-caption" class="text-xs text-[var(--muted-foreground)]"></p>
          </div>
          <canvas id="cv-sleeves" class="w-full h-60 block"></canvas>
        </div>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div>
            <h2 class="text-sm font-semibold">HRT Ex-Post 4-Way Cumulative PnL Attribution</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Decomposes realized gross return into Idiosyncratic Tilt (alpha_orthogonal), Factor Tilt, Factor Timing, and Idio Surprise.</p>
          </div>
          <canvas id="cv-attrib" class="w-full h-56 block"></canvas>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div>
            <h2 class="text-sm font-semibold">Causal Purged Empirical-Bayes Sleeve Combination Weights</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Weights evolve strictly from matured non-overlapping 2-week VWAP Rank-IC-IR (s + 1 + H &le; t).</p>
          </div>
          <canvas id="cv-sleeve-weights" class="w-full h-56 block"></canvas>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
        <div>
          <h2 class="text-sm font-semibold">Net Underwater Drawdown Profile</h2>
          <p class="text-xs text-[var(--muted-foreground)]">Peak-to-trough net return drawdown (unclipped tail extremes).</p>
        </div>
        <canvas id="cv-drawdown" class="w-full h-40 block"></canvas>
      </div>
    </section>

    <!-- TAB 4: CROSS-SECTIONAL OU & ASSET EXPLORER -->
    <section id="panel-assets" class="hidden space-y-3">
      <div class="grid grid-cols-1 lg:grid-cols-3 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2">
          <div>
            <h2 class="text-sm font-semibold">2-Week OU Stationarity Gate (Half-Life vs. DF t-stat)</h2>
            <p class="text-xs text-[var(--muted-foreground)]">Kendall bias-corrected half-life in [2.5, 25]d and Dickey-Fuller t &le; -2.20 separate mean reversion from unit-root drift.</p>
          </div>
          <canvas id="cv-ou-scatter" class="w-full h-64 block"></canvas>
        </div>

        <div class="lg:col-span-2 bg-[var(--card)] border border-[var(--border)] rounded-lg p-3.5 space-y-2 min-w-0">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h2 class="text-sm font-semibold">Top Cross-Sectional Orthogonal-Alpha &amp; Multi-Sleeve Holdings</h2>
            <input id="inp-search" type="text" placeholder="Filter ticker or sector..." class="text-xs px-2.5 py-1 rounded bg-[var(--background)] border border-[var(--border)] text-[var(--foreground)]" />
          </div>
          <div class="overflow-x-auto">
            <table class="w-full text-xs font-mono border-collapse">
              <thead>
                <tr class="border-b border-[var(--border)] text-left text-[var(--muted-foreground)]">
                  <th class="py-1.5 pr-2">Ticker</th>
                  <th class="py-1.5 px-2">Sector</th>
                  <th class="py-1.5 px-2 text-right">MDV($M)</th>
                  <th class="py-1.5 px-2 text-right">IdioVol%</th>
                  <th class="py-1.5 px-2 text-right">HL(d)</th>
                  <th class="py-1.5 px-2 text-right">z(OU)</th>
                  <th class="py-1.5 px-2 text-right">z(ToW)</th>
                  <th class="py-1.5 px-2 text-right">z(Flow)</th>
                  <th class="py-1.5 px-2 text-right">z(Peer)</th>
                  <th class="py-1.5 px-2 text-right">Alpha(bp)</th>
                  <th class="py-1.5 pl-2 text-right">Wt(%)</th>
                </tr>
              </thead>
              <tbody id="tbody-assets"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

  </div>

  <script>
    const DATA = __PAYLOAD_JSON__;

    let activeIdx = Math.max(0, DATA.snapshots.length - 1);
    let activeTab = 'rmt';

    function themePalette() {
      const cs = getComputedStyle(document.documentElement);
      const isLight = document.documentElement.classList.contains('light');
      const get = (k, fb) => (cs.getPropertyValue(k) || '').trim() || fb;
      return {
        fg: get('--foreground', isLight ? '#0f172a' : '#e2e8f0'),
        muted: get('--muted-foreground', isLight ? '#64748b' : '#94a3b8'),
        border: get('--border', isLight ? '#cbd5e1' : '#334155'),
        card: get('--card', isLight ? '#ffffff' : '#1e293b'),
        c1: get('--chart-1', '#0072B2'),
        c2: get('--chart-2', '#E69F00'),
        c3: get('--chart-3', '#009E73'),
        c4: get('--chart-4', '#D55E00'),
        c5: get('--chart-5', '#CC79A7'),
        c6: get('--chart-6', '#56B4E9'),
        err: get('--error', '#ef4444'),
        ok: get('--success', '#10b981'),
      };
    }

    function setupCanvas(id) {
      const cv = document.getElementById(id);
      if (!cv) return null;
      const rect = cv.getBoundingClientRect();
      const w = Math.max(260, rect.width || 520);
      const h = Math.max(140, rect.height || 220);
      const dpr = window.devicePixelRatio || 1;
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
      const ctx = cv.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      return { ctx, w, h };
    }

    function fmt(v, d = 2) {
      return (v === null || v === undefined || Number.isNaN(v)) ? '-' : Number(v).toFixed(d);
    }

    function updateHeaderAndKPIs() {
      const s = DATA.snapshots[activeIdx];
      if (!s) return;
      document.getElementById('badge-model').textContent = DATA.model_id;
      const totalSnaps = DATA.summary.n_snapshots_total || DATA.summary.n_snapshots;
      document.getElementById('subtitle-meta').textContent =
        `Derived Store: ${DATA.lake_root}/derived/factor_models/model_id=${DATA.model_id} | ${totalSnaps} causal snapshots (${DATA.summary.first_date} to ${DATA.summary.last_date}) | Avg N=${DATA.summary.avg_universe} equities`;
      document.getElementById('lbl-active-date').textContent = s.d;
      document.getElementById('lbl-start-date').textContent = DATA.summary.first_date;
      document.getElementById('lbl-end-date').textContent = DATA.summary.last_date;

      const slider = document.getElementById('date-slider');
      slider.max = Math.max(0, DATA.snapshots.length - 1);
      slider.value = activeIdx;

      document.getElementById('kpi-universe').textContent = `${s.n} eq`;
      document.getElementById('kpi-universe-sub').textContent = `Jaccard: ${fmt(s.jac, 3)} | OU pass: ${s.ou_n}`;

      document.getElementById('kpi-factors').textContent = `${s.kt} (${s.kf}F + ${s.kr}R)`;
      document.getElementById('kpi-factors-sub').textContent = `Var expl: ${fmt((s.exs || 0) * 100, 1)}% | Glitches: ${s.kg}`;

      document.getElementById('kpi-cos-fund').textContent = fmt(s.cf, 3);
      document.getElementById('kpi-cos-fund-sub').textContent = `Min: ${fmt(s.cfm, 3)} | Avg: ${fmt(DATA.summary.mean_fund_cosine, 3)}`;

      document.getElementById('kpi-cos-rmt').textContent = fmt(s.cr, 3);
      document.getElementById('kpi-cos-rmt-sub').textContent = `Min: ${fmt(s.crm, 3)} | Avg: ${fmt(DATA.summary.mean_rmt_cosine, 3)}`;

      document.getElementById('kpi-cos-sub').textContent = fmt(s.cs, 3);
      document.getElementById('kpi-cos-sub-min').textContent = `Worst angle cos: ${fmt(s.csm, 3)}`;

      const okpi = (DATA.oos && DATA.oos.kpis) || {};
      document.getElementById('kpi-sharpe').textContent =
        okpi.net_sharpe !== undefined ? `${fmt(okpi.net_sharpe, 2)} net / ${fmt(okpi.gross_sharpe, 2)} gr` : '-';
      document.getElementById('kpi-sharpe-sub').textContent =
        okpi.nw_tstat !== undefined ? `NW t=${fmt(okpi.nw_tstat, 2)} | DSR=${fmt(okpi.dsr_prob, 2)}` : '';
    }

    function drawAxes(ctx, pad, w, h, yMin, yMax, yFmt, xLabels, pal) {
      const pw = w - pad.l - pad.r;
      const ph = h - pad.t - pad.b;
      ctx.strokeStyle = pal.border;
      ctx.lineWidth = 1;
      ctx.font = '12px monospace';
      ctx.fillStyle = pal.muted;

      const ticks = 4;
      for (let i = 0; i <= ticks; i++) {
        const frac = i / ticks;
        const y = pad.t + ph * (1 - frac);
        const val = yMin + frac * (yMax - yMin);
        ctx.globalAlpha = 0.35;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(w - pad.r, y);
        ctx.stroke();
        ctx.globalAlpha = 1.0;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(yFmt(val), pad.l - 6, y);
      }

      if (xLabels && xLabels.length > 0) {
        ctx.textBaseline = 'top';
        const step = Math.max(1, Math.floor((xLabels.length - 1) / 4));
        for (let idx = 0; idx < xLabels.length; idx += step) {
          const x = pad.l + (xLabels.length === 1 ? pw / 2 : (idx / (xLabels.length - 1)) * pw);
          ctx.textAlign = idx === 0 ? 'left' : (idx + step >= xLabels.length ? 'right' : 'center');
          ctx.fillText(xLabels[idx], x, pad.t + ph + 6);
        }
      }
      return { pw, ph };
    }

    function drawRMTTab() {
      const pal = themePalette();
      const s = DATA.snapshots[activeIdx];
      if (!s) return;
      const spec = DATA.spectra[s.d] || [];
      const useLog = document.getElementById('chk-log-eig').checked;

      document.getElementById('rmt-spec-caption').textContent =
        `N=${s.n}, q_eff=${fmt(s.q, 3)}, noise_var=${fmt(s.s2, 3)}, MP+TW threshold=${fmt(s.mpt, 3)} | Top-1 eig=${fmt(s.e1, 2)} (${fmt((s.e1s || 0) * 100, 1)}% of trace)`;

      const c1 = setupCanvas('cv-spectrum');
      if (c1 && spec.length > 0) {
        const { ctx, w, h } = c1;
        const pad = { l: 48, r: 16, t: 16, b: 28 };
        const tr = (v) => useLog ? Math.log10(Math.max(0.05, v)) : v;
        const rawVals = spec.map(d => d.ev || 0.05);
        const mpt = s.mpt || 1.0;
        const yMin = useLog ? Math.min(tr(0.2), tr(Math.min(...rawVals))) : 0;
        const yMax = Math.max(tr(mpt) * 1.15, Math.max(...rawVals.map(tr)) * 1.06);
        const { pw, ph } = drawAxes(
          ctx, pad, w, h, yMin, yMax,
          (v) => useLog ? (Math.pow(10, v)).toFixed(1) : v.toFixed(1),
          spec.map(d => `#${d.r}`), pal
        );

        const yTh = pad.t + ph * (1 - (tr(mpt) - yMin) / Math.max(1e-9, yMax - yMin));
        ctx.save();
        ctx.strokeStyle = pal.c4;
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(pad.l, yTh);
        ctx.lineTo(w - pad.r, yTh);
        ctx.stroke();
        ctx.fillStyle = pal.c4;
        ctx.font = '12px monospace';
        ctx.textAlign = 'right';
        ctx.fillText(`MP+TW = ${fmt(mpt, 2)}`, w - pad.r - 4, Math.max(14, yTh - 8));
        ctx.restore();

        const barW = Math.max(3, Math.min(10, (pw / spec.length) * 0.62));
        spec.forEach((d, idx) => {
          const x = pad.l + ((idx + 0.5) / spec.length) * pw;
          const y = pad.t + ph * (1 - (tr(d.ev || 0.05) - yMin) / Math.max(1e-9, yMax - yMin));
          ctx.fillStyle = d.cls === 'rmt_signal' ? pal.c1 : (d.cls === 'rmt_glitch' ? pal.err : pal.muted);
          ctx.globalAlpha = d.cls === 'rmt_bulk' ? 0.5 : 0.95;
          ctx.fillRect(x - barW / 2, y, barW, pad.t + ph - y);
        });
        ctx.globalAlpha = 1.0;
      }

      const c2 = setupCanvas('cv-ipr');
      if (c2 && spec.length > 0) {
        const { ctx, w, h } = c2;
        const pad = { l: 48, r: 16, t: 16, b: 28 };
        const topSpec = spec.slice(0, 20);
        const yMax = Math.max(s.n * 0.85, ...topSpec.map(d => d.ne || 1));
        const { pw, ph } = drawAxes(ctx, pad, w, h, 0, yMax, v => Math.round(v).toString(), topSpec.map(d => `#${d.r}`), pal);

        const partFloor = Math.max(2.25, 0.02 * s.n);
        const yFl = pad.t + ph * (1 - partFloor / yMax);
        ctx.save();
        ctx.strokeStyle = pal.err;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.l, yFl);
        ctx.lineTo(w - pad.r, yFl);
        ctx.stroke();
        ctx.fillStyle = pal.err;
        ctx.font = '12px monospace';
        ctx.textAlign = 'right';
        ctx.fillText(`Glitch floor (${partFloor.toFixed(1)} eq)`, w - pad.r - 4, Math.max(14, yFl - 7));
        ctx.restore();

        const bw = Math.max(4, (pw / topSpec.length) * 0.65);
        topSpec.forEach((d, i) => {
          const x = pad.l + ((i + 0.5) / topSpec.length) * pw;
          const y = pad.t + ph * (1 - (d.ne || 0) / yMax);
          ctx.fillStyle = d.cls === 'rmt_signal' ? pal.c3 : (d.cls === 'rmt_glitch' ? pal.err : pal.muted);
          ctx.fillRect(x - bw / 2, y, bw, pad.t + ph - y);
        });
      }

      const c3 = setupCanvas('cv-rmt-history');
      if (c3 && DATA.snapshots.length > 1) {
        const { ctx, w, h } = c3;
        const pad = { l: 48, r: 16, t: 16, b: 26 };
        const shares = DATA.snapshots.map(x => (x.e1s || 0) * 100);
        const exShares = DATA.snapshots.map(x => (x.exs || 0) * 100);
        const yMax = Math.min(100, Math.max(60, ...exShares) * 1.05);
        const { pw, ph } = drawAxes(ctx, pad, w, h, 0, yMax, v => `${Math.round(v)}%`, DATA.snapshots.map(x => x.d), pal);

        const plotSeries = (arr, col, dash = []) => {
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.8;
          ctx.setLineDash(dash);
          ctx.beginPath();
          arr.forEach((v, i) => {
            const x = pad.l + (i / (arr.length - 1)) * pw;
            const y = pad.t + ph * (1 - v / yMax);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
          });
          ctx.stroke();
          ctx.restore();
        };
        plotSeries(exShares, pal.c3);
        plotSeries(shares, pal.c1);

        const xCur = pad.l + (activeIdx / Math.max(1, DATA.snapshots.length - 1)) * pw;
        ctx.strokeStyle = pal.c2;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(xCur, pad.t);
        ctx.lineTo(xCur, pad.t + ph);
        ctx.stroke();

        ctx.font = '12px monospace';
        ctx.fillStyle = pal.c3;
        ctx.textAlign = 'left';
        ctx.fillText('Total Retained Var %', pad.l + 8, pad.t + 10);
        ctx.fillStyle = pal.c1;
        ctx.fillText('Market Mode (eig_1 / N) %', pad.l + 175, pad.t + 10);
      }
    }

    function drawStabilityTab() {
      const pal = themePalette();
      const s = DATA.snapshots[activeIdx];
      if (!s) return;

      const c1 = setupCanvas('cv-cosine-ts');
      if (c1 && DATA.snapshots.length > 1) {
        const { ctx, w, h } = c1;
        const pad = { l: 48, r: 16, t: 18, b: 26 };
        const allVals = [];
        DATA.snapshots.forEach(x => {
          [x.cf, x.cr, x.cs, x.csm].forEach(v => { if (v !== null && v !== undefined) allVals.push(v); });
        });
        const yMin = Math.max(-0.2, Math.min(0.4, ...(allVals.length ? allVals : [0.4])) - 0.05);
        const yMax = 1.02;
        const { pw, ph } = drawAxes(ctx, pad, w, h, yMin, yMax, v => v.toFixed(2), DATA.snapshots.map(x => x.d), pal);

        const drawLine = (getter, col, dash = []) => {
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.8;
          ctx.setLineDash(dash);
          ctx.beginPath();
          let penDown = false;
          DATA.snapshots.forEach((item, i) => {
            const v = getter(item);
            if (v === null || v === undefined || Number.isNaN(v)) {
              penDown = false;
              return;
            }
            const x = pad.l + (i / (DATA.snapshots.length - 1)) * pw;
            const y = pad.t + ph * (1 - (v - yMin) / (yMax - yMin));
            if (!penDown) { ctx.moveTo(x, y); penDown = true; } else { ctx.lineTo(x, y); }
          });
          ctx.stroke();
          ctx.restore();
        };

        drawLine(x => x.cs, pal.c3);
        drawLine(x => x.cf, pal.c1);
        drawLine(x => x.cr, pal.c2);
        drawLine(x => x.csm, pal.c5, [4, 3]);

        const xCur = pad.l + (activeIdx / Math.max(1, DATA.snapshots.length - 1)) * pw;
        ctx.strokeStyle = pal.fg;
        ctx.globalAlpha = 0.4;
        ctx.beginPath();
        ctx.moveTo(xCur, pad.t);
        ctx.lineTo(xCur, pad.t + ph);
        ctx.stroke();
        ctx.globalAlpha = 1.0;

        ctx.font = '12px monospace';
        ctx.textAlign = 'left';
        const leg = [
          ['Subspace Mean Cos', pal.c3],
          ['Fund. Signed Cos', pal.c1],
          ['RMT Matched |Cos|', pal.c2],
          ['Subspace Min Cos', pal.c5],
        ];
        let lx = pad.l + 6;
        leg.forEach(([lbl, col]) => {
          ctx.fillStyle = col;
          ctx.fillText(lbl, lx, pad.t + 6);
          lx += lbl.length * 7.5 + 14;
        });
      }

      const rows = DATA.stability[s.d] || [];
      document.getElementById('stab-table-date').textContent = `Snapshot ${s.d} (${rows.length} factors)`;

      const c2 = setupCanvas('cv-cosine-decay');
      if (c2) {
        const { ctx, w, h } = c2;
        const pad = { l: 44, r: 16, t: 18, b: 28 };
        const avg = (arr) => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;
        const fundRows = rows.filter(r => r.k === 'FUND');
        const rmtRows = rows.filter(r => r.k === 'RMT');
        const lags = [
          ['1-Step', 'cm'],
          ['4w Lag', 'c4'],
          ['12w Lag', 'c12'],
          ['26w Lag', 'c26'],
        ];
        const { pw, ph } = drawAxes(ctx, pad, w, h, 0, 1.05, v => v.toFixed(2), lags.map(l => l[0]), pal);
        const grpW = pw / lags.length;
        lags.forEach(([lbl, key], i) => {
          const vf = avg(fundRows.map(r => r[key]).filter(v => v !== null && v !== undefined));
          const vr = avg(rmtRows.map(r => r[key]).filter(v => v !== null && v !== undefined));
          const cx = pad.l + (i + 0.5) * grpW;
          const bw = Math.min(20, grpW * 0.28);
          if (vf !== null) {
            const yf = pad.t + ph * (1 - Math.max(0, vf) / 1.05);
            ctx.fillStyle = pal.c1;
            ctx.fillRect(cx - bw - 2, yf, bw, pad.t + ph - yf);
          }
          if (vr !== null) {
            const yr = pad.t + ph * (1 - Math.max(0, vr) / 1.05);
            ctx.fillStyle = pal.c2;
            ctx.fillRect(cx + 2, yr, bw, pad.t + ph - yr);
          }
        });
        ctx.font = '12px monospace';
        ctx.textAlign = 'left';
        ctx.fillStyle = pal.c1;
        ctx.fillText('Fundamental', pad.l + 6, pad.t + 6);
        ctx.fillStyle = pal.c2;
        ctx.fillText('RMT Statistical', pad.l + 102, pad.t + 6);
      }

      const tbody = document.getElementById('tbody-stability');
      tbody.innerHTML = rows.map(r => {
        const annVol = r.vol !== null ? (r.vol * Math.sqrt(252) * 100).toFixed(1) + '%' : '-';
        return `<tr class="border-b border-[var(--border)]/50 hover:bg-[var(--secondary)]/40">
          <td class="py-1.5 pr-3 font-semibold">${r.f}</td>
          <td class="py-1.5 px-2 text-[var(--muted-foreground)]">${r.k}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${annVol}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.c1, 3)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums font-semibold">${fmt(r.cm, 3)}</td>
          <td class="py-1.5 px-2 text-[var(--muted-foreground)]">${r.mp || '-'}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.c4, 3)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.c12, 3)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.c26, 3)}</td>
          <td class="py-1.5 pl-2 text-right tabular-nums">${fmt(r.to, 3)}</td>
        </tr>`;
      }).join('');
    }

    function drawPnLTab() {
      const pal = themePalette();
      const oos = DATA.oos || {};
      const dates = oos.dates || [];
      if (!dates.length) return;
      const k = oos.kpis || {};
      document.getElementById('pnl-caption').textContent =
        `${k.n_oos_days} OOS days | Gross SR=${fmt(k.gross_sharpe, 2)}, Net SR=${fmt(k.net_sharpe, 2)} (breakeven=${fmt(k.breakeven_bps, 1)} bps) | NW t=${fmt(k.nw_tstat, 2)} | DSR(M=${k.n_trials || 1})=${fmt(k.dsr_prob, 2)}`;

      const slv = oos.sleeves || {};
      const ssr = oos.sleeve_sharpes || {};
      if (slv.tug_of_war) {
        document.getElementById('sleeves-caption').textContent =
          `Net SR @ VWAP_t+1 — Composite: ${fmt(k.net_sharpe, 2)} | Tug-of-War: ${fmt(ssr.tug_of_war, 2)} | ETF Flow: ${fmt(ssr.etf_flow, 2)} | Peer Lead-Lag: ${fmt(ssr.peer_lead_lag, 2)} | OU Only: ${fmt(ssr.ou_rev, 2)}`;
      } else {
        document.getElementById('sleeves-caption').textContent = 'Single-sleeve baseline run.';
      }

      const plotMulti = (canvasId, seriesList, yFmt, xLabelsOverride = null) => {
        const cv = setupCanvas(canvasId);
        if (!cv || !seriesList.length) return;
        const { ctx, w, h } = cv;
        const pad = { l: 54, r: 16, t: 18, b: 26 };
        let yMin = 0, yMax = 0;
        seriesList.forEach(s => s.data.forEach(v => {
          if (v !== null && v !== undefined) {
            if (v < yMin) yMin = v;
            if (v > yMax) yMax = v;
          }
        }));
        const span = Math.max(1e-4, yMax - yMin);
        yMin -= 0.06 * span;
        yMax += 0.12 * span;
        const { pw, ph } = drawAxes(ctx, pad, w, h, yMin, yMax, yFmt, xLabelsOverride || dates, pal);

        seriesList.forEach(s => {
          ctx.save();
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.width || 1.8;
          ctx.setLineDash(s.dash || []);
          ctx.beginPath();
          let pen = false;
          s.data.forEach((v, i) => {
            if (v === null || v === undefined || Number.isNaN(v)) { pen = false; return; }
            const x = pad.l + (i / Math.max(1, s.data.length - 1)) * pw;
            const y = pad.t + ph * (1 - (v - yMin) / (yMax - yMin));
            if (!pen) { ctx.moveTo(x, y); pen = true; } else { ctx.lineTo(x, y); }
          });
          ctx.stroke();
          ctx.restore();
        });

        ctx.font = '12px monospace';
        ctx.textAlign = 'left';
        let lx = pad.l + 6;
        seriesList.forEach(s => {
          ctx.fillStyle = s.color;
          ctx.fillText(s.label, lx, pad.t + 6);
          lx += s.label.length * 7.3 + 12;
        });
      };

      plotMulti('cv-pnl', [
        { label: 'Gross Cum Return', data: oos.cum_gross, color: pal.c1, dash: [4, 3] },
        { label: 'Net Cum Return (VWAP t+1)', data: oos.cum_net, color: pal.c3, width: 2.3 },
      ], v => `${(v * 100).toFixed(1)}%`);

      const sleeveSeries = [{ label: 'Composite', data: oos.cum_net, color: pal.c3, width: 2.4 }];
      if (slv.tug_of_war) sleeveSeries.push({ label: 'Tug-of-War', data: slv.tug_of_war, color: pal.c1 });
      if (slv.etf_flow) sleeveSeries.push({ label: 'ETF Flow', data: slv.etf_flow, color: pal.c2 });
      if (slv.peer_lead_lag) sleeveSeries.push({ label: 'Peer Lead-Lag', data: slv.peer_lead_lag, color: pal.c5 });
      if (slv.ou_rev) sleeveSeries.push({ label: 'OU Only', data: slv.ou_rev, color: pal.c4, dash: [3, 3] });
      plotMulti('cv-sleeves', sleeveSeries, v => `${(v * 100).toFixed(1)}%`);

      plotMulti('cv-attrib', [
        { label: 'Idio Tilt (alpha_perp)', data: oos.cum_idio_tilt, color: pal.c3, width: 2.1 },
        { label: 'Factor Tilt', data: oos.cum_fac_tilt, color: pal.c1 },
        { label: 'Factor Timing', data: oos.cum_fac_timing, color: pal.c2 },
        { label: 'Idio Timing', data: oos.cum_idio_timing, color: pal.c5, dash: [3, 3] },
      ], v => `${(v * 100).toFixed(0)}%`);

      if (DATA.snapshots.length > 1 && DATA.snapshots[0].w_tow !== null && DATA.snapshots[0].w_tow !== undefined) {
        plotMulti('cv-sleeve-weights', [
          { label: 'Tug-of-War', data: DATA.snapshots.map(x => x.w_tow), color: pal.c1, width: 1.9 },
          { label: 'ETF Flow', data: DATA.snapshots.map(x => x.w_fl), color: pal.c2, width: 1.9 },
          { label: 'Peer Lead-Lag', data: DATA.snapshots.map(x => x.w_pr), color: pal.c5, width: 1.9 },
          { label: 'OU Rev', data: DATA.snapshots.map(x => x.w_ou), color: pal.c4, dash: [3, 3] },
        ], v => `${Math.round(v * 100)}%`, DATA.snapshots.map(x => x.d));
      }

      plotMulti('cv-drawdown', [
        { label: `Underwater Drawdown (Max ${((k.max_drawdown || 0) * 100).toFixed(1)}%)`, data: oos.drawdown_net, color: pal.err, width: 1.8 },
      ], v => `${(v * 100).toFixed(1)}%`);
    }

    function drawAssetsTab() {
      const pal = themePalette();
      const s = DATA.snapshots[activeIdx];
      if (!s) return;
      const pack = DATA.assets[s.d] || { scatter: [], rows: [] };

      const cv = setupCanvas('cv-ou-scatter');
      if (cv) {
        const { ctx, w, h } = cv;
        const pad = { l: 44, r: 16, t: 16, b: 28 };
        const xMax = 60, yMin = -6.0, yMax = 0.5;
        const { pw, ph } = drawAxes(ctx, pad, w, h, yMin, yMax, v => v.toFixed(1), ['0d', '15d', '30d', '45d', '60d'], pal);

        const xLo = pad.l + (2.5 / xMax) * pw;
        const xHi = pad.l + (25.0 / xMax) * pw;
        const yGate = pad.t + ph * (1 - (-2.20 - yMin) / (yMax - yMin));
        ctx.save();
        ctx.fillStyle = pal.c3;
        ctx.globalAlpha = 0.12;
        ctx.fillRect(xLo, yGate, xHi - xLo, pad.t + ph - yGate);
        ctx.globalAlpha = 0.85;
        ctx.strokeStyle = pal.c3;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(xLo, yGate, xHi - xLo, pad.t + ph - yGate);
        ctx.restore();

        pack.scatter.forEach(([hl, df, act]) => {
          if (hl === null || df === null) return;
          const x = pad.l + (Math.min(xMax, Math.max(0, hl)) / xMax) * pw;
          const y = pad.t + ph * (1 - (Math.min(yMax, Math.max(yMin, df)) - yMin) / (yMax - yMin));
          ctx.fillStyle = act ? pal.c3 : pal.muted;
          ctx.globalAlpha = act ? 0.9 : 0.45;
          ctx.beginPath();
          ctx.arc(x, y, act ? 3.2 : 2.3, 0, Math.PI * 2);
          ctx.fill();
        });
        ctx.globalAlpha = 1.0;
      }

      const q = (document.getElementById('inp-search').value || '').trim().toUpperCase();
      const filtered = pack.rows.filter(r => !q || r.t.includes(q) || r.sec.toUpperCase().includes(q));
      document.getElementById('tbody-assets').innerHTML = filtered.slice(0, 40).map(r => {
        const wCls = (r.w || 0) > 0.01 ? 'text-[var(--success)]' : ((r.w || 0) < -0.01 ? 'text-[var(--error)]' : '');
        return `<tr class="border-b border-[var(--border)]/50 hover:bg-[var(--secondary)]/40">
          <td class="py-1.5 pr-2 font-semibold">${r.t}</td>
          <td class="py-1.5 px-2 text-[var(--muted-foreground)]">${r.sec}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.mdv, 1)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.iv, 1)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.hl, 1)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.zou, 2)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.ztow, 2)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.zfl, 2)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.zpr, 2)}</td>
          <td class="py-1.5 px-2 text-right tabular-nums">${fmt(r.a2w, 1)}</td>
          <td class="py-1.5 pl-2 text-right tabular-nums font-semibold ${wCls}">${fmt(r.w, 2)}%</td>
        </tr>`;
      }).join('');
    }

    function renderAll() {
      updateHeaderAndKPIs();
      document.querySelectorAll('.tab-btn').forEach(btn => {
        const on = btn.dataset.tab === activeTab;
        btn.className = `tab-btn px-3 py-1.5 rounded border text-xs font-medium ${
          on ? 'bg-[var(--primary)] text-[var(--primary-foreground)] border-[var(--primary)]'
             : 'bg-[var(--card)] text-[var(--muted-foreground)] border-[var(--border)] hover:text-[var(--foreground)]'
        }`;
      });
      ['rmt', 'stability', 'pnl', 'assets'].forEach(t => {
        document.getElementById(`panel-${t}`).classList.toggle('hidden', t !== activeTab);
      });
      if (activeTab === 'rmt') drawRMTTab();
      else if (activeTab === 'stability') drawStabilityTab();
      else if (activeTab === 'pnl') drawPnLTab();
      else if (activeTab === 'assets') drawAssetsTab();
    }

    document.getElementById('date-slider').addEventListener('input', (e) => {
      activeIdx = Number(e.target.value);
      renderAll();
    });
    document.getElementById('btn-prev').addEventListener('click', () => {
      activeIdx = Math.max(0, activeIdx - 1);
      renderAll();
    });
    document.getElementById('btn-next').addEventListener('click', () => {
      activeIdx = Math.min(DATA.snapshots.length - 1, activeIdx + 1);
      renderAll();
    });
    document.getElementById('chk-log-eig').addEventListener('change', drawRMTTab);
    document.getElementById('inp-search').addEventListener('input', drawAssetsTab);
    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        activeTab = btn.dataset.tab;
        renderAll();
      });
    });
    window.addEventListener('resize', renderAll);
    window.addEventListener('themechange', renderAll);

    renderAll();
  </script>
</body>
</html>
"""


def render_dashboard_html(
    lake_dir: Optional[str | Path] = None,
    model_id: str = "hrt_hybrid_2w",
    out_path: Optional[str | Path] = None,
    max_assets_per_snapshot: int = 60,
    snapshot_stride: int = 1,
) -> str:
    """Compile self-contained interactive HTML dashboard from derived factor Parquet tables."""
    payload = build_dashboard_payload(
        lake_dir=lake_dir,
        model_id=model_id,
        max_assets_per_snapshot=max_assets_per_snapshot,
        snapshot_stride=snapshot_stride,
    )
    payload_json = json.dumps(payload, separators=(",", ":"))
    html = DASHBOARD_HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(html, encoding="utf-8")
    return html


def main() -> None:
    cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(description="Generate or serve the HRT+RMT Derived Factor Dashboard.")
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Parquet DataLake root")
    parser.add_argument("--model-id", default="hrt_hybrid_2w", help="Derived factor model ID")
    parser.add_argument("--out", default="factor_rmt_dashboard.html", help="Output standalone HTML path")
    parser.add_argument("--stride", type=int, default=1, help="Optional snapshot stride for compact HTML exports")
    parser.add_argument("--serve", action="store_true", help="Serve live HTTP dashboard via FastAPI/uvicorn")
    parser.add_argument("--port", type=int, default=8050, help="HTTP port when --serve is enabled")
    args = parser.parse_args()

    html = render_dashboard_html(
        lake_dir=args.lake_dir,
        model_id=args.model_id,
        out_path=args.out,
        snapshot_stride=max(1, args.stride),
    )
    print(f"Generated interactive factor dashboard ({len(html):,} bytes) -> {Path(args.out).resolve()}")

    if args.serve:
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse
        import uvicorn

        app = FastAPI(title="HRT+RMT Factor & Stability Dashboard")

        @app.get("/", response_class=HTMLResponse)
        def index() -> str:
            return render_dashboard_html(lake_dir=args.lake_dir, model_id=args.model_id, out_path=None)

        uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
