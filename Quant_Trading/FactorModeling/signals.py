"""Orthogonal Mid-Frequency (2-Week / H=10d) Alpha Sleeves & Purged Shrinkage Combiner.

Implements four pre-committed, hypothesis-driven mid-frequency predictors layered
onto the Hybrid Barra + RMT GLS residual spine (``N_trials = 5`` total including the
composite, recorded upfront for Deflated Sharpe Ratio accounting):

  1. ``ou_rev`` — Stationarity-Gated Idiosyncratic OU Reversal:
       4-gate unit-root & timescale filtered cumulative GLS residual reversion
       (Kendall bias-corrected ``tau_{1/2} in [2.5, 25]d``, ``t_DF <= -2.20``,
       uncentered ``MSR(10) <= 1.00``).
  2. ``tug_of_war`` — GLS-Residualized Overnight vs. Intraday Return Split
       (Lou, Polk & Skouras, JFE 2019):
       20-day EWMA spread between factor-stripped overnight returns (institutional
       news underreaction -> continuation) minus factor-stripped intraday returns
       (retail/impatient liquidity overreaction -> reversal). Persists across
       2-4 weeks and survives next-day ``VWAP_{t+1}`` execution latency.
  3. ``etf_flow`` — Knowledge-Time Lagged ETF Creation/Redemption Flow Pressure
       (Ben-David, Franzoni & Moussawi, JF 2018):
       Projects daily ``etf_nav_flows.fund_flow`` onto lagged quarterly
       ``etf_constituents`` basket weights strictly enforcing real-world custodian
       knowledge time (``trade_date > effective_date`` AND ``trade_date >= processed_date``),
       scaled by causal 63-day stock MDV. Trades contrarian mean reversion against
       non-fundamental AP basket flow pressure after GLS factor neutralization.
  4. ``peer_lead_lag`` — Sparse K-NN Subspace Cosine Peer Lead-Lag Diffusion:
       Builds a zero-diagonal (``W_{ii} = 0``) top-K squared-cosine peer graph in
       risk-weighted factor loading space ``Sigma_f^{1/2} B_t`` and GLS-orthogonalizes
       10-day peer returns ``W r_{t-9:t}`` against ``B_t`` to isolate localized
       sub-industry information diffusion without self-return leakage.

Combines active sleeves via ``PurgedSignalCombiner``: a strictly causal Empirical-Bayes
Rank-IC-IR shrinkage combiner that evaluates historical forecasts ONLY after their
full ``VWAP_{s+1} -> VWAP_{s+1+H}`` holding window has matured (``s + 1 + H <= t``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import linalg as sla
from scipy import stats as sstats

from FactorModeling.estimators import cross_sectional_standardize, ewma_observation_weights
from FactorModeling.hrt_linear_model import LinearFactorRiskModel
from FactorModeling.stat_arb_2w import (
    OUResidualDiagnostics,
    TwoWeekStatArbConfig,
    fit_ou_residual_diagnostics,
)
from ReferentialData.dataLake import DataLake

SLEEVE_NAMES: tuple[str, ...] = (
    "ou_rev",
    "tug_of_war",
    "etf_flow",
    "peer_lead_lag",
)


@dataclass(frozen=True)
class MultiSignalConfig:
    """Pre-committed hyperparameters for the 4-sleeve 2-week alpha suite."""

    holding_horizon_days: int = 10
    tow_lookback_days: int = 20
    tow_half_life_days: float = 10.0
    etf_flow_lookback_days: int = 10
    etf_flow_half_life_days: float = 5.0
    peer_lookback_days: int = 10
    peer_top_k: int = 15
    combiner_ewma_half_life_snaps: float = 26.0
    combiner_prior_pseudocount: float = 16.0
    combiner_prior_ir: float = 0.25
    conviction_deadzone_z: float = 0.75  # matches TwoWeekStatArbConfig.entry_s_score
    expected_return_ic_scale: float = 0.08
    n_precommitted_trials: int = 6  # 4 sleeves + raw dense composite + deadzone/scale-consistent composite


@dataclass
class CrossSectionalSignalBundle:
    """Orthogonalized cross-sectional sleeve z-scores, weights, and 2-week forecast."""

    sleeve_orth_z: dict[str, np.ndarray]  # each (N_sel,) in col(B)^{perp_GLS}
    sleeve_active: dict[str, bool]
    sleeve_weights: dict[str, float]
    sleeve_trailing_ic: dict[str, float]
    composite_orth_z: np.ndarray
    expected_2w_alpha_orth: np.ndarray
    ou_diagnostics: OUResidualDiagnostics


def _soft_threshold_z(z_vec: np.ndarray, deadzone: float) -> np.ndarray:
    """Suppress sub-spread middle-decile noise |z| <= deadzone while preserving tail monotonicity."""
    if deadzone <= 0.0:
        return z_vec
    return np.sign(z_vec) * np.maximum(0.0, np.abs(z_vec) - deadzone)


def _gls_orthogonalize_and_scale(
    raw_score: np.ndarray,
    model: LinearFactorRiskModel,
    deadzone_z: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """Winsorize, optionally soft-threshold weak middle-decile noise, and GLS-orthogonalize."""
    s = np.asarray(raw_score, dtype=np.float64)
    finite = np.isfinite(s)
    if np.sum(finite) < 5 or float(np.nanstd(s[finite])) <= 1e-12:
        return np.zeros(model.n_assets, dtype=np.float64), False

    z = cross_sectional_standardize(np.where(finite, s, 0.0), cap_z=3.5)
    if deadzone_z > 0.0:
        z = _soft_threshold_z(z, deadzone_z)
    if float(np.std(z)) <= 1e-12:
        return np.zeros(model.n_assets, dtype=np.float64), False

    orth = model.decompose_alpha(z, mode="gls").alpha_orthogonal
    std_orth = float(np.std(orth))
    if std_orth <= 1e-12:
        return np.zeros(model.n_assets, dtype=np.float64), False
    return orth / std_orth, True


def compute_tug_of_war_signal(
    overnight_ret_win: np.ndarray,
    intraday_ret_win: np.ndarray,
    model: LinearFactorRiskModel,
    half_life_days: float = 10.0,
) -> np.ndarray:
    """Compute GLS-residualized Overnight-minus-Intraday Tug-of-War score."""
    r_ov = np.where(np.isfinite(overnight_ret_win), overnight_ret_win, 0.0)
    r_in = np.where(np.isfinite(intraday_ret_win), intraday_ret_win, 0.0)
    t_obs = r_ov.shape[0]
    if t_obs < 5 or r_in.shape != r_ov.shape:
        return np.zeros(model.n_assets, dtype=np.float64)

    _, eps_ov = model.estimate_cross_sectional_factor_returns(r_ov, mode="gls")
    _, eps_in = model.estimate_cross_sectional_factor_returns(r_in, mode="gls")

    w = ewma_observation_weights(t_obs, half_life_days)
    spread = np.sum((eps_ov - eps_in) * w[:, None], axis=0)
    idio_vol = np.sqrt(np.maximum(model.idio_var, 1e-12))
    return spread / idio_vol


def compute_etf_flow_pressure_signal(
    etf_dollar_flow_win: np.ndarray,
    mdv_63_sel: np.ndarray,
    half_life_days: float = 5.0,
) -> np.ndarray:
    """Compute contrarian (-1) non-fundamental ETF basket dollar flow shock / MDV_63."""
    flows = np.where(np.isfinite(etf_dollar_flow_win), etf_dollar_flow_win, 0.0)
    t_obs = flows.shape[0]
    if t_obs < 1 or float(np.max(np.abs(flows))) <= 1e-6:
        return np.zeros(mdv_63_sel.shape[0], dtype=np.float64)

    w = ewma_observation_weights(t_obs, half_life_days)
    agg_dollar_flow = np.sum(flows * w[:, None], axis=0) * float(t_obs)
    safe_mdv = np.maximum(np.where(np.isfinite(mdv_63_sel), mdv_63_sel, 1e6), 1_000_000.0)
    flow_pressure = agg_dollar_flow / safe_mdv
    # Contrarian sign: heavy mechanical AP buying overshoots and mean-reverts over 2 weeks
    return -flow_pressure


def compute_peer_lead_lag_signal(
    cc_ret_win: np.ndarray,
    model: LinearFactorRiskModel,
    top_k: int = 15,
) -> np.ndarray:
    """Compute zero-diagonal sparse K-NN loading-cosine peer cluster return."""
    r_win = np.where(np.isfinite(cc_ret_win), cc_ret_win, 0.0)
    n_assets = model.n_assets
    if r_win.shape[0] < 2 or n_assets < 6 or model.n_factors < 2:
        return np.zeros(n_assets, dtype=np.float64)

    # Risk-weight factor loadings by symmetric factor covariance square-root Sigma_f^{1/2}
    eigvals, eigvecs = np.linalg.eigh(0.5 * (model.factor_cov + model.factor_cov.T))
    sqrt_cov = (eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]) @ eigvecs.T
    b_risk = model.loadings @ sqrt_cov  # (N, K)

    norms = np.linalg.norm(b_risk, axis=1, keepdims=True)
    valid_rows = (norms[:, 0] > 1e-12)
    if np.sum(valid_rows) < 6:
        return np.zeros(n_assets, dtype=np.float64)

    b_unit = np.zeros_like(b_risk)
    b_unit[valid_rows] = b_risk[valid_rows] / norms[valid_rows]

    cos_mat = b_unit @ b_unit.T
    # Strictly zero self-contribution on diagonal!
    np.fill_diagonal(cos_mat, -1.0)

    k_eff = min(int(top_k), max(3, n_assets // 10), n_assets - 1)
    # Partition top-k neighbors per row in O(N^2) without full sort overhead
    part_idx = np.argpartition(cos_mat, -k_eff, axis=1)[:, -k_eff:]
    rows_idx = np.arange(n_assets)[:, None]
    top_cos = np.maximum(0.0, cos_mat[rows_idx, part_idx])
    weights_top = top_cos * top_cos  # squared-cosine local kernel

    adj = np.zeros((n_assets, n_assets), dtype=np.float64)
    adj[rows_idx, part_idx] = weights_top
    row_sums = np.sum(adj, axis=1, keepdims=True)
    has_peers = row_sums[:, 0] > 1e-12
    adj[has_peers] = adj[has_peers] / row_sums[has_peers]

    cum_ret = np.sum(r_win, axis=0)
    peer_ret = adj @ cum_ret
    idio_vol = np.sqrt(np.maximum(model.idio_var, 1e-12))
    return np.where(has_peers, peer_ret / idio_vol, 0.0)


def build_point_in_time_etf_flow_panel(
    lake: DataLake,
    dates: pd.DatetimeIndex,
    equities: list[str],
    start_date: str,
    end_date: str,
) -> np.ndarray:
    """Build knowledge-time causal ``(T, N)`` daily stock-level ETF dollar flow matrix.

    Enforces strict knowledge-time causality:
      - An ``etf_nav_flows`` row with ``(effective_date, processed_date)`` is mapped
        to the earliest NYSE trading date ``d`` satisfying BOTH
        ``d > effective_date`` (at least T+1 post-close custodian publication lag)
        AND ``d >= COALESCE(processed_date, effective_date)``.
      - Projects daily ETF dollar flows through the most recent quarterly
        ``etf_constituents`` snapshot whose ``MAX(effective_date, processed_date) < d``.
    """
    t_total = len(dates)
    n_eq = len(equities)
    flow_mat = np.zeros((t_total, n_eq), dtype=np.float64)
    if t_total == 0 or n_eq == 0:
        return flow_mat

    nav_dir = lake.root / "etf_nav_flows"
    const_dir = lake.root / "etf_constituents"
    if not nav_dir.is_dir() or not const_dir.is_dir():
        return flow_mat

    nav_files = [
        f for f in sorted(nav_dir.rglob("part.parquet")) if f.is_file() and f.stat().st_size > 0
    ]
    const_files = [
        f for f in sorted(const_dir.rglob("part.parquet")) if f.is_file() and f.stat().st_size > 0
    ]
    if not nav_files or not const_files:
        return flow_mat

    # Sample quarterly constituent partitions (+ earliest & latest) to bound SMB I/O
    if len(const_files) > 12:
        sampled = [
            f
            for f in const_files
            if any(m in f.parent.name for m in ("month=03", "month=06", "month=09", "month=12"))
        ]
        if const_files[0] not in sampled:
            sampled.insert(0, const_files[0])
        if const_files[-1] not in sampled:
            sampled.append(const_files[-1])
        const_files = sorted(set(sampled))

    eq_to_col = {t: i for i, t in enumerate(equities)}
    date_strs = np.array([d.strftime("%Y-%m-%d") for d in dates])

    # 1. Extract 1 snapshot date per quarterly file for all ETFs holding universe equities
    snapshots: list[tuple[str, dict[str, int], np.ndarray]] = []
    # Each entry: (knowledge_ready_date_str, etf_to_row_dict, weights_sparse_or_dense (E_q, N))
    all_relevant_etfs: set[str] = set()

    for cfile in const_files:
        fsql = lake._sql_file_list([cfile])
        df_c = lake.connection.execute(
            f"""
            WITH snap_dt AS (
                SELECT MIN(effective_date) AS target_dt
                FROM read_parquet({fsql}, union_by_name=true)
                WHERE effective_date IS NOT NULL
            )
            SELECT
                UPPER(TRIM(s.composite_ticker)) AS etf,
                UPPER(TRIM(s.constituent_ticker)) AS tkr,
                MAX(CAST(s.weight AS DOUBLE)) AS w,
                MAX(COALESCE(CAST(s.processed_date AS VARCHAR), CAST(s.effective_date AS VARCHAR))) AS proc_dt,
                MAX(CAST(s.effective_date AS VARCHAR)) AS eff_dt
            FROM read_parquet({fsql}, union_by_name=true) s
            JOIN snap_dt d ON s.effective_date = d.target_dt
            WHERE s.composite_ticker IS NOT NULL
              AND s.constituent_ticker IS NOT NULL
              AND s.weight IS NOT NULL
              AND CAST(s.weight AS DOUBLE) > 0.0
              AND CAST(s.weight AS DOUBLE) <= 1.0
            GROUP BY 1, 2
            """
        ).df()
        if df_c.empty:
            continue

        df_c = df_c[df_c["tkr"].isin(eq_to_col)]
        if df_c.empty:
            continue

        eff_max = str(df_c["eff_dt"].max())[:10]
        proc_max = str(df_c["proc_dt"].max())[:10]
        ready_dt = max(eff_max, proc_max)

        etf_list = sorted(df_c["etf"].unique().tolist())
        all_relevant_etfs.update(etf_list)
        etf_idx_map = {e: idx for idx, e in enumerate(etf_list)}
        w_mat = np.zeros((len(etf_list), n_eq), dtype=np.float64)

        r_indices = df_c["etf"].map(etf_idx_map).to_numpy(dtype=np.int64)
        c_indices = df_c["tkr"].map(eq_to_col).to_numpy(dtype=np.int64)
        w_vals = df_c["w"].to_numpy(dtype=np.float64)
        w_mat[r_indices, c_indices] = np.clip(w_vals, 0.0, 1.0)
        snapshots.append((ready_dt, etf_idx_map, w_mat))

    if not snapshots or not all_relevant_etfs:
        return flow_mat

    snapshots.sort(key=lambda x: x[0])

    # 2. Load daily ETF dollar fund flows across relevant ETFs
    nav_sql = lake._sql_file_list(nav_files)
    df_f = lake.connection.execute(
        f"""
        SELECT
            UPPER(TRIM(composite_ticker)) AS etf,
            SUBSTR(CAST(effective_date AS VARCHAR), 1, 10) AS eff_dt,
            SUBSTR(COALESCE(CAST(processed_date AS VARCHAR), CAST(effective_date AS VARCHAR)), 1, 10) AS proc_dt,
            CAST(fund_flow AS DOUBLE) AS flow
        FROM read_parquet({nav_sql}, union_by_name=true)
        WHERE effective_date >= ?
          AND effective_date <= ?
          AND fund_flow IS NOT NULL
          AND CAST(fund_flow AS DOUBLE) != 0.0
        """,
        [start_date, end_date],
    ).df()
    if df_f.empty:
        return flow_mat

    df_f = df_f[df_f["etf"].isin(all_relevant_etfs)].copy()
    if df_f.empty:
        return flow_mat

    # Map each flow observation strictly to knowledge trading date index d:
    #   date_strs[d] > eff_dt  (strictly > effective_date -> at least T+1)
    #   date_strs[d] >= proc_dt
    eff_arr = df_f["eff_dt"].to_numpy(dtype="U10")
    proc_arr = df_f["proc_dt"].to_numpy(dtype="U10")
    idx_after_eff = np.searchsorted(date_strs, eff_arr, side="right")
    idx_on_proc = np.searchsorted(date_strs, proc_arr, side="left")
    know_idx = np.maximum(idx_after_eff, idx_on_proc)

    valid_k = know_idx < t_total
    if not np.any(valid_k):
        return flow_mat

    df_f = df_f.loc[valid_k].copy()
    df_f["know_idx"] = know_idx[valid_k]
    # Clip extreme data-vendor flow glitches at +/- $15B single-ETF daily flow
    df_f["flow"] = df_f["flow"].clip(-1.5e10, 1.5e10)

    # 3. Project daily ETF flows onto constituent equities per quarterly weight regime
    snap_ready_dates = [s[0] for s in snapshots]
    # For each trading day d, find latest snapshot with ready_dt < date_strs[d]
    day_regime = np.searchsorted(snap_ready_dates, date_strs, side="left") - 1

    for q_idx, (_, etf_map, w_mat) in enumerate(snapshots):
        days_in_q = np.flatnonzero(day_regime == q_idx)
        if days_in_q.size == 0:
            continue
        d_lo, d_hi = int(days_in_q[0]), int(days_in_q[-1])
        sub = df_f[(df_f["know_idx"] >= d_lo) & (df_f["know_idx"] <= d_hi)]
        if sub.empty:
            continue
        sub = sub[sub["etf"].isin(etf_map)]
        if sub.empty:
            continue

        f_grid = np.zeros((days_in_q.size, len(etf_map)), dtype=np.float64)
        r_pos = sub["know_idx"].to_numpy(dtype=np.int64) - d_lo
        c_pos = sub["etf"].map(etf_map).to_numpy(dtype=np.int64)
        np.add.at(f_grid, (r_pos, c_pos), sub["flow"].to_numpy(dtype=np.float64))

        flow_mat[d_lo : d_hi + 1, :] = f_grid @ w_mat

    return flow_mat


@dataclass
class _QueuedSnapshotForecast:
    as_of_idx: int
    sel_col_indices: np.ndarray
    sleeve_orth_matrix: np.ndarray  # (N_sel, 4)
    sleeve_active_mask: np.ndarray  # (4,) bool


class PurgedSignalCombiner:
    """Strictly causal Empirical-Bayes Rank-IC-IR shrinkage combiner across alpha sleeves.

    A forecast snapshot emitted at ``Close_s`` (executed at ``VWAP_{s+1}`` over
    holding horizon ``H`` up to ``VWAP_{s+1+H}``) is strictly barred from entering
    the combiner's IC ledger until bar ``t >= s + 1 + H`` (zero label overlap!).
    """

    def __init__(self, cfg: MultiSignalConfig = MultiSignalConfig()) -> None:
        self.cfg = cfg
        self._pending: list[_QueuedSnapshotForecast] = []
        self._realized_ics: list[np.ndarray] = []  # each (4,) with NaN where sleeve inactive

    def ingest_matured_snapshots(
        self,
        current_idx: int,
        exec_prices_mat: np.ndarray,
    ) -> int:
        """Score any queued snapshot ``s`` whose ``[s+1, s+1+H]`` execution window matured ``<= current_idx``."""
        h = int(self.cfg.holding_horizon_days)
        still_pending: list[_QueuedSnapshotForecast] = []
        matured_count = 0

        for item in self._pending:
            entry_bar = item.as_of_idx + 1
            exit_bar = entry_bar + h
            if exit_bar <= current_idx and exit_bar < exec_prices_mat.shape[0]:
                p_in = exec_prices_mat[entry_bar, item.sel_col_indices]
                p_out = exec_prices_mat[exit_bar, item.sel_col_indices]
                valid_px = np.isfinite(p_in) & np.isfinite(p_out) & (p_in > 0.0)
                fwd_ret = np.zeros_like(p_in, dtype=np.float64)
                fwd_ret[valid_px] = (p_out[valid_px] / p_in[valid_px]) - 1.0

                ic_vec = np.full(len(SLEEVE_NAMES), np.nan, dtype=np.float64)
                if np.sum(valid_px) >= 8 and float(np.std(fwd_ret[valid_px])) > 1e-12:
                    for m_i in range(len(SLEEVE_NAMES)):
                        if not item.sleeve_active_mask[m_i]:
                            continue
                        sig_col = item.sleeve_orth_matrix[valid_px, m_i]
                        if float(np.std(sig_col)) <= 1e-12:
                            continue
                        rk, _ = sstats.spearmanr(sig_col, fwd_ret[valid_px])
                        if np.isfinite(rk):
                            ic_vec[m_i] = float(rk)
                self._realized_ics.append(ic_vec)
                matured_count += 1
            else:
                still_pending.append(item)

        self._pending = still_pending
        return matured_count

    def current_weights_and_ic(
        self,
        active_flags: dict[str, bool],
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Compute causal Empirical-Bayes shrunk Rank-IC-IR weights across currently active sleeves."""
        n_m = len(SLEEVE_NAMES)
        active_arr = np.array([bool(active_flags.get(name, False)) for name in SLEEVE_NAMES], dtype=bool)
        if not np.any(active_arr):
            zeros = {name: 0.0 for name in SLEEVE_NAMES}
            return zeros, zeros

        raw_scores = np.zeros(n_m, dtype=np.float64)
        trailing_ic = np.zeros(n_m, dtype=np.float64)

        if self._realized_ics:
            ic_hist = np.vstack(self._realized_ics)  # (K_snaps, 4)
            for m_i in range(n_m):
                col = ic_hist[:, m_i]
                valid = np.isfinite(col)
                n_obs = int(np.sum(valid))
                if not active_arr[m_i]:
                    raw_scores[m_i] = 0.0
                    trailing_ic[m_i] = float(np.nanmean(col)) if n_obs > 0 else 0.0
                    continue
                if n_obs < 3:
                    raw_scores[m_i] = self.cfg.combiner_prior_ir
                    trailing_ic[m_i] = float(np.mean(col[valid])) if n_obs > 0 else 0.0
                    continue

                vals = col[valid]
                w_ew = ewma_observation_weights(n_obs, self.cfg.combiner_ewma_half_life_snaps)
                mu_ic = float(np.sum(vals * w_ew))
                var_ic = float(np.sum(((vals - mu_ic) ** 2) * w_ew))
                sd_ic = max(float(np.sqrt(max(var_ic, 0.0))), 0.025)
                sample_ir = mu_ic / sd_ic

                lam = float(n_obs) / (float(n_obs) + self.cfg.combiner_prior_pseudocount)
                # Long-only economic hypothesis prior: never invert pre-committed economic sign
                shrunk_ir = lam * max(0.0, sample_ir) + (1.0 - lam) * self.cfg.combiner_prior_ir
                raw_scores[m_i] = max(0.0, shrunk_ir)
                trailing_ic[m_i] = mu_ic
        else:
            for m_i in range(n_m):
                if active_arr[m_i]:
                    raw_scores[m_i] = self.cfg.combiner_prior_ir

        total = float(np.sum(raw_scores))
        if total <= 1e-12:
            w_arr = np.where(active_arr, 1.0 / float(np.sum(active_arr)), 0.0)
        else:
            w_arr = raw_scores / total

        return (
            {SLEEVE_NAMES[i]: float(w_arr[i]) for i in range(n_m)},
            {SLEEVE_NAMES[i]: float(trailing_ic[i]) for i in range(n_m)},
        )

    def evaluate_and_combine(
        self,
        as_of_idx: int,
        sel_idx: np.ndarray,
        model: LinearFactorRiskModel,
        cc_ret_win: np.ndarray,
        overnight_ret_win: np.ndarray,
        intraday_ret_win: np.ndarray,
        etf_dollar_flow_win: np.ndarray,
        mdv_63_sel: np.ndarray,
        exec_prices_mat: np.ndarray,
        stat_cfg: TwoWeekStatArbConfig,
        queue_for_learning: bool = True,
    ) -> CrossSectionalSignalBundle:
        """Compute all 4 orthogonalized sleeves, update purged IC ledger, and form 2-week forecast."""
        self.ingest_matured_snapshots(current_idx=as_of_idx, exec_prices_mat=exec_prices_mat)

        # 1. Sleeve 1: Stationarity-gated OU residual reversal
        ou_slice = cc_ret_win[-min(stat_cfg.ou_lookback_days, cc_ret_win.shape[0]) :]
        _, eps_panel = model.estimate_cross_sectional_factor_returns(ou_slice, mode="gls")
        ou_diag = fit_ou_residual_diagnostics(eps_panel, cfg=stat_cfg)
        idio_vol = np.sqrt(np.maximum(model.idio_var, 1e-12))
        ou_risk_adj = np.where(
            ou_diag.active_mask,
            ou_diag.expected_2w_return / (idio_vol * np.sqrt(float(self.cfg.holding_horizon_days))),
            0.0,
        )
        z_ou, act_ou = _gls_orthogonalize_and_scale(ou_risk_adj, model)

        dz = self.cfg.conviction_deadzone_z
        # 2. Sleeve 2: Overnight-vs-Intraday Tug-of-War
        tow_len = min(self.cfg.tow_lookback_days, overnight_ret_win.shape[0])
        raw_tow = compute_tug_of_war_signal(
            overnight_ret_win[-tow_len:],
            intraday_ret_win[-tow_len:],
            model=model,
            half_life_days=self.cfg.tow_half_life_days,
        )
        z_tow, act_tow = _gls_orthogonalize_and_scale(raw_tow, model, deadzone_z=dz)

        # 3. Sleeve 3: Knowledge-time ETF creation/redemption flow pressure reversal
        fl_len = min(self.cfg.etf_flow_lookback_days, etf_dollar_flow_win.shape[0])
        raw_flow = compute_etf_flow_pressure_signal(
            etf_dollar_flow_win[-fl_len:],
            mdv_63_sel=mdv_63_sel,
            half_life_days=self.cfg.etf_flow_half_life_days,
        )
        z_flow, act_flow = _gls_orthogonalize_and_scale(raw_flow, model, deadzone_z=dz)

        # 4. Sleeve 4: Sparse K-NN Subspace Cosine Peer Lead-Lag
        pr_len = min(self.cfg.peer_lookback_days, cc_ret_win.shape[0])
        raw_peer = compute_peer_lead_lag_signal(
            cc_ret_win[-pr_len:],
            model=model,
            top_k=self.cfg.peer_top_k,
        )
        z_peer, act_peer = _gls_orthogonalize_and_scale(raw_peer, model, deadzone_z=dz)

        orth_map = {
            "ou_rev": z_ou,
            "tug_of_war": z_tow,
            "etf_flow": z_flow,
            "peer_lead_lag": z_peer,
        }
        act_map = {
            "ou_rev": act_ou,
            "tug_of_war": act_tow,
            "etf_flow": act_flow,
            "peer_lead_lag": act_peer,
        }

        weights_map, ic_map = self.current_weights_and_ic(act_map)
        comp_raw = np.zeros(model.n_assets, dtype=np.float64)
        for name in SLEEVE_NAMES:
            if act_map[name] and weights_map[name] > 0.0:
                comp_raw += weights_map[name] * orth_map[name]

        comp_orth, comp_act = _gls_orthogonalize_and_scale(comp_raw, model, deadzone_z=0.5 * dz)
        if comp_act:
            # Convert standardized composite alpha_perp into 2-week expected return units
            # E[r_{i, t+1..t+1+H}] ~= IC_eff * sigma_{eps, i} * sqrt(H) * z_{i, comp}
            alpha_2w = (
                self.cfg.expected_return_ic_scale
                * idio_vol
                * np.sqrt(float(self.cfg.holding_horizon_days))
                * comp_orth
            )
            alpha_2w = model.decompose_alpha(alpha_2w, mode="gls").alpha_orthogonal
        else:
            alpha_2w = np.zeros(model.n_assets, dtype=np.float64)

        if queue_for_learning:
            mat = np.column_stack([orth_map[k] for k in SLEEVE_NAMES])
            act_arr = np.array([act_map[k] for k in SLEEVE_NAMES], dtype=bool)
            self._pending.append(
                _QueuedSnapshotForecast(
                    as_of_idx=int(as_of_idx),
                    sel_col_indices=sel_idx.copy(),
                    sleeve_orth_matrix=mat,
                    sleeve_active_mask=act_arr,
                )
            )

        return CrossSectionalSignalBundle(
            sleeve_orth_z=orth_map,
            sleeve_active=act_map,
            sleeve_weights=weights_map,
            sleeve_trailing_ic=ic_map,
            composite_orth_z=comp_orth,
            expected_2w_alpha_orth=alpha_2w,
            ou_diagnostics=ou_diag,
        )


__all__ = [
    "CrossSectionalSignalBundle",
    "MultiSignalConfig",
    "PurgedSignalCombiner",
    "SLEEVE_NAMES",
    "build_point_in_time_etf_flow_panel",
    "compute_etf_flow_pressure_signal",
    "compute_peer_lead_lag_signal",
    "compute_tug_of_war_signal",
]
