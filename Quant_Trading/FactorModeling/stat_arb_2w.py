"""2-Week (H = 10 Trading Days) Mid-Frequency Residual Statistical Arbitrage Engine.

Combines:
  1. RMT-filtered / Hybrid Linear Factor Risk Modeling (HRT baseline),
  2. Causal Ornstein-Uhlenbeck / AR(1) cumulative idiosyncratic residual process
     (Avellaneda & Lee 2010) with strict stationarity & half-life gating anchored
     around the 2-week (10 trading day) holding horizon to reject spurious drifts,
  3. GLS precision-weighted alpha orthogonalization (``alpha_orthogonal``) ensuring
     exact ex-ante zero factor exposure (Lean Theorem 2b & Theorem 3b),
  4. Turnover-penalized Woodbury portfolio optimization calibrated to a 2-week
     holding period (Lean Theorem 6a) with realistic spread + impact cost accounting
     and HRT Ex-Post 4-Way PnL Attribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

from FactorModeling.estimators import (
    HybridStatArbFactorEstimator,
    StatisticalRMTFactorEstimator,
)
from FactorModeling.hrt_linear_model import ExPostAttributionResult, LinearFactorRiskModel


@dataclass(frozen=True)
class TwoWeekStatArbConfig:
    """Hyperparameters pre-committed for 2-week (H=10 trading days) residual stat-arb."""

    holding_horizon_days: int = 10
    factor_lookback_days: int = 252
    ou_lookback_days: int = 60
    min_half_life_days: float = 2.5
    max_half_life_days: float = 25.0
    max_variance_ratio: float = 1.00
    max_dickey_fuller_tstat: float = -2.20
    entry_s_score: float = 0.75
    stop_loss_s_score: float = 4.5
    risk_aversion: float = 1.0
    tc_turnover_penalty: float = 4.0  # matches ~10-day exponential decay toward target
    max_single_name_weight: float = 0.05
    target_gross_leverage: float = 2.0  # $1 long / $1 short per $1 equity
    rebalance_every_days: int = 5
    model_refit_every_days: int = 10
    half_spread_bps: float = 3.0
    estimator_mode: Literal["rmt", "hybrid"] = "hybrid"


@dataclass
class OUResidualDiagnostics:
    """Cross-sectional Ornstein-Uhlenbeck / AR(1) diagnostics for idiosyncratic residuals."""

    ar1_phi: np.ndarray
    ar1_phi_bias_corrected: np.ndarray
    dickey_fuller_tstat: np.ndarray
    half_life_days: np.ndarray
    equilibrium_std: np.ndarray
    s_score: np.ndarray
    variance_ratio_h: np.ndarray
    active_mask: np.ndarray
    expected_2w_return: np.ndarray


@dataclass
class WalkForwardBacktestResult:
    """Causal walk-forward backtest outputs and HRT 4-way PnL attribution."""

    weights_df: pd.DataFrame
    alpha_orth_df: pd.DataFrame
    gross_pnl: pd.Series
    cost_series: pd.Series
    net_pnl: pd.Series
    turnover: pd.Series
    active_asset_count: pd.Series
    retained_factor_count: pd.Series
    last_attribution: Optional[ExPostAttributionResult]
    gross_sharpe_annual: float
    net_sharpe_annual: float
    avg_holding_period_days: float


def fit_ou_residual_diagnostics(
    residual_returns: np.ndarray,
    cfg: TwoWeekStatArbConfig = TwoWeekStatArbConfig(),
) -> OUResidualDiagnostics:
    """Fit causal AR(1)/OU parameters on cumulative idiosyncratic residuals ``X_{i,t}``.

    Filters out unit-root / drifting residuals whose estimated half-life falls
    outside ``[min_half_life_days, max_half_life_days]``, whose ``H``-day variance
    ratio indicates trending behavior, or whose ``|s_score| > stop_loss_s_score``
    signals a structural corporate regime break rather than mean reversion.
    """
    eps = np.asarray(residual_returns, dtype=np.float64)
    if eps.ndim != 2 or eps.shape[0] < 15:
        raise ValueError("residual_returns must have shape (T >= 15, N).")

    eps_clean = np.where(np.isfinite(eps), eps, 0.0)
    t_obs, n_assets = eps_clean.shape
    h = int(cfg.holding_horizon_days)

    # Remove per-asset sample drift in residual return only if statistically tiny?
    # Crucial QR point: do NOT demean residual returns before cumsum! Demeaning eps_i
    # forces X_{i,T} == X_{i,0} == 0 (a Brownian bridge!) which creates FAKE mean reversion
    # on pure random walks! Keep cumulative residual X_{i,t} = sum_{s<=t} eps_{i,s} raw!
    x_cum = np.cumsum(eps_clean, axis=0)

    x_lag = x_cum[:-1]
    x_cur = x_cum[1:]
    t_reg = x_lag.shape[0]

    mean_lag = np.mean(x_lag, axis=0)
    mean_cur = np.mean(x_cur, axis=0)
    dx_lag = x_lag - mean_lag[None, :]
    dx_cur = x_cur - mean_cur[None, :]

    denom = np.sum(dx_lag * dx_lag, axis=0)
    numer = np.sum(dx_lag * dx_cur, axis=0)

    phi = np.where(denom > 1e-16, numer / np.maximum(denom, 1e-16), 1.0)
    intercept = mean_cur - phi * mean_lag
    innov = x_cur - (intercept[None, :] + phi[None, :] * x_lag)
    sigma_xi_sq = np.sum(innov * innov, axis=0) / max(1.0, float(t_reg - 2))

    # Dickey-Fuller unit-root t-statistic: t_DF = (phi - 1) / SE(phi)
    se_phi = np.sqrt(np.maximum(sigma_xi_sq, 1e-18) / np.maximum(denom, 1e-16))
    df_tstat = np.where(denom > 1e-16, (phi - 1.0) / np.maximum(se_phi, 1e-12), 0.0)

    # Kendall (1954) / Marriott-Pope finite-sample AR(1) downward-bias correction:
    # E[phi_OLS] ~= phi - (1 + 3*phi)/T on short windows -> pure random walks otherwise
    # look like ~15-day mean-reverting series!
    phi_bc = phi + (1.0 + 3.0 * phi) / float(max(10, t_reg))

    # Half-life tau_{1/2} = -ln(2) / ln(phi_bc) using bias-corrected persistence
    valid_phi = (phi > 1e-4) & (phi_bc > 1e-4) & (phi_bc < 1.0 - 1e-5)
    half_life = np.full(n_assets, np.inf, dtype=np.float64)
    half_life[valid_phi] = -np.log(2.0) / np.log(phi_bc[valid_phi])

    # Equilibrium spread std & s-score (safe finite values everywhere to avoid 0 * inf warnings)
    safe_1m_phi2 = np.where(valid_phi, np.maximum(1.0 - phi * phi, 1e-6), 1.0)
    eq_std = np.where(valid_phi, np.sqrt(np.maximum(sigma_xi_sq / safe_1m_phi2, 1e-16)), 0.0)
    mu_eq = np.where(valid_phi, intercept / np.maximum(1.0 - phi, 1e-6), x_cum[-1])

    raw_disp = x_cum[-1] - mu_eq
    if np.any(valid_phi):
        raw_disp = raw_disp - float(np.median(raw_disp[valid_phi]))

    s_score = np.where(valid_phi & (eq_std > 1e-12), raw_disp / np.where(eq_std > 1e-12, eq_std, 1.0), 0.0)

    # Uncentered Mean-Square Ratio MSR(H) = E[(X_t - X_{t-H})^2] / (H * E[(X_t - X_{t-1})^2])
    # Unlike centered variance ratio, MSR penalizes deterministic unit-root drift H^2 * mu^2!
    vr_lag = min(h, max(2, t_obs // 4))
    diff_1 = x_cum[1:] - x_cum[:-1]
    diff_h = x_cum[vr_lag:] - x_cum[:-vr_lag]
    ms_1 = np.mean(diff_1 * diff_1, axis=0)
    ms_h = np.mean(diff_h * diff_h, axis=0)
    vr = np.where(ms_1 > 1e-16, ms_h / (float(vr_lag) * np.maximum(ms_1, 1e-16)), np.inf)

    # Strict 4-gate stationarity & 2-week timescale filter:
    #   (1) Bias-corrected half-life inside [min_half_life_days, max_half_life_days]
    #   (2) Dickey-Fuller t-statistic <= max_dickey_fuller_tstat (rejects unit-root noise)
    #   (3) Uncentered H-day mean-square ratio <= max_variance_ratio (rejects drift)
    #   (4) |s_score| <= stop_loss_s_score (rejects structural regime breaks)
    active = (
        valid_phi
        & (df_tstat <= cfg.max_dickey_fuller_tstat)
        & (half_life >= cfg.min_half_life_days)
        & (half_life <= cfg.max_half_life_days)
        & (vr <= cfg.max_variance_ratio)
        & (np.abs(s_score) <= cfg.stop_loss_s_score)
    )

    # Soft-thresholded 2-week expected OU reversal return: E_t[X_{t+H} - X_t] = -(1 - phi_bc^H) * disp
    abs_s = np.abs(s_score)
    gated_s = np.sign(s_score) * np.maximum(0.0, abs_s - cfg.entry_s_score)
    phi_eff = np.where(active, np.clip(phi_bc, 0.0, 1.0), 1.0)
    reversion_frac = 1.0 - np.power(phi_eff, h)
    expected_2w = np.where(active, -reversion_frac * eq_std * gated_s, 0.0)

    return OUResidualDiagnostics(
        ar1_phi=phi,
        ar1_phi_bias_corrected=phi_bc,
        dickey_fuller_tstat=df_tstat,
        half_life_days=half_life,
        equilibrium_std=eq_std,
        s_score=s_score,
        variance_ratio_h=vr,
        active_mask=active,
        expected_2w_return=expected_2w,
    )


class TwoWeekStatArbEngine:
    """Causal 2-week statistical arbitrage signal generator and portfolio constructor."""

    def __init__(self, cfg: TwoWeekStatArbConfig = TwoWeekStatArbConfig()) -> None:
        self.cfg = cfg

    def fit_risk_model(
        self,
        returns_window: np.ndarray | pd.DataFrame,
        tickers: Optional[list[str]] = None,
        sector_labels: Optional[list[str]] = None,
        market_caps: Optional[np.ndarray] = None,
    ) -> LinearFactorRiskModel:
        """Estimate causal factor risk model on trailing ``returns_window``."""
        if self.cfg.estimator_mode == "rmt":
            est = StatisticalRMTFactorEstimator(
                method="clip_bulk",
                ewma_half_life=63.0,
                holding_horizon=self.cfg.holding_horizon_days,
                tracy_widom_sigma=2.0,
                filter_localized_glitches=True,
                min_factors=1,
            )
            return est.fit(returns_window, tickers=tickers)

        est_h = HybridStatArbFactorEstimator(
            factor_cov_half_life=63.0,
            idio_var_half_life=42.0,
            holding_horizon=self.cfg.holding_horizon_days,
            newey_west_lags=min(4, max(1, self.cfg.holding_horizon_days // 2)),
            tracy_widom_sigma=2.0,
            filter_localized_glitches=True,
        )
        return est_h.fit(
            returns_window,
            tickers=tickers,
            sector_labels=sector_labels,
            market_caps=market_caps,
        )

    def compute_target_portfolio(
        self,
        risk_model: LinearFactorRiskModel,
        trailing_returns: np.ndarray,
        prev_weights: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, OUResidualDiagnostics]:
        """Extract causal residuals, gate spurious OU relations, and solve Woodbury step."""
        ou_win = trailing_returns[-min(self.cfg.ou_lookback_days, trailing_returns.shape[0]) :]
        _, eps_panel = risk_model.estimate_cross_sectional_factor_returns(ou_win, mode="gls")
        ou_diag = fit_ou_residual_diagnostics(eps_panel, cfg=self.cfg)

        if not np.any(ou_diag.active_mask) or np.all(np.abs(ou_diag.expected_2w_return) <= 1e-14):
            decay_keep = self.cfg.tc_turnover_penalty / (self.cfg.risk_aversion + self.cfg.tc_turnover_penalty)
            w_idle = np.zeros(risk_model.n_assets) if prev_weights is None else decay_keep * prev_weights
            return w_idle, np.zeros(risk_model.n_assets), ou_diag

        # Orthogonalize expected 2-week reversal alpha in precision-weighted GLS metric
        alpha_decomp = risk_model.decompose_alpha(ou_diag.expected_2w_return, mode="gls")
        alpha_orth = alpha_decomp.alpha_orthogonal

        # Solve turnover-penalized Woodbury step with exact factor & dollar neutrality
        w_raw = risk_model.optimal_turnover_step(
            alpha=alpha_orth,
            prev_weights=prev_weights,
            risk_aversion=self.cfg.risk_aversion,
            tc_penalty=self.cfg.tc_turnover_penalty,
            neutralize_factors=True,
            dollar_neutral=True,
        )

        gross = float(np.sum(np.abs(w_raw)))
        if gross <= 1e-14:
            return np.zeros(risk_model.n_assets), alpha_orth, ou_diag

        # Scale to target gross leverage and enforce single-name concentration cap + re-neutralization
        w_scaled = w_raw * (self.cfg.target_gross_leverage / gross)
        w_clipped = np.clip(w_scaled, -self.cfg.max_single_name_weight, self.cfg.max_single_name_weight)
        c_mat = risk_model._build_neutrality_matrix(neutralize_factors=True, dollar_neutral=True)
        if c_mat is not None:
            w_clipped = w_clipped - c_mat @ (c_mat.T @ w_clipped)
        gross_final = float(np.sum(np.abs(w_clipped)))
        if gross_final > self.cfg.target_gross_leverage:
            w_clipped *= self.cfg.target_gross_leverage / gross_final

        return w_clipped, alpha_orth, ou_diag

    def run_walk_forward_backtest(
        self,
        returns_df: pd.DataFrame,
        sector_labels: Optional[list[str]] = None,
        market_caps: Optional[np.ndarray] = None,
    ) -> WalkForwardBacktestResult:
        """Strictly causal out-of-sample walk-forward simulation for 2-week stat-arb.

        At bar ``t``, fits risk model and OU parameters strictly on ``returns_df.iloc[:t]``
        (information up to close ``t-1``) to determine holdings ``w_t`` earning ``r_t``.
        """
        if not isinstance(returns_df, pd.DataFrame):
            returns_df = pd.DataFrame(returns_df)
        r_mat = np.where(np.isfinite(returns_df.to_numpy(dtype=np.float64)), returns_df.to_numpy(dtype=np.float64), 0.0)
        t_total, n_assets = r_mat.shape
        tickers = list(returns_df.columns)
        warmup = max(self.cfg.factor_lookback_days, self.cfg.ou_lookback_days + 10)
        if t_total <= warmup + 5:
            raise ValueError(
                f"returns_df length {t_total} must exceed warmup={warmup} by at least 6 bars."
            )

        n_oos = t_total - warmup
        oos_index = returns_df.index[warmup:]
        weights_hist = np.zeros((n_oos, n_assets), dtype=np.float64)
        alpha_hist = np.zeros((n_oos, n_assets), dtype=np.float64)
        turnover_hist = np.zeros(n_oos, dtype=np.float64)
        active_cnt = np.zeros(n_oos, dtype=np.int64)
        factor_cnt = np.zeros(n_oos, dtype=np.int64)

        w_curr = np.zeros(n_assets, dtype=np.float64)
        a_curr = np.zeros(n_assets, dtype=np.float64)
        act_curr = 0
        current_model: Optional[LinearFactorRiskModel] = None

        for step, t in enumerate(range(warmup, t_total)):
            win_start = max(0, t - self.cfg.factor_lookback_days)
            causal_win = r_mat[win_start:t]

            if current_model is None or (step % self.cfg.model_refit_every_days == 0):
                current_model = self.fit_risk_model(
                    causal_win,
                    tickers=tickers,
                    sector_labels=sector_labels,
                    market_caps=market_caps,
                )

            if step % self.cfg.rebalance_every_days == 0:
                w_next, a_curr, ou_diag = self.compute_target_portfolio(
                    current_model, causal_win, prev_weights=w_curr
                )
                act_curr = int(np.sum(ou_diag.active_mask))
            else:
                w_next = w_curr

            turnover_hist[step] = float(np.sum(np.abs(w_next - w_curr)))
            w_curr = w_next
            weights_hist[step] = w_curr
            alpha_hist[step] = a_curr
            active_cnt[step] = act_curr
            factor_cnt[step] = current_model.n_factors

        oos_rets = r_mat[warmup:]
        gross_pnl_arr = np.sum(weights_hist * oos_rets, axis=1)
        cost_arr = turnover_hist * (self.cfg.half_spread_bps * 1e-4)
        net_pnl_arr = gross_pnl_arr - cost_arr

        g_std = float(np.std(gross_pnl_arr, ddof=1))
        n_std = float(np.std(net_pnl_arr, ddof=1))
        gross_sr = float(np.sqrt(252.0) * np.mean(gross_pnl_arr) / g_std) if g_std > 1e-16 else 0.0
        net_sr = float(np.sqrt(252.0) * np.mean(net_pnl_arr) / n_std) if n_std > 1e-16 else 0.0

        # Effective holding period in days: 2 * mean(gross_leverage) / mean(daily_turnover)
        mean_gross = float(np.mean(np.sum(np.abs(weights_hist), axis=1)))
        mean_to = float(np.mean(turnover_hist))
        eff_hold = (2.0 * mean_gross / mean_to) if mean_to > 1e-12 else np.inf

        attr = (
            current_model.attribute_pnl_ex_post(
                weights_panel=pd.DataFrame(weights_hist, index=oos_index, columns=tickers),
                returns_panel=pd.DataFrame(oos_rets, index=oos_index, columns=tickers),
                alpha_panel=pd.DataFrame(alpha_hist, index=oos_index, columns=tickers),
                mode="gls",
            )
            if current_model is not None
            else None
        )

        return WalkForwardBacktestResult(
            weights_df=pd.DataFrame(weights_hist, index=oos_index, columns=tickers),
            alpha_orth_df=pd.DataFrame(alpha_hist, index=oos_index, columns=tickers),
            gross_pnl=pd.Series(gross_pnl_arr, index=oos_index, name="gross_pnl"),
            cost_series=pd.Series(cost_arr, index=oos_index, name="tc_cost"),
            net_pnl=pd.Series(net_pnl_arr, index=oos_index, name="net_pnl"),
            turnover=pd.Series(turnover_hist, index=oos_index, name="turnover"),
            active_asset_count=pd.Series(active_cnt, index=oos_index, name="active_assets"),
            retained_factor_count=pd.Series(factor_cnt, index=oos_index, name="n_factors"),
            last_attribution=attr,
            gross_sharpe_annual=gross_sr,
            net_sharpe_annual=net_sr,
            avg_holding_period_days=eff_hold,
        )


__all__ = [
    "OUResidualDiagnostics",
    "TwoWeekStatArbConfig",
    "TwoWeekStatArbEngine",
    "WalkForwardBacktestResult",
    "fit_ou_residual_diagnostics",
]
