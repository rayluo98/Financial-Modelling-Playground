"""Causal Fundamental, RMT Statistical, and Hybrid Stat-Arb Factor Model Estimators.

Designed for 2-week (``H = 10`` trading days) mid-frequency equity statistical arbitrage:
  - ``FundamentalFactorEstimator``: Barra-style two-pass WLS (GLS weighted by lagged
    inverse idiosyncratic variance) with Newey-West multi-lag factor covariance and
    empirical-Bayes idiosyncratic variance shrinkage.
  - ``StatisticalRMTFactorEstimator``: Pure Marchenko-Pastur + Tracy-Widom + IPR
    filtered eigenportfolio factor model.
  - ``HybridStatArbFactorEstimator``: Strips observable fundamental/sector/ETF
    loadings first, then applies RMT bulk filtering (adjusting for the ``m_fund``
    projected degrees of freedom) to extract true latent statistical factors while
    rejecting spurious residual correlations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import linalg as sla

from FactorModeling.hrt_linear_model import LinearFactorRiskModel
from FactorModeling.rmt_filtering import (
    DenoiseMethod,
    RMTCovarianceFilter,
    RMTEigenFilterResult,
    compute_effective_sample_size,
    compute_ipr,
    estimate_mp_noise_variance,
    ewma_observation_weights,
)


def shrink_idiosyncratic_variances(
    raw_idio_var: np.ndarray,
    shrinkage: float = 0.10,
    min_rel_floor: float = 0.05,
) -> np.ndarray:
    """Empirical-Bayes shrinkage of idiosyncratic variances toward cross-sectional median.

    Prevents finite-sample minimum-variance outliers from receiving extreme precision
    weights ``Sigma_eps^{-1}`` inside Woodbury optimization.
    """
    v = np.asarray(raw_idio_var, dtype=np.float64)
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError("shrinkage must lie in [0, 1].")
    pos = v[np.isfinite(v) & (v > 0.0)]
    med = 1e-4 if pos.size == 0 else float(np.median(pos))
    v_clean = np.where(np.isfinite(v) & (v > 0.0), v, med)
    shrunk = (1.0 - shrinkage) * v_clean + shrinkage * med
    return np.maximum(shrunk, min_rel_floor * med)


def newey_west_factor_covariance(
    factor_returns: np.ndarray,
    ewma_half_life: Optional[float] = 63.0,
    newey_west_lags: int = 4,
    center: bool = False,
) -> np.ndarray:
    """Estimate daily factor covariance ``Sigma_f`` with EWMA + Bartlett Newey-West lags.

    Follows HRT's uncentered empirical factor covariance ``T^{-1} sum f_t f_t'`` by
    default (``center=False``) while incorporating multi-day factor autocorrelation
    relevant to a 2-week (``H = 10`` day) holding horizon, then projects onto the
    symmetric PSD cone.
    """
    f = np.asarray(factor_returns, dtype=np.float64)
    if f.ndim != 2:
        raise ValueError("factor_returns must be a 2D (T, m) array.")
    t_obs, m = f.shape
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64)

    w = ewma_observation_weights(t_obs, ewma_half_life)
    x = f - np.sum(f * w[:, None], axis=0, keepdims=True) if center else f.copy()

    cov = (x.T * w[None, :]) @ x
    max_lag = min(max(0, int(newey_west_lags)), t_obs // 4)
    for lag in range(1, max_lag + 1):
        bartlett = 1.0 - lag / float(max_lag + 1)
        w_lag = 0.5 * (w[lag:] + w[:-lag])
        w_lag_sum = float(np.sum(w_lag))
        if w_lag_sum <= 1e-18:
            continue
        w_norm = w_lag / w_lag_sum
        gamma_l = (x[lag:].T * w_norm[None, :]) @ x[:-lag]
        cov = cov + bartlett * (gamma_l + gamma_l.T)

    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    trace_scale = max(1e-12, float(np.sum(np.maximum(eigvals, 0.0))) / max(1, m))
    clipped = np.maximum(eigvals, 1e-8 * trace_scale)
    return 0.5 * ((eigvecs * clipped[None, :]) @ eigvecs.T + ((eigvecs * clipped[None, :]) @ eigvecs.T).T)


def cross_sectional_standardize(
    raw_exposure: np.ndarray,
    cap_z: float = 3.5,
) -> np.ndarray:
    """Winsorized z-score standardization of continuous style factor characteristics."""
    x = np.asarray(raw_exposure, dtype=np.float64)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-12 else float(np.nanstd(x))
    if not np.isfinite(scale) or scale <= 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    z = np.where(np.isfinite(x), (x - med) / scale, 0.0)
    z = np.clip(z, -cap_z, cap_z)
    std = float(np.std(z))
    return (z - float(np.mean(z))) / std if std > 1e-12 else np.zeros_like(z)


def build_causal_style_loadings(
    returns_window: np.ndarray | pd.DataFrame,
    market_caps: Optional[np.ndarray] = None,
    sector_labels: Optional[list[str]] = None,
) -> tuple[np.ndarray, list[str]]:
    """Construct point-in-time Barra-style characteristic loadings from trailing data ONLY.

    Characteristics built strictly from ``returns_window`` (shape ``(T, N)``, causal up to ``t``):
      - ``MARKET``: unit market intercept (or omitted when full sector dummies span ``1``)
      - ``REV_2W``: trailing 10-day (2-week) short-term reversal characteristic
      - ``MOM_MED``: medium-term momentum ``[-T, -10)`` skipping the most recent 2 weeks
      - ``VOL_21D``: trailing 21-day realized volatility characteristic
      - ``LOG_SIZE``: winsorized log market cap (if ``market_caps`` supplied)
      - ``SEC_<name>``: one-hot sector memberships (if ``sector_labels`` supplied)
    """
    r = (
        returns_window.to_numpy(dtype=np.float64)
        if isinstance(returns_window, pd.DataFrame)
        else np.asarray(returns_window, dtype=np.float64)
    )
    if r.ndim != 2 or r.shape[0] < 15:
        raise ValueError("returns_window must have shape (T >= 15, N).")
    t_obs, n_assets = r.shape
    r_clean = np.where(np.isfinite(r), r, 0.0)

    cols: list[np.ndarray] = []
    names: list[str] = []

    if sector_labels is not None:
        if len(sector_labels) != n_assets:
            raise ValueError("sector_labels length must match N.")
        unique_secs = sorted(set(sector_labels))
        for sec in unique_secs:
            cols.append(np.array([1.0 if s == sec else 0.0 for s in sector_labels], dtype=np.float64))
            names.append(f"SEC_{sec}")
    else:
        cols.append(np.ones(n_assets, dtype=np.float64))
        names.append("MARKET")

    # 2-week (10-day) cumulative return characteristic
    rev_2w = np.sum(r_clean[-min(10, t_obs) :], axis=0)
    cols.append(cross_sectional_standardize(rev_2w))
    names.append("STYLE_REV_2W")

    # Medium-term momentum skipping the latest 10 days (avoids 2-week reversal contamination)
    if t_obs >= 30:
        mom_start = max(0, t_obs - 126)
        mom_med = np.sum(r_clean[mom_start : t_obs - 10], axis=0)
        cols.append(cross_sectional_standardize(mom_med))
        names.append("STYLE_MOM_MED")

    # Trailing 21-day realized volatility
    vol_21 = np.std(r_clean[-min(21, t_obs) :], axis=0)
    cols.append(cross_sectional_standardize(vol_21))
    names.append("STYLE_VOL_21D")

    if market_caps is not None:
        mc = np.asarray(market_caps, dtype=np.float64)
        if mc.shape != (n_assets,):
            raise ValueError("market_caps must have shape (N,).")
        log_mc = np.log(np.maximum(mc, 1.0))
        cols.append(cross_sectional_standardize(log_mc))
        names.append("STYLE_LOG_SIZE")

    b_mat = np.column_stack(cols)
    return b_mat, names


class FundamentalFactorEstimator:
    """Two-pass Barra-style WLS fundamental factor risk model estimator."""

    def __init__(
        self,
        factor_cov_half_life: Optional[float] = 63.0,
        idio_var_half_life: Optional[float] = 42.0,
        newey_west_lags: int = 4,
        idio_shrinkage: float = 0.10,
        ridge: float = 1e-10,
    ) -> None:
        self.factor_cov_half_life = factor_cov_half_life
        self.idio_var_half_life = idio_var_half_life
        self.newey_west_lags = int(newey_west_lags)
        self.idio_shrinkage = float(idio_shrinkage)
        self.ridge = float(ridge)
        self.model_: Optional[LinearFactorRiskModel] = None
        self.factor_returns_: Optional[np.ndarray] = None
        self.residuals_: Optional[np.ndarray] = None

    def fit(
        self,
        returns: np.ndarray | pd.DataFrame,
        loadings: Optional[np.ndarray | pd.DataFrame] = None,
        tickers: Optional[list[str]] = None,
        factor_names: Optional[list[str]] = None,
        market_caps: Optional[np.ndarray] = None,
        sector_labels: Optional[list[str]] = None,
    ) -> LinearFactorRiskModel:
        if isinstance(returns, pd.DataFrame):
            names = list(returns.columns) if tickers is None else list(tickers)
            r_mat = returns.to_numpy(dtype=np.float64)
        else:
            r_mat = np.asarray(returns, dtype=np.float64)
            names = [f"ASSET_{i:04d}" for i in range(r_mat.shape[1])] if tickers is None else list(tickers)

        r_clean = np.where(np.isfinite(r_mat), r_mat, 0.0)
        t_obs, n_assets = r_clean.shape

        if loadings is None:
            b_mat, f_names = build_causal_style_loadings(
                r_clean, market_caps=market_caps, sector_labels=sector_labels
            )
            if factor_names is not None:
                f_names = list(factor_names)
        elif isinstance(loadings, pd.DataFrame):
            b_mat = loadings.to_numpy(dtype=np.float64)
            f_names = list(loadings.columns) if factor_names is None else list(factor_names)
        else:
            b_mat = np.asarray(loadings, dtype=np.float64)
            f_names = (
                [f"FUND_{k:02d}" for k in range(b_mat.shape[1])]
                if factor_names is None
                else list(factor_names)
            )

        m = b_mat.shape[1]
        w_idio = ewma_observation_weights(t_obs, self.idio_var_half_life)

        # Pass 1: OLS cross-sectional factor returns -> provisional idiosyncratic variance
        gram_ols = b_mat.T @ b_mat + self.ridge * np.eye(m)
        proj_ols = sla.solve(gram_ols, b_mat.T, assume_a="pos")
        f_pass1 = r_clean @ proj_ols.T
        eps_pass1 = r_clean - f_pass1 @ b_mat.T
        var_pass1 = shrink_idiosyncratic_variances(
            np.sum((eps_pass1 * eps_pass1) * w_idio[:, None], axis=0),
            shrinkage=self.idio_shrinkage,
        )

        # Pass 2: GLS cross-sectional regression weighted by Sigma_eps^{-1}
        inv_v1 = 1.0 / var_pass1
        wb = b_mat * inv_v1[:, None]
        gram_gls = b_mat.T @ wb + self.ridge * np.eye(m)
        proj_gls = sla.solve(gram_gls, wb.T, assume_a="pos")
        f_gls = r_clean @ proj_gls.T
        eps_gls = r_clean - f_gls @ b_mat.T

        idio_var = shrink_idiosyncratic_variances(
            np.sum((eps_gls * eps_gls) * w_idio[:, None], axis=0),
            shrinkage=self.idio_shrinkage,
        )
        sigma_f = newey_west_factor_covariance(
            f_gls,
            ewma_half_life=self.factor_cov_half_life,
            newey_west_lags=self.newey_west_lags,
            center=False,
        )

        model = LinearFactorRiskModel(
            loadings=b_mat,
            factor_cov=sigma_f,
            idio_var=idio_var,
            tickers=names,
            factor_names=f_names,
        )
        self.model_ = model
        self.factor_returns_ = f_gls
        self.residuals_ = eps_gls
        return model


class StatisticalRMTFactorEstimator:
    """Pure RMT Marchenko-Pastur + Tracy-Widom eigenportfolio factor model estimator."""

    def __init__(
        self,
        method: DenoiseMethod = "clip_bulk",
        ewma_half_life: Optional[float] = 63.0,
        holding_horizon: int = 10,
        tracy_widom_sigma: float = 2.0,
        filter_localized_glitches: bool = True,
        idio_shrinkage: float = 0.05,
        max_factors: Optional[int] = None,
        min_factors: int = 0,
    ) -> None:
        self.rmt_filter = RMTCovarianceFilter(
            method=method,
            ewma_half_life=ewma_half_life,
            holding_horizon=holding_horizon,
            tracy_widom_sigma=tracy_widom_sigma,
            filter_localized_glitches=filter_localized_glitches,
            max_factors=max_factors,
            min_factors=min_factors,
        )
        self.idio_shrinkage = float(idio_shrinkage)
        self.model_: Optional[LinearFactorRiskModel] = None
        self.rmt_result_: Optional[RMTEigenFilterResult] = None

    def fit(
        self,
        returns: np.ndarray | pd.DataFrame,
        tickers: Optional[list[str]] = None,
    ) -> LinearFactorRiskModel:
        if isinstance(returns, pd.DataFrame):
            names = list(returns.columns) if tickers is None else list(tickers)
            r_mat = returns.to_numpy(dtype=np.float64)
        else:
            r_mat = np.asarray(returns, dtype=np.float64)
            names = tickers

        rmt_res = self.rmt_filter.fit(r_mat, tickers=names)
        k = rmt_res.factor_loadings.shape[1]
        f_names = [f"RMT_EIGEN_{j + 1:02d}" for j in range(k)]
        idio = (
            shrink_idiosyncratic_variances(rmt_res.idio_var, shrinkage=self.idio_shrinkage)
            if self.idio_shrinkage > 0.0
            else rmt_res.idio_var
        )
        model = LinearFactorRiskModel(
            loadings=rmt_res.factor_loadings,
            factor_cov=rmt_res.factor_cov,
            idio_var=idio,
            tickers=rmt_res.tickers,
            factor_names=f_names,
        )
        self.rmt_result_ = rmt_res
        self.model_ = model
        return model


@dataclass
class HybridRMTDiagnostics:
    """Diagnostics from Stage-2 RMT filtering on Stage-1 fundamental residuals."""

    n_fundamental_factors: int
    n_statistical_factors: int
    n_localized_glitches_filtered: int
    mp_threshold: float
    sigma_noise_sq: float
    q_eff_residual: float
    residual_eigenvalues: np.ndarray
    retained_residual_eigenvalues: np.ndarray


class HybridStatArbFactorEstimator:
    """Two-stage Fundamental + RMT Residual Eigenportfolio Factor Model.

    Stage 1 strips observable fundamental/sector/ETF characteristics ``B_fund`` via WLS.
    Stage 2 standardizes the Stage-1 residuals, accounts for the ``m_fund`` projected
    structural zero eigenvalues when fitting the Marchenko-Pastur noise edge, filters
    out spurious correlation bulk and single-stock glitches, and appends any true
    latent statistical factors ``B_stat`` (GLS-orthogonalized to ``B_fund``) into a
    unified joint ``LinearFactorRiskModel``.
    """

    def __init__(
        self,
        factor_cov_half_life: Optional[float] = 63.0,
        idio_var_half_life: Optional[float] = 42.0,
        holding_horizon: int = 10,
        newey_west_lags: int = 4,
        tracy_widom_sigma: float = 2.0,
        filter_localized_glitches: bool = True,
        idio_shrinkage: float = 0.10,
        max_stat_factors: Optional[int] = 15,
    ) -> None:
        self.fund_estimator = FundamentalFactorEstimator(
            factor_cov_half_life=factor_cov_half_life,
            idio_var_half_life=idio_var_half_life,
            newey_west_lags=newey_west_lags,
            idio_shrinkage=idio_shrinkage,
        )
        self.factor_cov_half_life = factor_cov_half_life
        self.idio_var_half_life = idio_var_half_life
        self.holding_horizon = int(holding_horizon)
        self.newey_west_lags = int(newey_west_lags)
        self.tracy_widom_sigma = float(tracy_widom_sigma)
        self.filter_localized_glitches = bool(filter_localized_glitches)
        self.idio_shrinkage = float(idio_shrinkage)
        self.max_stat_factors = max_stat_factors
        self.model_: Optional[LinearFactorRiskModel] = None
        self.diagnostics_: Optional[HybridRMTDiagnostics] = None

    def fit(
        self,
        returns: np.ndarray | pd.DataFrame,
        fundamental_loadings: Optional[np.ndarray | pd.DataFrame] = None,
        tickers: Optional[list[str]] = None,
        fundamental_names: Optional[list[str]] = None,
        market_caps: Optional[np.ndarray] = None,
        sector_labels: Optional[list[str]] = None,
    ) -> LinearFactorRiskModel:
        if isinstance(returns, pd.DataFrame):
            names = list(returns.columns) if tickers is None else list(tickers)
            r_mat = returns.to_numpy(dtype=np.float64)
        else:
            r_mat = np.asarray(returns, dtype=np.float64)
            names = [f"ASSET_{i:04d}" for i in range(r_mat.shape[1])] if tickers is None else list(tickers)

        r_clean = np.where(np.isfinite(r_mat), r_mat, 0.0)
        t_obs, n_assets = r_clean.shape

        # Stage 1: Fundamental WLS
        fund_model = self.fund_estimator.fit(
            r_clean,
            loadings=fundamental_loadings,
            tickers=names,
            factor_names=fundamental_names,
            market_caps=market_caps,
            sector_labels=sector_labels,
        )
        u_resid = self.fund_estimator.residuals_
        assert u_resid is not None
        m_fund = fund_model.n_factors

        # Stage 2: RMT Marchenko-Pastur filtering on standardized Stage-1 residuals
        obs_w = ewma_observation_weights(t_obs, self.factor_cov_half_life)
        u_var = np.sum((u_resid * u_resid) * obs_w[:, None], axis=0)
        u_vols = np.sqrt(shrink_idiosyncratic_variances(u_var, shrinkage=0.05))
        z_u = u_resid / u_vols[None, :]
        zw_u = z_u * np.sqrt(obs_w)[:, None]
        corr_u = 0.5 * (zw_u.T @ zw_u + (zw_u.T @ zw_u).T)
        np.fill_diagonal(corr_u, 1.0)

        eigs_asc, vecs_asc = np.linalg.eigh(corr_u)
        order = np.argsort(eigs_asc)[::-1]
        raw_eigs = np.maximum(eigs_asc[order], 0.0)
        vecs = vecs_asc[:, order]

        # Drop the trailing m_fund structural projection zeros when calibrating MP noise edge
        n_subspace = max(2, n_assets - m_fund)
        subspace_eigs = raw_eigs[:n_subspace]
        eff_diag = compute_effective_sample_size(
            u_resid, obs_weights=obs_w, holding_horizon=self.holding_horizon
        )
        q_sub = float(n_subspace) / eff_diag.t_eff
        mp_bounds = estimate_mp_noise_variance(
            subspace_eigs,
            q=q_sub,
            n_assets=n_subspace,
            tracy_widom_sigma=self.tracy_widom_sigma,
        )

        ipr, n_eff_part = compute_ipr(vecs)
        above_mp = np.flatnonzero(raw_eigs[:n_subspace] > mp_bounds.threshold)
        n_glitches = 0
        if self.filter_localized_glitches and above_mp.size > 0:
            part_floor = max(2.25, 0.02 * n_assets)
            glitch_mask = n_eff_part[above_mp] < part_floor
            n_glitches = int(np.sum(glitch_mask))
            stat_idx = above_mp[~glitch_mask]
        else:
            stat_idx = above_mp

        if self.max_stat_factors is not None and stat_idx.size > self.max_stat_factors:
            stat_idx = stat_idx[: int(self.max_stat_factors)]

        if stat_idx.size == 0:
            self.model_ = fund_model
            self.diagnostics_ = HybridRMTDiagnostics(
                n_fundamental_factors=m_fund,
                n_statistical_factors=0,
                n_localized_glitches_filtered=n_glitches,
                mp_threshold=mp_bounds.threshold,
                sigma_noise_sq=mp_bounds.sigma_noise_sq,
                q_eff_residual=q_sub,
                residual_eigenvalues=raw_eigs,
                retained_residual_eigenvalues=np.empty(0, dtype=np.float64),
            )
            return fund_model

        # Construct latent statistical loadings B_stat = D_{u_vol} V_stat and GLS-orthogonalize against B_fund
        b_stat_raw = u_vols[:, None] * vecs[:, stat_idx]
        inv_v_fund = fund_model.inv_idio_var
        wb_fund = fund_model.loadings * inv_v_fund[:, None]
        gram_fund = fund_model.loadings.T @ wb_fund + 1e-10 * np.eye(m_fund)
        proj_coeff = sla.solve(gram_fund, wb_fund.T @ b_stat_raw, assume_a="pos")
        b_stat_orth = b_stat_raw - fund_model.loadings @ proj_coeff

        b_joint = np.hstack([fund_model.loadings, b_stat_orth])
        joint_names = list(fund_model.factor_names) + [
            f"RMT_STAT_{k + 1:02d}" for k in range(stat_idx.size)
        ]

        # Re-estimate joint GLS factor realizations & Newey-West joint covariance
        w_idio = ewma_observation_weights(t_obs, self.idio_var_half_life)
        wb_joint = b_joint * inv_v_fund[:, None]
        gram_joint = b_joint.T @ wb_joint + 1e-10 * np.eye(b_joint.shape[1])
        f_joint = r_clean @ sla.solve(gram_joint, wb_joint.T, assume_a="pos").T
        eps_joint = r_clean - f_joint @ b_joint.T

        idio_joint = shrink_idiosyncratic_variances(
            np.sum((eps_joint * eps_joint) * w_idio[:, None], axis=0),
            shrinkage=self.idio_shrinkage,
        )
        sigma_f_joint = newey_west_factor_covariance(
            f_joint,
            ewma_half_life=self.factor_cov_half_life,
            newey_west_lags=self.newey_west_lags,
            center=False,
        )

        joint_model = LinearFactorRiskModel(
            loadings=b_joint,
            factor_cov=sigma_f_joint,
            idio_var=idio_joint,
            tickers=names,
            factor_names=joint_names,
        )
        self.model_ = joint_model
        self.diagnostics_ = HybridRMTDiagnostics(
            n_fundamental_factors=m_fund,
            n_statistical_factors=int(stat_idx.size),
            n_localized_glitches_filtered=n_glitches,
            mp_threshold=mp_bounds.threshold,
            sigma_noise_sq=mp_bounds.sigma_noise_sq,
            q_eff_residual=q_sub,
            residual_eigenvalues=raw_eigs,
            retained_residual_eigenvalues=raw_eigs[stat_idx],
        )
        return joint_model


def load_return_panel_from_store(
    tickers: list[str],
    start: str,
    end: str,
    timespan: str = "day",
    adjusted: bool = True,
    use_log_returns: bool = False,
    min_coverage: float = 0.85,
) -> pd.DataFrame:
    """Load close-to-close return panel ``(T, N)`` from ``ReferentialData.open_data_store()``."""
    from ReferentialData.dataStore import open_data_store

    with open_data_store() as store:
        bars = store.read_bars(
            tickers=tickers,
            start=start,
            end=end,
            timespan=timespan,
            adjusted=adjusted,
        )
    if bars.empty:
        return pd.DataFrame()

    work = bars.copy()
    work["ts"] = pd.to_datetime(work["ts"], utc=True).dt.tz_localize(None)
    if timespan == "day":
        work["ts"] = work["ts"].dt.normalize()
    px = work.pivot_table(index="ts", columns="ticker", values="close", aggfunc="last").sort_index()
    valid_cols = px.notna().mean(axis=0) >= float(min_coverage)
    px = px.loc[:, valid_cols]
    if px.empty:
        return pd.DataFrame()

    if use_log_returns:
        rets = np.log(px / px.shift(1))
    else:
        # HRT blog definition: r_t = p_t / p_{t-1} - 1
        rets = px.pct_change(fill_method=None)
    return rets.iloc[1:]


__all__ = [
    "FundamentalFactorEstimator",
    "HybridRMTDiagnostics",
    "HybridStatArbFactorEstimator",
    "StatisticalRMTFactorEstimator",
    "build_causal_style_loadings",
    "cross_sectional_standardize",
    "load_return_panel_from_store",
    "newey_west_factor_covariance",
    "shrink_idiosyncratic_variances",
]
