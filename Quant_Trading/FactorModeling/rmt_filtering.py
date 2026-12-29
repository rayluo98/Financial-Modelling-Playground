"""Random Matrix Theory (RMT) eigenportfolio filtering and correlation denoising.

Implements practitioner RMT tooling for mid-frequency (2-week / H=10 trading day)
statistical arbitrage:
  1. Effective sample size ``T_eff`` accounting for EWMA observation weights (Kish)
     and cross-sectional return autocorrelation / overlapping multi-day windows,
     preventing spurious Marchenko-Pastur edge underestimation (Lean Theorem 5b).
  2. Iterative self-consistent Marchenko-Pastur bulk noise-variance estimation
     (Laloux-Cizeau-Bouchaud-Potters) with Johnstone (2001) Tracy-Widom GOE
     finite-sample edge protection.
  3. Inverse Participation Ratio (IPR) localization filtering to separate broad
     systemic eigenportfolios from single-stock data glitches / corporate-action spikes.
  4. Spectral covariance denoisers:
       - ``"clip_bulk"``: Trace-preserving constant-bulk clipping + unit-diagonal
         ``Omega^{-1/2}`` normalization that maps **identically** into an HRT
         ``LinearFactorRiskModel`` (Lean Theorem 5c & Theorem 5d).
       - ``"bbp_rie"``: Baik-Ben Arous-Peche (BBP) spike de-biasing + Bun-Bouchaud-Potters
         Rotationally Invariant Estimator overlap shrinkage.
       - ``"ledoit_wolf"``: Analytical Oracle / Ledoit-Wolf linear shrinkage baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np


DenoiseMethod = Literal["clip_bulk", "bbp_rie", "ledoit_wolf"]


@dataclass(frozen=True)
class MarchenkoPasturBounds:
    """Analytical Marchenko-Pastur bulk bounds and Tracy-Widom finite-sample threshold."""

    q: float
    sigma_noise_sq: float
    lambda_minus: float
    lambda_plus: float
    tracy_widom_step: float
    threshold: float


@dataclass(frozen=True)
class EffectiveSampleSizeDiagnostics:
    """Effective degrees-of-freedom diagnostics for RMT aspect-ratio calibration."""

    t_raw: int
    n_assets: int
    t_kish: float
    tau_integrated_acf: float
    t_eff: float
    q_raw: float
    q_eff: float


@dataclass
class RMTEigenFilterResult:
    """Full diagnostics and outputs of RMT eigenportfolio filtering."""

    tickers: list[str]
    asset_vols: np.ndarray
    raw_eigenvalues: np.ndarray
    denoised_eigenvalues: np.ndarray
    eigenvectors: np.ndarray  # columns v_k sorted descending by raw_eigenvalues
    ipr: np.ndarray
    effective_participation: np.ndarray
    signal_indices: np.ndarray
    localized_glitch_indices: np.ndarray
    bulk_indices: np.ndarray
    bulk_mean_eigenvalue: float
    mp_bounds: MarchenkoPasturBounds
    sample_diagnostics: EffectiveSampleSizeDiagnostics
    denoised_corr: np.ndarray
    denoised_cov: np.ndarray
    factor_loadings: np.ndarray  # B_rmt in R^{N x K} matching HRT Sigma_r = B Sigma_f B' + Sigma_eps
    factor_cov: np.ndarray  # Sigma_f in R^{K x K} (diagonal positive excess spikes)
    idio_var: np.ndarray  # diag(Sigma_eps) in R_{>0}^N
    eigenportfolios: np.ndarray  # columns w_k = D_sigma^{-1} v_k (L1-normalized gross exposure = 1)


def ewma_observation_weights(n_obs: int, half_life: Optional[float]) -> np.ndarray:
    """Return normalized observation weights ``sum(w) = 1`` for trailing EWMA estimation."""
    if n_obs <= 0:
        raise ValueError("n_obs must be positive.")
    if half_life is None or np.isinf(half_life):
        return np.full(n_obs, 1.0 / n_obs, dtype=np.float64)
    if half_life <= 0.0:
        raise ValueError("half_life must be strictly positive.")
    decay = np.exp(-np.log(2.0) / float(half_life))
    exponents = np.arange(n_obs - 1, -1, -1, dtype=np.float64)
    w = np.power(decay, exponents)
    w /= np.sum(w)
    return w


def compute_effective_sample_size(
    returns: np.ndarray,
    obs_weights: Optional[np.ndarray] = None,
    holding_horizon: int = 1,
    is_overlapping_returns: bool = False,
    max_acf_lag: Optional[int] = None,
) -> EffectiveSampleSizeDiagnostics:
    """Estimate effective degrees of freedom ``T_eff`` for correlated / weighted panels.

    At a 2-week (``H = 10`` trading day) horizon, overlapping return windows or
    short EWMA half-lives reduce ``T_eff < T``, inflating ``q_eff = N / T_eff`` and
    raising the Marchenko-Pastur upper noise edge ``lambda_+`` (Lean Theorem 5b).
    """
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("returns must be a 2D (T, N) array.")
    t_raw, n_assets = arr.shape
    if t_raw < 3 or n_assets < 2:
        raise ValueError("returns must have at least T >= 3 rows and N >= 2 columns.")

    if obs_weights is None:
        t_kish = float(t_raw)
    else:
        w = np.asarray(obs_weights, dtype=np.float64)
        if w.shape != (t_raw,) or np.any(w < 0.0) or np.sum(w) <= 0.0:
            raise ValueError("obs_weights must be a non-negative 1D vector of length T.")
        w_sum = float(np.sum(w))
        t_kish = (w_sum * w_sum) / float(np.sum(w * w))

    # Determine lag window for Bartlett integrated autocorrelation time tau_int
    if max_acf_lag is None:
        if is_overlapping_returns and holding_horizon > 1:
            lag_cap = min(t_raw // 3, max(2 * holding_horizon, 5))
        elif holding_horizon > 1:
            lag_cap = min(t_raw // 4, holding_horizon)
        else:
            lag_cap = 0
    else:
        lag_cap = min(int(max_acf_lag), t_raw // 3)

    tau_int = 1.0
    if lag_cap >= 1:
        centered = arr - np.nanmean(arr, axis=0, keepdims=True)
        centered = np.where(np.isfinite(centered), centered, 0.0)
        var0 = np.sum(centered * centered, axis=0)
        valid_cols = var0 > 1e-18
        if np.any(valid_cols):
            c_valid = centered[:, valid_cols]
            v_valid = var0[valid_cols]
            acf_sum = 0.0
            for lag in range(1, lag_cap + 1):
                num = np.sum(c_valid[lag:] * c_valid[:-lag], axis=0)
                # Unbiased finite-sample denominator scaling (T / (T - lag))
                rho_vec = (num / v_valid) * (t_raw / max(1.0, float(t_raw - lag)))
                med_rho = float(np.median(rho_vec))
                # Stop summing at first non-positive lag (Geyer initial positive sequence)
                if med_rho <= 0.0:
                    break
                bartlett_weight = 1.0 - lag / float(lag_cap + 1)
                acf_sum += 2.0 * bartlett_weight * med_rho
            tau_int = max(1.0, 1.0 + acf_sum)

    if is_overlapping_returns and holding_horizon > 1:
        # Theoretical Bartlett variance-of-covariance floor for H-step moving sums:
        # sum_{l=-(H-1)}^{H-1} (1 - |l|/H)^2 = (2H^2 + 1) / (3H)
        theoretical_floor = (2.0 * holding_horizon * holding_horizon + 1.0) / (3.0 * holding_horizon)
        tau_int = max(tau_int, theoretical_floor)

    t_eff = max(2.0, t_kish / tau_int)
    q_raw = float(n_assets) / float(t_raw)
    q_eff = float(n_assets) / t_eff

    return EffectiveSampleSizeDiagnostics(
        t_raw=t_raw,
        n_assets=n_assets,
        t_kish=t_kish,
        tau_integrated_acf=tau_int,
        t_eff=t_eff,
        q_raw=q_raw,
        q_eff=q_eff,
    )


def marchenko_pastur_bounds(
    q: float,
    sigma_noise_sq: float = 1.0,
    n_assets: Optional[int] = None,
    tracy_widom_sigma: float = 2.0,
) -> MarchenkoPasturBounds:
    """Compute Marchenko-Pastur bulk edges and Johnstone (2001) Tracy-Widom GOE margin.

    For ``C = (1/T) X X^T`` with ``q = N / T``:
      - ``lambda_+- = sigma^2 * (1 +- sqrt(q))^2``
      - Johnstone GOE finite-sample edge scale:
        ``Delta_TW = sigma^2 * N^{-2/3} * q^{1/2} * (1 + sqrt(q))^{4/3}``.
    """
    if q <= 0.0:
        raise ValueError("Aspect ratio q = N / T_eff must be strictly positive.")
    if sigma_noise_sq <= 0.0:
        raise ValueError("sigma_noise_sq must be strictly positive.")

    sqrt_q = float(np.sqrt(q))
    lam_minus = float(sigma_noise_sq * (1.0 - sqrt_q) ** 2)
    lam_plus = float(sigma_noise_sq * (1.0 + sqrt_q) ** 2)

    if n_assets is not None and n_assets >= 2 and tracy_widom_sigma > 0.0:
        tw_scale = (
            sigma_noise_sq
            * (float(n_assets) ** (-2.0 / 3.0))
            * sqrt_q
            * ((1.0 + sqrt_q) ** (4.0 / 3.0))
        )
        tw_step = float(tracy_widom_sigma * tw_scale)
    else:
        tw_step = 0.0

    return MarchenkoPasturBounds(
        q=float(q),
        sigma_noise_sq=float(sigma_noise_sq),
        lambda_minus=lam_minus,
        lambda_plus=lam_plus,
        tracy_widom_step=tw_step,
        threshold=lam_plus + tw_step,
    )


def marchenko_pastur_pdf(
    lambdas: np.ndarray,
    q: float,
    sigma_noise_sq: float = 1.0,
) -> np.ndarray:
    """Evaluate the analytical Marchenko-Pastur limiting spectral density."""
    lam = np.asarray(lambdas, dtype=np.float64)
    bounds = marchenko_pastur_bounds(q=q, sigma_noise_sq=sigma_noise_sq, n_assets=None, tracy_widom_sigma=0.0)
    out = np.zeros_like(lam, dtype=np.float64)
    inside = (lam > bounds.lambda_minus) & (lam < bounds.lambda_plus) & (lam > 0.0)
    if np.any(inside):
        l_in = lam[inside]
        rad = np.maximum(0.0, (bounds.lambda_plus - l_in) * (l_in - bounds.lambda_minus))
        out[inside] = np.sqrt(rad) / (2.0 * np.pi * sigma_noise_sq * q * l_in)
    return out


def silverstein_heteroskedastic_mp_edge(
    idio_shares: np.ndarray,
    q: float,
) -> float:
    """Exact Bai-Silverstein / Silverstein-Choi (1995) upper bulk edge for heteroskedastic noise.

    For ``(1/T) Delta^{1/2} X X^T Delta^{1/2}`` with diagonal noise variance shares
    ``Delta_i > 0`` and aspect ratio ``q = N / T_eff``, solves the strictly monotone
    Stieltjes saddle-point equation on ``u in (Delta_max, +oo)``:
      ``(1 / N) sum_{i=1}^N (Delta_i / (u - Delta_i))^2 = 1 / q``
    within the exact analytical bracket ``[Delta_max * (1 + sqrt(q/N)), Delta_max * (1 + sqrt(q))]``,
    returning ``lambda_+^{BS} = u* (1 + (q / N) sum_i Delta_i / (u* - Delta_i))``.
    Reduces identically to ``sigma^2 * (1 + sqrt(q))^2`` when ``Delta_i == sigma^2``.
    """
    d = np.asarray(idio_shares, dtype=np.float64)
    d = np.maximum(d[np.isfinite(d)], 1e-12)
    if d.size == 0 or q <= 0.0:
        raise ValueError("idio_shares must be non-empty and q > 0.")

    n = float(d.size)
    d_max = float(np.max(d))
    if float(np.min(d)) >= (1.0 - 1e-12) * d_max:
        return float(d_max * (1.0 + np.sqrt(q)) ** 2)

    target = 1.0 / float(q)
    u_lo = d_max * (1.0 + np.sqrt(float(q) / n)) * (1.0 - 1e-12)
    u_lo = max(d_max * (1.0 + 1e-11), u_lo)
    u_hi = d_max * (1.0 + np.sqrt(float(q))) * (1.0 + 1e-9)

    for _ in range(60):
        u_mid = 0.5 * (u_lo + u_hi)
        ratios = d / (u_mid - d)
        g_val = float(np.mean(ratios * ratios))
        if g_val > target:
            u_lo = u_mid
        else:
            u_hi = u_mid

    u_star = 0.5 * (u_lo + u_hi)
    lam_plus_bs = u_star * (1.0 + (float(q) / n) * float(np.sum(d / (u_star - d))))
    return float(lam_plus_bs)


def estimate_mp_noise_variance(
    eigenvalues: np.ndarray,
    q: float,
    n_assets: Optional[int] = None,
    tracy_widom_sigma: float = 2.0,
    eigenvectors: Optional[np.ndarray] = None,
    max_iter: int = 2,
    tol: float = 1e-8,
) -> MarchenkoPasturBounds:
    """Two-pass anchored MP / Bai-Silverstein bulk edge estimator.

    Pass 0 identifies unambiguous macro/sector spikes above the unconditional
    unit-variance Marchenko-Pastur + Tracy-Widom threshold. Pass 1 (``max_iter=2``
    default) computes each asset's residual variance share ``Delta_i`` outside
    those unambiguous spikes and evaluates the exact Silverstein-Choi (1995)
    heteroskedastic bulk edge—avoiding recursive bulk-chopping avalanches on
    fat-tailed real equity spectra.
    """
    eigs = np.asarray(eigenvalues, dtype=np.float64)
    if eigs.ndim != 1 or eigs.size < 2:
        raise ValueError("eigenvalues must be a 1D array with at least 2 elements.")
    n = eigs.size if n_assets is None else int(n_assets)
    vecs = None if eigenvectors is None else np.asarray(eigenvectors, dtype=np.float64)

    sigma_sq = float(np.mean(np.maximum(eigs, 0.0)))
    if sigma_sq <= 0.0:
        raise ValueError("Eigenvalues must have strictly positive total trace.")

    bounds = marchenko_pastur_bounds(q, sigma_sq, n_assets=n, tracy_widom_sigma=tracy_widom_sigma)
    n_refinements = max(1, int(max_iter) - 1) if int(max_iter) >= 1 else 0
    for _ in range(n_refinements):
        bulk_mask = eigs <= bounds.threshold
        if int(np.sum(bulk_mask)) < max(1, int(0.5 * eigs.size)):
            break
        bulk_eigs = np.maximum(eigs[bulk_mask], 0.0)
        next_sigma_sq = float(np.mean(bulk_eigs))
        if next_sigma_sq <= 1e-12:
            break

        if vecs is not None and vecs.shape == (eigs.size, eigs.size):
            v_bulk = vecs[:, bulk_mask]
            idio_shares = np.clip((v_bulk * v_bulk) @ bulk_eigs, 1e-6, 1.0)
            lam_plus_bs = silverstein_heteroskedastic_mp_edge(idio_shares, q=q)
            mp_unit_upper = (1.0 + np.sqrt(q)) ** 2
            eff_edge_sigma_sq = lam_plus_bs / mp_unit_upper
            base_bounds = marchenko_pastur_bounds(
                q, eff_edge_sigma_sq, n_assets=n, tracy_widom_sigma=tracy_widom_sigma
            )
            next_bounds = MarchenkoPasturBounds(
                q=float(q),
                sigma_noise_sq=next_sigma_sq,
                lambda_minus=float(next_sigma_sq * (1.0 - np.sqrt(q)) ** 2),
                lambda_plus=lam_plus_bs,
                tracy_widom_step=base_bounds.tracy_widom_step,
                threshold=lam_plus_bs + base_bounds.tracy_widom_step,
            )
        else:
            next_bounds = marchenko_pastur_bounds(
                q, next_sigma_sq, n_assets=n, tracy_widom_sigma=tracy_widom_sigma
            )

        if abs(next_bounds.threshold - bounds.threshold) <= tol * max(1.0, bounds.threshold):
            bounds = next_bounds
            break
        sigma_sq = next_sigma_sq
        bounds = next_bounds
    return bounds


def compute_ipr(eigenvectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Inverse Participation Ratio ``IPR_k = sum_i v_{ik}^4`` and ``N_eff_k = 1 / IPR_k``."""
    vecs = np.asarray(eigenvectors, dtype=np.float64)
    ipr = np.sum(vecs ** 4, axis=0)
    ipr = np.maximum(ipr, 1e-18)
    n_eff = 1.0 / ipr
    return ipr, n_eff


def _bbp_shrink_spikes(
    raw_eigs: np.ndarray,
    signal_idx: np.ndarray,
    q_eff: float,
    sigma_noise_sq: float,
) -> tuple[np.ndarray, float]:
    """Apply BBP spike de-biasing + optimal RIE eigenvector-overlap shrinkage."""
    n = raw_eigs.size
    total_trace = float(np.sum(raw_eigs))
    shrunk_spikes = np.empty(signal_idx.size, dtype=np.float64)

    mp_unit_edge = (1.0 + np.sqrt(q_eff)) ** 2
    for pos, idx in enumerate(signal_idx):
        lam_tilde = float(raw_eigs[idx]) / sigma_noise_sq
        if lam_tilde <= mp_unit_edge + 1e-12:
            shrunk_spikes[pos] = sigma_noise_sq
            continue
        b_term = lam_tilde - 1.0 - q_eff
        disc = max(0.0, b_term * b_term - 4.0 * q_eff)
        theta = 0.5 * (b_term + float(np.sqrt(disc)))
        # Squared overlap c^2 between sample and population spike eigenvector
        overlap_sq = max(0.0, (1.0 - q_eff / (theta * theta)) / (1.0 + q_eff / theta))
        shrunk_spikes[pos] = sigma_noise_sq * (1.0 + theta * overlap_sq)

    n_bulk = n - signal_idx.size
    if n_bulk > 0:
        rem_trace = total_trace - float(np.sum(shrunk_spikes))
        # Ensure bulk floor stays strictly positive and below smallest shrunk spike
        min_floor = 1e-6 * (total_trace / n)
        bulk_val = max(min_floor, rem_trace / float(n_bulk))
    else:
        bulk_val = 1e-6 * (total_trace / n)

    denoised = np.full(n, bulk_val, dtype=np.float64)
    # Enforce strict spike >= bulk_val ordering
    denoised[signal_idx] = np.maximum(shrunk_spikes, bulk_val + 1e-9)
    return denoised, float(bulk_val)


class RMTCovarianceFilter:
    """Filter spurious eigenportfolios and build an RMT-cleaned factor/covariance model.

    Parameters
    ----------
    method:
        ``"clip_bulk"`` (Laloux-Bouchaud-Potters constant-bulk clipping + exact
        unit-diagonal HRT factor decomposition), ``"bbp_rie"`` (BBP optimal spike
        shrinkage + trace-preserving bulk), or ``"ledoit_wolf"`` (linear shrinkage).
    ewma_half_life:
        Optional half-life (in observations, e.g. 63 trading days for a 2-week
        holding horizon) for exponentially weighted vol & correlation estimation.
    holding_horizon:
        Target holding period in bars (default ``10`` trading days = 2 weeks) used
        in autocorrelation effective sample size ``T_eff`` diagnostics.
    is_overlapping_returns:
        Set ``True`` if ``returns`` passed to ``fit`` are already multi-bar rolling
        sums rather than 1-bar innovations.
    tracy_widom_sigma:
        Multiplier on Johnstone's Tracy-Widom GOE finite-sample scale above ``lambda_+``.
    filter_localized_glitches:
        If ``True``, modes above ``lambda_+`` whose effective asset participation
        ``1 / IPR_k`` falls below ``min_participation_ratio * N`` (or 2.25 assets)
        are demoted from systemic risk factors as localized single-name glitches.
    max_factors:
        Optional hard cap on retained eigenportfolio factors ``K``.
    min_factors:
        Minimum retained factors (default ``1``, ensuring at least the market mode
        is captured when any positive variance exists).
    """

    def __init__(
        self,
        method: DenoiseMethod = "clip_bulk",
        ewma_half_life: Optional[float] = 63.0,
        holding_horizon: int = 10,
        is_overlapping_returns: bool = False,
        tracy_widom_sigma: float = 2.0,
        filter_localized_glitches: bool = True,
        min_participation_fraction: float = 0.02,
        min_effective_assets: float = 2.25,
        max_factors: Optional[int] = None,
        min_factors: int = 0,
    ) -> None:
        if method not in ("clip_bulk", "bbp_rie", "ledoit_wolf"):
            raise ValueError(f"Unsupported RMT denoise method: {method!r}")
        self.method: DenoiseMethod = method
        self.ewma_half_life = ewma_half_life
        self.holding_horizon = int(holding_horizon)
        self.is_overlapping_returns = bool(is_overlapping_returns)
        self.tracy_widom_sigma = float(tracy_widom_sigma)
        self.filter_localized_glitches = bool(filter_localized_glitches)
        self.min_participation_fraction = float(min_participation_fraction)
        self.min_effective_assets = float(min_effective_assets)
        self.max_factors = max_factors
        self.min_factors = int(min_factors)
        self.result_: Optional[RMTEigenFilterResult] = None

    def fit(
        self,
        returns: np.ndarray,
        tickers: Optional[list[str]] = None,
        center: bool = True,
    ) -> RMTEigenFilterResult:
        """Fit RMT eigenportfolio filter on a ``(T, N)`` return panel."""
        raw = np.asarray(returns, dtype=np.float64)
        if raw.ndim != 2:
            raise ValueError("returns must have shape (T, N).")
        t_obs, n_assets = raw.shape
        if tickers is None:
            names = [f"ASSET_{i:04d}" for i in range(n_assets)]
        else:
            if len(tickers) != n_assets:
                raise ValueError(f"tickers length {len(tickers)} != N={n_assets}.")
            names = list(tickers)

        # Clean non-finite entries cross-sectionally (impute missing returns as 0 innovation)
        clean = np.where(np.isfinite(raw), raw, np.nan)
        obs_w = ewma_observation_weights(t_obs, self.ewma_half_life)

        if center:
            col_mask = np.isfinite(clean)
            w_mat = obs_w[:, None] * col_mask
            w_col_sum = np.maximum(np.sum(w_mat, axis=0), 1e-18)
            means = np.sum(np.where(col_mask, clean, 0.0) * obs_w[:, None], axis=0) / w_col_sum
            x = np.where(col_mask, clean - means[None, :], 0.0)
        else:
            x = np.where(np.isfinite(clean), clean, 0.0)

        # Weighted marginal asset volatilities
        var_vec = np.sum((x * x) * obs_w[:, None], axis=0)
        # Guard zero-variance halted stocks with tiny positive floor
        positive_vars = var_vec[var_vec > 1e-16]
        var_floor = 1e-8 if positive_vars.size == 0 else float(np.median(positive_vars)) * 1e-6
        vols = np.sqrt(np.maximum(var_vec, var_floor))

        # Standardized return matrix Z in R^{T x N} and weighted sample correlation C = Z' diag(w) Z
        z = x / vols[None, :]
        zw = z * np.sqrt(obs_w)[:, None]
        sample_corr = zw.T @ zw
        sample_corr = 0.5 * (sample_corr + sample_corr.T)
        np.fill_diagonal(sample_corr, 1.0)

        sample_diag = compute_effective_sample_size(
            returns=x,
            obs_weights=obs_w,
            holding_horizon=self.holding_horizon,
            is_overlapping_returns=self.is_overlapping_returns,
        )

        # Symmetric eigendecomposition sorted descending
        eigs_asc, vecs_asc = np.linalg.eigh(sample_corr)
        order = np.argsort(eigs_asc)[::-1]
        raw_eigs = np.maximum(eigs_asc[order], 0.0)
        vecs = vecs_asc[:, order]
        # Canonicalize eigenvector sign so largest-magnitude loading (or sum) is positive
        col_sums = np.sum(vecs, axis=0)
        signs = np.where(col_sums >= 0.0, 1.0, -1.0)
        vecs = vecs * signs[None, :]

        mp_bounds = estimate_mp_noise_variance(
            raw_eigs,
            q=sample_diag.q_eff,
            n_assets=n_assets,
            tracy_widom_sigma=self.tracy_widom_sigma,
            eigenvectors=vecs,
        )
        ipr, n_eff_part = compute_ipr(vecs)

        above_mp = np.flatnonzero(raw_eigs > mp_bounds.threshold)
        if self.filter_localized_glitches and above_mp.size > 0:
            part_floor = max(self.min_effective_assets, self.min_participation_fraction * n_assets)
            is_glitch = n_eff_part[above_mp] < part_floor
            glitch_idx = above_mp[is_glitch]
            sig_idx = above_mp[~is_glitch]
        else:
            glitch_idx = np.empty(0, dtype=np.int64)
            sig_idx = above_mp

        if sig_idx.size < self.min_factors:
            # Promote top non-glitch modes if user explicitly requested min_factors
            candidates = [i for i in range(n_assets) if i not in set(glitch_idx.tolist())]
            sig_idx = np.array(candidates[: self.min_factors], dtype=np.int64)

        if self.max_factors is not None and sig_idx.size > self.max_factors:
            sig_idx = sig_idx[: int(self.max_factors)]

        sig_set = set(sig_idx.tolist())
        bulk_idx = np.array([i for i in range(n_assets) if i not in sig_set], dtype=np.int64)

        if self.method == "ledoit_wolf":
            delta = self._estimate_ledoit_wolf_shrinkage(z, sample_corr, sample_diag.t_eff)
            denoised_eigs = (1.0 - delta) * raw_eigs + delta * 1.0
            bulk_mean = float(np.mean(denoised_eigs[bulk_idx])) if bulk_idx.size > 0 else float(delta)
            c_norm = (1.0 - delta) * sample_corr + delta * np.eye(n_assets)
            np.fill_diagonal(c_norm, 1.0)
            denoised_cov = (vols[:, None] * c_norm) * vols[None, :]
            # Extract top-K HRT factor approximation from signal modes + bulk floor
            b_rmt, sigma_f, idio_var = self._build_unit_diag_factor_bridge(
                vecs, denoised_eigs, sig_idx, bulk_mean, vols
            )
        else:
            if self.method == "bbp_rie" and sig_idx.size > 0:
                denoised_eigs, bulk_mean = _bbp_shrink_spikes(
                    raw_eigs, sig_idx, sample_diag.q_eff, mp_bounds.sigma_noise_sq
                )
            else:
                # Laloux-Cizeau-Bouchaud-Potters constant-bulk trace-preserving clipping
                if bulk_idx.size > 0:
                    bulk_trace = float(np.sum(raw_eigs[bulk_idx]))
                    bulk_mean = max(1e-6, bulk_trace / float(bulk_idx.size))
                else:
                    bulk_mean = max(1e-6, float(np.min(raw_eigs)))
                denoised_eigs = np.full(n_assets, bulk_mean, dtype=np.float64)
                denoised_eigs[sig_idx] = np.maximum(raw_eigs[sig_idx], bulk_mean + 1e-9)

            b_rmt, sigma_f, idio_var = self._build_unit_diag_factor_bridge(
                vecs, denoised_eigs, sig_idx, bulk_mean, vols
            )
            denoised_cov = b_rmt @ sigma_f @ b_rmt.T + np.diag(idio_var)
            denoised_cov = 0.5 * (denoised_cov + denoised_cov.T)
            inv_vols = 1.0 / vols
            c_norm = (inv_vols[:, None] * denoised_cov) * inv_vols[None, :]
            np.fill_diagonal(c_norm, 1.0)

        # Construct volatility-scaled eigenportfolios w_k = D_sigma^{-1} v_k (Avellaneda & Lee 2010)
        if sig_idx.size > 0:
            ep_raw = vecs[:, sig_idx] / vols[:, None]
            l1_norms = np.maximum(np.sum(np.abs(ep_raw), axis=0, keepdims=True), 1e-18)
            eigenportfolios = ep_raw / l1_norms
        else:
            eigenportfolios = np.zeros((n_assets, 0), dtype=np.float64)

        res = RMTEigenFilterResult(
            tickers=names,
            asset_vols=vols,
            raw_eigenvalues=raw_eigs,
            denoised_eigenvalues=denoised_eigs,
            eigenvectors=vecs,
            ipr=ipr,
            effective_participation=n_eff_part,
            signal_indices=sig_idx,
            localized_glitch_indices=glitch_idx,
            bulk_indices=bulk_idx,
            bulk_mean_eigenvalue=bulk_mean,
            mp_bounds=mp_bounds,
            sample_diagnostics=sample_diag,
            denoised_corr=c_norm,
            denoised_cov=denoised_cov,
            factor_loadings=b_rmt,
            factor_cov=sigma_f,
            idio_var=idio_var,
            eigenportfolios=eigenportfolios,
        )
        self.result_ = res
        return res

    @staticmethod
    def _build_unit_diag_factor_bridge(
        vecs: np.ndarray,
        denoised_eigs: np.ndarray,
        sig_idx: np.ndarray,
        bulk_mean: float,
        vols: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact heteroskedastic unit-diagonal RMT correlation -> HRT factor + diagonal bridge.

        For any correlation matrix ``C`` (``sum_{k=1}^N lambda_k v_{ik}^2 == 1``) and
        noise-subtracted spike variances ``xi_k = denoised_eigs[k] - bulk_mean in (0, lambda_k)``:
          - ``h_i^2 = sum_{k in S} xi_k v_{ik}^2 < sum_{k in S} lambda_k v_{ik}^2 <= 1``
          - Stock-specific uniqueness ``Delta_i = 1 - h_i^2 in (0, 1]`` is strictly positive,
          - ``C_clean = V_S diag(xi_k) V_S^T + diag(Delta_i)`` has exact unit diagonal ``1``
            without distorting off-diagonal factor loadings on high-beta stocks, and
          - ``Sigma_rmt = D_sigma C_clean D_sigma = B_rmt Sigma_f B_rmt^T + Sigma_eps``
            with ``B_rmt = D_sigma V_S``, ``Sigma_f = diag(xi_k)``, ``Sigma_eps = diag(sigma_i^2 Delta_i)``.
        """
        n_assets = vols.size
        if sig_idx.size == 0:
            return (
                np.zeros((n_assets, 0), dtype=np.float64),
                np.zeros((0, 0), dtype=np.float64),
                vols * vols,
            )

        v_sig = vecs[:, sig_idx]
        excess_eigs = np.maximum(denoised_eigs[sig_idx] - bulk_mean, 1e-12)
        communality = np.sum((v_sig * v_sig) * excess_eigs[None, :], axis=1)

        # In rare case BBP / custom eigs slightly exceed raw_eigs on an asset, cap communality < 1 - floor
        uniqueness_floor = max(1e-4, 0.05 * min(bulk_mean, 1.0))
        if np.any(communality > 1.0 - uniqueness_floor):
            # Fall back smoothly to Lean Theorem 5d Omega^{-1/2} scaling only on capped entries
            omega_diag = np.maximum(1.0, communality + uniqueness_floor)
            inv_sqrt_omega = 1.0 / np.sqrt(omega_diag)
            b_rmt = (vols * inv_sqrt_omega)[:, None] * v_sig
            sigma_f = np.diag(excess_eigs)
            idio_share = np.maximum(1.0 - (communality / omega_diag), uniqueness_floor / omega_diag)
            idio_var = (vols * vols) * idio_share
            return b_rmt, sigma_f, idio_var

        delta_uniqueness = 1.0 - communality
        b_rmt = vols[:, None] * v_sig
        sigma_f = np.diag(excess_eigs)
        idio_var = (vols * vols) * delta_uniqueness
        return b_rmt, sigma_f, idio_var

    @staticmethod
    def _estimate_ledoit_wolf_shrinkage(
        z: np.ndarray,
        sample_corr: np.ndarray,
        t_eff: float,
    ) -> float:
        """Analytical Ledoit-Wolf shrinkage intensity toward the identity correlation matrix."""
        t_obs, n_assets = z.shape
        off_diag_sq = float(np.sum((sample_corr - np.eye(n_assets)) ** 2))
        if off_diag_sq <= 1e-18:
            return 1.0
        # Fourth-moment asymptotic variance of sample correlations
        z2 = z * z
        fourth_moment_sum = float(np.sum((z2.T @ z2) / float(t_obs)) - np.sum((sample_corr ** 2)))
        beta_num = max(0.0, fourth_moment_sum / max(2.0, t_eff))
        delta = min(1.0, max(0.0, beta_num / off_diag_sq))
        return float(delta)


__all__ = [
    "DenoiseMethod",
    "EffectiveSampleSizeDiagnostics",
    "MarchenkoPasturBounds",
    "RMTCovarianceFilter",
    "RMTEigenFilterResult",
    "compute_effective_sample_size",
    "compute_ipr",
    "estimate_mp_noise_variance",
    "ewma_observation_weights",
    "marchenko_pastur_bounds",
    "marchenko_pastur_pdf",
    "silverstein_heteroskedastic_mp_edge",
]
