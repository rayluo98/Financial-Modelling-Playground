"""HRT Linear Equities Factor Model: Covariance, Woodbury Precision, Sharpe & Attribution.

Reference:
  Hudson River Trading (HRT Beat), *Modeling Equities Returns: The Linear Case*:
  https://www.hudsonrivertrading.com/hrtbeat/modeling-equities-returns/

Machine-checked theorems corresponding to this module live in:
  ``FormalVerification/LinearFactorRMTBlueprint.lean``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy import linalg as sla


OrthogonalityMode = Literal["gls", "ols"]


@dataclass(frozen=True)
class AlphaDecomposition:
    """HRT Ex-Ante expected-return & Sharpe decomposition into parallel and orthogonal components."""

    alpha_total: np.ndarray
    mu_f: np.ndarray
    alpha_parallel: np.ndarray
    alpha_orthogonal: np.ndarray
    orthogonality_mode: OrthogonalityMode
    sharpe_total: float
    sharpe_parallel: float
    sharpe_orthogonal: float
    cross_term_sharpe_sq: float


@dataclass(frozen=True)
class ExPostAttributionResult:
    """HRT Ex-Post 4-way PnL attribution and factor-timing covariance diagnostics."""

    period_df: pd.DataFrame
    factor_exposure_df: pd.DataFrame
    factor_timing_breakdown_df: pd.DataFrame
    total_pnl: float
    factor_tilt_pnl: float
    idio_tilt_pnl: float
    factor_timing_pnl: float
    idio_timing_pnl: float


@dataclass(frozen=True)
class ActiveExtensionStepResult:
    """Woodbury KKT Active-Extension Decomposition ``w_total = w_core + w_overlay`` (Lean Theorem 7a).

    Guarantees ``w_core^T Sigma_r w_overlay = 0`` and ``Var(w_total) = Var(w_core) + Var(w_overlay)``
    while keeping unconstrained factors (such as Stage-2 ``RMT_STAT``) inside ``Sigma_r`` as a
    soft quadratic risk penalty rather than hard-zeroing unmodeled fundamental alpha.
    """

    w_total: np.ndarray
    w_core: np.ndarray
    w_overlay: np.ndarray
    core_overlay_covariance: float
    var_total: float
    var_core: float
    var_overlay: float


class LinearFactorRiskModel:
    """Low-rank + diagonal equities return covariance and Woodbury precision engine.

    Models ``r_t = B f_t + eps_t`` with covariance:
      ``Sigma_r = B Sigma_f B^T + Sigma_eps``
    where ``B in R^{N x m}``, ``Sigma_f in R^{m x m}`` (symmetric PSD), and
    ``Sigma_eps = diag(idio_var)`` with ``idio_var_i > 0``.

    Internally factors ``Sigma_f = L_f L_f^T`` into ``G = B L_f`` so Woodbury solves
    ``(I_r + G^T Sigma_eps^{-1} G)`` via Cholesky—never inverting ``Sigma_f`` directly
    and remaining unconditionally positive-definite even when ``Sigma_f`` is singular
    or ``m = 0``.
    """

    def __init__(
        self,
        loadings: np.ndarray,
        factor_cov: np.ndarray,
        idio_var: np.ndarray,
        tickers: Optional[list[str]] = None,
        factor_names: Optional[list[str]] = None,
    ) -> None:
        b_mat = np.asarray(loadings, dtype=np.float64)
        if b_mat.ndim != 2:
            raise ValueError("loadings B must be a 2D (N, m) array.")
        n_assets, n_factors = b_mat.shape

        sf_mat = np.asarray(factor_cov, dtype=np.float64)
        if sf_mat.shape != (n_factors, n_factors):
            raise ValueError(
                f"factor_cov shape {sf_mat.shape} must match (m, m)=({n_factors}, {n_factors})."
            )
        sf_mat = 0.5 * (sf_mat + sf_mat.T)

        ivar = np.asarray(idio_var, dtype=np.float64)
        if ivar.shape != (n_assets,):
            raise ValueError(f"idio_var shape {ivar.shape} must match (N,)=({n_assets},).")
        if np.any(~np.isfinite(ivar)) or np.any(ivar <= 0.0):
            raise ValueError("idio_var must be finite and strictly positive for all assets.")
        if np.any(~np.isfinite(b_mat)) or np.any(~np.isfinite(sf_mat)):
            raise ValueError("loadings and factor_cov must contain only finite entries.")

        if tickers is None:
            self.tickers = [f"ASSET_{i:04d}" for i in range(n_assets)]
        else:
            if len(tickers) != n_assets:
                raise ValueError(f"tickers length {len(tickers)} != N={n_assets}.")
            self.tickers = list(tickers)

        if factor_names is None:
            self.factor_names = [f"FACTOR_{k:02d}" for k in range(n_factors)]
        else:
            if len(factor_names) != n_factors:
                raise ValueError(f"factor_names length {len(factor_names)} != m={n_factors}.")
            self.factor_names = list(factor_names)

        self.loadings = b_mat
        self.factor_cov = sf_mat
        self.idio_var = ivar
        self.inv_idio_var = 1.0 / ivar

        # Scale-free symmetric factor square root Sigma_f = L_f L_f^T
        if n_factors > 0:
            eigvals, eigvecs = np.linalg.eigh(sf_mat)
            if np.min(eigvals) < -1e-10 * max(1.0, float(np.max(np.abs(eigvals)))):
                raise ValueError("factor_cov must be symmetric positive semi-definite.")
            pos = eigvals > 1e-15 * max(1.0, float(np.max(eigvals)))
            if np.any(pos):
                self._g_mat = b_mat @ (eigvecs[:, pos] * np.sqrt(eigvals[pos])[None, :])
                r_eff = self._g_mat.shape[1]
                cap_mat = np.eye(r_eff, dtype=np.float64) + (
                    self._g_mat.T * self.inv_idio_var[None, :]
                ) @ self._g_mat
                self._cap_cho = sla.cho_factor(0.5 * (cap_mat + cap_mat.T), lower=True)
            else:
                self._g_mat = np.zeros((n_assets, 0), dtype=np.float64)
                self._cap_cho = None
        else:
            self._g_mat = np.zeros((n_assets, 0), dtype=np.float64)
            self._cap_cho = None

    @property
    def n_assets(self) -> int:
        return int(self.loadings.shape[0])

    @property
    def n_factors(self) -> int:
        return int(self.loadings.shape[1])

    def memory_footprint_floats(self) -> int:
        """Compact factor storage count ``N*m + m^2 + N`` (vs ``N^2`` dense)."""
        n, m = self.n_assets, self.n_factors
        return n * m + m * m + n

    def dense_footprint_floats(self) -> int:
        """Dense covariance storage count ``N^2``."""
        return self.n_assets * self.n_assets

    def factor_exposure(self, weights: np.ndarray) -> np.ndarray:
        """Compute low-dimensional portfolio factor exposure sketch ``b = B^T w`` in ``O(Nm)``."""
        w = np.asarray(weights, dtype=np.float64)
        return self.loadings.T @ w

    def portfolio_variance(self, weights: np.ndarray) -> float:
        """Compute ``w^T Sigma_r w = b^T Sigma_f b + w^T Sigma_eps w`` in ``O(Nm + m^2 + N)``."""
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.n_assets,):
            raise ValueError(f"weights must have shape ({self.n_assets},), got {w.shape}.")
        idio_term = float(np.sum(self.idio_var * (w * w)))
        if self.n_factors == 0:
            return idio_term
        b = self.loadings.T @ w
        factor_term = float(b @ (self.factor_cov @ b))
        return max(0.0, factor_term + idio_term)

    def portfolio_volatility(self, weights: np.ndarray) -> float:
        """Compute portfolio PnL standard deviation ``sqrt(w^T Sigma_r w)``."""
        return float(np.sqrt(self.portfolio_variance(weights)))

    def multiply_covariance(self, vec: np.ndarray) -> np.ndarray:
        """Evaluate ``Sigma_r @ vec`` in ``O(Nm + m^2 + N)`` without forming ``N x N``."""
        v = np.asarray(vec, dtype=np.float64)
        if v.ndim == 1:
            if v.shape[0] != self.n_assets:
                raise ValueError("vec length mismatch.")
            out = self.idio_var * v
            if self.n_factors > 0:
                out = out + self.loadings @ (self.factor_cov @ (self.loadings.T @ v))
            return out
        if v.ndim == 2 and v.shape[0] == self.n_assets:
            out = self.idio_var[:, None] * v
            if self.n_factors > 0:
                out = out + self.loadings @ (self.factor_cov @ (self.loadings.T @ v))
            return out
        raise ValueError(f"Expected shape ({self.n_assets},) or ({self.n_assets}, K), got {v.shape}.")

    def risk_decomposition(self, weights: np.ndarray) -> dict[str, object]:
        """Decompose portfolio variance into factor vs. idiosyncratic contributions."""
        w = np.asarray(weights, dtype=np.float64)
        b = self.factor_exposure(w)
        factor_var = float(b @ (self.factor_cov @ b)) if self.n_factors > 0 else 0.0
        idio_var = float(np.sum(self.idio_var * (w * w)))
        total_var = max(0.0, factor_var + idio_var)
        vol = float(np.sqrt(total_var))
        marginal_cov = self.multiply_covariance(w)
        mctr = marginal_cov / vol if vol > 0.0 else np.zeros_like(w)
        return {
            "total_variance": total_var,
            "total_volatility": vol,
            "factor_variance": factor_var,
            "idio_variance": idio_var,
            "factor_variance_share": factor_var / total_var if total_var > 0.0 else 0.0,
            "idio_variance_share": idio_var / total_var if total_var > 0.0 else 0.0,
            "factor_exposures": pd.Series(b, index=self.factor_names),
            "marginal_vol_contribution": pd.Series(mctr, index=self.tickers),
        }

    def solve_precision(self, rhs: np.ndarray) -> np.ndarray:
        """Apply Woodbury precision matrix ``Sigma_r^{-1} @ rhs`` in ``O(N m^2 + N)``.

        Supports 1D ``(N,)`` vectors and 2D ``(N, K)`` multi-RHS batches.
        """
        x = np.asarray(rhs, dtype=np.float64)
        is_1d = x.ndim == 1
        if is_1d:
            if x.shape[0] != self.n_assets:
                raise ValueError(f"rhs length {x.shape[0]} != N={self.n_assets}.")
            x2 = x[:, None]
        elif x.ndim == 2 and x.shape[0] == self.n_assets:
            x2 = x
        else:
            raise ValueError(f"rhs must have shape ({self.n_assets},) or ({self.n_assets}, K).")

        d_inv_x = self.inv_idio_var[:, None] * x2
        if self._cap_cho is None or self._g_mat.shape[1] == 0:
            return d_inv_x[:, 0] if is_1d else d_inv_x

        gt_d_inv_x = self._g_mat.T @ d_inv_x
        cap_sol = sla.cho_solve(self._cap_cho, gt_d_inv_x)
        out = d_inv_x - self.inv_idio_var[:, None] * (self._g_mat @ cap_sol)
        return out[:, 0] if is_1d else out

    def to_dense_covariance(self) -> np.ndarray:
        """Materialize dense ``(N, N)`` covariance matrix (for testing / small-N inspection)."""
        cov = np.diag(self.idio_var)
        if self.n_factors > 0:
            cov = cov + self.loadings @ self.factor_cov @ self.loadings.T
        return 0.5 * (cov + cov.T)

    def to_dense_precision(self) -> np.ndarray:
        """Materialize dense ``(N, N)`` Woodbury precision matrix."""
        return self.solve_precision(np.eye(self.n_assets, dtype=np.float64))

    def decompose_alpha(
        self,
        alpha: np.ndarray,
        mode: OrthogonalityMode = "gls",
        ridge: float = 1e-12,
    ) -> AlphaDecomposition:
        """Decompose ``alpha = B mu_f + mu_eps`` into ``alpha_parallel`` and ``alpha_orthogonal``.

        - ``mode="gls"`` (Recommended, Lean Theorem 2b & 3b): imposes precision-weighted
          orthogonality ``B^T Sigma_eps^{-1} mu_eps = 0``, guaranteeing zero cross-term
          in ``alpha^T Sigma_r^{-1} alpha`` AND zero factor exposure ``B^T Sigma_r^{-1} mu_eps = 0``
          under general heteroskedastic idiosyncratic risk!
        - ``mode="ols"``: imposes unweighted Euclidean orthogonality ``B^T mu_eps = 0``
          (matches HRT's homoskedastic ``Sigma_eps = sigma^2 I`` special case, and reports
          any non-zero cross-term under heteroskedasticity).
        """
        a = np.asarray(alpha, dtype=np.float64)
        if a.shape != (self.n_assets,):
            raise ValueError(f"alpha must have shape ({self.n_assets},).")
        if mode not in ("gls", "ols"):
            raise ValueError(f"mode must be 'gls' or 'ols', got {mode!r}.")

        if self.n_factors == 0:
            mu_f = np.zeros(0, dtype=np.float64)
            a_par = np.zeros_like(a)
            a_orth = a.copy()
        else:
            if mode == "gls":
                w_b = self.loadings * self.inv_idio_var[:, None]
                gram = self.loadings.T @ w_b + ridge * np.eye(self.n_factors)
                rhs = w_b.T @ a
            else:
                gram = self.loadings.T @ self.loadings + ridge * np.eye(self.n_factors)
                rhs = self.loadings.T @ a
            mu_f = sla.solve(gram, rhs, assume_a="pos")
            a_par = self.loadings @ mu_f
            a_orth = a - a_par

        prec_all = self.solve_precision(np.column_stack([a, a_par, a_orth]))
        sr2_tot = max(0.0, float(a @ prec_all[:, 0]))
        sr2_par = max(0.0, float(a_par @ prec_all[:, 1]))
        sr2_orth = max(0.0, float(a_orth @ prec_all[:, 2]))
        cross_sq = float(2.0 * (a_par @ prec_all[:, 2]))

        return AlphaDecomposition(
            alpha_total=a,
            mu_f=mu_f,
            alpha_parallel=a_par,
            alpha_orthogonal=a_orth,
            orthogonality_mode=mode,
            sharpe_total=float(np.sqrt(sr2_tot)),
            sharpe_parallel=float(np.sqrt(sr2_par)),
            sharpe_orthogonal=float(np.sqrt(sr2_orth)),
            cross_term_sharpe_sq=cross_sq,
        )

    def _build_neutrality_matrix(
        self,
        neutralize_factors: bool,
        dollar_neutral: bool,
    ) -> Optional[np.ndarray]:
        """Assemble full-column-rank constraint matrix ``C`` for ``C^T w = 0``."""
        cols: list[np.ndarray] = []
        if dollar_neutral:
            cols.append(np.ones((self.n_assets, 1), dtype=np.float64))
        if neutralize_factors and self.n_factors > 0:
            cols.append(self.loadings)
        if not cols:
            return None
        c_raw = np.hstack(cols)
        # Orthonormalize columns via QR to drop collinear constraints (e.g. sum of sector dummies == 1)
        q_mat, r_mat = np.linalg.qr(c_raw, mode="reduced")
        diag_r = np.abs(np.diag(r_mat))
        if diag_r.size == 0:
            return None
        tol = 1e-10 * max(1.0, float(np.max(diag_r)))
        keep = diag_r > tol
        if not np.any(keep):
            return None
        return q_mat[:, keep]

    def optimal_sharpe_weights(
        self,
        alpha: np.ndarray,
        target_vol: float = 1.0,
        orthogonal_only: bool = False,
        neutralize_factors: bool = False,
        dollar_neutral: bool = False,
    ) -> np.ndarray:
        """Compute ex-ante Sharpe-maximizing holdings ``w*`` scaled to ``target_vol``.

        When ``neutralize_factors`` or ``dollar_neutral`` is enabled, solves:
          ``max_w alpha^T w  s.t.  w^T Sigma_r w <= target_vol^2,  C^T w = 0``
        in ``O(N m^2)`` via Woodbury + low-dimensional Schur complement.
        """
        if target_vol <= 0.0:
            raise ValueError("target_vol must be strictly positive.")
        sig = self.decompose_alpha(alpha, mode="gls").alpha_orthogonal if orthogonal_only else np.asarray(alpha, dtype=np.float64)

        w_unc = self.solve_precision(sig)
        c_mat = self._build_neutrality_matrix(neutralize_factors=neutralize_factors, dollar_neutral=dollar_neutral)
        if c_mat is not None:
            sinv_c = self.solve_precision(c_mat)
            schur = c_mat.T @ sinv_c
            lagrange = sla.solve(0.5 * (schur + schur.T) + 1e-14 * np.eye(schur.shape[0]), c_mat.T @ w_unc, assume_a="pos")
            w_raw = w_unc - sinv_c @ lagrange
        else:
            w_raw = w_unc

        raw_vol = self.portfolio_volatility(w_raw)
        if raw_vol <= 1e-18:
            return np.zeros(self.n_assets, dtype=np.float64)
        return w_raw * (float(target_vol) / raw_vol)

    def optimal_turnover_step(
        self,
        alpha: np.ndarray,
        prev_weights: Optional[np.ndarray] = None,
        risk_aversion: float = 1.0,
        tc_penalty: float = 0.0,
        tc_weights: Optional[np.ndarray] = None,
        neutralize_factors: bool = False,
        dollar_neutral: bool = False,
    ) -> np.ndarray:
        """Solve the 2-week turnover-penalized quadratic stat-arb step (Lean Theorem 6a):

          ``max_w alpha^T w - (gamma / 2) w^T Sigma_r w - (kappa / 2) (w - w_0)^T D_tc (w - w_0)``
          subject to optional ``C^T w = 0`` (exact factor / dollar neutrality).

        Because ``gamma * Sigma_eps + kappa * D_tc`` remains diagonal, the exact global
        optimum is computed in ``O(N m^2 + N)`` via Woodbury inversion!
        """
        if risk_aversion <= 0.0:
            raise ValueError("risk_aversion (gamma) must be strictly positive.")
        if tc_penalty < 0.0:
            raise ValueError("tc_penalty (kappa) must be non-negative.")

        a = np.asarray(alpha, dtype=np.float64)
        if a.shape != (self.n_assets,):
            raise ValueError(f"alpha shape {a.shape} != ({self.n_assets},).")

        w0 = np.zeros(self.n_assets, dtype=np.float64) if prev_weights is None else np.asarray(prev_weights, dtype=np.float64)
        if w0.shape != (self.n_assets,):
            raise ValueError(f"prev_weights shape {w0.shape} != ({self.n_assets},).")

        if tc_weights is None:
            d_tc = self.idio_var.copy()
        else:
            d_tc = np.asarray(tc_weights, dtype=np.float64)
            if d_tc.shape != (self.n_assets,) or np.any(d_tc < 0.0):
                raise ValueError("tc_weights must be a non-negative 1D array of length N.")

        eff_model = LinearFactorRiskModel(
            loadings=self.loadings,
            factor_cov=risk_aversion * self.factor_cov,
            idio_var=risk_aversion * self.idio_var + tc_penalty * d_tc,
            tickers=self.tickers,
            factor_names=self.factor_names,
        )
        alpha_eff = a + tc_penalty * d_tc * w0
        w_unc = eff_model.solve_precision(alpha_eff)

        c_mat = self._build_neutrality_matrix(neutralize_factors=neutralize_factors, dollar_neutral=dollar_neutral)
        if c_mat is None:
            return w_unc

        hinv_c = eff_model.solve_precision(c_mat)
        schur = c_mat.T @ hinv_c
        lagrange = sla.solve(0.5 * (schur + schur.T) + 1e-14 * np.eye(schur.shape[0]), c_mat.T @ w_unc, assume_a="pos")
        return w_unc - hinv_c @ lagrange

    def optimal_active_extension_step(
        self,
        alpha: np.ndarray,
        hard_constraints_c: Optional[np.ndarray] = None,
        target_exposures_b: Optional[np.ndarray] = None,
        core_weights: Optional[np.ndarray] = None,
        overlay_neutral_c: Optional[np.ndarray] = None,
        risk_aversion: float = 1.0,
        overlay_target_gross: Optional[float] = None,
        overlay_max_single_weight: Optional[float] = None,
    ) -> ActiveExtensionStepResult:
        """Solve the Woodbury KKT Active-Extension Portfolio ``w* = w_core + w_overlay`` (Lean Theorem 7a).

        Supports two mathematically equivalent KKT parameterizations:
          1. **Explicit Constraint Targets** (``hard_constraints_c``, ``target_exposures_b``):
             Solves ``max_w w^T alpha - (gamma / 2) w^T Sigma_r w`` s.t. ``C^T w = b_target``,
             yielding minimum-variance core ``w_core = Sigma_r^{-1} C (C^T Sigma_r^{-1} C)^{-1} b_target``
             and zero-exposure active overlay ``w_overlay`` with ``C^T w_overlay = 0`` and
             ``w_core^T Sigma_r w_overlay = 0``.
          2. **Black-Litterman Long-Only Core + Orthogonal L/S Overlay** (``core_weights``):
             Fixes ``w_core`` (e.g. a 100% long-only, zero-short-borrow dynamic-beta market core
             ``beta_t^* w_mkt``), automatically appends the Black-Litterman implied equilibrium
             column ``c_BL = Sigma_r w_core`` to ``overlay_neutral_c``, and solves the Woodbury
             active L/S overlay ``w_overlay`` satisfying BOTH ``C_neutral^T w_overlay = 0`` AND
             exact covariance orthogonality ``w_core^T Sigma_r w_overlay = 0``!

        Any factors in ``self.loadings`` omitted from ``hard_constraints_c`` / ``overlay_neutral_c``
        (specifically Stage-2 ``RMT_STAT``) remain inside ``Sigma_r`` as a soft Woodbury
        quadratic risk penalty rather than hard-eliminating unmodeled fundamental alpha.
        """
        if risk_aversion <= 0.0:
            raise ValueError("risk_aversion (gamma) must be strictly positive.")
        a = np.asarray(alpha, dtype=np.float64)
        if a.shape != (self.n_assets,):
            raise ValueError(f"alpha must have shape ({self.n_assets},), got {a.shape}.")

        z_vec = self.solve_precision(a) / float(risk_aversion)

        if core_weights is not None:
            w_core = np.asarray(core_weights, dtype=np.float64).copy()
            if w_core.shape != (self.n_assets,):
                raise ValueError(f"core_weights must have shape ({self.n_assets},).")
            c_cols: list[np.ndarray] = []
            if float(np.linalg.norm(w_core)) > 1e-15:
                # Black-Litterman implied return column Sigma_r * w_core enforces w_core^T Sigma_r w_overlay == 0
                c_bl = self.multiply_covariance(w_core)[:, None]
                c_cols.append(c_bl)
            if overlay_neutral_c is not None:
                c_ext = np.asarray(overlay_neutral_c, dtype=np.float64)
                if c_ext.ndim == 1:
                    c_ext = c_ext[:, None]
                if c_ext.shape[0] != self.n_assets:
                    raise ValueError("overlay_neutral_c row count must match n_assets.")
                if c_ext.shape[1] > 0:
                    c_cols.append(c_ext)

            if c_cols:
                c_raw = np.hstack(c_cols)
                u_svd, s_svd, _ = np.linalg.svd(c_raw, full_matrices=False)
                keep = s_svd > (1e-10 * max(1.0, float(np.max(s_svd))))
                q_mat = u_svd[:, keep] if np.any(keep) else None
            else:
                q_mat = None

            if q_mat is not None:
                u_prec = self.solve_precision(q_mat)
                schur = q_mat.T @ u_prec
                schur_reg = 0.5 * (schur + schur.T) + 1e-14 * np.eye(schur.shape[0])
                w_overlay = z_vec - u_prec @ sla.solve(schur_reg, q_mat.T @ z_vec, assume_a="pos")
            else:
                u_prec = None
                schur_reg = None
                w_overlay = z_vec.copy()
        else:
            q_mat = None
            u_prec = None
            schur_reg = None
            if hard_constraints_c is None:
                w_core = np.zeros(self.n_assets, dtype=np.float64)
                w_overlay = z_vec.copy()
            else:
                c_in = np.asarray(hard_constraints_c, dtype=np.float64)
                if c_in.ndim == 1:
                    c_in = c_in[:, None]
                if c_in.shape[0] != self.n_assets:
                    raise ValueError("hard_constraints_c must have shape (N, k).")
                b_in = (
                    np.zeros(c_in.shape[1], dtype=np.float64)
                    if target_exposures_b is None
                    else np.asarray(target_exposures_b, dtype=np.float64).reshape(-1)
                )
                if b_in.shape != (c_in.shape[1],):
                    raise ValueError("target_exposures_b length must match hard_constraints_c columns.")

                u_svd, s_svd, vt_svd = np.linalg.svd(c_in, full_matrices=False)
                keep = s_svd > (1e-10 * max(1.0, float(np.max(s_svd))))
                if not np.any(keep):
                    w_core = np.zeros(self.n_assets, dtype=np.float64)
                    w_overlay = z_vec.copy()
                else:
                    q_mat = u_svd[:, keep]
                    b_red = (vt_svd[keep, :] @ b_in) / s_svd[keep]
                    u_prec = self.solve_precision(q_mat)
                    schur = q_mat.T @ u_prec
                    schur_reg = 0.5 * (schur + schur.T) + 1e-14 * np.eye(schur.shape[0])
                    w_core = u_prec @ sla.solve(schur_reg, b_red, assume_a="pos")
                    w_overlay = z_vec - u_prec @ sla.solve(schur_reg, q_mat.T @ z_vec, assume_a="pos")

        # Optional gross-leverage scaling & single-name clipping with exact KKT re-projection
        if overlay_target_gross is not None and overlay_target_gross > 0.0:
            g_raw = float(np.sum(np.abs(w_overlay)))
            if g_raw > 1e-14:
                w_overlay = w_overlay * (float(overlay_target_gross) / g_raw)
                if overlay_max_single_weight is not None and overlay_max_single_weight > 0.0:
                    cap_w = float(overlay_max_single_weight)
                    for _ in range(3):
                        w_overlay = np.clip(w_overlay, -cap_w, cap_w)
                        if q_mat is not None and u_prec is not None and schur_reg is not None:
                            # Minimum-Sigma_r-variance projection back onto Q^T w_overlay = 0!
                            w_overlay = w_overlay - u_prec @ sla.solve(
                                schur_reg, q_mat.T @ w_overlay, assume_a="pos"
                            )
                    g_post = float(np.sum(np.abs(w_overlay)))
                    if g_post > 1e-14:
                        scale_post = min(
                            float(overlay_target_gross) / g_post,
                            (cap_w / float(np.max(np.abs(w_overlay))))
                            if float(np.max(np.abs(w_overlay))) > cap_w
                            else float(overlay_target_gross) / g_post,
                        )
                        w_overlay = w_overlay * scale_post
            else:
                w_overlay = np.zeros(self.n_assets, dtype=np.float64)

        w_total = w_core + w_overlay
        cov_co = float(w_core @ self.multiply_covariance(w_overlay))
        var_c = self.portfolio_variance(w_core)
        var_o = self.portfolio_variance(w_overlay)
        var_t = self.portfolio_variance(w_total)

        return ActiveExtensionStepResult(
            w_total=w_total,
            w_core=w_core,
            w_overlay=w_overlay,
            core_overlay_covariance=cov_co,
            var_total=var_t,
            var_core=var_c,
            var_overlay=var_o,
        )

    def estimate_cross_sectional_factor_returns(
        self,
        returns_panel: np.ndarray,
        mode: OrthogonalityMode = "gls",
        ridge: float = 1e-12,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate realized factor returns ``f_t`` and residuals ``eps_t`` across ``(T, N)``."""
        r = np.asarray(returns_panel, dtype=np.float64)
        single = r.ndim == 1
        r2 = r[None, :] if single else r
        if r2.ndim != 2 or r2.shape[1] != self.n_assets:
            raise ValueError(f"returns_panel must have shape (T, {self.n_assets}) or ({self.n_assets},).")

        if self.n_factors == 0:
            f_hat = np.zeros((r2.shape[0], 0), dtype=np.float64)
            eps_hat = r2.copy()
        else:
            if mode == "gls":
                w_b = self.loadings * self.inv_idio_var[:, None]
                gram = self.loadings.T @ w_b
                scale_g = max(1.0, float(np.trace(gram)) / max(1, self.n_factors))
                gram = gram + max(ridge, 1e-10 * scale_g) * np.eye(self.n_factors)
                try:
                    proj = sla.solve(gram, w_b.T, assume_a="pos")  # (m, N)
                except sla.LinAlgError:
                    proj = np.linalg.pinv(gram) @ w_b.T
            else:
                gram = self.loadings.T @ self.loadings
                scale_g = max(1.0, float(np.trace(gram)) / max(1, self.n_factors))
                gram = gram + max(ridge, 1e-10 * scale_g) * np.eye(self.n_factors)
                try:
                    proj = sla.solve(gram, self.loadings.T, assume_a="pos")
                except sla.LinAlgError:
                    proj = np.linalg.pinv(gram) @ self.loadings.T
            f_hat = r2 @ proj.T
            eps_hat = r2 - f_hat @ self.loadings.T

        if single:
            return f_hat[0], eps_hat[0]
        return f_hat, eps_hat

    def attribute_pnl_ex_post(
        self,
        weights_panel: np.ndarray | pd.DataFrame,
        returns_panel: np.ndarray | pd.DataFrame,
        alpha_panel: Optional[np.ndarray | pd.DataFrame] = None,
        mode: OrthogonalityMode = "gls",
    ) -> ExPostAttributionResult:
        """HRT Ex-Post 4-Way PnL Attribution (Lean Theorem 4a & Theorem 4b).

        Decomposes realized PnL ``sum_t w_t^T r_t`` into:
          1. ``factor_tilt_pnl``: ``sum_t b_t^T mu_{f,t}``
          2. ``idio_tilt_pnl``:   ``sum_t w_t^T mu_{eps,t}``
          3. ``factor_timing_pnl``: ``sum_t b_t^T f_tilde_t``
          4. ``idio_timing_pnl``: ``sum_t w_t^T eps_tilde_t``
        plus per-factor empirical covariance vs. finite-sample drift wedge:
          ``sum_t b_{t,k} f_tilde_{t,k} = T * Cov_T(b_{.,k}, f_tilde_{.,k}) + T * mean(b_k) * mean(f_tilde_k)``.
        """
        if isinstance(returns_panel, pd.DataFrame):
            idx = returns_panel.index
            r_mat = returns_panel.to_numpy(dtype=np.float64)
        else:
            r_mat = np.asarray(returns_panel, dtype=np.float64)
            idx = pd.RangeIndex(r_mat.shape[0])

        w_mat = (
            weights_panel.to_numpy(dtype=np.float64)
            if isinstance(weights_panel, pd.DataFrame)
            else np.asarray(weights_panel, dtype=np.float64)
        )
        if r_mat.ndim != 2 or w_mat.shape != r_mat.shape or r_mat.shape[1] != self.n_assets:
            raise ValueError("weights_panel and returns_panel must share shape (T, N).")

        t_obs = r_mat.shape[0]
        if alpha_panel is None:
            a_mat = np.zeros_like(r_mat)
        else:
            a_mat = (
                alpha_panel.to_numpy(dtype=np.float64)
                if isinstance(alpha_panel, pd.DataFrame)
                else np.asarray(alpha_panel, dtype=np.float64)
            )
            if a_mat.shape == (self.n_assets,):
                a_mat = np.broadcast_to(a_mat[None, :], r_mat.shape).copy()
            elif a_mat.shape != r_mat.shape:
                raise ValueError("alpha_panel must have shape (T, N) or (N,).")

        # Decompose forecasts alpha_t = B mu_{f,t} + mu_{eps,t} and realizations r_t = B f_t + eps_t
        mu_f_mat, mu_eps_mat = self.estimate_cross_sectional_factor_returns(a_mat, mode=mode)
        f_real_mat, eps_real_mat = self.estimate_cross_sectional_factor_returns(r_mat, mode=mode)
        f_tilde_mat = f_real_mat - mu_f_mat
        eps_tilde_mat = eps_real_mat - mu_eps_mat

        # Portfolio factor exposure sketch b_t = w_t @ B in R^{T x m}
        b_exp_mat = w_mat @ self.loadings if self.n_factors > 0 else np.zeros((t_obs, 0), dtype=np.float64)

        factor_tilt_t = np.sum(b_exp_mat * mu_f_mat, axis=1) if self.n_factors > 0 else np.zeros(t_obs)
        idio_tilt_t = np.sum(w_mat * mu_eps_mat, axis=1)
        factor_timing_t = np.sum(b_exp_mat * f_tilde_mat, axis=1) if self.n_factors > 0 else np.zeros(t_obs)
        idio_timing_t = np.sum(w_mat * eps_tilde_mat, axis=1)
        total_pnl_t = np.sum(w_mat * r_mat, axis=1)

        period_df = pd.DataFrame(
            {
                "total_pnl": total_pnl_t,
                "factor_tilt_pnl": factor_tilt_t,
                "idio_tilt_pnl": idio_tilt_t,
                "factor_timing_pnl": factor_timing_t,
                "idio_timing_pnl": idio_timing_t,
            },
            index=idx,
        )
        exposure_df = pd.DataFrame(b_exp_mat, index=idx, columns=self.factor_names)

        # Theorem 4b per-factor timing covariance vs drift wedge breakdown
        timing_rows = []
        for k, fname in enumerate(self.factor_names):
            bk = b_exp_mat[:, k]
            fk = f_tilde_mat[:, k]
            b_bar = float(np.mean(bk))
            f_bar = float(np.mean(fk))
            cov_t = float(np.mean((bk - b_bar) * (fk - f_bar)))
            total_k = float(np.sum(bk * fk))
            timing_rows.append(
                {
                    "factor": fname,
                    "total_timing_pnl": total_k,
                    "covariance_skill_pnl": t_obs * cov_t,
                    "unhedged_drift_wedge_pnl": t_obs * b_bar * f_bar,
                    "mean_exposure": b_bar,
                    "mean_factor_surprise": f_bar,
                }
            )
        timing_df = pd.DataFrame(timing_rows)

        return ExPostAttributionResult(
            period_df=period_df,
            factor_exposure_df=exposure_df,
            factor_timing_breakdown_df=timing_df,
            total_pnl=float(np.sum(total_pnl_t)),
            factor_tilt_pnl=float(np.sum(factor_tilt_t)),
            idio_tilt_pnl=float(np.sum(idio_tilt_t)),
            factor_timing_pnl=float(np.sum(factor_timing_t)),
            idio_timing_pnl=float(np.sum(idio_timing_t)),
        )


__all__ = [
    "ActiveExtensionStepResult",
    "AlphaDecomposition",
    "ExPostAttributionResult",
    "LinearFactorRiskModel",
    "OrthogonalityMode",
]
