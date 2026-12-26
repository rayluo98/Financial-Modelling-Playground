"""Kalman filter wrappers backed by native C++17 ``C2Py._quant_core.filtering``."""

from __future__ import annotations

from typing import Optional

import numpy as np

from C2Py import _quant_core

_flt = _quant_core.filtering


def univariate_kalman(
    y,
    init_mu: float = 0.0,
    init_cov: float = 1.0,
    obs_cov: Optional[float] = None,
    trans_cov: float = 1.0,
    return_diagnostics: bool = False,
):
    """Run exact 1D random-walk local-level Kalman filter in C++."""
    arr = np.asarray(y, dtype=np.float64)
    r_val = float(init_cov if obs_cov is None else obs_cov)
    if return_diagnostics:
        return _flt.univariate_filter_diagnostics(
            arr,
            init_mu=float(init_mu),
            init_cov=float(init_cov),
            obs_cov=r_val,
            trans_cov=float(trans_cov),
        )
    return _flt.univariate_filter(
        arr,
        init_mu=float(init_mu),
        init_cov=float(init_cov),
        obs_cov=r_val,
        trans_cov=float(trans_cov),
    )


def pairs_kalman(
    x,
    y,
    delta: float = 1e-5,
    obs_cov: float = 1.0,
    init_mean=None,
    init_cov=None,
    return_diagnostics: bool = False,
):
    """Run exact 2D time-varying hedge-ratio/intercept Kalman filter in C++."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if return_diagnostics:
        return _flt.pairs_slope_intercept_diagnostics(
            x_arr,
            y_arr,
            delta=float(delta),
            obs_cov=float(obs_cov),
            init_mean=init_mean,
            init_cov=init_cov,
        )
    return _flt.pairs_slope_intercept_filter(
        x_arr,
        y_arr,
        delta=float(delta),
        obs_cov=float(obs_cov),
        init_mean=init_mean,
        init_cov=init_cov,
    )


class LinearKalmanFilter:
    """General-purpose linear Kalman filter with Joseph-form covariance update."""

    def __init__(self, F, B, H, Q, R, x0, P0) -> None:
        self.F = np.asarray(F, dtype=np.float64)
        self.B = np.asarray(B, dtype=np.float64)
        self.H = np.asarray(H, dtype=np.float64)
        self.Q = np.asarray(Q, dtype=np.float64)
        self.R = np.asarray(R, dtype=np.float64)
        self.x = np.asarray(x0, dtype=np.float64).copy()
        self.P = np.asarray(P0, dtype=np.float64).copy()

    def predict(self, u):
        self.x = self.F @ self.x + self.B @ np.asarray(u, dtype=np.float64)
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        z_arr = np.asarray(z, dtype=np.float64)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z_arr - self.H @ self.x
        self.x = self.x + K @ y
        eye = np.eye(self.P.shape[0], dtype=np.float64)
        i_kh = eye - K @ self.H
        self.P = i_kh @ self.P @ i_kh.T + K @ self.R @ K.T
        return self.x


class KalmanFilter:
    """Backward-compatible wrapper matching legacy ``KalmanFilter`` static calls."""

    def __init__(self, data) -> None:
        self.data = data
        self.signal = data
        self.kf = None

    @staticmethod
    def UnivariateKF(
        name: str,
        df,
        init_mu: float = 0.0,
        init_cov: float = 1.0,
        obs_cov: Optional[float] = None,
        trans_cov: float = 1.0,
    ):
        """Filter column ``df[name]`` using the native C++ 1D Kalman filter."""
        return univariate_kalman(
            df[name].to_numpy(dtype=np.float64),
            init_mu=init_mu,
            init_cov=init_cov,
            obs_cov=obs_cov,
            trans_cov=trans_cov,
            return_diagnostics=False,
        )

    @staticmethod
    def calc_slope_intercept_kalman(
        names,
        df,
        delta: float = 1e-5,
        obs_cov: float = 1.0,
    ):
        """Estimate time-varying slope/intercept for ``y = beta*x + alpha`` in C++."""
        return pairs_kalman(
            df[names[0]].to_numpy(dtype=np.float64),
            df[names[1]].to_numpy(dtype=np.float64),
            delta=delta,
            obs_cov=obs_cov,
            return_diagnostics=False,
        )


__all__ = ["KalmanFilter", "LinearKalmanFilter", "pairs_kalman", "univariate_kalman"]
