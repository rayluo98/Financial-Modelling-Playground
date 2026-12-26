"""Python wrapper over the compiled ``C2Py._quant_core.path_signatures`` kernels."""

from __future__ import annotations

import numpy as np

from C2Py import _quant_core

_ps = _quant_core.path_signatures


def pvar(x, p: float) -> float:
    """Compute the p-variation V_p(x)^p using the native C++ implementation."""
    arr = np.asarray(x, dtype=np.float64)
    return float(_ps.pvar(arr, float(p)))


def pvar_norm(x, p: float) -> float:
    """Compute the p-variation norm V_p(x) = pvar(x, p)^(1/p) in C++."""
    arr = np.asarray(x, dtype=np.float64)
    return float(_ps.pvar_norm(arr, float(p)))


def pvar_batch(x_2d, p: float, return_norm: bool = False) -> np.ndarray:
    """Compute p-variation across rows of a 2D array in a single GIL-free C++ call."""
    arr = np.asarray(x_2d, dtype=np.float64)
    return _ps.pvar_batch(arr, float(p), bool(return_norm))


class pMetric:
    """Backward-compatible namespace wrapper for legacy ``pMetric`` callers."""

    @staticmethod
    def pvar(x, p: float) -> float:
        return pvar(x, p)

    @staticmethod
    def pvar_norm(x, p: float) -> float:
        return pvar_norm(x, p)


def pvar_reference_dp(x, p: float) -> float:
    """Exact O(n^2) dynamic-programming reference oracle for small-array testing."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("x must be a 1D array")
    if not np.isfinite(p) or p < 1.0:
        raise ValueError("p must be finite and >= 1.0")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x contains NaN or Inf")

    n = len(arr)
    if n <= 1:
        return 0.0
    dp = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        diffs = np.abs(arr[i] - arr[:i]) ** p
        dp[i] = float(np.max(dp[:i] + diffs))
    return float(dp[-1])


__all__ = ["pMetric", "pvar", "pvar_batch", "pvar_norm", "pvar_reference_dp"]
