import concurrent.futures
import unittest

import numpy as np
import pandas as pd

from BetaModels.BetaCovFactory import BetaCovFactory
from C2Py import HAS_NATIVE_CORE, stats


def _ref_hurst(ts, min_lag=2, max_lag=100):
    arr = np.asarray(ts, dtype=np.float64)
    lags = np.arange(min_lag, max_lag, dtype=np.float64)
    taus = np.array([np.sqrt(np.std(arr[int(l):] - arr[:-int(l)])) for l in lags])
    if np.any(taus <= 0.0):
        return float("nan")
    return float(np.polyfit(np.log(lags), np.log(taus), 1)[0] * 2.0)


def _ref_pairwise_beta_corr(mat, min_obs=2):
    T, N = mat.shape
    beta = np.full((N, N), np.nan)
    corr = np.full((N, N), np.nan)
    for i in range(N):
        vi = mat[:, i]
        ok = np.isfinite(vi)
        if ok.sum() >= min_obs and np.var(vi[ok]) > 0:
            beta[i, i] = 1.0
            corr[i, i] = 1.0
        for j in range(i + 1, N):
            vj = mat[:, j]
            mask = np.isfinite(vi) & np.isfinite(vj)
            if mask.sum() < min_obs:
                continue
            xi, xj = vi[mask], vj[mask]
            di, dj = xi - xi.mean(), xj - xj.mean()
            m2i, m2j = np.dot(di, di), np.dot(dj, dj)
            cij = np.dot(di, dj)
            beta[i, j] = cij / m2i if m2i > 0 else np.nan
            beta[j, i] = cij / m2j if m2j > 0 else np.nan
            if m2i > 0 and m2j > 0:
                c = float(np.clip(cij / np.sqrt(m2i * m2j), -1.0, 1.0))
                corr[i, j] = corr[j, i] = c
    return beta, corr


def _ref_rolling_ols(x, y, window):
    n = len(x)
    beta = np.full(n, np.nan)
    alpha = np.full(n, np.nan)
    for t in range(window - 1, n):
        xw = x[t + 1 - window : t + 1]
        yw = y[t + 1 - window : t + 1]
        if not (np.all(np.isfinite(xw)) and np.all(np.isfinite(yw))):
            continue
        dx = xw - xw.mean()
        dy = yw - yw.mean()
        sxx = np.dot(dx, dx)
        if sxx <= 1e-15 * max(1.0, sxx):
            continue
        b = np.dot(dx, dy) / sxx
        beta[t] = b
        alpha[t] = yw.mean() - b * xw.mean()
    return beta, alpha


class TestStatsCoreNative(unittest.TestCase):
    def test_submodule_loaded(self) -> None:
        self.assertTrue(HAS_NATIVE_CORE)
        self.assertIsNotNone(stats)

    def test_hurst_exponent_exact_and_regimes(self) -> None:
        rng = np.random.default_rng(42)
        bm = np.cumsum(rng.normal(0.0, 1.0, size=2000))
        h_cpp = stats.hurst_exponent(bm, 2, 100)
        h_ref = _ref_hurst(bm, 2, 100)
        self.assertAlmostEqual(h_cpp, h_ref, places=12)
        self.assertGreater(h_cpp, 0.35)
        self.assertLess(h_cpp, 0.65)

        # Mean-reverting stationary series -> low Hurst
        mr = rng.normal(0.0, 1.0, size=2000)
        self.assertLess(stats.hurst_exponent(mr, 2, 100), 0.15)

        # Strongly persistent (integrated random walk) -> high Hurst (~1.0)
        trend = np.cumsum(np.cumsum(rng.normal(0.0, 0.05, size=500)))
        self.assertGreater(stats.hurst_exponent(trend, 2, 50), 0.85)

        # Constant series -> NaN
        self.assertTrue(np.isnan(stats.hurst_exponent(np.full(200, 5.0), 2, 50)))

    def test_rolling_hurst_causality_and_nan_handling(self) -> None:
        rng = np.random.default_rng(7)
        x = np.cumsum(rng.normal(0.0, 1.0, size=180))
        x[100] = np.nan

        rh = stats.rolling_hurst(x, window=60, min_lag=2, max_lag=15)
        self.assertEqual(rh.shape, (180,))
        self.assertTrue(np.all(np.isnan(rh[:59])))

        # Spot-check clean window matches hurst_exponent exactly
        self.assertAlmostEqual(rh[70], stats.hurst_exponent(x[11:71], 2, 15), places=12)
        # Windows containing index 100 must be NaN; post-NaN window recovers cleanly
        self.assertTrue(np.all(np.isnan(rh[100:160])))
        self.assertTrue(np.isfinite(rh[160]))

        # Causality: mutating future entries does not alter earlier estimates
        x_future = x.copy()
        x_future[80] = 99999.0
        rh_future = stats.rolling_hurst(x_future, window=60, min_lag=2, max_lag=15)
        np.testing.assert_allclose(rh[:80], rh_future[:80], equal_nan=True)

    def test_pairwise_beta_corr_with_nans_and_constant_col(self) -> None:
        rng = np.random.default_rng(19)
        mat = rng.normal(0.0, 0.02, size=(200, 12))
        # Inject missing values & one constant zero-variance column
        mat[5:15, 0] = np.nan
        mat[50:70, 3] = np.nan
        mat[:, 7] = 0.5  # exact in IEEE 754 binary so ref np.mean() has zero rounding noise
        mat[:199, 9] = np.nan  # too few obs with min_obs=5

        b_cpp, c_cpp = stats.pairwise_beta_corr(mat, min_obs=5)
        b_ref, c_ref = _ref_pairwise_beta_corr(mat, min_obs=5)
        np.testing.assert_allclose(b_cpp, b_ref, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(c_cpp, c_ref, rtol=1e-12, atol=1e-12, equal_nan=True)

        # Verify BetaCovFactory.calcBetaFromUniverse integration
        df = pd.DataFrame(mat[:, :4], columns=["A", "B", "C", "D"])
        factory = BetaCovFactory(benchmark=None)
        factory._universe = df
        b_dict, c_dict = factory.calcBetaFromUniverse(min_obs=5)
        self.assertEqual(len(b_dict), 6)
        self.assertAlmostEqual(b_dict["A,B"], b_ref[0, 1], places=12)
        self.assertAlmostEqual(c_dict["A,B"], c_ref[0, 1], places=12)

    def test_rolling_ols_exact_large_offset_and_nans(self) -> None:
        rng = np.random.default_rng(31)
        n = 800
        # Large-offset stress test (1e6 + small noise breaks naive sum-of-squares formulas)
        x = 1e6 + rng.normal(0.0, 1.0, size=n)
        y = 2.35 * (x - 1e6) - 4.2 + rng.normal(0.0, 0.2, size=n)
        # Inject NaNs entering and leaving the window
        x[120] = np.nan
        y[350] = np.nan

        b_cpp, a_cpp = stats.rolling_ols_beta(x, y, window=30)
        b_ref, a_ref = _ref_rolling_ols(x, y, window=30)
        np.testing.assert_allclose(b_cpp, b_ref, rtol=1e-10, atol=1e-10, equal_nan=True)
        np.testing.assert_allclose(a_cpp, a_ref, rtol=1e-8, atol=1e-8, equal_nan=True)

    def test_validation_and_multithreaded_gil(self) -> None:
        with self.assertRaises(ValueError):
            stats.hurst_exponent([1.0, 2.0, 3.0], 2, 10)
        with self.assertRaises(ValueError):
            stats.hurst_exponent([1.0, float("nan")] * 20, 2, 10)
        with self.assertRaises(ValueError):
            stats.rolling_ols_beta([1.0, 2.0], [1.0], 2)
        with self.assertRaises(ValueError):
            stats.rolling_ols_beta([1.0, 2.0], [1.0, 2.0], 1)
        with self.assertRaises(ValueError):
            stats.pairwise_beta_corr(np.zeros((5, 3)), min_obs=1)

        rng = np.random.default_rng(55)
        mats = [rng.normal(0.0, 0.02, size=(100, 15)) for _ in range(8)]
        expected = [stats.pairwise_beta_corr(m, 2)[1] for m in mats]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            actual = list(executor.map(lambda m: stats.pairwise_beta_corr(m, 2)[1], mats))
        for e, a in zip(expected, actual):
            np.testing.assert_allclose(a, e, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
