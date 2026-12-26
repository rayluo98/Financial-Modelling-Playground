import concurrent.futures
import math
import unittest

import numpy as np
import pandas as pd

from C2Py import HAS_NATIVE_CORE, filtering
from Filtering.KalmanFilter.KalmanFilter import (
    KalmanFilter,
    LinearKalmanFilter,
    pairs_kalman,
    univariate_kalman,
)


def _numpy_ref_univariate(y, init_mu=0.0, init_cov=1.0, obs_cov=1.0, trans_cov=1.0):
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    means = np.zeros(n, dtype=np.float64)
    covs = np.zeros(n, dtype=np.float64)
    innovs = np.zeros(n, dtype=np.float64)
    innov_vars = np.zeros(n, dtype=np.float64)
    mu, P = float(init_mu), float(init_cov)
    ll = 0.0
    for t in range(n):
        P_pred = P if t == 0 else P + trans_cov
        S = P_pred + obs_cov
        innov = arr[t] - mu
        K = P_pred / S
        mu = mu + K * innov
        P = (1.0 - K) * P_pred * (1.0 - K) + K * obs_cov * K
        means[t] = mu
        covs[t] = P
        innovs[t] = innov
        innov_vars[t] = S
        ll += -0.5 * (math.log(2.0 * math.pi) + math.log(S) + (innov * innov) / S)
    return means, covs, innovs, innov_vars, ll


def _numpy_ref_pairs(x, y, delta=1e-5, obs_cov=1.0, init_mean=None, init_cov=None):
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    theta = np.zeros(2, dtype=np.float64) if init_mean is None else np.asarray(init_mean, dtype=np.float64).copy()
    P = np.eye(2, dtype=np.float64) if init_cov is None else np.asarray(init_cov, dtype=np.float64).copy()
    Q = (delta / (1.0 - delta)) * np.eye(2, dtype=np.float64)
    means = np.zeros((n, 2), dtype=np.float64)
    covs = np.zeros((n, 2, 2), dtype=np.float64)
    innovs = np.zeros(n, dtype=np.float64)
    innov_vars = np.zeros(n, dtype=np.float64)
    ll = 0.0
    for t in range(n):
        P_pred = P if t == 0 else P + Q
        H = np.array([[xa[t], 1.0]], dtype=np.float64)
        innov = ya[t] - (H @ theta).item()
        S = (H @ P_pred @ H.T).item() + obs_cov
        K = (P_pred @ H.T) / S
        theta = theta + K[:, 0] * innov
        A = np.eye(2) - K @ H
        P = A @ P_pred @ A.T + obs_cov * (K @ K.T)
        P = 0.5 * (P + P.T)
        means[t] = theta
        covs[t] = P
        innovs[t] = innov
        innov_vars[t] = S
        ll += -0.5 * (math.log(2.0 * math.pi) + math.log(S) + (innov * innov) / S)
    return means, covs, innovs, innov_vars, ll


class TestKalmanFilterNative(unittest.TestCase):
    def test_submodule_loaded(self) -> None:
        self.assertTrue(HAS_NATIVE_CORE)
        self.assertIsNotNone(filtering)

    def test_univariate_exact_match_and_edge_cases(self) -> None:
        rng = np.random.default_rng(11)
        for arr in (
            np.array([], dtype=np.float64),
            np.array([2.5], dtype=np.float64),
            np.array([2.5, 3.1], dtype=np.float64),
            np.cumsum(rng.normal(0.0, 0.5, size=200)),
        ):
            ref_m, ref_c, ref_i, ref_s, ref_ll = _numpy_ref_univariate(
                arr, init_mu=1.2, init_cov=2.5, obs_cov=0.8, trans_cov=0.3
            )
            diag = univariate_kalman(
                arr, init_mu=1.2, init_cov=2.5, obs_cov=0.8, trans_cov=0.3, return_diagnostics=True
            )
            np.testing.assert_allclose(diag["means"], ref_m, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(diag["covs"], ref_c, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(diag["innovations"], ref_i, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(diag["innovation_vars"], ref_s, rtol=1e-12, atol=1e-12)
            self.assertAlmostEqual(diag["log_likelihood"], ref_ll, places=11)

            m, c = univariate_kalman(arr, init_mu=1.2, init_cov=2.5, obs_cov=0.8, trans_cov=0.3)
            np.testing.assert_allclose(m, ref_m, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(c, ref_c, rtol=1e-12, atol=1e-12)

    def test_pairs_exact_match_symmetry_and_psd(self) -> None:
        rng = np.random.default_rng(23)
        n = 300
        x = np.cumsum(rng.normal(0.0, 1.0, size=n)) + 50.0
        true_beta = np.where(np.arange(n) < 150, 1.25, 1.80)
        y = true_beta * x + 2.5 + rng.normal(0.0, 0.2, size=n)

        init_mean = np.array([1.0, 0.5], dtype=np.float64)
        init_cov = np.array([[2.0, 0.2], [0.2, 3.0]], dtype=np.float64)
        ref_m, ref_c, ref_i, ref_s, ref_ll = _numpy_ref_pairs(
            x, y, delta=1e-4, obs_cov=0.5, init_mean=init_mean, init_cov=init_cov
        )
        diag = pairs_kalman(
            x, y, delta=1e-4, obs_cov=0.5, init_mean=init_mean, init_cov=init_cov, return_diagnostics=True
        )
        np.testing.assert_allclose(diag["means"], ref_m, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(diag["covs"], ref_c, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(diag["innovations"], ref_i, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(diag["innovation_vars"], ref_s, rtol=1e-11, atol=1e-11)
        self.assertAlmostEqual(diag["log_likelihood"], ref_ll, places=10)

        # Symmetry & positive-semidefiniteness at every timestep
        for t in range(n):
            P = diag["covs"][t]
            self.assertEqual(P[0, 1], P[1, 0])
            self.assertGreaterEqual(P[0, 0], 0.0)
            self.assertGreaterEqual(P[1, 1], 0.0)
            self.assertGreaterEqual(P[0, 0] * P[1, 1] - P[0, 1] * P[1, 0], -1e-12)

        # Empty & length-1 edge cases
        m0, c0 = pairs_kalman([], [])
        self.assertEqual(m0.shape, (0, 2))
        self.assertEqual(c0.shape, (0, 2, 2))

    def test_dataframe_compatibility_and_linear_kf(self) -> None:
        df = pd.DataFrame({"A": [10.0, 11.0, 12.0, 13.0], "B": [22.0, 24.0, 26.0, 28.0]})
        m1, c1 = KalmanFilter.UnivariateKF("A", df, init_mu=10.0, init_cov=2.0)
        self.assertEqual(m1.shape, (4,))
        self.assertEqual(c1.shape, (4,))

        m2, c2 = KalmanFilter.calc_slope_intercept_kalman(["A", "B"], df)
        self.assertEqual(m2.shape, (4, 2))
        self.assertEqual(c2.shape, (4, 2, 2))

        lkf = LinearKalmanFilter(
            F=[[1, 1], [0, 1]],
            B=[[0.5], [1]],
            H=[[1, 0]],
            Q=np.eye(2),
            R=[[1]],
            x0=[[0], [1]],
            P0=np.eye(2),
        )
        lkf.predict([[1]])
        x_post = lkf.update([[1]])
        self.assertEqual(x_post.shape, (2, 1))

    def test_validation_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            univariate_kalman([1.0, float("nan"), 2.0])
        with self.assertRaises(ValueError):
            univariate_kalman([1.0, 2.0], obs_cov=-1.0)
        with self.assertRaises(ValueError):
            pairs_kalman([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            pairs_kalman([1.0, 2.0], [1.0, 2.0], delta=1.0)
        with self.assertRaises(ValueError):
            pairs_kalman([1.0, 2.0], [1.0, 2.0], delta=-1e-4)
        with self.assertRaises(ValueError):
            pairs_kalman([1.0, 2.0], [1.0, float("inf")])
        with self.assertRaises(ValueError):
            pairs_kalman([1.0, 2.0], [1.0, 2.0], init_cov=[[1.0, 5.0], [5.0, 1.0]])  # non-PSD
        with self.assertRaises(ValueError):
            pairs_kalman([1.0, 2.0], [1.0, 2.0], init_cov=[[1.0, 0.5], [0.0, 1.0]])  # asymmetric

    def test_multithreaded_gil_release(self) -> None:
        rng = np.random.default_rng(77)
        pairs = [
            (rng.normal(50.0, 2.0, size=500), rng.normal(100.0, 4.0, size=500))
            for _ in range(12)
        ]
        expected = [pairs_kalman(x, y)[0] for x, y in pairs]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            actual = list(executor.map(lambda xy: pairs_kalman(xy[0], xy[1])[0], pairs))
        for e, a in zip(expected, actual):
            np.testing.assert_allclose(a, e, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
