import concurrent.futures
import unittest

import numpy as np

from C2Py import HAS_NATIVE_CORE, path_signatures
from PathSignatures.p_metric import pMetric, pvar, pvar_batch, pvar_norm, pvar_reference_dp


class TestPMetricNative(unittest.TestCase):
    def test_native_module_loaded(self) -> None:
        self.assertTrue(HAS_NATIVE_CORE)
        self.assertIsNotNone(path_signatures)

    def test_exact_match_against_dp_oracle(self) -> None:
        rng = np.random.default_rng(42)
        cases = [
            np.array([], dtype=np.float64),
            np.array([5.0], dtype=np.float64),
            np.array([1.0, 4.0], dtype=np.float64),
            np.array([0.0, 2.0, 1.0], dtype=np.float64),
            np.array([0.0, 2.0, 1.0, 3.0], dtype=np.float64),
            np.full(5, 3.14, dtype=np.float64),
            np.linspace(-2.0, 5.0, 25),
            np.array([(-1.0) ** i * 2.0 for i in range(15)], dtype=np.float64),
            np.cumsum(rng.normal(0.0, 1.0, size=50)),
            np.cumsum(rng.normal(0.0, 1.0, size=80)) + np.array([0.0] * 30 + [15.0] + [0.0] * 49),
        ]
        for p in (1.0, 1.5, 2.0, 3.0):
            for arr in cases:
                expected = pvar_reference_dp(arr, p)
                actual = pvar(arr, p)
                self.assertAlmostEqual(actual, expected, places=10, msg=f"Mismatch for len={len(arr)}, p={p}")
                expected_norm = 0.0 if expected == 0.0 else expected ** (1.0 / p)
                self.assertAlmostEqual(pvar_norm(arr, p), expected_norm, places=10)
                self.assertAlmostEqual(pMetric.pvar(arr, p), expected, places=10)

    def test_non_contiguous_and_dtype_casting(self) -> None:
        full = np.arange(20, dtype=np.float64)
        strided = full[::2]  # non-contiguous
        self.assertFalse(strided.flags.c_contiguous)
        self.assertAlmostEqual(pvar(strided, 2.0), pvar_reference_dp(strided, 2.0), places=10)

        f32 = np.array([0.0, 2.0, 1.0, 3.0], dtype=np.float32)
        i64 = np.array([0, 2, 1, 3], dtype=np.int64)
        py_list = [0.0, 2.0, 1.0, 3.0]
        ref = pvar_reference_dp(py_list, 2.0)
        self.assertAlmostEqual(pvar(f32, 2.0), ref, places=6)
        self.assertAlmostEqual(pvar(i64, 2.0), ref, places=10)
        self.assertAlmostEqual(pvar(py_list, 2.0), ref, places=10)

    def test_pvar_batch_matches_single_calls(self) -> None:
        rng = np.random.default_rng(7)
        mat = np.cumsum(rng.normal(0.0, 1.0, size=(16, 100)), axis=1)
        batch_vals = pvar_batch(mat, 2.0)
        batch_norms = pvar_batch(mat, 2.0, return_norm=True)
        self.assertEqual(batch_vals.shape, (16,))
        self.assertEqual(batch_norms.shape, (16,))
        for idx in range(mat.shape[0]):
            self.assertAlmostEqual(batch_vals[idx], pvar(mat[idx], 2.0), places=10)
            self.assertAlmostEqual(batch_norms[idx], pvar_norm(mat[idx], 2.0), places=10)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            pvar([1.0, float("nan"), 2.0], 2.0)
        with self.assertRaises(ValueError):
            pvar([float("nan")], 2.0)
        with self.assertRaises(ValueError):
            pvar([1.0, float("inf")], 2.0)
        with self.assertRaises(ValueError):
            pvar([1.0, 2.0, 3.0], 0.5)
        with self.assertRaises(ValueError):
            pvar([1.0, 2.0, 3.0], float("nan"))
        with self.assertRaises(ValueError):
            path_signatures.pvar(np.zeros((2, 3)), 2.0)
        with self.assertRaises(ValueError):
            pvar_batch(np.zeros(5), 2.0)

    def test_multithreaded_gil_release(self) -> None:
        rng = np.random.default_rng(99)
        paths = [np.cumsum(rng.normal(0.0, 1.0, size=500)) for _ in range(16)]
        expected = [pvar(path, 2.0) for path in paths]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            actual = list(executor.map(lambda arr: pvar(arr, 2.0), paths))
        for e, a in zip(expected, actual):
            self.assertAlmostEqual(a, e, places=10)


if __name__ == "__main__":
    unittest.main()
