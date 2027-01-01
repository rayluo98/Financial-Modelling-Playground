"""Unit tests verifying all 7 audited bug fixes in Clustering/DBSCAN.py."""

from __future__ import annotations

import unittest

import numpy as np

from Clustering.DBSCAN import (
    DBSCANwrapper,
    classical_mds_2d,
    cluster_correlation_matrix,
    correlation_to_distance,
    procrustes_align_2d,
)


class TestAuditedDBSCAN(unittest.TestCase):
    def test_fit_actually_uses_scaled_features(self) -> None:
        """Bug 1 regression: unscaled huge feature must not break DBSCAN when scale=True."""
        rng = np.random.default_rng(7)
        c1 = np.column_stack([rng.normal(0.0, 1e4, 15), rng.normal(0.0, 0.2, 15)])
        c2 = np.column_stack([rng.normal(1e5, 1e4, 15), rng.normal(5.0, 0.2, 15)])
        X = np.vstack([c1, c2])
        m = DBSCANwrapper(X, metric="euclidean", scale=True)
        m.fit(X, eps=0.75, min_samples=4)
        self.assertEqual(m._n_clusters_, 2)

    def test_optimize_selects_true_argmax_and_accepts_numpy_y_true(self) -> None:
        """Bugs 2, 3, 4, 5 regression: _optimize picks best score (not last) & handles ndarray y_true."""
        rng = np.random.default_rng(11)
        c1 = rng.normal([-3.0, -3.0], 0.3, (18, 2))
        c2 = rng.normal([3.0, 3.0], 0.3, (18, 2))
        c3 = rng.normal([-3.0, 3.0], 0.3, (18, 2))
        X = np.vstack([c1, c2, c3])
        y_true = np.array([0] * 18 + [1] * 18 + [2] * 18)

        m = DBSCANwrapper(X, metric="euclidean", scale=True)
        opt_eps, opt_ms = m._optimize(metric="SC", y_true=y_true)
        sc = m.getScore(y_true=y_true)
        self.assertGreater(opt_eps, 0.0)
        self.assertGreaterEqual(opt_ms, 3)
        self.assertEqual(m._n_clusters_, 3)
        self.assertIsNotNone(sc.Silhouette)
        self.assertGreater(sc.Silhouette, 0.65)
        self.assertIsNotNone(sc.Rand)
        self.assertGreater(sc.Rand, 0.90)

    def test_get_score_handles_single_cluster_or_all_noise_without_crash(self) -> None:
        """Bug 4 regression: silhouette_score must return None gracefully instead of ValueError."""
        X = np.zeros((10, 2))
        m = DBSCANwrapper(X, metric="euclidean", scale=False)
        m.fit(X, eps=0.1, min_samples=3)
        sc = m.getScore()
        self.assertIsNone(sc.Silhouette)
        self.assertIsNone(sc.Rand)

    def test_correlation_matrix_clustering_and_procrustes_mds(self) -> None:
        """Bug 6 regression: block-correlated return matrix clusters cleanly via Mantegna distance."""
        n = 24
        corr = np.full((n, n), 0.05)
        for blk in range(3):
            sl = slice(blk * 8, (blk + 1) * 8)
            corr[sl, sl] = 0.82
        np.fill_diagonal(corr, 1.0)

        res = cluster_correlation_matrix(corr, min_samples=3, optimize=True)
        self.assertEqual(res["n_clusters"], 3)
        self.assertIsNotNone(res["silhouette"])
        self.assertGreater(res["silhouette"], 0.55)

        d = correlation_to_distance(corr)
        pts1 = classical_mds_2d(d)
        pts2 = pts1.copy()
        pts2[:, 0] *= -1.0
        aligned = procrustes_align_2d(pts2, pts1)
        self.assertTrue(np.allclose(aligned, pts1, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
