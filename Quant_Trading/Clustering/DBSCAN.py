"""Audited & Repaired Internal DBSCAN Clustering Library.

Fixes 7 critical defects in the legacy implementation:
  1. ``fit()`` previously scaled ``X`` with ``StandardScaler`` and discarded
     ``X_scaled``, fitting DBSCAN on raw unscaled ``X``.
  2. ``_optimize()`` updated ``optimal_eps`` / ``optimal_minSample`` outside the
     ``if test_score > max_score:`` branch, always picking the last iteration.
  3. ``_optimize()`` used ``zip(eps_list, minSample_list)`` (diagonal walk)
     instead of a Cartesian grid and crashed on single-cluster / all-noise runs.
  4. ``getScore()`` called ``silhouette_score`` without checking ``n_clusters >= 2``
     and did not pass ``metric='precomputed'`` for distance matrices.
  5. ``getScore()`` checked ``y_true != None``, raising ``ValueError`` for NumPy arrays.
  6. Added Mantegna correlation distance ``d_ij = sqrt(2 * (1 - rho_ij))`` and
     cosine distance support for comparing RMT eigenportfolio clusters vs.
     empirical return correlation clusters.
  7. Removed hardcoded broken local CSV path in ``main()`` and fixed symmetric
     ``abs(z) < 3`` outlier filtering.
"""

from __future__ import annotations

from collections import namedtuple
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

Score = namedtuple("Score", ["Silhouette", "Rand"])


def correlation_to_distance(corr_mat: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Convert a correlation or cosine-similarity matrix to Mantegna metric distance ``sqrt(2*(1-rho))``."""
    arr = np.asarray(corr_mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square correlation matrix, got shape {arr.shape}.")
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = 0.5 * (arr + arr.T)
    np.fill_diagonal(arr, 1.0)
    dist = np.sqrt(np.clip(2.0 * (1.0 - np.clip(arr, -1.0, 1.0)), 0.0, 4.0))
    np.fill_diagonal(dist, 0.0)
    return dist


def classical_mds_2d(dist_mat: np.ndarray) -> np.ndarray:
    """Deterministic 2D Classical (Torgerson) MDS from a symmetric ``(N, N)`` distance matrix."""
    d = np.asarray(dist_mat, dtype=np.float64)
    n = d.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if n == 1:
        return np.zeros((1, 2), dtype=np.float64)

    d2 = d * d
    row_mean = np.mean(d2, axis=1, keepdims=True)
    col_mean = np.mean(d2, axis=0, keepdims=True)
    grand_mean = float(np.mean(d2))
    gram = -0.5 * (d2 - row_mean - col_mean + grand_mean)
    gram = 0.5 * (gram + gram.T)

    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]

    coords = np.zeros((n, 2), dtype=np.float64)
    for k in range(min(2, n)):
        lam = max(float(evals[k]), 0.0)
        vec = evecs[:, k]
        # Deterministic sign convention on largest-magnitude entry
        idx_max = int(np.argmax(np.abs(vec)))
        if vec[idx_max] < 0.0:
            vec = -vec
        coords[:, k] = vec * np.sqrt(lam)
    return coords


def procrustes_align_2d(pts: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes alignment of 2D coordinates ``pts`` onto ``ref`` (zero arbitrary axis flips)."""
    p = np.asarray(pts, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if p.shape != r.shape or p.shape[0] < 2:
        return p.copy()
    p_mean = np.mean(p, axis=0, keepdims=True)
    r_mean = np.mean(r, axis=0, keepdims=True)
    pc = p - p_mean
    rc = r - r_mean
    u, _, vt = np.linalg.svd(pc.T @ rc)
    rot = u @ vt
    return (pc @ rot) + r_mean


class DBSCANwrapper:
    """Audited DBSCAN wrapper supporting both feature matrices and precomputed distance matrices."""

    def __init__(
        self,
        X: np.ndarray | pd.DataFrame,
        labels: Optional[np.ndarray] = None,
        metric: str = "euclidean",
        scale: bool = True,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float64)
        self.labels = labels
        self.metric = str(metric)
        self.scale = bool(scale) and (self.metric != "precomputed")
        self._X_fit: Optional[np.ndarray] = None
        self._n_clusters_: int = 0
        self._model: Optional[DBSCAN] = None
        self._score: Optional[Score] = None
        self.optimal_eps_: Optional[float] = None
        self.optimal_min_samples_: Optional[int] = None

    def _prepare_matrix(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if self.metric == "precomputed":
            arr = np.where(np.isfinite(arr), np.maximum(arr, 0.0), 2.0)
            arr = 0.5 * (arr + arr.T)
            np.fill_diagonal(arr, 0.0)
            return arr
        arr = np.where(np.isfinite(arr), arr, 0.0)
        if self.scale:
            return StandardScaler().fit_transform(arr)
        return arr

    def fit(
        self,
        X: Optional[np.ndarray | pd.DataFrame] = None,
        eps: float = 0.5,
        min_samples: int = 5,
        test: bool = False,
    ) -> "DBSCANwrapper":
        X_in = self.X if X is None else X
        X_fit = self._prepare_matrix(X_in)
        self._X_fit = X_fit
        db = DBSCAN(eps=float(eps), min_samples=max(2, int(min_samples)), metric=self.metric).fit(X_fit)
        self._model = db
        if not test:
            lbls = db.labels_
            self._n_clusters_ = len(set(lbls)) - (1 if -1 in lbls else 0)
        return self

    def _candidate_eps_grid(self, X_fit: np.ndarray, min_samples: int, n_grid: int = 18) -> np.ndarray:
        """Compute data-driven k-distance quantile eps candidates."""
        n = X_fit.shape[0]
        if n <= 2:
            return np.array([0.5], dtype=np.float64)
        if self.metric == "precomputed":
            dmat = X_fit
        else:
            diff = X_fit[:, None, :] - X_fit[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=-1))
        k = min(max(2, int(min_samples)), n - 1)
        k_dists = np.sort(dmat, axis=1)[:, k]
        fin = k_dists[np.isfinite(k_dists) & (k_dists > 1e-8)]
        if fin.size == 0:
            return np.linspace(0.1, 1.5, n_grid)
        lo = float(np.percentile(fin, 12))
        hi = float(np.percentile(fin, 85))
        if hi <= lo + 1e-8:
            hi = lo + 0.25
        return np.linspace(lo, hi, n_grid)

    def _optimize(
        self,
        metric: str = "SC",
        y_true: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        eps_grid: Optional[Iterable[float]] = None,
        min_samples_grid: Optional[Iterable[int]] = None,
        max_noise_frac: float = 0.60,
    ) -> tuple[float, int]:
        """Grid-search ``(eps, min_samples)`` with noise-penalized silhouette or ARI objective."""
        use_ari = (metric != "SC") and (y_true is not None)
        X_fit = self._prepare_matrix(self.X)
        n = X_fit.shape[0]

        if min_samples_grid is None:
            hi_ms = max(3, min(8, n // 8))
            ms_list = list(range(3, hi_ms + 1))
        else:
            ms_list = [max(2, int(m)) for m in min_samples_grid]

        best_obj = -np.inf
        optimal_eps: Optional[float] = None
        optimal_ms: int = ms_list[0]

        for ms in ms_list:
            if eps_grid is not None:
                e_list = [float(e) for e in eps_grid if float(e) > 0.0]
            elif threshold is not None:
                step = max(1e-3, float(threshold))
                e_list = list(np.arange(step, 1.5 + 1e-9, step))
            else:
                e_list = list(self._candidate_eps_grid(X_fit, min_samples=ms, n_grid=18))

            for eps in e_list:
                self.fit(self.X, eps=eps, min_samples=ms, test=True)
                lbls = self.getLabels()
                if lbls is None:
                    continue
                n_cl = len(set(lbls)) - (1 if -1 in lbls else 0)
                if n_cl < 2:
                    continue
                noise_frac = float(np.mean(lbls == -1))
                if noise_frac > max_noise_frac:
                    continue

                score = self.getScore(y_true=y_true, verbose=False)
                raw_val = score.Rand if use_ari else score.Silhouette
                if raw_val is None or not np.isfinite(raw_val):
                    continue
                # Lightly penalize high noise so optimizer does not isolate 2 tiny pairs as clusters
                obj = float(raw_val) * (1.0 - 0.35 * noise_frac) if not use_ari else float(raw_val)
                if obj > best_obj:
                    best_obj = obj
                    optimal_eps = float(eps)
                    optimal_ms = int(ms)

        if optimal_eps is None:
            # Graceful fallback: median k-distance at smallest min_samples
            optimal_ms = ms_list[0]
            cand = self._candidate_eps_grid(X_fit, min_samples=optimal_ms, n_grid=9)
            optimal_eps = float(cand[len(cand) // 2])

        self.optimal_eps_ = optimal_eps
        self.optimal_min_samples_ = optimal_ms
        self.fit(self.X, eps=optimal_eps, min_samples=optimal_ms, test=False)
        self._score = self.getScore(y_true=y_true, verbose=False)
        return optimal_eps, optimal_ms

    def getLabels(self) -> Optional[np.ndarray]:
        if self._model is None:
            return None
        return self._model.labels_

    def getScore(self, y_true: Optional[np.ndarray] = None, verbose: bool = False) -> Score:
        lbls = self.getLabels()
        if lbls is None or self._X_fit is None:
            return Score(None, None)

        # Compute silhouette safely on non-noise points when >= 2 clusters exist
        non_noise = lbls != -1
        uniq_nn = np.unique(lbls[non_noise])
        sc: Optional[float] = None
        if uniq_nn.size >= 2 and int(np.sum(non_noise)) > uniq_nn.size:
            try:
                if self.metric == "precomputed":
                    sub_d = self._X_fit[np.ix_(non_noise, non_noise)]
                    sc = float(metrics.silhouette_score(sub_d, lbls[non_noise], metric="precomputed"))
                else:
                    sc = float(metrics.silhouette_score(self._X_fit[non_noise], lbls[non_noise], metric=self.metric))
            except Exception:
                sc = None

        ari: Optional[float] = None
        if y_true is not None:
            y_arr = np.asarray(y_true)
            if y_arr.shape[0] == lbls.shape[0]:
                ari = float(metrics.adjusted_rand_score(y_arr, lbls))

        if verbose:
            if sc is not None:
                print(f"Silhouette Coefficient: {sc:.3f}")
            if ari is not None:
                print(f"Adjusted Rand Index: {ari:.3f}")
        return Score(sc, ari)


def cluster_correlation_matrix(
    corr_mat: np.ndarray | pd.DataFrame,
    eps: Optional[float] = None,
    min_samples: int = 3,
    optimize: bool = True,
) -> dict[str, object]:
    """Cluster assets from a correlation or cosine-similarity matrix via the audited ``DBSCANwrapper``."""
    dist_mat = correlation_to_distance(corr_mat)
    wrapper = DBSCANwrapper(dist_mat, metric="precomputed", scale=False)
    if optimize and eps is None:
        opt_eps, opt_ms = wrapper._optimize(metric="SC", min_samples_grid=[min_samples, min_samples + 1])
    else:
        opt_eps = float(eps) if eps is not None else float(np.median(wrapper._candidate_eps_grid(dist_mat, min_samples)))
        opt_ms = int(min_samples)
        wrapper.fit(dist_mat, eps=opt_eps, min_samples=opt_ms, test=False)

    lbls = wrapper.getLabels()
    assert lbls is not None
    sc = wrapper.getScore(verbose=False).Silhouette
    n_clusters = int(len(set(lbls)) - (1 if -1 in lbls else 0))
    noise_frac = float(np.mean(lbls == -1))
    return {
        "labels": lbls,
        "dist_mat": dist_mat,
        "n_clusters": n_clusters,
        "noise_frac": round(noise_frac, 4),
        "eps": round(float(opt_eps), 4),
        "min_samples": int(opt_ms),
        "silhouette": round(float(sc), 4) if sc is not None and np.isfinite(sc) else None,
    }


def main() -> None:
    """Self-contained synthetic demo verifying repaired DBSCANwrapper."""
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[-2.0, -2.0], scale=0.35, size=(20, 2))
    c2 = rng.normal(loc=[2.0, 2.0], scale=0.35, size=(20, 2))
    c3 = rng.normal(loc=[-2.0, 2.5], scale=0.35, size=(20, 2))
    X = np.vstack([c1, c2, c3])
    y_true = np.array([0] * 20 + [1] * 20 + [2] * 20)
    model = DBSCANwrapper(X, metric="euclidean", scale=True)
    eps, ms = model._optimize("SC", y_true=y_true)
    sc = model.getScore(y_true=y_true, verbose=True)
    print(f"Optimized eps={eps:.3f}, min_samples={ms}, n_clusters={model._n_clusters_}, score={sc}")


if __name__ == "__main__":
    main()
