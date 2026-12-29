"""Statistical Validation, Purged/Embargoed CV, CPCV, Newey-West HAC & Deflated Sharpe.

Enforces ``quant-research-rigor`` invariants for overlapping 2-week (``H = 10`` trading
days) forward-return labels:
  - ``PurgedEmbargoedKFold``: Purges all training observations whose ``[t, t + H)``
    forward-return evaluation interval overlaps any test observation's ``[s, s + H)``
    interval (Lean Theorem 6b: ``|t - s| < H``), plus post-test embargo ``embargo_bars``.
  - ``CombinatorialPurgedKFold`` (CPCV) & ``estimate_pbo``: Generates all ``C(N, k)``
    purged/embargoed splits, reconstructs ``C(N-1, k-1)`` full OOS paths, and estimates
    the Probability of Backtest Overfitting (PBO).
  - ``newey_west_tstat``: Bartlett-kernel HAC inference for autocorrelated / overlapping
    2-week return and IC series.
  - ``deflated_sharpe_ratio``: Multiple-testing & non-normality adjusted Sharpe p-value
    (Bailey & Lopez de Prado 2014).
  - ``ic_decay_profile``: Cross-sectional Rank & Linear IC term structure across horizons
    ``h = 1, 2, 5, 10, 15, 20`` trading days.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterator, Optional

import numpy as np
import pandas as pd
from scipy import stats as sstats


@dataclass(frozen=True)
class HACInferenceResult:
    """Newey-West Heteroskedasticity & Autocorrelation Consistent (HAC) mean test."""

    mean: float
    hac_se: float
    t_stat: float
    p_value_two_sided: float
    lags_used: int
    n_obs: int


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio diagnostics."""

    observed_sharpe_per_period: float
    observed_sharpe_annual: float
    expected_max_null_sharpe_per_period: float
    expected_max_null_sharpe_annual: float
    deflated_sharpe_prob: float
    skewness: float
    kurtosis_pearson: float
    n_obs: int
    n_trials: int


class PurgedEmbargoedKFold:
    """Time-ordered K-Fold splitter with exact ``H``-bar purging and post-test embargo.

    For an observation at index ``i`` whose label spans ``[i, i + label_horizon_bars)``,
    any training index ``i`` satisfying:
      - ``test_start - (label_horizon_bars - 1) <= i < test_start`` (pre-test overlap), OR
      - ``test_end <= i < test_end + (label_horizon_bars - 1) + embargo_bars`` (post-test overlap + embargo)
    is strictly purged from the training fold (Lean Theorem 6b).
    """

    def __init__(
        self,
        n_splits: int = 5,
        label_horizon_bars: int = 10,
        embargo_bars: int = 5,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        if label_horizon_bars < 1:
            raise ValueError("label_horizon_bars must be >= 1.")
        if embargo_bars < 0:
            raise ValueError("embargo_bars must be >= 0.")
        self.n_splits = int(n_splits)
        self.label_horizon_bars = int(label_horizon_bars)
        self.embargo_bars = int(embargo_bars)

    def get_n_splits(self, X: object = None, y: object = None, groups: object = None) -> int:
        return self.n_splits

    def split(
        self,
        X: np.ndarray | pd.DataFrame,
        y: object = None,
        groups: object = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n_samples = len(X)
        if n_samples < self.n_splits * 2:
            raise ValueError(f"n_samples={n_samples} is too small for n_splits={self.n_splits}.")

        indices = np.arange(n_samples, dtype=np.int64)
        fold_Bounds = np.array_split(indices, self.n_splits)
        overlap_pad = self.label_horizon_bars - 1

        for test_idx in fold_Bounds:
            t_start = int(test_idx[0])
            t_end = int(test_idx[-1]) + 1  # exclusive

            purge_lo = max(0, t_start - overlap_pad)
            purge_hi = min(n_samples, t_end + overlap_pad + self.embargo_bars)

            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[purge_lo:purge_hi] = False
            train_idx = indices[train_mask]
            if train_idx.size == 0:
                raise ValueError(
                    "Purge + embargo window consumed entire training set; increase sample length or reduce horizon."
                )
            yield train_idx, test_idx


class CombinatorialPurgedKFold:
    """Combinatorial Purged Cross-Validation (CPCV) over ``C(n_groups, n_test_groups)`` splits."""

    def __init__(
        self,
        n_groups: int = 6,
        n_test_groups: int = 2,
        label_horizon_bars: int = 10,
        embargo_bars: int = 5,
    ) -> None:
        if n_groups < 3 or not (1 <= n_test_groups < n_groups):
            raise ValueError("Require n_groups >= 3 and 1 <= n_test_groups < n_groups.")
        self.n_groups = int(n_groups)
        self.n_test_groups = int(n_test_groups)
        self.label_horizon_bars = int(label_horizon_bars)
        self.embargo_bars = int(embargo_bars)

    @property
    def n_combinations(self) -> int:
        from math import comb

        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_oos_paths(self) -> int:
        from math import comb

        return comb(self.n_groups - 1, self.n_test_groups - 1)

    def split_with_groups(
        self,
        n_samples: int,
    ) -> Iterator[tuple[tuple[int, ...], np.ndarray, np.ndarray]]:
        """Yield ``(test_group_tuple, train_idx, test_idx)`` across all ``C(N, k)`` combinations."""
        indices = np.arange(n_samples, dtype=np.int64)
        blocks = np.array_split(indices, self.n_groups)
        overlap_pad = self.label_horizon_bars - 1

        for test_groups in combinations(range(self.n_groups), self.n_test_groups):
            train_mask = np.ones(n_samples, dtype=bool)
            test_parts = []
            for g in test_groups:
                blk = blocks[g]
                test_parts.append(blk)
                t_start = int(blk[0])
                t_end = int(blk[-1]) + 1
                lo = max(0, t_start - overlap_pad)
                hi = min(n_samples, t_end + overlap_pad + self.embargo_bars)
                train_mask[lo:hi] = False

            train_idx = indices[train_mask]
            test_idx = np.concatenate(test_parts)
            yield test_groups, train_idx, test_idx

    def split(
        self,
        X: np.ndarray | pd.DataFrame,
        y: object = None,
        groups: object = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for _, tr, te in self.split_with_groups(len(X)):
            yield tr, te


def estimate_pbo(in_sample_scores: np.ndarray, out_of_sample_scores: np.ndarray) -> float:
    """Estimate Probability of Backtest Overfitting (PBO) across ``(n_splits, n_models)``."""
    is_mat = np.asarray(in_sample_scores, dtype=np.float64)
    oos_mat = np.asarray(out_of_sample_scores, dtype=np.float64)
    if is_mat.ndim != 2 or is_mat.shape != oos_mat.shape or is_mat.shape[1] < 2:
        raise ValueError("Expected matching 2D (n_splits, n_models >= 2) score matrices.")

    n_splits, n_models = is_mat.shape
    under_median_count = 0
    for s in range(n_splits):
        best_is = int(np.argmax(is_mat[s]))
        # Relative OOS rank in (0, 1)
        rank = float(np.sum(oos_mat[s] <= oos_mat[s, best_is])) / float(n_models + 1)
        if rank <= 0.5:
            under_median_count += 1
    return float(under_median_count) / float(n_splits)


def newey_west_tstat(
    series: np.ndarray | pd.Series,
    lags: Optional[int] = None,
    holding_horizon_bars: int = 10,
) -> HACInferenceResult:
    """Compute Newey-West HAC standard error and two-sided t-test for ``E[series] = 0``.

    For 2-week (``H = 10`` day) overlapping returns or IC series, sets default
    Bartlett lag ``L = max(H - 1, floor(4 * (T / 100)^(2/9)))``.
    """
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 5:
        raise ValueError("Need at least 5 finite observations for Newey-West inference.")

    auto_lag = int(np.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))))
    l_max = min(n // 3, max(holding_horizon_bars - 1, auto_lag) if lags is None else int(lags))

    mu = float(np.mean(x))
    u = x - mu
    gamma_0 = float(np.dot(u, u)) / float(n)
    lrv = gamma_0
    for lag in range(1, l_max + 1):
        w_b = 1.0 - lag / float(l_max + 1)
        gamma_l = float(np.dot(u[lag:], u[:-lag])) / float(n)
        lrv += 2.0 * w_b * gamma_l

    # Finite-sample variance floor (in case negative high-lag sample ACF slightly dips below 0)
    lrv = max(lrv, 1e-12 * max(gamma_0, 1e-18))
    se = float(np.sqrt(lrv / float(n)))
    t_val = mu / se if se > 0.0 else 0.0
    p_val = float(2.0 * sstats.t.sf(abs(t_val), df=max(1, n - 1)))

    return HACInferenceResult(
        mean=mu,
        hac_se=se,
        t_stat=t_val,
        p_value_two_sided=p_val,
        lags_used=l_max,
        n_obs=n,
    )


def deflated_sharpe_ratio(
    returns: np.ndarray | pd.Series,
    n_trials: int = 1,
    periods_per_year: float = 252.0,
    benchmark_sharpe_per_period: float = 0.0,
) -> DeflatedSharpeResult:
    """Compute Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability ``PSR(SR*)``."""
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = r.size
    if n < 10:
        raise ValueError("Need at least 10 finite return observations for Deflated Sharpe Ratio.")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")

    std = float(np.std(r, ddof=1))
    sr_obs = float(np.mean(r)) / std if std > 1e-16 else 0.0
    skew = float(sstats.skew(r, bias=False)) if std > 1e-16 else 0.0
    kurt_pearson = float(sstats.kurtosis(r, fisher=False, bias=False)) if std > 1e-16 else 3.0

    # Expected maximum Sharpe across M independent null trials (False Strategy Theorem)
    if n_trials == 1:
        e_max_z = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = float(sstats.norm.ppf(1.0 - 1.0 / float(n_trials)))
        z2 = float(sstats.norm.ppf(1.0 - 1.0 / (float(n_trials) * np.e)))
        e_max_z = (1.0 - euler_gamma) * z1 + euler_gamma * z2

    sr_star = benchmark_sharpe_per_period + e_max_z / float(np.sqrt(n - 1))

    # Non-normal Sharpe estimator variance factor: 1 - gamma_3 * SR + ((gamma_4 - 1) / 4) * SR^2
    var_adj = max(1e-8, 1.0 - skew * sr_obs + 0.25 * (kurt_pearson - 1.0) * (sr_obs * sr_obs))
    z_dsr = (sr_obs - sr_star) * float(np.sqrt(n - 1)) / float(np.sqrt(var_adj))
    prob = float(sstats.norm.cdf(z_dsr))

    ann = float(np.sqrt(periods_per_year))
    return DeflatedSharpeResult(
        observed_sharpe_per_period=sr_obs,
        observed_sharpe_annual=sr_obs * ann,
        expected_max_null_sharpe_per_period=sr_star,
        expected_max_null_sharpe_annual=sr_star * ann,
        deflated_sharpe_prob=prob,
        skewness=skew,
        kurtosis_pearson=kurt_pearson,
        n_obs=n,
        n_trials=int(n_trials),
    )


def ic_decay_profile(
    signal_df: pd.DataFrame,
    daily_returns_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 2, 5, 10, 15, 20),
) -> pd.DataFrame:
    """Evaluate cross-sectional Linear & Rank IC decay across forward holding horizons."""
    sig_aligned, ret_aligned = signal_df.align(daily_returns_df, join="inner", axis=0)
    sig_aligned, ret_aligned = sig_aligned.align(ret_aligned, join="inner", axis=1)

    s_mat = sig_aligned.to_numpy(dtype=np.float64)
    r_mat = np.where(np.isfinite(ret_aligned.to_numpy(dtype=np.float64)), ret_aligned.to_numpy(dtype=np.float64), 0.0)
    t_obs, n_assets = r_mat.shape

    # Cumulative sum for fast exact forward H-bar returns
    cum_r = np.vstack([np.zeros((1, n_assets), dtype=np.float64), np.cumsum(r_mat, axis=0)])

    rows = []
    for h in horizons:
        if h < 1 or t_obs - h < 10:
            continue
        # Forward return [t, t + h): signals at t-1 (row idx) predict returns [idx, idx + h)
        # Convention: signal_df.iloc[t] is known before return_df.iloc[t] is realized
        fwd_h = cum_r[h:] - cum_r[:-h]  # shape (T - h + 1, N)
        sig_h = s_mat[: fwd_h.shape[0]]

        lin_ics = []
        rank_ics = []
        for row_s, row_r in zip(sig_h, fwd_h):
            mask = np.isfinite(row_s) & np.isfinite(row_r)
            if np.sum(mask) < 5 or np.std(row_s[mask]) <= 1e-14 or np.std(row_r[mask]) <= 1e-14:
                continue
            lin_ics.append(float(np.corrcoef(row_s[mask], row_r[mask])[0, 1]))
            rk_corr, _ = sstats.spearmanr(row_s[mask], row_r[mask])
            if np.isfinite(rk_corr):
                rank_ics.append(float(rk_corr))

        if len(rank_ics) >= 5:
            hac_rk = newey_west_tstat(np.array(rank_ics), holding_horizon_bars=h)
            hac_ln = newey_west_tstat(np.array(lin_ics), holding_horizon_bars=h)
            rk_std = float(np.std(rank_ics, ddof=1))
            rows.append(
                {
                    "horizon_days": int(h),
                    "mean_rank_ic": hac_rk.mean,
                    "rank_ic_ir": hac_rk.mean / rk_std if rk_std > 1e-14 else 0.0,
                    "rank_ic_nw_tstat": hac_rk.t_stat,
                    "mean_linear_ic": hac_ln.mean,
                    "linear_ic_nw_tstat": hac_ln.t_stat,
                    "n_periods": hac_rk.n_obs,
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "CombinatorialPurgedKFold",
    "DeflatedSharpeResult",
    "HACInferenceResult",
    "PurgedEmbargoedKFold",
    "deflated_sharpe_ratio",
    "estimate_pbo",
    "ic_decay_profile",
    "newey_west_tstat",
]
