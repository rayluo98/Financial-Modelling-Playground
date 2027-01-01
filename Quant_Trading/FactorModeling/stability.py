"""Factor Loading & Eigenportfolio Stability Metrics (Cosine Similarity & Principal Angles).

Measures structural persistence vs. regime turnover across dynamic equity universes:
  1. **Named Fundamental Factor Signed Cosine Similarity**:
     ``cos(b_k^{(t)}, b_k^{(t-1)})`` over the intersecting tradable universe
     ``I_t = U_t cap U_{t-1}``, preserving economic sign and measuring ``L_2``
     exposure turnover ``sqrt(2 * (1 - cos))``.
  2. **Latent RMT Eigenportfolio Hungarian-Matched Cosine Similarity & Sign Alignment**:
     Latent eigenvectors suffer arbitrary ``+-1`` sign flips and rank permutations
     when adjacent eigenvalues cross. Solves the maximum-weight bipartite matching
     on ``|cos(B_rmt^{(t)}, B_rmt^{(t-1)})|`` via ``scipy.optimize.linear_sum_assignment``
     and aligns column signs for temporally coherent stored loadings.
  3. **Grassmannian Principal-Angle Subspace Cosine Similarity**:
     Singular values ``sigma_1 >= ... >= sigma_r in [0, 1]`` of ``Q_t^T Q_{t-1}``
     (where ``Q = orth(B)``) equal ``cos(theta_j)`` of the Bjorck-Golub principal
     angles—separating benign within-subspace eigen-rotations (high subspace cosine,
     dip in single-vector cosine) from genuine market regime breaks (both drop).
  4. **Multi-Lag Cosine Decay Profile**:
     Tracks loading persistence across ``4w``, ``12w``, and ``26w`` lookbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from FactorModeling.hrt_linear_model import LinearFactorRiskModel


@dataclass(frozen=True)
class SnapshotStabilityReport:
    """Comprehensive factor & subspace stability diagnostics at a single rebalance date."""

    as_of_date: str
    common_assets_n: int
    universe_jaccard: float
    mean_fund_cosine: float
    min_fund_cosine: float
    mean_rmt_matched_cosine: float
    min_rmt_matched_cosine: float
    subspace_mean_cosine: float
    subspace_min_cosine: float
    principal_cosines: np.ndarray
    cross_cosine_matrix: np.ndarray
    curr_factor_names: list[str]
    prev_factor_names: list[str]
    per_factor_df: pd.DataFrame


def _intersect_loadings(
    loadings_a: np.ndarray,
    tickers_a: list[str],
    loadings_b: np.ndarray,
    tickers_b: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    """Align two loading matrices onto their common ticker intersection."""
    idx_b = {t: i for i, t in enumerate(tickers_b)}
    common_a_idx: list[int] = []
    common_b_idx: list[int] = []
    common_tickers: list[str] = []
    for ia, tkr in enumerate(tickers_a):
        ib = idx_b.get(tkr)
        if ib is not None:
            common_a_idx.append(ia)
            common_b_idx.append(ib)
            common_tickers.append(tkr)

    union_n = len(set(tickers_a) | set(tickers_b))
    jaccard = float(len(common_tickers)) / float(max(1, union_n))
    if not common_tickers:
        return (
            np.zeros((0, loadings_a.shape[1]), dtype=np.float64),
            np.zeros((0, loadings_b.shape[1]), dtype=np.float64),
            [],
            0.0,
        )
    return (
        np.asarray(loadings_a[common_a_idx], dtype=np.float64),
        np.asarray(loadings_b[common_b_idx], dtype=np.float64),
        common_tickers,
        jaccard,
    )


def cosine_similarity_matrix(
    loadings_a: np.ndarray,
    tickers_a: list[str],
    loadings_b: np.ndarray,
    tickers_b: list[str],
) -> tuple[np.ndarray, int, float]:
    """Compute signed cross-factor cosine similarity matrix ``C in [-1, 1]^{m_a x m_b}``."""
    ba, bb, common, jaccard = _intersect_loadings(loadings_a, tickers_a, loadings_b, tickers_b)
    ma, mb = loadings_a.shape[1], loadings_b.shape[1]
    if len(common) < 2 or ma == 0 or mb == 0:
        return np.zeros((ma, mb), dtype=np.float64), len(common), jaccard

    na = np.linalg.norm(ba, axis=0, keepdims=True)
    nb = np.linalg.norm(bb, axis=0, keepdims=True)
    ua = np.where(na > 1e-15, ba / np.maximum(na, 1e-15), 0.0)
    ub = np.where(nb > 1e-15, bb / np.maximum(nb, 1e-15), 0.0)
    cos_mat = np.clip(ua.T @ ub, -1.0, 1.0)
    return cos_mat, len(common), jaccard


def principal_subspace_cosines(
    loadings_a: np.ndarray,
    tickers_a: list[str],
    loadings_b: np.ndarray,
    tickers_b: list[str],
) -> np.ndarray:
    """Compute cosines ``cos(theta_k) in [0, 1]`` of Bjorck-Golub principal subspace angles."""
    ba, bb, common, _ = _intersect_loadings(loadings_a, tickers_a, loadings_b, tickers_b)
    if len(common) < 2 or ba.shape[1] == 0 or bb.shape[1] == 0:
        return np.empty(0, dtype=np.float64)

    ua, sa, _ = np.linalg.svd(ba, full_matrices=False)
    ub, sb, _ = np.linalg.svd(bb, full_matrices=False)
    tol_a = 1e-10 * max(1.0, float(sa[0])) if sa.size > 0 else 1e-10
    tol_b = 1e-10 * max(1.0, float(sb[0])) if sb.size > 0 else 1e-10
    qa = ua[:, sa > tol_a]
    qb = ub[:, sb > tol_b]
    if qa.shape[1] == 0 or qb.shape[1] == 0:
        return np.empty(0, dtype=np.float64)

    sv = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.clip(sv, 0.0, 1.0)


def _is_rmt_factor(name: str) -> bool:
    return name.startswith("RMT_")


def _matched_cosine_against_reference(
    curr_model: LinearFactorRiskModel,
    ref_model: Optional[LinearFactorRiskModel],
) -> dict[str, float]:
    """Compute per-factor cosine similarity against an arbitrary lagged snapshot."""
    if ref_model is None:
        return {}
    cos_mat, common_n, _ = cosine_similarity_matrix(
        curr_model.loadings, curr_model.tickers, ref_model.loadings, ref_model.tickers
    )
    if common_n < 2:
        return {}

    out: dict[str, float] = {}
    ref_map = {f: j for j, f in enumerate(ref_model.factor_names)}

    # Named factors: direct signed cosine
    for i, fname in enumerate(curr_model.factor_names):
        if not _is_rmt_factor(fname) and fname in ref_map:
            out[fname] = float(cos_mat[i, ref_map[fname]])

    # Latent RMT factors: Hungarian optimal assignment on |cos|
    curr_rmt = [i for i, f in enumerate(curr_model.factor_names) if _is_rmt_factor(f)]
    ref_rmt = [j for j, f in enumerate(ref_model.factor_names) if _is_rmt_factor(f)]
    if curr_rmt and ref_rmt:
        sub_abs = np.abs(cos_mat[np.ix_(curr_rmt, ref_rmt)])
        r_ind, c_ind = linear_sum_assignment(-sub_abs)
        for ri, ci in zip(r_ind, c_ind):
            fname = curr_model.factor_names[curr_rmt[ri]]
            out[fname] = float(sub_abs[ri, ci])
    return out


def align_and_score_factors(
    curr_model: LinearFactorRiskModel,
    prev_model: Optional[LinearFactorRiskModel],
    as_of_date: str,
    lag_4w_model: Optional[LinearFactorRiskModel] = None,
    lag_12w_model: Optional[LinearFactorRiskModel] = None,
    lag_26w_model: Optional[LinearFactorRiskModel] = None,
) -> tuple[LinearFactorRiskModel, SnapshotStabilityReport]:
    """Sign-align latent RMT factors to ``prev_model`` and compute full stability report.

    Returns ``(aligned_curr_model, stability_report)``. When ``prev_model is None``
    (initial snapshot), returns ``curr_model`` unchanged with ``NaN`` lag cosines.
    """
    factor_vols = np.sqrt(np.maximum(np.diag(curr_model.factor_cov), 0.0))

    if prev_model is None:
        rows = [
            {
                "as_of_date": as_of_date,
                "factor_name": fname,
                "factor_kind": "rmt_statistical" if _is_rmt_factor(fname) else "fundamental",
                "factor_vol_daily": float(factor_vols[i]),
                "signed_cosine_prev": np.nan,
                "matched_abs_cosine_prev": np.nan,
                "matched_prev_factor": "",
                "cosine_lag_4w": np.nan,
                "cosine_lag_12w": np.nan,
                "cosine_lag_26w": np.nan,
                "loading_turnover_l2": np.nan,
                "common_assets_n": curr_model.n_assets,
            }
            for i, fname in enumerate(curr_model.factor_names)
        ]
        rep = SnapshotStabilityReport(
            as_of_date=as_of_date,
            common_assets_n=curr_model.n_assets,
            universe_jaccard=1.0,
            mean_fund_cosine=np.nan,
            min_fund_cosine=np.nan,
            mean_rmt_matched_cosine=np.nan,
            min_rmt_matched_cosine=np.nan,
            subspace_mean_cosine=np.nan,
            subspace_min_cosine=np.nan,
            principal_cosines=np.empty(0, dtype=np.float64),
            cross_cosine_matrix=np.eye(curr_model.n_factors, dtype=np.float64),
            curr_factor_names=list(curr_model.factor_names),
            prev_factor_names=[],
            per_factor_df=pd.DataFrame(rows),
        )
        return curr_model, rep

    cos_raw, common_n, jaccard = cosine_similarity_matrix(
        curr_model.loadings, curr_model.tickers, prev_model.loadings, prev_model.tickers
    )

    curr_rmt_idx = [i for i, f in enumerate(curr_model.factor_names) if _is_rmt_factor(f)]
    prev_rmt_idx = [j for j, f in enumerate(prev_model.factor_names) if _is_rmt_factor(f)]

    # Sign-align latent RMT columns against Hungarian-matched previous RMT factors
    signs = np.ones(curr_model.n_factors, dtype=np.float64)
    rmt_match_map: dict[int, tuple[int, float]] = {}
    if curr_rmt_idx and prev_rmt_idx and common_n >= 2:
        sub_cos = cos_raw[np.ix_(curr_rmt_idx, prev_rmt_idx)]
        r_ind, c_ind = linear_sum_assignment(-np.abs(sub_cos))
        for ri, ci in zip(r_ind, c_ind):
            c_col = curr_rmt_idx[ri]
            p_col = prev_rmt_idx[ci]
            raw_c = float(sub_cos[ri, ci])
            if raw_c < 0.0:
                signs[c_col] = -1.0
            rmt_match_map[c_col] = (p_col, abs(raw_c))

    if np.any(signs < 0.0):
        aligned_b = curr_model.loadings * signs[None, :]
        aligned_sf = (signs[:, None] * curr_model.factor_cov) * signs[None, :]
        aligned_model = LinearFactorRiskModel(
            loadings=aligned_b,
            factor_cov=aligned_sf,
            idio_var=curr_model.idio_var,
            tickers=curr_model.tickers,
            factor_names=curr_model.factor_names,
        )
        cos_aligned = cos_raw * signs[:, None]
    else:
        aligned_model = curr_model
        cos_aligned = cos_raw

    p_cos = principal_subspace_cosines(
        aligned_model.loadings, aligned_model.tickers, prev_model.loadings, prev_model.tickers
    )
    sub_mean = float(np.mean(p_cos)) if p_cos.size > 0 else np.nan
    sub_min = float(np.min(p_cos)) if p_cos.size > 0 else np.nan

    lag4_map = _matched_cosine_against_reference(aligned_model, lag_4w_model)
    lag12_map = _matched_cosine_against_reference(aligned_model, lag_12w_model)
    lag26_map = _matched_cosine_against_reference(aligned_model, lag_26w_model)

    prev_name_to_idx = {f: j for j, f in enumerate(prev_model.factor_names)}
    fund_cosines: list[float] = []
    rmt_cosines: list[float] = []
    rows = []

    for i, fname in enumerate(aligned_model.factor_names):
        is_rmt = _is_rmt_factor(fname)
        signed_c = np.nan
        matched_abs_c = np.nan
        matched_name = ""

        if not is_rmt and fname in prev_name_to_idx and common_n >= 2:
            j_prev = prev_name_to_idx[fname]
            signed_c = float(cos_aligned[i, j_prev])
            matched_abs_c = abs(signed_c)
            matched_name = fname
            fund_cosines.append(signed_c)
        elif is_rmt and i in rmt_match_map:
            j_prev, abs_c = rmt_match_map[i]
            signed_c = float(cos_aligned[i, j_prev])
            matched_abs_c = abs_c
            matched_name = prev_model.factor_names[j_prev]
            rmt_cosines.append(abs_c)

        turnover_l2 = float(np.sqrt(max(0.0, 2.0 * (1.0 - signed_c)))) if np.isfinite(signed_c) else np.nan
        rows.append(
            {
                "as_of_date": as_of_date,
                "factor_name": fname,
                "factor_kind": "rmt_statistical" if is_rmt else "fundamental",
                "factor_vol_daily": float(factor_vols[i]),
                "signed_cosine_prev": signed_c,
                "matched_abs_cosine_prev": matched_abs_c,
                "matched_prev_factor": matched_name,
                "cosine_lag_4w": lag4_map.get(fname, np.nan),
                "cosine_lag_12w": lag12_map.get(fname, np.nan),
                "cosine_lag_26w": lag26_map.get(fname, np.nan),
                "loading_turnover_l2": turnover_l2,
                "common_assets_n": int(common_n),
            }
        )

    rep = SnapshotStabilityReport(
        as_of_date=as_of_date,
        common_assets_n=int(common_n),
        universe_jaccard=jaccard,
        mean_fund_cosine=float(np.mean(fund_cosines)) if fund_cosines else np.nan,
        min_fund_cosine=float(np.min(fund_cosines)) if fund_cosines else np.nan,
        mean_rmt_matched_cosine=float(np.mean(rmt_cosines)) if rmt_cosines else np.nan,
        min_rmt_matched_cosine=float(np.min(rmt_cosines)) if rmt_cosines else np.nan,
        subspace_mean_cosine=sub_mean,
        subspace_min_cosine=sub_min,
        principal_cosines=p_cos,
        cross_cosine_matrix=cos_aligned,
        curr_factor_names=list(aligned_model.factor_names),
        prev_factor_names=list(prev_model.factor_names),
        per_factor_df=pd.DataFrame(rows),
    )
    return aligned_model, rep


__all__ = [
    "SnapshotStabilityReport",
    "align_and_score_factors",
    "cosine_similarity_matrix",
    "principal_subspace_cosines",
]
