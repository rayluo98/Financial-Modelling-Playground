"""Purged & Embargoed Time-Series Cross-Validation Demo for 2-Week (H=10d) Holdings.

Replaces naive ``sklearn.model_selection.TimeSeriesSplit`` (which leaks ``H - 1 = 9``
overlapping forward-return bars across train/test boundaries on 2-week holdings)
with ``PurgedEmbargoedKFold`` and ``CombinatorialPurgedKFold`` from ``FactorModeling``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from FactorModeling.validation import CombinatorialPurgedKFold, PurgedEmbargoedKFold  # noqa: E402


def demo_purged_cv(n_obs: int = 504, holding_horizon_bars: int = 10, embargo_bars: int = 5) -> None:
    dates = pd.bdate_range("2023-01-02", periods=n_obs)
    panel = pd.DataFrame({"dummy_return": np.zeros(n_obs)}, index=dates)

    pkf = PurgedEmbargoedKFold(
        n_splits=5,
        label_horizon_bars=holding_horizon_bars,
        embargo_bars=embargo_bars,
    )
    print(f"=== PurgedEmbargoedKFold (H={holding_horizon_bars}d, embargo={embargo_bars}d) ===")
    for fold, (train_idx, test_idx) in enumerate(pkf.split(panel)):
        min_gap = int(np.min(np.abs(train_idx[:, None] - test_idx[None, :])))
        print(
            f"Fold {fold}: Train={len(train_idx)} Test={len(test_idx)} "
            f"[{test_idx[0]}..{test_idx[-1]}] min_|train-test|_gap={min_gap} bars (>= H={holding_horizon_bars})"
        )

    cpcv = CombinatorialPurgedKFold(
        n_groups=6,
        n_test_groups=2,
        label_horizon_bars=holding_horizon_bars,
        embargo_bars=embargo_bars,
    )
    print(
        f"CPCV(6, 2): {cpcv.n_combinations} purged splits assembling {cpcv.n_oos_paths} full OOS paths."
    )


if __name__ == "__main__":
    demo_purged_cv()
