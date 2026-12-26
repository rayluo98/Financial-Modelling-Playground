"""Build correlation-based pairs-trading buckets from derived beta/corr outputs."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from configLoader import StorageConfig


def _resolve_calibration_file(filename: str, cfg: StorageConfig) -> Path:
    primary = cfg.derived_dir / "beta_calibration" / filename
    if primary.is_file():
        return primary
    legacy = cfg.legacy_cache_dir / "Beta_Callibration" / filename
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(
        f"Could not locate {filename} under {primary.parent} or {legacy.parent}."
    )


def build_correlation_buckets(
    corr_df: pd.DataFrame,
    threshold: float = 0.9,
    allow_shorts: bool = False,
) -> tuple[dict[str, list[str]], list[list[str]]]:
    """Build correlation adjacency graph and tight cycles above ``threshold``."""
    candidate_pairs = {
        pair: val
        for pair, val in corr_df["Cross Correlation"].items()
        if abs(val) > threshold
    }

    corr_graph: dict[str, list[str]] = {}
    for pair, val in candidate_pairs.items():
        if val > 0 and not allow_shorts:
            continue
        t1, t2 = pair.split(",")
        corr_graph.setdefault(t1, [t1]).append(t2)

    cycles: list[list[str]] = []
    visited: list[str] = []
    for root in corr_graph:
        if root in visited:
            continue
        visited.append(root)
        nbrs = corr_graph[root]
        for nbr in corr_graph[root]:
            if nbr in visited:
                continue
            if nbr not in corr_graph:
                nbrs = []
            else:
                nbrs = list(set(nbrs) & set(corr_graph[nbr]))
            visited.append(nbr)
        if len(nbrs) > 1:
            cycles.append(nbrs)
    return corr_graph, cycles


def main(allow_shorts: bool = False, plot: bool = True) -> dict[str, list[str]]:
    cfg = StorageConfig.from_env()
    clustering_dir = Path(__file__).resolve().parent.parent / "Clustering"
    clustering_dir.mkdir(parents=True, exist_ok=True)

    beta_path = _resolve_calibration_file("^FTW5000_beta.csv", cfg)
    beta = pd.read_csv(beta_path).set_index("Ticker")
    beta = beta.loc[:, ~beta.columns.str.contains("^Unnamed")]
    beta["Beta"] = [float(str(x).split(",")[0].lstrip("(")) for x in beta["Beta"]]

    corr_path = _resolve_calibration_file("pairwise_corr.csv", cfg)
    corr = pd.read_csv(corr_path).set_index("Ticker Pair")
    corr = corr.loc[:, ~corr.columns.str.contains("^Unnamed")]

    if plot:
        plt.plot(corr["Cross Correlation"], np.zeros_like(corr["Cross Correlation"]), ".")
        plt.show()
        plt.hist(abs(corr["Cross Correlation"]))
        plt.show()

    corr_graph, cycles = build_correlation_buckets(corr, threshold=0.9, allow_shorts=allow_shorts)
    out_name = "correlation_buckets.pkl" if allow_shorts else "correlation_buckets_no_shorts.pkl"
    with open(os.path.join(clustering_dir, out_name), "wb") as fh:
        pickle.dump(corr_graph, fh)
    print(f"Saved {len(corr_graph)} bucket roots ({len(cycles)} cycles) to {clustering_dir / out_name}")
    return corr_graph


if __name__ == "__main__":
    main()
