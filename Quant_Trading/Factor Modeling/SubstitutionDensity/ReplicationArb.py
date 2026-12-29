"""Causal Basket Replication Arbitrage with Purged 2-Week CV & Kalman Filtering.

Refines ``Factor Modeling/SubstitutionDensity/ReplicationArb.py`` to eliminate:
  1. Temporal shuffle leakage (replaces ``RepeatedKFold`` with ``PurgedEmbargoedKFold``
     using ``label_horizon_bars=10`` for 2-week mid-frequency holdings),
  2. Full-sample benchmark-beta lookahead & unassigned ``mf_summary`` ``NameError``
     (uses causal ``rolling_ols_beta`` from ``C2Py.stats``),
  3. Dimensional mismatch ``sum(P_j^{beta_j}) - P_ref`` (replaces with exact log-price
     cointegrating residual ``log(P_ref) - sum_j beta_j * log(P_j)``),
  4. Top-level unused ``tensorflow`` import failure.
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from configLoader import StorageConfig  # noqa: E402
from FactorModeling.validation import PurgedEmbargoedKFold  # noqa: E402
from Filtering.KalmanFilter import KalmanFilter  # noqa: E402
from ReferentialData.dataStore import open_data_store  # noqa: E402

DAILY_DT_MS = 1000.0 * 60.0 * 60.0 * 24.0
MIN_DT_MS = 1000.0 * 60.0
DT_RATIO = DAILY_DT_MS / MIN_DT_MS


def _bars_df_to_ticker_dict(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if df.empty:
        return {}
    work = df.copy()
    if "timestamp" not in work.columns and "ts" in work.columns:
        work["timestamp"] = pd.to_datetime(work["ts"], utc=True).astype("int64") // 10**6
    return {
        tkr: grp.drop(columns=["ts", "timespan", "adjusted", "year", "month"], errors="ignore").reset_index(drop=True)
        for tkr, grp in work.groupby("ticker")
    }


def loadHisto(BUCKETS: dict[str, list[str]], start_dt: str, end_dt: str, DIR: Optional[Path] = None):
    universe: list[str] = []
    for bucket in BUCKETS.values():
        universe.extend(bucket)
    universe = sorted(set(universe))

    with open_data_store() as store:
        mid_raw = store.read_bars(tickers=universe, start=start_dt, end=end_dt, timespan="day")
        high_raw = store.read_bars(tickers=universe, start=start_dt, end=end_dt, timespan="minute")

    return (_bars_df_to_ticker_dict(high_raw), {}), (_bars_df_to_ticker_dict(mid_raw), {})


def _resolve_beta_file(filename: str, cfg: StorageConfig) -> Path:
    primary = cfg.derived_dir / "beta_calibration" / filename
    if primary.is_file():
        return primary
    legacy = cfg.legacy_cache_dir / "Beta_Callibration" / filename
    if legacy.is_file():
        return legacy
    raise FileNotFoundError(f"Could not find {filename} under {primary.parent} or {legacy.parent}.")


def getBenchmarkData():
    cfg = StorageConfig.from_env()
    beta_df = pd.read_csv(_resolve_beta_file("^FTW5000_beta.csv", cfg))
    beta_df = beta_df.loc[:, ~beta_df.columns.str.contains("^Unnamed")]
    beta_df["Beta"] = [float(str(x).split(",")[0].lstrip("(")) for x in beta_df["Beta"]]
    beta = beta_df.set_index("Ticker")["Beta"].to_dict()

    bm_data = pd.read_csv(_REPO_ROOT / "BetaModels" / "FTW5000.csv")
    return beta, bm_data


def getCorrData(BUCKETS: dict[str, list[str]]) -> pd.DataFrame:
    cfg = StorageConfig.from_env()
    corr = pd.read_csv(_resolve_beta_file("pairwise_corr.csv", cfg))
    corr = corr.loc[:, ~corr.columns.str.contains("^Unnamed")]
    first_bucket = set(BUCKETS[next(iter(BUCKETS))])
    mask = corr.iloc[:, 0].map(lambda pair: len(set(str(pair).split(",")).intersection(first_bucket)) == 2)
    return corr.loc[mask].sort_values(by="Cross Correlation")


def datetime_to_ms_epoch(dt_val) -> int:
    microseconds = time.mktime(dt_val.timetuple()) * 1_000_000 + dt_val.microsecond
    return int(round(microseconds / 1000.0))


def get_unixtime(dt64: np.ndarray) -> np.ndarray:
    return dt64.astype("datetime64[s]").astype(np.int64)


def shift(xs: np.ndarray, n: int) -> np.ndarray:
    if n > 0:
        return np.concatenate((np.full(n, np.nan), xs[:-n]))
    if n < 0:
        return np.concatenate((xs[-n:], np.full(-n, np.nan)))
    return xs.copy()


def getTimeDiffs(dt_list: np.ndarray) -> np.ndarray:
    arr = np.asarray(dt_list)
    if np.issubdtype(arr.dtype, np.datetime64):
        arr = get_unixtime(arr)
    shifted_dt = np.roll(arr, 1)
    res = (arr - shifted_dt).astype(np.float64)
    res[0] = np.nan
    return res


def logReturnTransform(df: pd.DataFrame) -> pd.DataFrame:
    num_df = df.loc[:, ~df.columns.str.contains("timestamp")]
    return np.log(num_df / num_df.shift(1))


def logRetDtDailyTransform(df: pd.DataFrame) -> pd.DataFrame:
    rets = logReturnTransform(df)
    diffs = np.maximum(getTimeDiffs(np.asarray(df.index.values)), 1.0)
    return rets.apply(lambda col: np.asarray(col) / diffs * math.sqrt(DT_RATIO))


def summarize_bucket(
    mf_bucket: dict[str, pd.DataFrame],
    hf_bucket: dict[str, pd.DataFrame],
    static_beta: dict[str, float],
) -> pd.DataFrame:
    """Compute descriptive summary across daily and minute bars without side-effect bugs."""
    mf_summary = {}
    for tkr, mf_tkr_df in mf_bucket.items():
        mf_clean = mf_tkr_df.drop(columns=["otc"], errors="ignore")
        mf_ret = logReturnTransform(mf_clean)["close"]
        entry = {
            "Mu": float(mf_ret.mean()),
            "Sigma": float(mf_ret.std()),
            "Beta": float(static_beta.get(tkr, np.nan)),
        }
        if tkr in hf_bucket:
            hf_clean = hf_bucket[tkr].drop(columns=["otc"], errors="ignore")
            hf_ret = logRetDtDailyTransform(hf_clean)["close"]
            entry["Mu_Min"] = float(hf_ret.mean())
            entry["Sigma_Min"] = float(hf_ret.std())
        mf_summary[tkr] = entry
    return pd.DataFrame(mf_summary)


def causal_beta_neutralize(
    asset_log_returns: pd.DataFrame,
    benchmark_log_returns: pd.Series,
    window: int = 63,
) -> pd.DataFrame:
    """Neutralize benchmark beta strictly causally using lagged rolling OLS beta ``beta_{t-1}``."""
    from C2Py import stats as _stats

    aligned_assets, aligned_bm = asset_log_returns.align(benchmark_log_returns, join="inner", axis=0)
    bm_arr = aligned_bm.to_numpy(dtype=np.float64)
    neutral = pd.DataFrame(index=aligned_assets.index, columns=aligned_assets.columns, dtype=np.float64)

    for col in aligned_assets.columns:
        y_arr = aligned_assets[col].to_numpy(dtype=np.float64)
        beta_t, _ = _stats.rolling_ols_beta(bm_arr, y_arr, int(window))
        # Shift beta by 1 bar so bar-t return only uses beta estimated through t-1!
        beta_lag = shift(beta_t, 1)
        neutral[col] = y_arr - np.where(np.isfinite(beta_lag), beta_lag, 0.0) * bm_arr

    return neutral.iloc[window:]


def PurgedRidgeRegression(
    X: np.ndarray,
    y: np.ndarray,
    holding_horizon_bars: int = 10,
    embargo_bars: int = 5,
    n_splits: int = 5,
) -> RidgeCV:
    """Fit Ridge replication weights using Purged & Embargoed CV (zero temporal shuffle leakage)."""
    cv = PurgedEmbargoedKFold(
        n_splits=n_splits,
        label_horizon_bars=holding_horizon_bars,
        embargo_bars=embargo_bars,
    )
    alphas = np.logspace(-4, 2, 40)
    model = RidgeCV(
        alphas=alphas,
        cv=list(cv.split(X)),
        scoring="neg_mean_squared_error",
        fit_intercept=False,
    )
    model.fit(X, y)
    return model


def compute_replication_log_spread(
    prices_df: pd.DataFrame,
    ref_ticker: str,
    hedge_coeffs: np.ndarray,
) -> pd.Series:
    """Compute dimensionally consistent log-price replication residual:

      ``s_t = log(P_{ref, t}) - sum_{j != ref} beta_j * log(P_{j, t})``.
    """
    peer_cols = [c for c in prices_df.columns if c != ref_ticker]
    if len(peer_cols) != len(hedge_coeffs):
        raise ValueError("hedge_coeffs length must match peer column count.")
    log_ref = np.log(prices_df[ref_ticker].to_numpy(dtype=np.float64))
    log_peers = np.log(prices_df[peer_cols].to_numpy(dtype=np.float64))
    spread = log_ref - (log_peers @ np.asarray(hedge_coeffs, dtype=np.float64))
    return pd.Series(spread, index=prices_df.index, name="Signal")


def main() -> None:
    end_dt = "2025-02-10"
    start_dt = "2020-01-20"
    cfg = StorageConfig.from_env()
    cor_dir = _REPO_ROOT / "Clustering"
    with open(cor_dir / "correlation_buckets_no_shorts.pkl", "rb") as file:
        buckets = pickle.load(file)

    high_df, mid_df = loadHisto(buckets, start_dt, end_dt, cfg.datalake_dir)
    static_beta, bm_data = getBenchmarkData()
    bm_ticker = "^FTW5000"

    bm_work = bm_data.copy()
    if "timestamp" in bm_work.columns:
        bm_work["timestamp"] = pd.to_datetime(bm_work["timestamp"], unit="ms", errors="ignore")
        bm_work = bm_work.set_index("timestamp")
    bm_log_ret = logReturnTransform(bm_work)[bm_ticker].dropna()

    for ref_ticker, members in buckets.items():
        mf_bucket = {k: v for k, v in mid_df[0].items() if k in members}
        hf_bucket = {k: v for k, v in high_df[0].items() if k in members}
        if ref_ticker not in mf_bucket or len(mf_bucket) < 2:
            continue

        _ = summarize_bucket(mf_bucket, hf_bucket, static_beta)

        mf_frames = []
        for tkr, tdf in mf_bucket.items():
            temp = tdf[["timestamp", "close"]].rename(columns={"close": tkr}).copy()
            temp["timestamp"] = pd.to_datetime(temp["timestamp"], unit="ms")
            mf_frames.append(temp.set_index("timestamp"))
        mf_df = pd.concat(mf_frames, axis=1).ffill().dropna()
        if len(mf_df) < 120:
            continue

        mf_log = logReturnTransform(mf_df).dropna()
        neutral_log = causal_beta_neutralize(mf_log, bm_log_ret, window=63)
        if len(neutral_log) < 60:
            continue

        # Fit Ridge replication strictly on first 70% training block with Purged 2-Week CV
        split_idx = int(0.7 * len(neutral_log))
        peer_cols = [c for c in neutral_log.columns if c != ref_ticker]
        x_train = neutral_log[peer_cols].iloc[:split_idx].to_numpy(dtype=np.float64)
        y_train = neutral_log[ref_ticker].iloc[:split_idx].to_numpy(dtype=np.float64)

        ridge_model = PurgedRidgeRegression(x_train, y_train, holding_horizon_bars=10, embargo_bars=5)
        spread_series = compute_replication_log_spread(mf_df.loc[neutral_log.index], ref_ticker, ridge_model.coef_)
        signal_df = spread_series.to_frame(name="Signal")

        means, covs = KalmanFilter.KalmanFilter.UnivariateKF("Signal", signal_df, 1.0, 1e-3)
        resid = signal_df["Signal"].to_numpy(dtype=np.float64) - np.asarray(means, dtype=np.float64).ravel()
        stdevs = np.sqrt(np.maximum(np.asarray(covs, dtype=np.float64).ravel(), 1e-12))
        z_kalman = resid / stdevs
        print(
            f"[{ref_ticker}] peers={len(peer_cols)} ridge_alpha={ridge_model.alpha_:.4g} "
            f"OOS_z_std={np.std(z_kalman[split_idx:]):.3f}"
        )


if __name__ == "__main__":
    main()
