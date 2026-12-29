"""Barra-Style Fundamental & Hybrid RMT Equity Risk Model.

Completes the previously empty ``Factor Modeling/Denice/Barra_Risk.py`` module by
bridging point-in-time price and float-adjusted market capitalization (``fmc``)
data into the repository's ``FactorModeling`` HRT + RMT engine:
  - Builds causal Barra style exposures (Log-Float-Market-Cap, 2-Week Reversal,
    Medium-Term Momentum skipping latest 2 weeks, 21d Realized Vol, Sector/Market).
  - Supports pure WLS Barra estimation (``mode="fundamental"``) and two-stage
    Barra + RMT Marchenko-Pastur residual eigenportfolio filtering (``mode="hybrid"``).
  - Computes active tracking error, active factor exposures, Woodbury minimum
    tracking-error replicating baskets, and HRT 4-way active PnL attribution.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from FactorModeling.estimators import (  # noqa: E402
    FundamentalFactorEstimator,
    HybridStatArbFactorEstimator,
)
from FactorModeling.hrt_linear_model import (  # noqa: E402
    ExPostAttributionResult,
    LinearFactorRiskModel,
)


class BarraRiskEngine:
    """Point-in-time Barra WLS + optional RMT residual risk and tracking-error engine."""

    def __init__(
        self,
        mode: Literal["fundamental", "hybrid"] = "hybrid",
        holding_horizon_days: int = 10,
        factor_cov_half_life: float = 63.0,
        idio_var_half_life: float = 42.0,
        idio_shrinkage: float = 0.10,
    ) -> None:
        self.mode = mode
        self.holding_horizon_days = int(holding_horizon_days)
        self.factor_cov_half_life = float(factor_cov_half_life)
        self.idio_var_half_life = float(idio_var_half_life)
        self.idio_shrinkage = float(idio_shrinkage)
        self.risk_model_: Optional[LinearFactorRiskModel] = None

    @staticmethod
    def load_denice_panel(
        price_csv_path: str | Path,
        iwf_csv_path: Optional[str | Path] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        min_coverage: float = 0.95,
    ) -> tuple[pd.DataFrame, Optional[pd.Series]]:
        """Load close-to-close return panel and point-in-time float market caps from CSVs."""
        px_raw = pd.read_csv(price_csv_path)
        px_raw["Date"] = pd.to_datetime(px_raw["Date"])
        if start_date is not None:
            px_raw = px_raw[px_raw["Date"] >= pd.to_datetime(start_date)]
        if end_date is not None:
            px_raw = px_raw[px_raw["Date"] <= pd.to_datetime(end_date)]

        px = px_raw.pivot_table(index="Date", columns="Ticker", values="Close", aggfunc="last").sort_index()
        # Drop non-NYSE sparse calendar dates where <25% of tickers traded
        px = px.loc[px.notna().mean(axis=1) >= 0.25]
        keep = px.notna().mean(axis=0) >= float(min_coverage)
        px = px.loc[:, keep]
        returns_df = px.pct_change(fill_method=None).iloc[1:]

        fmc_series: Optional[pd.Series] = None
        if iwf_csv_path is not None and Path(iwf_csv_path).is_file():
            iwf_df = pd.read_csv(iwf_csv_path)
            iwf_df["date"] = pd.to_datetime(iwf_df["date"])
            ref_dt = returns_df.index[-1]
            snap = iwf_df[iwf_df["date"] <= ref_dt].sort_values("date").groupby("ticker").last()
            common = [t for t in returns_df.columns if t in snap.index]
            if common:
                returns_df = returns_df[common]
                last_px = px.loc[returns_df.index[-1], common]
                fmc_vals = (
                    last_px.to_numpy(dtype=np.float64)
                    * snap.loc[common, "shares_outstanding"].to_numpy(dtype=np.float64)
                    * snap.loc[common, "iwf"].fillna(1.0).to_numpy(dtype=np.float64)
                )
                fmc_series = pd.Series(fmc_vals, index=common, name="float_market_cap")

        return returns_df, fmc_series

    def fit(
        self,
        returns_df: pd.DataFrame,
        float_market_caps: Optional[pd.Series | np.ndarray] = None,
        sector_labels: Optional[list[str]] = None,
    ) -> LinearFactorRiskModel:
        """Fit causal Barra (or Hybrid Barra + RMT) linear factor risk model."""
        tickers = list(returns_df.columns)
        mc_arr: Optional[np.ndarray] = None
        if float_market_caps is not None:
            if isinstance(float_market_caps, pd.Series):
                mc_arr = float_market_caps.reindex(tickers).fillna(float_market_caps.median()).to_numpy(dtype=np.float64)
            else:
                mc_arr = np.asarray(float_market_caps, dtype=np.float64)

        if self.mode == "fundamental":
            est = FundamentalFactorEstimator(
                factor_cov_half_life=self.factor_cov_half_life,
                idio_var_half_life=self.idio_var_half_life,
                newey_west_lags=min(4, max(1, self.holding_horizon_days // 2)),
                idio_shrinkage=self.idio_shrinkage,
            )
            model = est.fit(returns_df, tickers=tickers, market_caps=mc_arr, sector_labels=sector_labels)
        else:
            est_h = HybridStatArbFactorEstimator(
                factor_cov_half_life=self.factor_cov_half_life,
                idio_var_half_life=self.idio_var_half_life,
                holding_horizon=self.holding_horizon_days,
                newey_west_lags=min(4, max(1, self.holding_horizon_days // 2)),
                idio_shrinkage=self.idio_shrinkage,
            )
            model = est_h.fit(returns_df, tickers=tickers, market_caps=mc_arr, sector_labels=sector_labels)

        self.risk_model_ = model
        return model

    def tracking_error_report(
        self,
        portfolio_weights: pd.Series | np.ndarray,
        benchmark_weights: pd.Series | np.ndarray,
    ) -> dict[str, object]:
        """Compute ex-ante daily & annualized active tracking error and factor tilts."""
        if self.risk_model_ is None:
            raise RuntimeError("Call fit(...) before tracking_error_report(...).")
        tickers = self.risk_model_.tickers
        w_p = (
            portfolio_weights.reindex(tickers).fillna(0.0).to_numpy(dtype=np.float64)
            if isinstance(portfolio_weights, pd.Series)
            else np.asarray(portfolio_weights, dtype=np.float64)
        )
        w_b = (
            benchmark_weights.reindex(tickers).fillna(0.0).to_numpy(dtype=np.float64)
            if isinstance(benchmark_weights, pd.Series)
            else np.asarray(benchmark_weights, dtype=np.float64)
        )
        active_w = w_p - w_b
        decomp = self.risk_model_.risk_decomposition(active_w)
        daily_te = float(decomp["total_volatility"])
        decomp["active_daily_te"] = daily_te
        decomp["active_annual_te"] = daily_te * float(np.sqrt(252.0))
        decomp["active_2w_te"] = daily_te * float(np.sqrt(self.holding_horizon_days))
        return decomp

    def replicate_benchmark_subset(
        self,
        benchmark_weights: pd.Series | np.ndarray,
        allowed_tickers: list[str],
        full_investment: bool = True,
    ) -> pd.Series:
        """Compute minimum-tracking-error replicating basket over ``allowed_tickers``.

        Minimizes ``(w_sub - w_bench)^T Sigma_r (w_sub - w_bench)`` with ``w_sub``
        supported strictly on ``allowed_tickers`` (and ``sum(w_sub) == sum(w_bench)``
        when ``full_investment=True``).
        """
        if self.risk_model_ is None:
            raise RuntimeError("Call fit(...) before replicate_benchmark_subset(...).")
        tickers = self.risk_model_.tickers
        w_b = (
            benchmark_weights.reindex(tickers).fillna(0.0).to_numpy(dtype=np.float64)
            if isinstance(benchmark_weights, pd.Series)
            else np.asarray(benchmark_weights, dtype=np.float64)
        )
        idx_map = {t: i for i, t in enumerate(tickers)}
        sub_idx = np.array([idx_map[t] for t in allowed_tickers if t in idx_map], dtype=np.int64)
        if sub_idx.size == 0:
            raise ValueError("No allowed_tickers matched risk_model tickers.")

        # Sub-covariance Sigma_{SS} and cross-covariance rhs = Sigma_{S, all} w_b
        full_cov_wb = self.risk_model_.multiply_covariance(w_b)
        rhs = full_cov_wb[sub_idx]

        sub_model = LinearFactorRiskModel(
            loadings=self.risk_model_.loadings[sub_idx],
            factor_cov=self.risk_model_.factor_cov,
            idio_var=self.risk_model_.idio_var[sub_idx],
            tickers=[tickers[i] for i in sub_idx],
            factor_names=self.risk_model_.factor_names,
        )
        w_sub = sub_model.solve_precision(rhs)
        if full_investment:
            ones = np.ones(sub_idx.size, dtype=np.float64)
            sinv_1 = sub_model.solve_precision(ones)
            denom = float(ones @ sinv_1)
            if denom > 1e-16:
                target_sum = float(np.sum(w_b))
                lam = (float(np.sum(w_sub)) - target_sum) / denom
                w_sub = w_sub - lam * sinv_1

        out = np.zeros(self.risk_model_.n_assets, dtype=np.float64)
        out[sub_idx] = w_sub
        return pd.Series(out, index=tickers, name="replicating_weight")

    def attribute_active_pnl(
        self,
        active_weights_df: pd.DataFrame,
        returns_df: pd.DataFrame,
        alpha_df: Optional[pd.DataFrame] = None,
    ) -> ExPostAttributionResult:
        """Run HRT 4-way ex-post PnL attribution on active holdings."""
        if self.risk_model_ is None:
            raise RuntimeError("Call fit(...) before attribute_active_pnl(...).")
        cols = self.risk_model_.tickers
        return self.risk_model_.attribute_pnl_ex_post(
            weights_panel=active_weights_df[cols],
            returns_panel=returns_df[cols],
            alpha_panel=None if alpha_df is None else alpha_df[cols],
            mode="gls",
        )


def main() -> None:
    here = Path(__file__).resolve().parent
    price_csv = here / "all_close_prices.csv"
    iwf_csv = here / "iwf_data.csv"
    if not price_csv.is_file():
        print(f"Price CSV not found at {price_csv}")
        return

    rets_df, fmc = BarraRiskEngine.load_denice_panel(
        price_csv_path=price_csv,
        iwf_csv_path=iwf_csv,
        start_date="2023-01-01",
        end_date="2024-12-31",
    )
    engine = BarraRiskEngine(mode="hybrid", holding_horizon_days=10)
    model = engine.fit(rets_df.iloc[:252], float_market_caps=fmc)
    print(
        f"Fitted Hybrid Barra+RMT model on N={model.n_assets} stocks, "
        f"m={model.n_factors} factors ({model.factor_names}), "
        f"compact floats={model.memory_footprint_floats()} vs dense={model.dense_footprint_floats()}."
    )


if __name__ == "__main__":
    main()
