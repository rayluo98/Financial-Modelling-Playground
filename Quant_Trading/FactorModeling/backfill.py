"""Historical & Incremental Factor, Cosine Stability & Multi-Signal 2-Week Backfill Engine.

Reads referential data from ``DataLake`` (materializing split-adjusted daily RTH
OHLCV+VWAP bars from ``timespan=hour/adjusted=true`` if needed), constructs a
survivorship-aware point-in-time U.S. common equity universe at every rebalance
date, fits the Hybrid Barra + RMT factor model, tracks cosine & Grassmannian
subspace stability, evaluates the 4-sleeve orthogonal mid-frequency alpha suite
(OU Reversal, Overnight-vs-Intraday Tug-of-War, Knowledge-Time ETF Flow Pressure,
and Subspace Cosine Peer Lead-Lag + Purged Empirical-Bayes IC-IR Shrinkage
Composite), executes trades at realistic **next-day ``VWAP_{t+1}``** prices, and
writes atomic ZSTD Parquet partitions under:

  ``<datalake>/derived/factor_models/model_id={model_id}/{table}/year={YYYY}/part.parquet``

Supports ``--incremental`` mode for fast automated daily/weekly updates (loading a
rolling warmup window to hydrate the 252d factor estimator, 26w cosine lag cache,
and purged IC-IR combiner before appending only newly realized trading days and
snapshots).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

from configLoader import StorageConfig
from FactorModeling.estimators import HybridStatArbFactorEstimator
from FactorModeling.hrt_linear_model import LinearFactorRiskModel
from FactorModeling.signals import (
    SLEEVE_NAMES,
    MultiSignalConfig,
    PurgedSignalCombiner,
    build_point_in_time_etf_flow_panel,
)
from FactorModeling.stability import align_and_score_factors
from FactorModeling.stat_arb_2w import TwoWeekStatArbConfig
from FactorModeling.universe import (
    UniverseFilterConfig,
    discover_common_equity_metadata,
    resolve_point_in_time_sectors,
    select_point_in_time_universe,
)
from FactorModeling.validation import deflated_sharpe_ratio, newey_west_tstat
from ReferentialData.dataLake import DataLake

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FactorBackfillConfig:
    """Configuration for historical & incremental factor, stability, and multi-signal backfill."""

    model_id: str = "hrt_hybrid_2w"
    start_date: str = "2020-01-01"
    end_date: str = "2026-12-31"
    rebalance_every_days: int = 5
    holding_horizon_days: int = 10
    factor_lookback_days: int = 252
    factor_cov_half_life: float = 126.0
    idio_var_half_life: float = 42.0
    ou_lookback_days: int = 63
    half_spread_bps: float = 3.0
    top_spectrum_ranks: int = 40
    corporate_action_jump_cap: float = 0.65
    min_universe_size: int = 15
    signal_mode: Literal["composite", "ou_only"] = "composite"
    store_loadings: bool = True


def _solve_constrained_woodbury_target(
    model: LinearFactorRiskModel,
    alpha_orth: np.ndarray,
    prev_w_sel: np.ndarray,
    stat_cfg: TwoWeekStatArbConfig,
) -> np.ndarray:
    """Solve scale-consistent Woodbury precision target + 2-week turnover blend & re-neutralization.

    Separates exact Woodbury inverse-covariance precision weighting (``tc_penalty=0`` so
    daily variance ``Sigma ~ 2.5e-4`` is not drowned out by O(1) ``tc_turnover_penalty``)
    from target-leverage-consistent partial adjustment ``w = (1 - eta) w_prev + eta w*``
    where ``eta = gamma / (gamma + tau)`` matches the 2-week holding horizon.
    """
    c_mat = model._build_neutrality_matrix(neutralize_factors=True, dollar_neutral=True)
    decay_keep = stat_cfg.tc_turnover_penalty / (stat_cfg.risk_aversion + stat_cfg.tc_turnover_penalty)
    step_eta = 1.0 - decay_keep  # 1 / (1 + 4) = 0.20 per weekly step (~12-15d effective holding period)

    if np.all(np.abs(alpha_orth) <= 1e-14):
        w_idle = decay_keep * prev_w_sel
        if c_mat is not None and np.any(np.abs(w_idle) > 1e-14):
            w_idle = w_idle - c_mat @ (c_mat.T @ w_idle)
        return w_idle

    # 1. Pure Woodbury precision-weighted factor- & dollar-neutral conviction target w*
    w_ideal = model.optimal_turnover_step(
        alpha=alpha_orth,
        prev_weights=None,
        risk_aversion=stat_cfg.risk_aversion,
        tc_penalty=0.0,
        neutralize_factors=True,
        dollar_neutral=True,
    )
    gross = float(np.sum(np.abs(w_ideal)))
    if gross <= 1e-14:
        w_idle = decay_keep * prev_w_sel
        if c_mat is not None and np.any(np.abs(w_idle) > 1e-14):
            w_idle = w_idle - c_mat @ (c_mat.T @ w_idle)
        return w_idle

    w_star = w_ideal * (stat_cfg.target_gross_leverage / gross)
    w_star = np.clip(w_star, -stat_cfg.max_single_name_weight, stat_cfg.max_single_name_weight)
    if c_mat is not None:
        w_star = w_star - c_mat @ (c_mat.T @ w_star)
    g_star = float(np.sum(np.abs(w_star)))
    if g_star > 1e-14:
        w_star *= stat_cfg.target_gross_leverage / g_star

    # 2. Scale-consistent 2-week partial adjustment + micro-trade suppression buffer
    if float(np.sum(np.abs(prev_w_sel))) <= 1e-12:
        w_blend = w_star
    else:
        delta = w_star - prev_w_sel
        # Suppress micro-adjustments smaller than 1.5 bps of book (sub-spread churn)
        delta_filtered = np.where(np.abs(delta) >= 1.5e-4, step_eta * delta, 0.0)
        w_blend = prev_w_sel + delta_filtered

    w_cl = np.clip(w_blend, -stat_cfg.max_single_name_weight, stat_cfg.max_single_name_weight)
    if c_mat is not None:
        w_cl = w_cl - c_mat @ (c_mat.T @ w_cl)
    gf = float(np.sum(np.abs(w_cl)))
    if gf > stat_cfg.target_gross_leverage:
        w_cl *= stat_cfg.target_gross_leverage / gf
    return w_cl


def _load_aligned_panels(
    lake: DataLake,
    start_date: str,
    end_date: str,
) -> tuple[
    pd.DatetimeIndex,
    list[str],
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load and align adjusted open/close/VWAP, raw close/MDV, market cap, and PIT ETF dollar flows."""
    lake.materialize_daily_bars_from_hourly(adjusted=True, rth_only=True, overwrite_years=False)

    adj_bars = lake.read_bars(start=start_date, end=end_date, timespan="day", adjusted=True)
    if adj_bars.empty:
        raise RuntimeError(f"No adjusted daily bars found in {lake.root} for {start_date}..{end_date}.")

    adj_bars["date"] = (
        pd.to_datetime(adj_bars["ts"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    candidate_tickers = sorted(adj_bars["ticker"].dropna().unique().tolist())

    equities, meta_df = discover_common_equity_metadata(lake, candidate_tickers)
    if len(equities) < 10:
        # Fallback for synthetic small-universe unit tests without ETF Global tables
        equities = candidate_tickers

    adj_eq = adj_bars[adj_bars["ticker"].isin(equities)].copy()
    adj_close_df = adj_eq.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
    # Keep genuine NYSE trading dates where at least 15% of tracked equities printed
    valid_days = adj_close_df.notna().mean(axis=1) >= 0.15
    adj_close_df = adj_close_df.loc[valid_days]
    equities = list(adj_close_df.columns)
    dates = pd.DatetimeIndex(adj_close_df.index)

    adj_open_df = (
        adj_eq.pivot_table(index="date", columns="ticker", values="open", aggfunc="last")
        .reindex(index=dates, columns=equities)
        .fillna(adj_close_df)
    )
    adj_vwap_df = (
        adj_eq.pivot_table(index="date", columns="ticker", values="vwap", aggfunc="last")
        .reindex(index=dates, columns=equities)
        .fillna(adj_close_df)
    )
    adj_vol_df = (
        adj_eq.pivot_table(index="date", columns="ticker", values="volume", aggfunc="last")
        .reindex(index=dates, columns=equities)
        .fillna(0.0)
    )
    # Split-invariant dollar volume from split-adjusted close * split-adjusted volume
    adj_dvol_df = adj_close_df * adj_vol_df

    # Load raw unadjusted daily bars for exact point-in-time $5 raw price & dollar-ADV gates
    raw_bars = lake.read_bars(tickers=equities, start=start_date, end=end_date, timespan="day", adjusted=False)
    if not raw_bars.empty:
        raw_bars["date"] = (
            pd.to_datetime(raw_bars["ts"], utc=True)
            .dt.tz_convert("America/New_York")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        raw_close_piv = raw_bars.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").reindex(
            index=dates, columns=equities
        )
        raw_vol_piv = raw_bars.pivot_table(index="date", columns="ticker", values="volume", aggfunc="last").reindex(
            index=dates, columns=equities
        )
        has_raw_close = raw_close_piv.notna().to_numpy(dtype=bool)
        both_raw = raw_close_piv.notna() & raw_vol_piv.notna()
        raw_dvol_df = (raw_close_piv * raw_vol_piv).where(both_raw, adj_dvol_df)
        raw_close_df = raw_close_piv.fillna(adj_close_df)
    else:
        has_raw_close = np.ones(adj_close_df.shape, dtype=bool)
        raw_close_df = adj_close_df.copy()
        raw_dvol_df = adj_dvol_df.copy()

    # Load point-in-time shares outstanding (forward-filled causally) for float/market-cap characteristic
    so_raw = lake.read_shares_outstanding(tickers=equities, start="2018-01-01", end=end_date)
    fallback_mcap = 25.0 * raw_dvol_df.rolling(63, min_periods=5).median().to_numpy(dtype=np.float64)
    if not so_raw.empty and "shares_outstanding" in so_raw.columns:
        so_raw["date"] = pd.to_datetime(so_raw["effective_date"]).dt.normalize()
        so_piv = so_raw.pivot_table(index="date", columns="ticker", values="shares_outstanding", aggfunc="last")
        so_aligned = (
            so_piv.reindex(index=dates.union(so_piv.index))
            .sort_index()
            .ffill()
            .reindex(index=dates, columns=equities)
        )
        # Use unadjusted close where available for unadjusted shares_outstanding
        mcap_raw = (raw_close_df * so_aligned).to_numpy(dtype=np.float64)
        mcap_mat = np.where(has_raw_close & np.isfinite(mcap_raw) & (mcap_raw > 0.0), mcap_raw, fallback_mcap)
    else:
        mcap_mat = fallback_mcap

    mcap_mat = np.where(np.isfinite(mcap_mat) & (mcap_mat > 0.0), mcap_mat, 1e9)

    # Build knowledge-time causal daily stock-level ETF dollar flow matrix
    etf_flow_mat = build_point_in_time_etf_flow_panel(
        lake=lake,
        dates=dates,
        equities=equities,
        start_date=start_date,
        end_date=end_date,
    )

    return (
        dates,
        equities,
        meta_df,
        adj_open_df.to_numpy(dtype=np.float64),
        adj_close_df.to_numpy(dtype=np.float64),
        adj_vwap_df.to_numpy(dtype=np.float64),
        raw_close_df.to_numpy(dtype=np.float64),
        has_raw_close,
        raw_dvol_df.to_numpy(dtype=np.float64),
        mcap_mat,
        etf_flow_mat,
    )


def run_factor_backfill(
    lake_dir: Optional[str | Path] = None,
    bf_cfg: FactorBackfillConfig = FactorBackfillConfig(),
    uni_cfg: UniverseFilterConfig = UniverseFilterConfig(),
    sa_cfg: Optional[TwoWeekStatArbConfig] = None,
    ms_cfg: Optional[MultiSignalConfig] = None,
    incremental: bool = False,
    clear_existing: bool = False,
) -> dict[str, object]:
    """Execute end-to-end causal factor, stability & multi-signal next-day-VWAP backfill."""
    t0 = time.perf_counter()
    stat_cfg = sa_cfg or TwoWeekStatArbConfig(
        holding_horizon_days=bf_cfg.holding_horizon_days,
        factor_lookback_days=bf_cfg.factor_lookback_days,
        ou_lookback_days=bf_cfg.ou_lookback_days,
        rebalance_every_days=bf_cfg.rebalance_every_days,
        half_spread_bps=bf_cfg.half_spread_bps,
        estimator_mode="hybrid",
    )
    sig_cfg = ms_cfg or MultiSignalConfig(holding_horizon_days=bf_cfg.holding_horizon_days)

    with DataLake(lake_dir) as lake:
        effective_start = bf_cfg.start_date
        write_cutoff_date: Optional[str] = None
        last_existing_oos_date: Optional[str] = None

        if incremental:
            prev_snaps = lake.read_derived_factor_table(bf_cfg.model_id, "snapshots")
            prev_oos = lake.read_derived_factor_table(bf_cfg.model_id, "oos_performance")
            if not prev_snaps.empty and "as_of_date" in prev_snaps.columns:
                max_snap_str = str(prev_snaps["as_of_date"].max())
                write_cutoff_date = max_snap_str
                # Hydrate 252d lookback + 26w cosine lag + purged IC combiner (~650 calendar days)
                warm_dt = pd.Timestamp(max_snap_str) - pd.Timedelta(days=650)
                effective_start = max(bf_cfg.start_date, warm_dt.strftime("%Y-%m-%d"))
            if not prev_oos.empty and "trade_date" in prev_oos.columns:
                last_existing_oos_date = str(prev_oos["trade_date"].max())
                # Fast Parquet max-ts pre-check avoids multi-GB SMB constituent scan when already up-to-date
                lake.materialize_daily_bars_from_hourly(adjusted=True, rth_only=True, overwrite_years=False)
                day_adj_dir = lake.root / "market_bars" / "timespan=day" / "adjusted=true"
                day_files = sorted(day_adj_dir.rglob("part.parquet")) if day_adj_dir.is_dir() else []
                if day_files:
                    last_f_sql = lake._sql_file_list([day_files[-1]])
                    max_ts_row = lake.connection.execute(
                        f"SELECT MAX(ts) FROM read_parquet({last_f_sql}, union_by_name=true) WHERE ts <= CAST(? AS TIMESTAMPTZ)",
                        [f"{bf_cfg.end_date} 23:59:59Z"],
                    ).fetchone()
                    if max_ts_row and max_ts_row[0] is not None:
                        fast_max_dt = (
                            pd.Timestamp(max_ts_row[0])
                            .tz_convert("America/New_York")
                            .strftime("%Y-%m-%d")
                        )
                        if fast_max_dt <= last_existing_oos_date:
                            return {
                                "model_id": bf_cfg.model_id,
                                "mode": "incremental_noop",
                                "status": "up_to_date",
                                "latest_bar_date": fast_max_dt,
                                "last_existing_oos_date": last_existing_oos_date,
                                "elapsed_sec": round(time.perf_counter() - t0, 2),
                            }

        (
            dates,
            equities,
            meta_df,
            adj_open,
            adj_close,
            adj_vwap,
            raw_close,
            has_raw_close,
            raw_dvol,
            mcap_mat,
            etf_flow_mat,
        ) = _load_aligned_panels(lake, effective_start, bf_cfg.end_date)

        latest_bar_date = dates[-1].strftime("%Y-%m-%d")
        if (
            incremental
            and last_existing_oos_date is not None
            and latest_bar_date <= last_existing_oos_date
        ):
            return {
                "model_id": bf_cfg.model_id,
                "mode": "incremental_noop",
                "status": "up_to_date",
                "latest_bar_date": latest_bar_date,
                "last_existing_oos_date": last_existing_oos_date,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }

        t_total, n_all = adj_close.shape
        warmup = max(bf_cfg.factor_lookback_days, uni_cfg.min_seasoning_days)
        if t_total <= warmup + 2:
            raise ValueError(f"Insufficient trading dates ({t_total}) for warmup={warmup}.")

        # Precompute close-to-close, overnight (Close_{t-1} -> Open_t), and intraday (Open_t -> Close_t) returns
        cc_ret = np.zeros((t_total, n_all), dtype=np.float64)
        overnight_ret = np.zeros((t_total, n_all), dtype=np.float64)
        intraday_ret = np.zeros((t_total, n_all), dtype=np.float64)
        c_to_vwap = np.zeros((t_total, n_all), dtype=np.float64)
        vwap_to_c = np.zeros((t_total, n_all), dtype=np.float64)

        cap = bf_cfg.corporate_action_jump_cap
        with np.errstate(divide="ignore", invalid="ignore"):
            r_cc = (adj_close[1:] / adj_close[:-1]) - 1.0
            r_ov = (adj_open[1:] / adj_close[:-1]) - 1.0
            r_in = (adj_close / adj_open) - 1.0
            r_cv = (adj_vwap[1:] / adj_close[:-1]) - 1.0
            r_vc = (adj_close[1:] / adj_vwap[1:]) - 1.0

        cc_ret[1:] = np.where(np.isfinite(r_cc) & (np.abs(r_cc) <= cap), r_cc, 0.0)
        overnight_ret[1:] = np.where(np.isfinite(r_ov) & (np.abs(r_ov) <= cap), r_ov, 0.0)
        intraday_ret[:] = np.where(np.isfinite(r_in) & (np.abs(r_in) <= cap), r_in, 0.0)
        c_to_vwap[1:] = np.where(np.isfinite(r_cv) & (np.abs(r_cv) <= cap), r_cv, 0.0)
        vwap_to_c[1:] = np.where(np.isfinite(r_vc) & (np.abs(r_vc) <= cap), r_vc, 0.0)

        snapshot_rows: list[dict[str, object]] = []
        spectrum_rows: list[dict[str, object]] = []
        stability_frames: list[pd.DataFrame] = []
        loading_frames: list[pd.DataFrame] = []
        asset_frames: list[pd.DataFrame] = []
        oos_rows: list[dict[str, object]] = []

        model_history: list[LinearFactorRiskModel] = []
        prev_active_set: set[str] = set()
        combiner = PurgedSignalCombiner(sig_cfg)

        # Primary portfolio + 4 standalone benchmark sleeves tracked on identical VWAP_{t+1} fills
        w_full = np.zeros(n_all, dtype=np.float64)
        pending_target_w: Optional[np.ndarray] = None
        w_sleeves: dict[str, np.ndarray] = {s: np.zeros(n_all, dtype=np.float64) for s in SLEEVE_NAMES}
        pending_sleeves: dict[str, Optional[np.ndarray]] = {s: None for s in SLEEVE_NAMES}

        current_model: Optional[LinearFactorRiskModel] = None
        current_sel_idx: Optional[np.ndarray] = None
        current_alpha_sel: Optional[np.ndarray] = None
        current_as_of_str = ""
        current_active_ou_count = 0

        reb_step = max(1, int(bf_cfg.rebalance_every_days))
        lag_4w_steps = max(1, round(20 / reb_step))
        lag_12w_steps = max(2, round(60 / reb_step))
        lag_26w_steps = max(3, round(130 / reb_step))
        tc_rate = bf_cfg.half_spread_bps * 1e-4

        for step_i, t in enumerate(range(warmup, t_total)):
            date_str = dates[t].strftime("%Y-%m-%d")
            should_record = (write_cutoff_date is None) or (date_str >= write_cutoff_date)

            # ------------------------------------------------------------------
            # 1. Realize Day-t OOS PnL BEFORE observing Close_t for new signals!
            # ------------------------------------------------------------------
            if step_i > 0 and current_model is not None and current_sel_idx is not None:
                sleeve_net_today: dict[str, float] = {}
                if pending_target_w is not None:
                    pre_exec_pnl = float(np.dot(w_full, c_to_vwap[t]))
                    turnover = float(np.sum(np.abs(pending_target_w - w_full)))
                    tc_cost = turnover * tc_rate
                    w_full = pending_target_w
                    pending_target_w = None
                    post_exec_pnl = float(np.dot(w_full, vwap_to_c[t]))
                    gross_pnl = pre_exec_pnl + post_exec_pnl
                    realized_vec_sel = c_to_vwap[t, current_sel_idx] + vwap_to_c[t, current_sel_idx]

                    for s_name in SLEEVE_NAMES:
                        pw_s = pending_sleeves[s_name]
                        w_s = w_sleeves[s_name]
                        if pw_s is not None:
                            pre_s = float(np.dot(w_s, c_to_vwap[t]))
                            to_s = float(np.sum(np.abs(pw_s - w_s)))
                            w_sleeves[s_name] = pw_s
                            pending_sleeves[s_name] = None
                            post_s = float(np.dot(pw_s, vwap_to_c[t]))
                            sleeve_net_today[s_name] = (pre_s + post_s) - to_s * tc_rate
                        else:
                            sleeve_net_today[s_name] = float(np.dot(w_s, cc_ret[t]))
                else:
                    turnover = 0.0
                    tc_cost = 0.0
                    gross_pnl = float(np.dot(w_full, cc_ret[t]))
                    realized_vec_sel = cc_ret[t, current_sel_idx]
                    for s_name in SLEEVE_NAMES:
                        sleeve_net_today[s_name] = float(np.dot(w_sleeves[s_name], cc_ret[t]))

                net_pnl = gross_pnl - tc_cost

                if should_record:
                    w_sel_now = w_full[current_sel_idx]
                    a_sel_now = (
                        current_alpha_sel
                        if current_alpha_sel is not None
                        else np.zeros(current_sel_idx.size, dtype=np.float64)
                    )
                    a_sel_1d = a_sel_now / max(1.0, float(bf_cfg.holding_horizon_days))
                    attr_1d = current_model.attribute_pnl_ex_post(
                        weights_panel=w_sel_now[None, :],
                        returns_panel=realized_vec_sel[None, :],
                        alpha_panel=a_sel_1d[None, :],
                        mode="gls",
                    )
                    attr_gap = gross_pnl - attr_1d.total_pnl
                    oos_rows.append(
                        {
                            "trade_date": date_str,
                            "rebalance_as_of": current_as_of_str,
                            "gross_pnl": gross_pnl,
                            "tc_cost": tc_cost,
                            "net_pnl": net_pnl,
                            "turnover": turnover,
                            "active_assets": int(current_active_ou_count),
                            "n_universe": int(current_sel_idx.size),
                            "n_factors": int(current_model.n_factors),
                            "factor_tilt_pnl": attr_1d.factor_tilt_pnl,
                            "idio_tilt_pnl": attr_1d.idio_tilt_pnl,
                            "factor_timing_pnl": attr_1d.factor_timing_pnl,
                            "idio_timing_pnl": attr_1d.idio_timing_pnl + attr_gap,
                            "net_pnl_ou_rev": sleeve_net_today["ou_rev"],
                            "net_pnl_tug_of_war": sleeve_net_today["tug_of_war"],
                            "net_pnl_etf_flow": sleeve_net_today["etf_flow"],
                            "net_pnl_peer_lead_lag": sleeve_net_today["peer_lead_lag"],
                        }
                    )

            # ------------------------------------------------------------------
            # 2. At Close_t on scheduled rebalance dates, refit causal Factor+RMT
            #    model, score cosine stability, evaluate 4 sleeves, and queue VWAP_{t+1}!
            # ------------------------------------------------------------------
            if step_i % reb_step != 0:
                continue

            sel_idx, raw_px_sel, mdv_sel = select_point_in_time_universe(
                as_of_idx=t,
                adj_close_mat=adj_close,
                raw_close_mat=raw_close,
                raw_dollar_vol_mat=raw_dvol,
                all_tickers=equities,
                prev_active_set=prev_active_set,
                factor_lookback_days=bf_cfg.factor_lookback_days,
                cfg=uni_cfg,
                has_raw_close_mat=has_raw_close,
            )
            if sel_idx.size < bf_cfg.min_universe_size:
                continue

            sel_tickers = [equities[i] for i in sel_idx]
            prev_active_set = set(sel_tickers)
            sectors_pit = resolve_point_in_time_sectors(
                sel_tickers, date_str, meta_df, min_sector_members=uni_cfg.min_sector_members
            )
            mcap_sel = mcap_mat[t, sel_idx]

            win_start = max(1, t + 1 - bf_cfg.factor_lookback_days)
            ret_win = cc_ret[win_start : t + 1, :][:, sel_idx]
            ov_win = overnight_ret[win_start : t + 1, :][:, sel_idx]
            in_win = intraday_ret[win_start : t + 1, :][:, sel_idx]
            fl_win = etf_flow_mat[win_start : t + 1, :][:, sel_idx]

            est = HybridStatArbFactorEstimator(
                factor_cov_half_life=bf_cfg.factor_cov_half_life,
                idio_var_half_life=bf_cfg.idio_var_half_life,
                holding_horizon=bf_cfg.holding_horizon_days,
                newey_west_lags=min(4, max(1, bf_cfg.holding_horizon_days // 2)),
                tracy_widom_sigma=2.0,
                filter_localized_glitches=True,
                idio_shrinkage=0.10,
                max_stat_factors=15,
            )
            raw_model = est.fit(
                ret_win,
                tickers=sel_tickers,
                market_caps=mcap_sel,
                sector_labels=sectors_pit,
            )
            diag = est.diagnostics_
            assert diag is not None

            prev_m = model_history[-1] if len(model_history) >= 1 else None
            lag4_m = model_history[-lag_4w_steps] if len(model_history) >= lag_4w_steps else None
            lag12_m = model_history[-lag_12w_steps] if len(model_history) >= lag_12w_steps else None
            lag26_m = model_history[-lag_26w_steps] if len(model_history) >= lag_26w_steps else None

            aligned_model, stab_rep = align_and_score_factors(
                curr_model=raw_model,
                prev_model=prev_m,
                as_of_date=date_str,
                lag_4w_model=lag4_m,
                lag_12w_model=lag12_m,
                lag_26w_model=lag26_m,
            )
            model_history.append(aligned_model)

            # Evaluate 4 orthogonalized sleeves + purged Empirical-Bayes combiner
            sig_bundle = combiner.evaluate_and_combine(
                as_of_idx=t,
                sel_idx=sel_idx,
                model=aligned_model,
                cc_ret_win=ret_win,
                overnight_ret_win=ov_win,
                intraday_ret_win=in_win,
                etf_dollar_flow_win=fl_win,
                mdv_63_sel=mdv_sel,
                exec_prices_mat=adj_vwap,
                stat_cfg=stat_cfg,
                queue_for_learning=True,
            )
            ou_diag = sig_bundle.ou_diagnostics
            idio_vol = np.sqrt(np.maximum(aligned_model.idio_var, 1e-12))
            scale_2w = sig_cfg.expected_return_ic_scale * idio_vol * np.sqrt(float(bf_cfg.holding_horizon_days))

            # Standalone Woodbury targets for each individual sleeve (benchmarking)
            for s_name in SLEEVE_NAMES:
                prev_ws = w_sleeves[s_name][sel_idx]
                if sig_bundle.sleeve_active[s_name]:
                    a_s = aligned_model.decompose_alpha(
                        scale_2w * sig_bundle.sleeve_orth_z[s_name], mode="gls"
                    ).alpha_orthogonal
                else:
                    a_s = np.zeros(sel_idx.size, dtype=np.float64)
                ws_target = _solve_constrained_woodbury_target(aligned_model, a_s, prev_ws, stat_cfg)
                next_ws = np.zeros(n_all, dtype=np.float64)
                next_ws[sel_idx] = ws_target
                pending_sleeves[s_name] = next_ws

            # Primary portfolio target (composite vs ou_only)
            prev_w_sel = w_full[sel_idx]
            if bf_cfg.signal_mode == "ou_only":
                if np.any(ou_diag.active_mask) and np.any(np.abs(ou_diag.expected_2w_return) > 1e-14):
                    alpha_orth = aligned_model.decompose_alpha(ou_diag.expected_2w_return, mode="gls").alpha_orthogonal
                else:
                    alpha_orth = np.zeros(sel_idx.size, dtype=np.float64)
            else:
                alpha_orth = sig_bundle.expected_2w_alpha_orth

            w_target_sel = _solve_constrained_woodbury_target(aligned_model, alpha_orth, prev_w_sel, stat_cfg)

            next_full = np.zeros(n_all, dtype=np.float64)
            next_full[sel_idx] = w_target_sel
            pending_target_w = next_full
            current_model = aligned_model
            current_sel_idx = sel_idx
            current_alpha_sel = alpha_orth
            current_as_of_str = date_str
            current_active_ou_count = int(np.sum(ou_diag.active_mask))

            if not should_record:
                continue

            stability_frames.append(stab_rep.per_factor_df)

            # Full correlation spectrum of active universe for Marchenko-Pastur visualization
            z_std = ret_win - np.mean(ret_win, axis=0, keepdims=True)
            vols_raw = np.maximum(np.std(z_std, axis=0), 1e-8)
            z_norm = z_std / vols_raw[None, :]
            corr_full = 0.5 * ((z_norm.T @ z_norm) / float(ret_win.shape[0]))
            corr_full = corr_full + corr_full.T
            np.fill_diagonal(corr_full, 1.0)
            eigs_asc, vecs_asc = np.linalg.eigh(corr_full)
            ord_desc = np.argsort(eigs_asc)[::-1]
            full_eigs = np.maximum(eigs_asc[ord_desc], 0.0)
            full_vecs = vecs_asc[:, ord_desc]
            full_ipr = np.maximum(np.sum(full_vecs ** 4, axis=0), 1e-18)
            full_neff = 1.0 / full_ipr

            total_eig_sum = max(1e-12, float(np.sum(full_eigs)))
            k_tot = aligned_model.n_factors
            explained_share = float(np.sum(full_eigs[: min(k_tot, full_eigs.size)]) / total_eig_sum)

            top_m = min(int(bf_cfg.top_spectrum_ranks), full_eigs.size)
            part_floor = max(2.25, 0.02 * sel_idx.size)
            for rk in range(top_m):
                ev = float(full_eigs[rk])
                ne = float(full_neff[rk])
                if ev > diag.mp_threshold:
                    rclass = "rmt_glitch" if ne < part_floor else "rmt_signal"
                else:
                    rclass = "rmt_bulk"
                spectrum_rows.append(
                    {
                        "as_of_date": date_str,
                        "rank": rk + 1,
                        "raw_eigenvalue": ev,
                        "variance_share": ev / total_eig_sum,
                        "ipr": float(full_ipr[rk]),
                        "effective_participation": ne,
                        "mp_threshold": float(diag.mp_threshold),
                        "regime_class": rclass,
                    }
                )

            sw = sig_bundle.sleeve_weights
            sic = sig_bundle.sleeve_trailing_ic
            snapshot_rows.append(
                {
                    "as_of_date": date_str,
                    "n_universe": int(sel_idx.size),
                    "n_factors_total": int(aligned_model.n_factors),
                    "n_factors_fund": int(diag.n_fundamental_factors),
                    "n_factors_rmt": int(diag.n_statistical_factors),
                    "n_glitches_filtered": int(diag.n_localized_glitches_filtered),
                    "t_raw": int(ret_win.shape[0]),
                    "q_eff_residual": float(diag.q_eff_residual),
                    "mp_sigma_noise_sq": float(diag.sigma_noise_sq),
                    "mp_threshold": float(diag.mp_threshold),
                    "top1_eigenvalue": float(full_eigs[0]),
                    "top1_var_share": float(full_eigs[0] / total_eig_sum),
                    "explained_var_share": explained_share,
                    "mean_fund_cosine": stab_rep.mean_fund_cosine,
                    "min_fund_cosine": stab_rep.min_fund_cosine,
                    "mean_rmt_matched_cosine": stab_rep.mean_rmt_matched_cosine,
                    "min_rmt_matched_cosine": stab_rep.min_rmt_matched_cosine,
                    "subspace_mean_cosine": stab_rep.subspace_mean_cosine,
                    "subspace_min_cosine": stab_rep.subspace_min_cosine,
                    "universe_jaccard": stab_rep.universe_jaccard,
                    "active_ou_names": int(current_active_ou_count),
                    "w_sleeve_ou_rev": sw["ou_rev"],
                    "w_sleeve_tug_of_war": sw["tug_of_war"],
                    "w_sleeve_etf_flow": sw["etf_flow"],
                    "w_sleeve_peer_lead_lag": sw["peer_lead_lag"],
                    "ic_sleeve_ou_rev": sic["ou_rev"],
                    "ic_sleeve_tug_of_war": sic["tug_of_war"],
                    "ic_sleeve_etf_flow": sic["etf_flow"],
                    "ic_sleeve_peer_lead_lag": sic["peer_lead_lag"],
                }
            )

            tot_asset_var = (
                np.sum((aligned_model.loadings @ aligned_model.factor_cov) * aligned_model.loadings, axis=1)
                + aligned_model.idio_var
            )
            asset_frames.append(
                pd.DataFrame(
                    {
                        "as_of_date": date_str,
                        "ticker": sel_tickers,
                        "sector": sectors_pit,
                        "raw_close": raw_px_sel,
                        "mdv_63": mdv_sel,
                        "market_cap": mcap_sel,
                        "idio_vol_daily": idio_vol,
                        "total_vol_daily": np.sqrt(np.maximum(tot_asset_var, 0.0)),
                        "ou_ar1_phi_bc": ou_diag.ar1_phi_bias_corrected,
                        "ou_half_life_days": np.where(
                            np.isfinite(ou_diag.half_life_days), ou_diag.half_life_days, np.nan
                        ),
                        "ou_dickey_fuller_tstat": ou_diag.dickey_fuller_tstat,
                        "ou_msr_10d": np.where(
                            np.isfinite(ou_diag.variance_ratio_h), ou_diag.variance_ratio_h, np.nan
                        ),
                        "ou_s_score": ou_diag.s_score,
                        "ou_active": ou_diag.active_mask,
                        "z_ou_rev": sig_bundle.sleeve_orth_z["ou_rev"],
                        "z_tug_of_war": sig_bundle.sleeve_orth_z["tug_of_war"],
                        "z_etf_flow": sig_bundle.sleeve_orth_z["etf_flow"],
                        "z_peer_lead_lag": sig_bundle.sleeve_orth_z["peer_lead_lag"],
                        "z_composite": sig_bundle.composite_orth_z,
                        "alpha_orth_2w": alpha_orth,
                        "target_weight": w_target_sel,
                    }
                )
            )

            if bf_cfg.store_loadings:
                n_s, k_f = aligned_model.loadings.shape
                loading_frames.append(
                    pd.DataFrame(
                        {
                            "as_of_date": date_str,
                            "ticker": np.repeat(np.asarray(sel_tickers, dtype=object), k_f),
                            "factor_name": np.tile(np.asarray(aligned_model.factor_names, dtype=object), n_s),
                            "loading": aligned_model.loadings.reshape(-1),
                        }
                    )
                )

        # Persist all 6 derived tables atomically into datalake/derived/factor_models/model_id={id}/
        if clear_existing and not incremental:
            model_dir = lake.derived_root / "factor_models" / f"model_id={bf_cfg.model_id}"
            if model_dir.is_dir():
                for old_pq in sorted(model_dir.rglob("*.parquet")):
                    old_pq.unlink(missing_ok=True)

        snap_df = pd.DataFrame(snapshot_rows)
        spec_df = pd.DataFrame(spectrum_rows)
        stab_df = pd.concat(stability_frames, ignore_index=True) if stability_frames else pd.DataFrame()
        load_df = pd.concat(loading_frames, ignore_index=True) if loading_frames else pd.DataFrame()
        asset_df = pd.concat(asset_frames, ignore_index=True) if asset_frames else pd.DataFrame()
        oos_df = pd.DataFrame(oos_rows)

        lake.write_derived_factor_table(bf_cfg.model_id, "snapshots", snap_df)
        lake.write_derived_factor_table(bf_cfg.model_id, "eigen_spectrum", spec_df)
        lake.write_derived_factor_table(bf_cfg.model_id, "factor_stability", stab_df)
        if not load_df.empty:
            lake.write_derived_factor_table(bf_cfg.model_id, "factor_loadings", load_df)
        lake.write_derived_factor_table(bf_cfg.model_id, "asset_diagnostics", asset_df)
        lake.write_derived_factor_table(bf_cfg.model_id, "oos_performance", oos_df)

        # Read full persisted tables for unified KPI summary (covers incremental runs cleanly)
        full_snap_df = lake.read_derived_factor_table(bf_cfg.model_id, "snapshots")
        full_oos_df = lake.read_derived_factor_table(bf_cfg.model_id, "oos_performance")

        elapsed = time.perf_counter() - t0
        summary: dict[str, object] = {
            "model_id": bf_cfg.model_id,
            "mode": "incremental_append" if (incremental and write_cutoff_date is not None) else "full_backfill",
            "signal_mode": bf_cfg.signal_mode,
            "lake_root": str(lake.root),
            "derived_path": str(lake.derived_root / "factor_models" / f"model_id={bf_cfg.model_id}"),
            "n_snapshots_written": int(len(snap_df)),
            "n_snapshots": int(len(full_snap_df)),
            "n_oos_days": int(len(full_oos_df)),
            "first_snapshot": str(full_snap_df["as_of_date"].min()) if not full_snap_df.empty else None,
            "last_snapshot": str(full_snap_df["as_of_date"].max()) if not full_snap_df.empty else None,
            "mean_universe_size": round(float(full_snap_df["n_universe"].mean()), 1) if not full_snap_df.empty else 0.0,
            "max_universe_size": int(full_snap_df["n_universe"].max()) if not full_snap_df.empty else 0,
            "mean_factors_total": round(float(full_snap_df["n_factors_total"].mean()), 2) if not full_snap_df.empty else 0.0,
            "mean_fund_cosine": round(float(full_snap_df["mean_fund_cosine"].dropna().mean()), 4) if not full_snap_df.empty else np.nan,
            "mean_rmt_matched_cosine": round(float(full_snap_df["mean_rmt_matched_cosine"].dropna().mean()), 4) if not full_snap_df.empty else np.nan,
            "mean_subspace_cosine": round(float(full_snap_df["subspace_mean_cosine"].dropna().mean()), 4) if not full_snap_df.empty else np.nan,
            "elapsed_sec": round(elapsed, 2),
        }

        if len(full_oos_df) >= 15:
            g_arr = full_oos_df["gross_pnl"].to_numpy(dtype=np.float64)
            n_arr = full_oos_df["net_pnl"].to_numpy(dtype=np.float64)
            g_sr = float(np.sqrt(252.0) * np.mean(g_arr) / max(np.std(g_arr, ddof=1), 1e-16))
            n_sr = float(np.sqrt(252.0) * np.mean(n_arr) / max(np.std(n_arr, ddof=1), 1e-16))
            hac = newey_west_tstat(n_arr, holding_horizon_bars=bf_cfg.holding_horizon_days)
            n_trials = sig_cfg.n_precommitted_trials if bf_cfg.signal_mode == "composite" else 1
            dsr = deflated_sharpe_ratio(n_arr, n_trials=n_trials)
            tot_to = float(np.sum(full_oos_df["turnover"]))
            breakeven_bps = (float(np.sum(g_arr)) / tot_to * 1e4) if tot_to > 1e-12 else 0.0

            sleeve_sharpes: dict[str, float] = {}
            for s_name in SLEEVE_NAMES:
                col_s = f"net_pnl_{s_name}"
                if col_s in full_oos_df.columns:
                    arr_s = full_oos_df[col_s].dropna().to_numpy(dtype=np.float64)
                    if arr_s.size >= 15 and float(np.std(arr_s, ddof=1)) > 1e-16:
                        sleeve_sharpes[s_name] = round(
                            float(np.sqrt(252.0) * np.mean(arr_s) / np.std(arr_s, ddof=1)), 3
                        )

            summary.update(
                {
                    "gross_sharpe_vwap_t1": round(g_sr, 3),
                    "net_sharpe_vwap_t1": round(n_sr, 3),
                    "breakeven_half_spread_bps": round(breakeven_bps, 2),
                    "nw_hac_tstat": round(hac.t_stat, 3),
                    "nw_hac_pvalue": round(hac.p_value_two_sided, 4),
                    "deflated_sharpe_prob": round(dsr.deflated_sharpe_prob, 4),
                    "n_trials_dsr": int(n_trials),
                    "sleeve_net_sharpes_vwap_t1": sleeve_sharpes,
                    "cum_gross_pnl": round(float(np.sum(g_arr)), 4),
                    "cum_net_pnl": round(float(np.sum(n_arr)), 4),
                    "cum_idio_tilt_pnl": round(float(full_oos_df["idio_tilt_pnl"].sum()), 4),
                    "cum_factor_tilt_pnl": round(float(full_oos_df["factor_tilt_pnl"].sum()), 4),
                    "cum_factor_timing_pnl": round(float(full_oos_df["factor_timing_pnl"].sum()), 4),
                    "cum_idio_timing_pnl": round(float(full_oos_df["idio_timing_pnl"].sum()), 4),
                }
            )
        return summary


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    storage_cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Run causal HRT+RMT historical or incremental factor, stability & multi-signal backfill."
    )
    parser.add_argument("--lake-dir", default=str(storage_cfg.datalake_dir), help="Parquet DataLake root")
    parser.add_argument("--model-id", default="hrt_hybrid_2w", help="Derived factor model identifier")
    parser.add_argument("--start", default="2020-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument("--rebalance-days", type=int, default=5, help="Rebalance cadence in trading days")
    parser.add_argument("--horizon-days", type=int, default=10, help="Target holding horizon (10 = 2 weeks)")
    parser.add_argument("--lookback-days", type=int, default=252, help="Trailing factor estimation window")
    parser.add_argument("--entry-mdv", type=float, default=15_000_000.0, help="Entry 63d median dollar volume ($)")
    parser.add_argument("--stay-mdv", type=float, default=10_000_000.0, help="Stay 63d median dollar volume ($)")
    parser.add_argument("--min-price", type=float, default=5.0, help="Minimum raw unadjusted price ($)")
    parser.add_argument(
        "--signal-mode",
        choices=["composite", "ou_only"],
        default="composite",
        help="Multi-signal purged composite vs baseline pure OU reversal",
    )
    parser.add_argument("--incremental", action="store_true", help="Warm-start and append only new dates/snapshots")
    parser.add_argument("--clear-existing", action="store_true", help="Purge prior model_id Parquet partitions before full rebuild")
    args = parser.parse_args()

    bf_cfg = FactorBackfillConfig(
        model_id=args.model_id,
        start_date=args.start,
        end_date=args.end,
        rebalance_every_days=args.rebalance_days,
        holding_horizon_days=args.horizon_days,
        factor_lookback_days=args.lookback_days,
        signal_mode=args.signal_mode,
    )
    uni_cfg = UniverseFilterConfig(
        min_raw_price=args.min_price,
        entry_mdv_dollars=args.entry_mdv,
        stay_mdv_dollars=args.stay_mdv,
    )
    summary = run_factor_backfill(
        lake_dir=args.lake_dir,
        bf_cfg=bf_cfg,
        uni_cfg=uni_cfg,
        incremental=args.incremental,
        clear_existing=args.clear_existing,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
