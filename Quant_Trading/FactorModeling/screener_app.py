"""Live Dark-Mode 2-Week Factor Screener, Trade Blotter & Observatory Server.

Listens continuously to the Parquet DataLake (``<datalake>/derived/factor_models/``)
for newly written factor snapshots or OOS updates (e.g. from the scheduled weekday
``QuantTrading_FactorModelPipeline`` job), invalidates its cache on change, and pushes
real-time Server-Sent Events (``/api/events``) to connected browser clients.

Provides:
  - Concentrated **2-Week (H = 10 Trading Days) Trade Blotter** capped to user-chosen
    Max Longs / Max Shorts (default 10L / 10S) with exact dollar sizing, share counts,
    2-week expected alpha (bps), 2-week implied volatility, and plain-English factor
    driver badges for every recommended position.
  - Per-ticker **Stage-1 Fundamental & Stage-2 RMT Factor Loading Drill-Down**
    (``/api/ticker/{ticker}``) pulled directly from ``factor_loadings`` Parquet.
  - Full interactive **Universe Screener** (filter by sector, liquidity, signal sleeve,
    or ticker search) and **Observatory Charts** (``$1.00`` geometric compounding,
    dynamic beta trajectory, cosine stability, and RMT eigenvalue spectrum).
  - Offline **Dark-Mode Static Export** (``export_static_screener_html``) so the same
    dark-mode screener UI also works standalone as ``dashboard.html``.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from sklearn import metrics as sk_metrics

from Clustering.DBSCAN import (
    classical_mds_2d,
    cluster_correlation_matrix,
    procrustes_align_2d,
)
from configLoader import StorageConfig
from FactorModeling.validation import deflated_sharpe_ratio, newey_west_tstat
from ReferentialData.dataLake import DataLake

logger = logging.getLogger(__name__)

FUNDAMENTAL_SLEEVE_LABELS: dict[str, str] = {
    "accrual_conservatism": "Accrual Conservatism",
    "quality_value": "Quality-Value",
    "sue_pead": "SUE/SUR PEAD",
    "earnings_peer_lead_lag": "Peer Earnings Lead-Lag",
}

STATARB_SLEEVE_LABELS: dict[str, str] = {
    "ou_rev": "OU Reversal",
    "tug_of_war": "Overnight/Intraday ToW",
    "etf_flow": "ETF Flow Reversion",
    "peer_lead_lag": "Subspace Peer Lead-Lag",
}

SIGNAL_GLOSSARY: dict[str, dict[str, str]] = {
    "accrual_conservatism": {
        "title": "Accrual Conservatism (Cash Conversion)",
        "formula": "(Operating Cash Flow - Net Income) / Total Assets - YoY Asset Growth",
        "meaning": "Favors companies whose reported earnings are backed by real cash flow and disciplined balance-sheet growth, avoiding aggressive accounting accruals or empire-building expansion. Historically our strongest & most rotation-resilient fundamental sleeve (+0.50 Net Sharpe).",
    },
    "quality_value": {
        "title": "Quality-Value (Cash Yield + Profitability)",
        "formula": "Within-industry OCF/EV + Operating Income/EV + Gross Profit/Assets - Net Debt/Assets",
        "meaning": "Targets cash-generative, high-gross-margin businesses trading cheaply relative to enterprise value within their own industry, while avoiding high-leverage value traps. Improved during factor-rotation shocks (+0.26 full SR, ΔSR +0.38 in rotations).",
    },
    "sue_pead": {
        "title": "SUE / SUR PEAD (Post-Earnings Announcement Drift)",
        "formula": "YoY Single-Quarter Earnings Surprise (SUE) + Revenue Surprise (SUR) × Filing Freshness",
        "meaning": "Captures sluggish analyst/investor updating after upside earnings and revenue surprises. Caveat: triggered on SEC 10-Q/10-K filing dates (which lag 8-K press releases by 1–3 weeks), so it can mean-revert; you can dial its weight to 0% in the Manual Studio.",
    },
    "earnings_peer_lead_lag": {
        "title": "Peer Earnings Lead-Lag (Spillover)",
        "formula": "Fresh SUE/SUR of early-reporting factor-cosine peers projected onto pre-announcement peers",
        "meaning": "Uses early earnings reporters in a stock's economic peer cluster to forecast demand/margin surprises for similar companies that have not yet filed this quarter.",
    },
    "ou_rev": {
        "title": "OU Reversal (Stationarity-Gated Mean Reversion)",
        "formula": "Ornstein-Uhlenbeck residual z-score gated by half-life 2.5–25d & Dickey-Fuller t <= -2.2",
        "meaning": "Buys stocks whose factor-stripped residual price has temporarily dislocated below equilibrium and passes strict statistical stationarity tests.",
    },
    "tug_of_war": {
        "title": "Overnight vs. Intraday Tug-of-War",
        "formula": "20-day EWMA of factor-stripped Overnight Returns minus Intraday Returns",
        "meaning": "Separates institutional overnight news accumulation (continuation) from impatient intraday retail overreaction (reversal) over a 2-week horizon.",
    },
    "etf_flow": {
        "title": "ETF Flow Reversion (AP Basket Pressure)",
        "formula": "-1 × Lagged ETF Creation/Redemption Dollar Flows / 63d Median Dollar Volume",
        "meaning": "Trades contrarian against non-fundamental mechanical ETF basket buying/selling pressure once custodian flow data becomes public.",
    },
    "peer_lead_lag": {
        "title": "Subspace Peer Lead-Lag (Price Diffusion)",
        "formula": "10-day return of top-15 risk-weighted factor-loading cosine neighbors (zero self-weight)",
        "meaning": "Captures slow cross-stock price diffusion across tightly linked economic sub-industries.",
    },
}

MANUAL_ROTATION_FACTORS: tuple[dict[str, str], ...] = (
    {"key": "STYLE_VALUE", "label": "Value (B/M, Cash Yield)", "hint": "Slide negative to rotate OUT of Value"},
    {"key": "STYLE_PROFITABILITY", "label": "Profitability / Quality", "hint": "Slide negative if junk/low-quality rallies"},
    {"key": "STYLE_MOM_MED", "label": "Momentum (6M ex-2W)", "hint": "Slide negative to avoid Momentum crashes"},
    {"key": "STYLE_VOL_21D", "label": "High Volatility / Beta", "hint": "Slide negative to rotate into defensive low-vol"},
    {"key": "STYLE_LOG_SIZE", "label": "Mega-Cap Size", "hint": "Slide negative to lean toward Mid-Caps"},
    {"key": "STYLE_LEVERAGE", "label": "Balance-Sheet Leverage", "hint": "Slide negative to avoid debt-heavy names"},
)


def _sf(val: object, digits: int = 4) -> Optional[float]:
    try:
        f = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not np.isfinite(f):
        return None
    return round(f, digits)


def _compute_2w_exit_dates(
    as_of_date: str,
    entry_time_et: str = "09:40 ET",
    exit_time_et: str = "15:40 ET",
    hold_calendar_days: int = 10,
) -> tuple[str, str, str, str]:
    """Compute next-session entry (T+1 at 09:40 ET) and exit eligible after ``hold_calendar_days`` calendar days (15:40 ET)."""
    try:
        bdays = pd.bdate_range(start=pd.Timestamp(as_of_date), periods=3)
        exec_ts = bdays[1]
        raw_exit_ts = exec_ts + pd.Timedelta(days=int(hold_calendar_days))
        # If 10 calendar days lands on a weekend, snap to the next business day
        exit_ts = pd.bdate_range(start=raw_exit_ts, periods=1)[0]
        exec_dt = exec_ts.strftime("%Y-%m-%d")
        exit_dt = exit_ts.strftime("%Y-%m-%d")
        return exec_dt, exit_dt, f"{exec_dt} {entry_time_et}", f"{exit_dt} {exit_time_et}"
    except Exception:
        return as_of_date, as_of_date, f"{as_of_date} {entry_time_et}", f"{as_of_date} {exit_time_et}"


def _scan_derived_fingerprint(lake_dir: Path) -> str:
    """Fast mtime+size signature across derived factor_models Parquet partitions."""
    fm_root = lake_dir / "derived" / "factor_models"
    if not fm_root.is_dir():
        return "empty"
    parts: list[str] = []
    for model_dir in sorted(fm_root.iterdir()):
        if not (model_dir.is_dir() and model_dir.name.startswith("model_id=")):
            continue
        for tbl in ("snapshots", "oos_performance", "asset_diagnostics"):
            tbl_dir = model_dir / tbl
            if not tbl_dir.is_dir():
                continue
            yr_dirs = sorted(d for d in tbl_dir.iterdir() if d.is_dir() and d.name.startswith("year="))
            # Stat latest 2 year partitions per table (fast even over SMB!)
            for yd in yr_dirs[-2:]:
                pq = yd / "part.parquet"
                if pq.is_file():
                    st = pq.stat()
                    parts.append(f"{model_dir.name}/{tbl}/{yd.name}:{st.st_size}:{int(st.st_mtime)}")
    return "|".join(parts) if parts else "empty"


class DataLakeScreenerStore:
    """Thread-safe cached DataLake reader with background Parquet file-change listener."""

    def __init__(self, lake_dir: str | Path, poll_interval_sec: float = 5.0) -> None:
        self.lake_dir = Path(lake_dir)
        self.poll_interval_sec = max(1.0, float(poll_interval_sec))
        self._lock = threading.RLock()
        self._cache: dict[str, Any] = {}
        self._fingerprint: str = _scan_derived_fingerprint(self.lake_dir)
        self.data_version: int = 1
        self.last_change_utc: str = dt.datetime.now(dt.timezone.utc).isoformat()
        self._stop_evt = threading.Event()
        self._watcher_thread: Optional[threading.Thread] = None
        self._listeners: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = []

    def start_watching(self) -> None:
        if self._watcher_thread is not None and self._watcher_thread.is_alive():
            return
        self._stop_evt.clear()
        self._watcher_thread = threading.Thread(
            target=self._watch_loop, name="DataLakeScreenerWatcher", daemon=True
        )
        self._watcher_thread.start()
        logger.info("DataLake watcher listening on %s (poll=%.1fs)", self.lake_dir, self.poll_interval_sec)

    def stop_watching(self) -> None:
        self._stop_evt.set()
        if self._watcher_thread is not None:
            self._watcher_thread.join(timeout=2.0)

    def _watch_loop(self) -> None:
        while not self._stop_evt.wait(self.poll_interval_sec):
            try:
                fp = _scan_derived_fingerprint(self.lake_dir)
                if fp != self._fingerprint:
                    self._on_data_changed(fp, reason="datalake_parquet_updated")
            except Exception as exc:
                logger.warning("DataLake watcher poll error: %s", exc)

    def _on_data_changed(self, new_fp: str, reason: str) -> dict[str, Any]:
        with self._lock:
            self._fingerprint = new_fp
            self._cache.clear()
            self.data_version += 1
            self.last_change_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            event = {
                "event": "data_updated",
                "reason": reason,
                "data_version": self.data_version,
                "last_change_utc": self.last_change_utc,
            }
            listeners_snap = list(self._listeners)

        for loop, q in listeners_snap:
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception:
                pass
        logger.info("DataLake update detected (%s) -> version=%d", reason, self.data_version)
        return event

    def force_refresh(self) -> dict[str, Any]:
        fp = _scan_derived_fingerprint(self.lake_dir)
        return self._on_data_changed(fp, reason="manual_refresh")

    def register_sse_queue(
        self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue[dict[str, Any]]
    ) -> None:
        with self._lock:
            self._listeners.append((loop, q))

    def unregister_sse_queue(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._listeners = [(lp, qq) for lp, qq in self._listeners if qq is not q]

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            cached = self._cache.get("_models_list")
            if cached is not None:
                return cached

        models_out: list[dict[str, Any]] = []
        with DataLake(self.lake_dir) as lake:
            m_ids = lake.list_derived_factor_models()
            for mid in m_ids:
                snaps = lake.read_derived_factor_table(mid, "snapshots")
                if snaps.empty:
                    continue
                snaps = snaps.sort_values("as_of_date")
                is_fund = "beta_target" in snaps.columns
                models_out.append(
                    {
                        "model_id": mid,
                        "kind": "fundamental_active_ext" if is_fund else "stat_arb_price_flow",
                        "label": (
                            "Fundamental L/S + Dynamic Beta Active Extension"
                            if is_fund
                            else "Price & Flow Multi-Signal Stat-Arb (2W)"
                        ),
                        "first_date": str(snaps["as_of_date"].iloc[0]),
                        "last_date": str(snaps["as_of_date"].iloc[-1]),
                        "n_snapshots": int(len(snaps)),
                        "latest_universe": int(snaps["n_universe"].iloc[-1]),
                        "latest_beta_target": _sf(snaps["beta_target"].iloc[-1], 3) if is_fund else 0.0,
                    }
                )
        # Prefer hrt_fundamental_ls_ext first when present
        models_out.sort(key=lambda m: (0 if m["model_id"] == "hrt_fundamental_ls_ext" else 1, m["model_id"]))
        with self._lock:
            self._cache["_models_list"] = models_out
        return models_out

    def _get_table(self, model_id: str, table: str) -> pd.DataFrame:
        key = f"tbl:{model_id}:{table}"
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        with DataLake(self.lake_dir) as lake:
            df = lake.read_derived_factor_table(model_id, table)
        with self._lock:
            self._cache[key] = df
        return df

    def _get_date_assets(self, model_id: str, as_of_date: str) -> pd.DataFrame:
        key = f"assets:{model_id}:{as_of_date}"
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        with DataLake(self.lake_dir) as lake:
            df = lake.read_derived_factor_table(
                model_id, "asset_diagnostics", start=as_of_date, end=as_of_date
            )
        with self._lock:
            # Cap cached dates to keep memory tidy
            if len(self._cache) > 64:
                for old_k in [k for k in self._cache if k.startswith(("assets:", "loadings:"))][:24]:
                    self._cache.pop(old_k, None)
            self._cache[key] = df
        return df

    def _get_date_loadings(
        self, model_id: str, as_of_date: str, tickers: Optional[list[str]] = None
    ) -> pd.DataFrame:
        key = f"loadings:{model_id}:{as_of_date}"
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            if tickers:
                up = {t.strip().upper() for t in tickers}
                return cached[cached["ticker"].isin(up)]
            return cached

        with DataLake(self.lake_dir) as lake:
            # Query only requested tickers when small; otherwise cache date slice
            if tickers and len(tickers) <= 40:
                return lake.read_derived_factor_table(
                    model_id, "factor_loadings", start=as_of_date, end=as_of_date, tickers=tickers
                )
            df = lake.read_derived_factor_table(
                model_id, "factor_loadings", start=as_of_date, end=as_of_date
            )
        with self._lock:
            self._cache[key] = df
        if tickers:
            up = {t.strip().upper() for t in tickers}
            return df[df["ticker"].isin(up)]
        return df

    def _get_trailing_bar_pivots(
        self, as_of_date: str, lookback_cal_days: int = 410
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load cached adjusted daily (open, close) pivots strictly <= as_of_date."""
        key = f"bars_piv:{as_of_date}:{lookback_cal_days}"
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached

        end_ts = pd.Timestamp(as_of_date)
        start_str = (end_ts - pd.Timedelta(days=int(lookback_cal_days))).strftime("%Y-%m-%d")
        try:
            with DataLake(self.lake_dir) as lake:
                bars = lake.read_bars(start=start_str, end=as_of_date, timespan="day", adjusted=True)
        except Exception:
            bars = pd.DataFrame()

        if bars.empty:
            empty = (pd.DataFrame(), pd.DataFrame())
            with self._lock:
                self._cache[key] = empty
            return empty

        bars = bars.copy()
        bars["date"] = (
            pd.to_datetime(bars["ts"], utc=True)
            .dt.tz_convert("America/New_York")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        bars = bars[bars["date"] <= end_ts]
        close_piv = bars.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
        open_piv = (
            bars.pivot_table(index="date", columns="ticker", values="open", aggfunc="last")
            .reindex(index=close_piv.index, columns=close_piv.columns)
            .fillna(close_piv)
        )
        res = (open_piv, close_piv)
        with self._lock:
            if len(self._cache) > 64:
                for old_k in [k for k in self._cache if k.startswith("bars_piv:")][:8]:
                    self._cache.pop(old_k, None)
            self._cache[key] = res
        return res

    def _get_2w_tail_risk_map(self, as_of_date: str) -> dict[str, dict[str, float]]:
        """Vectorized causal 2-week (10d) empirical upside P90 & downside CVaR95 map per ticker."""
        key = f"tail2w:{as_of_date}"
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return cached

        _, close_piv = self._get_trailing_bar_pivots(as_of_date, lookback_cal_days=410)
        out: dict[str, dict[str, float]] = {}
        if close_piv.empty or len(close_piv) < 25:
            with self._lock:
                self._cache[key] = out
            return out

        sub = close_piv.iloc[-min(265, len(close_piv)) :]
        px = sub.to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            r10 = (px[10:] / px[:-10]) - 1.0
        r10 = np.where(np.isfinite(r10) & (np.abs(r10) <= 1.50), r10, np.nan)

        cols = list(sub.columns)
        for j, tk in enumerate(cols):
            col_r = r10[:, j]
            fin = col_r[np.isfinite(col_r)]
            if fin.size < 20:
                continue
            p90 = float(np.percentile(fin, 90))
            p10 = float(np.percentile(fin, 10))
            k5 = max(1, int(np.ceil(0.05 * fin.size)))
            s_asc = np.sort(fin)
            cvar_dn = float(-np.mean(s_asc[:k5]))
            cvar_up = float(np.mean(s_asc[-k5:]))
            out[str(tk).upper()] = {
                "p90": p90,
                "p10": p10,
                "cvar_dn": max(0.0, cvar_dn),
                "cvar_up": max(0.0, cvar_up),
                "max_dn": max(0.0, float(-s_asc[0])),
                "max_up": max(0.0, float(s_asc[-1])),
            }

        with self._lock:
            self._cache[key] = out
        return out

    def resolve_as_of_date(self, model_id: str, requested_date: Optional[str]) -> tuple[str, pd.DataFrame]:
        snaps = self._get_table(model_id, "snapshots")
        if snaps.empty:
            raise HTTPException(status_code=404, detail=f"No derived snapshots found for model_id={model_id!r}.")
        snaps = snaps.sort_values("as_of_date").reset_index(drop=True)
        dates = snaps["as_of_date"].astype(str).tolist()
        if not requested_date or requested_date.strip().lower() == "latest":
            return dates[-1], snaps
        req = requested_date.strip()[:10]
        if req in set(dates):
            return req, snaps
        # Nearest prior available snapshot
        prior = [d for d in dates if d <= req]
        return (prior[-1] if prior else dates[-1]), snaps

    def _compute_adjusted_conviction(
        self,
        model_id: str,
        as_of_date: str,
        work: pd.DataFrame,
        snap_row: pd.Series,
        sleeve_labels: dict[str, str],
        sleeve_focus: str = "composite",
        sleeve_weights_override: Optional[dict[str, float]] = None,
        factor_tilts_override: Optional[dict[str, float]] = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Compute per-stock conviction z-score incorporating manual sleeve weights & factor rotation overrides."""
        focus_clean = (sleeve_focus or "composite").strip().lower()
        eff_weights: dict[str, float] = {}

        if sleeve_weights_override:
            raw_sum = sum(max(0.0, float(sleeve_weights_override.get(sk, 0.0))) for sk in sleeve_labels)
            if raw_sum > 1e-8:
                for sk in sleeve_labels:
                    eff_weights[sk] = max(0.0, float(sleeve_weights_override.get(sk, 0.0))) / raw_sum
            else:
                eq = 1.0 / max(1, len(sleeve_labels))
                eff_weights = {sk: eq for sk in sleeve_labels}
            z_vec = np.zeros(len(work), dtype=np.float64)
            for sk, w_s in eff_weights.items():
                col = f"z_{sk}"
                if w_s > 0.0 and col in work.columns:
                    z_vec += w_s * pd.to_numeric(work[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            sd = float(np.std(z_vec))
            if sd > 1e-8:
                z_vec = (z_vec - float(np.mean(z_vec))) / sd
        elif focus_clean != "composite" and f"z_{focus_clean}" in work.columns:
            z_vec = pd.to_numeric(work[f"z_{focus_clean}"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            for sk in sleeve_labels:
                eff_weights[sk] = 1.0 if sk == focus_clean else 0.0
        else:
            if "z_composite" in work.columns:
                z_vec = pd.to_numeric(work["z_composite"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            else:
                z_vec = (
                    pd.to_numeric(work["alpha_orth_2w"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                    / np.maximum(
                        pd.to_numeric(work["idio_vol_daily"], errors="coerce").fillna(0.015).to_numpy(dtype=np.float64)
                        * np.sqrt(10.0),
                        1e-4,
                    )
                )
            for sk in sleeve_labels:
                wcol = f"w_sleeve_{sk}"
                eff_weights[sk] = round(float(snap_row[wcol]), 3) if (wcol in snap_row and pd.notna(snap_row[wcol])) else round(1.0 / max(1, len(sleeve_labels)), 3)

        # Apply manual factor rotation overrides: z_adj = z + sum_f theta_f * B_{i,f}
        active_tilts = {k: float(v) for k, v in (factor_tilts_override or {}).items() if abs(float(v)) > 1e-4}
        if active_tilts:
            load_df = self._get_date_loadings(model_id, as_of_date)
            if not load_df.empty:
                sub_l = load_df[load_df["factor_name"].isin(active_tilts.keys())]
                if not sub_l.empty:
                    piv = sub_l.pivot_table(index="ticker", columns="factor_name", values="loading", aggfunc="last")
                    tk_list = work["ticker"].astype(str).str.upper().tolist()
                    adj = np.zeros(len(work), dtype=np.float64)
                    for f_name, theta in active_tilts.items():
                        if f_name in piv.columns:
                            f_map = piv[f_name].to_dict()
                            adj += theta * np.array([float(f_map.get(t, 0.0) or 0.0) for t in tk_list], dtype=np.float64)
                    z_vec = z_vec + adj
                    sd2 = float(np.std(z_vec))
                    if sd2 > 1e-8:
                        z_vec = (z_vec - float(np.mean(z_vec))) / sd2

        z_vec = z_vec * np.where(pd.to_numeric(work["raw_close"], errors="coerce").fillna(0.0).to_numpy() >= 5.0, 1.0, 0.0)
        return z_vec, {k: round(v, 3) for k, v in eff_weights.items()}

    def build_screener_response(
        self,
        model_id: str,
        as_of_date: Optional[str] = None,
        max_positions: int = 20,
        max_adds: int = 5,
        min_hold_days: int = 10,
        entry_z_threshold: float = 0.85,
        capital: float = 100_000.0,
        mode: str = "dynamic_beta_cash",
        max_per_sector: int = 4,
        min_mdv_m: float = 15.0,
        max_tail_risk_pct: float = 100.0,
        sector: str = "ALL",
        search: str = "",
        sleeve_focus: str = "composite",
        sleeve_weights_override: Optional[dict[str, float]] = None,
        factor_tilts_override: Optional[dict[str, float]] = None,
        entry_time_et: str = "09:40 ET",
        exit_time_et: str = "15:40 ET",
    ) -> dict[str, Any]:
        """Build the Long-Only Rolling 2-Week Cohort Book (zero margin, max 20 positions, <=5 adds/rebalance)."""
        resolved_date, snaps = self.resolve_as_of_date(model_id, as_of_date)
        all_dates = snaps["as_of_date"].astype(str).tolist()
        pos_idx = all_dates.index(resolved_date)
        is_fund = "beta_target" in snaps.columns
        sleeve_labels = FUNDAMENTAL_SLEEVE_LABELS if is_fund else STATARB_SLEEVE_LABELS

        # Walk causally across up to 8 trailing snapshots (~8 weeks) to construct genuine staggered 2-week cohorts
        warm_start = max(0, pos_idx - 7)
        sim_dates = all_dates[warm_start : pos_idx + 1]

        max_pos = max(1, min(30, int(max_positions)))
        max_add_cap = max(1, min(15, int(max_adds)))
        min_hold = max(1, int(min_hold_days))
        sec_upper = (sector or "ALL").strip()
        sec_cap = 99 if (sec_upper and sec_upper.upper() != "ALL") else max(1, int(max_per_sector))

        # Held book state: ticker -> {entry_date, entry_px, entry_z, shares_held, entry_cost_usd, ...}
        # Frozen-share rule: shares_held is fixed on entry_date and NEVER rebalanced during the 2-week hold!
        held_book: dict[str, dict[str, Any]] = {}
        today_exits: list[dict[str, Any]] = []
        today_new_adds: set[str] = set()
        final_work: Optional[pd.DataFrame] = None
        final_snap_row: Optional[pd.Series] = None
        final_eff_weights: dict[str, float] = {}
        qualifying_count_today = 0
        eff_mode = mode if mode in ("dynamic_beta_cash", "fully_invested") else "dynamic_beta_cash"

        for step_d in sim_dates:
            s_row = snaps[snaps["as_of_date"].astype(str) == step_d].iloc[-1]
            a_df = self._get_date_assets(model_id, step_d)
            if a_df.empty:
                continue
            step_beta_tgt = float(s_row["beta_target"]) if is_fund and pd.notna(s_row.get("beta_target")) else 0.90
            step_target_inv = float(np.clip(step_beta_tgt, 0.25, 1.00)) if eff_mode == "dynamic_beta_cash" else 1.00
            # Strict max_add / max_book deployment cap: each slot <= (capital * step_target_inv) / max_pos <= capital / max_pos
            step_slot_budget = (float(capital) * step_target_inv) / float(max_pos)
            w_df = a_df.copy()
            w_df["ticker"] = w_df["ticker"].astype(str).str.strip().str.upper()
            w_df["sector"] = w_df["sector"].fillna("Other").astype(str)
            w_df["mdv_m"] = pd.to_numeric(w_df["mdv_63"], errors="coerce").fillna(0.0) / 1e6
            w_df["raw_close"] = pd.to_numeric(w_df["raw_close"], errors="coerce").fillna(0.0)
            w_df["idio_vol_daily"] = pd.to_numeric(w_df["idio_vol_daily"], errors="coerce").fillna(0.015)
            w_df["total_vol_daily"] = pd.to_numeric(w_df["total_vol_daily"], errors="coerce").fillna(0.02)
            w_df["alpha_orth_2w"] = pd.to_numeric(w_df["alpha_orth_2w"], errors="coerce").fillna(0.0)
            w_df["market_beta"] = (
                pd.to_numeric(w_df["market_beta"], errors="coerce").fillna(1.0)
                if "market_beta" in w_df.columns
                else 1.0
            )

            z_adj, eff_w = self._compute_adjusted_conviction(
                model_id=model_id,
                as_of_date=step_d,
                work=w_df,
                snap_row=s_row,
                sleeve_labels=sleeve_labels,
                sleeve_focus=sleeve_focus,
                sleeve_weights_override=sleeve_weights_override,
                factor_tilts_override=factor_tilts_override,
            )
            w_df["_conv_2w"] = z_adj

            # Tail risk (only needed on final date or when tail cap filter is active)
            is_final = step_d == resolved_date
            if is_final or float(max_tail_risk_pct) < 99.5:
                tail_map = self._get_2w_tail_risk_map(step_d)
                up_a = np.zeros(len(w_df), dtype=np.float64)
                dn_a = np.zeros(len(w_df), dtype=np.float64)
                ma_a = np.zeros(len(w_df), dtype=np.float64)
                for ii, (tk_u, tv_d) in enumerate(
                    zip(w_df["ticker"].tolist(), w_df["total_vol_daily"].to_numpy(dtype=np.float64))
                ):
                    tm = tail_map.get(tk_u)
                    tv2 = float(tv_d) * np.sqrt(10.0)
                    if tm is not None:
                        up_a[ii] = max(0.0, tm["p90"] * 100.0)
                        dn_a[ii] = tm["cvar_dn"] * 100.0
                        ma_a[ii] = tm["max_dn"] * 100.0
                    else:
                        up_a[ii] = 1.28 * tv2 * 100.0
                        dn_a[ii] = 2.06 * tv2 * 100.0
                        ma_a[ii] = 2.50 * tv2 * 100.0
                w_df["upside_p90_2w_pct"] = up_a
                w_df["downside_cvar95_2w_pct"] = dn_a
                w_df["max_adverse_2w_pct"] = ma_a
                w_df["asymmetry_ratio"] = up_a / np.maximum(dn_a, 0.5)
            else:
                w_df["upside_p90_2w_pct"] = 0.0
                w_df["downside_cvar95_2w_pct"] = 0.0
                w_df["max_adverse_2w_pct"] = 0.0
                w_df["asymmetry_ratio"] = 1.0

            row_by_tk = {str(r["ticker"]): r for _, r in w_df.iterrows()}

            # Qualifying candidate pool for today
            cand_df = w_df[(w_df["mdv_m"] >= float(min_mdv_m)) & (w_df["_conv_2w"] >= float(entry_z_threshold))].copy()
            if float(max_tail_risk_pct) < 99.5:
                cand_df = cand_df[cand_df["downside_cvar95_2w_pct"] <= float(max_tail_risk_pct)]
            if sec_upper and sec_upper.upper() != "ALL":
                cand_df = cand_df[cand_df["sector"] == sec_upper]
            cand_df = cand_df.sort_values("_conv_2w", ascending=False)

            step_exits: list[dict[str, Any]] = []
            step_adds: set[str] = set()

            # 1. Remove any held ticker no longer in universe
            for tk in list(held_book.keys()):
                if tk not in row_by_tk:
                    meta_h = held_book.pop(tk)
                    sh_h = int(meta_h.get("shares_held", 0))
                    ent_px = float(meta_h["entry_px"])
                    ent_cost = float(meta_h.get("entry_cost_usd", sh_h * ent_px))
                    step_exits.append(
                        {
                            "ticker": tk,
                            "sector": meta_h.get("sector", "Other"),
                            "order_action": f"SELL {sh_h:,} sh",
                            "shares_held": sh_h,
                            "entry_date": meta_h["entry_date"],
                            "holding_days": int((pd.Timestamp(step_d) - pd.Timestamp(meta_h["entry_date"])).days),
                            "entry_px": round(ent_px, 2),
                            "current_px": round(ent_px, 2),
                            "entry_cost_usd": round(ent_cost, 2),
                            "exit_value_usd": round(ent_cost, 2),
                            "realized_pnl_usd": 0.0,
                            "realized_since_entry_pct": 0.0,
                            "z_score": 0.0,
                            "reason": "Dropped from PIT liquidity universe",
                        }
                    )

            # 2. Evaluate holding days & eligibility (>= min_hold calendar days, default 10 cal days)
            eligible_tks: list[tuple[str, float]] = []
            locked_tks: list[tuple[str, float]] = []
            for tk, meta_h in held_book.items():
                h_days = int((pd.Timestamp(step_d) - pd.Timestamp(meta_h["entry_date"])).days)
                cur_z = float(row_by_tk[tk]["_conv_2w"])
                meta_h["holding_days"] = h_days
                meta_h["current_z"] = cur_z
                if h_days >= min_hold:
                    eligible_tks.append((tk, cur_z))
                else:
                    locked_tks.append((tk, cur_z))

            # Sort eligible weakest-first
            eligible_tks.sort(key=lambda kv: kv[1])
            non_held_cands = [
                (str(r["ticker"]), float(r["_conv_2w"]), str(r["sector"]))
                for _, r in cand_df.iterrows()
                if str(r["ticker"]) not in held_book
            ]

            # 3. Strict Removal Rule:
            #    Remove an ELIGIBLE (>=2w) holding ONLY IF:
            #      (a) It is weaker than ALL other held signals AND (weaker than best new candidate or z <= 0), OR
            #      (b) Total qualifying signals > max_pos (20) and an incoming stronger signal displaces the weakest eligible!
            total_signals_avail = len(held_book) + len(non_held_cands)
            over_cap_signals = total_signals_avail > max_pos

            removed_this_step: set[str] = set()
            for tk, z_tk in eligible_tks:
                other_z = [
                    float(row_by_tk[o]["_conv_2w"])
                    for o in held_book
                    if o != tk and o not in removed_this_step
                ]
                is_weakest_in_book = (not other_z) or (z_tk < min(other_z))
                best_incoming_z = non_held_cands[0][1] if non_held_cands else -999.0
                # Check if strictly weaker than all other holdings OR displaced by >20 available stronger signals
                should_exit = False
                exit_reason = ""
                if is_weakest_in_book and (z_tk <= 0.0 or best_incoming_z > z_tk):
                    should_exit = True
                    exit_reason = f"Eligible (>={min_hold} cal d) & weakest signal in book"
                elif over_cap_signals and best_incoming_z > z_tk and len(removed_this_step) < max_add_cap:
                    should_exit = True
                    exit_reason = f"Eligible (>={min_hold} cal d) & displaced ({total_signals_avail} > {max_pos} signals)"

                if should_exit:
                    meta_h = held_book.pop(tk)
                    removed_this_step.add(tk)
                    cur_px = float(row_by_tk[tk]["raw_close"])
                    ent_px = float(meta_h["entry_px"])
                    sh_h = int(meta_h.get("shares_held", 0))
                    ent_cost = float(meta_h.get("entry_cost_usd", sh_h * ent_px))
                    exit_val = sh_h * cur_px
                    ret_s = ((cur_px / ent_px) - 1.0) * 100.0 if ent_px > 0 else 0.0
                    step_exits.append(
                        {
                            "ticker": tk,
                            "sector": str(row_by_tk[tk]["sector"]),
                            "order_action": f"SELL {sh_h:,} sh",
                            "shares_held": sh_h,
                            "entry_date": meta_h["entry_date"],
                            "holding_days": meta_h["holding_days"],
                            "entry_px": round(ent_px, 2),
                            "current_px": round(cur_px, 2),
                            "entry_cost_usd": round(ent_cost, 2),
                            "exit_value_usd": round(exit_val, 2),
                            "realized_pnl_usd": round(exit_val - ent_cost, 2),
                            "realized_since_entry_pct": round(ret_s, 2),
                            "z_score": round(z_tk, 2),
                            "reason": exit_reason,
                        }
                    )

            # 4. Addition Rule: Add up to max_adds (5) strongest non-held candidates without exceeding max_positions (20).
            #    Freeze whole share count on entry_date so holdings are NEVER rebalanced intra-hold,
            #    and total new entry dollars <= capital * (max_adds / max_positions).
            sec_counts: dict[str, int] = {}
            for tk in held_book:
                sc = str(row_by_tk[tk]["sector"])
                sec_counts[sc] = sec_counts.get(sc, 0) + 1

            added_n = 0
            step_deploy_cap_usd = float(capital) * (float(max_add_cap) / float(max_pos))
            step_deployed_usd = 0.0
            for tk, z_c, sc in non_held_cands:
                if len(held_book) >= max_pos or added_n >= max_add_cap:
                    break
                if sec_counts.get(sc, 0) >= sec_cap:
                    continue
                px_c = float(row_by_tk[tk]["raw_close"])
                if px_c <= 0.0:
                    continue
                rem_deploy = max(0.0, step_deploy_cap_usd - step_deployed_usd)
                eff_slot = min(step_slot_budget, rem_deploy)
                sh_buy = int(np.floor(eff_slot / px_c))
                if sh_buy < 1:
                    continue
                ent_cost = sh_buy * px_c
                held_book[tk] = {
                    "entry_date": step_d,
                    "entry_px": px_c,
                    "entry_z": z_c,
                    "shares_held": sh_buy,
                    "entry_cost_usd": ent_cost,
                    "holding_days": 0,
                    "current_z": z_c,
                    "sector": sc,
                }
                sec_counts[sc] = sec_counts.get(sc, 0) + 1
                step_deployed_usd += ent_cost
                step_adds.add(tk)
                added_n += 1

            if is_final:
                today_exits = step_exits
                today_new_adds = step_adds
                final_work = w_df
                final_snap_row = s_row
                final_eff_weights = eff_w
                qualifying_count_today = len(cand_df)

        assert final_work is not None and final_snap_row is not None

        # Long-Only Zero-Margin Frozen-Share Accounting (NO intra-hold rebalancing!)
        beta_tgt = float(final_snap_row["beta_target"]) if is_fund and pd.notna(final_snap_row.get("beta_target")) else 0.90
        target_invested = float(np.clip(beta_tgt, 0.25, 1.00)) if eff_mode == "dynamic_beta_cash" else 1.00
        slot_budget_today = (float(capital) * target_invested) / float(max_pos)
        max_deploy_usd = float(capital) * (float(max_add_cap) / float(max_pos))

        row_map_final = {str(r["ticker"]): r for _, r in final_work.iterrows()}
        held_tks_sorted = sorted(
            held_book.keys(),
            key=lambda tk: (
                0 if tk in today_new_adds else 1,
                -float(row_map_final[tk]["_conv_2w"]),
            ),
        )

        # Compute exact frozen-share cost basis, live market value, and unallocated cash reserve
        total_entry_cost_usd = sum(float(held_book[tk]["entry_cost_usd"]) for tk in held_tks_sorted)
        total_market_value_usd = sum(
            int(held_book[tk]["shares_held"]) * float(row_map_final[tk]["raw_close"])
            for tk in held_tks_sorted
        )
        cash_reserve_usd = max(0.0, float(capital) - total_entry_cost_usd)
        total_nav_usd = max(1.0, cash_reserve_usd + total_market_value_usd)
        w_arr = np.array(
            [
                (int(held_book[tk]["shares_held"]) * float(row_map_final[tk]["raw_close"])) / total_nav_usd
                for tk in held_tks_sorted
            ],
            dtype=np.float64,
        )
        invested_pct_actual = float(np.sum(w_arr))
        cash_reserve_pct = max(0.0, 1.0 - invested_pct_actual)

        def _format_long_row(r: Any, weight_dec: float, meta_h: Optional[dict[str, Any]] = None) -> dict[str, Any]:
            sleeves_z: dict[str, float] = {}
            for sk in sleeve_labels:
                col = f"z_{sk}"
                if col in r and pd.notna(r[col]):
                    sleeves_z[sk] = round(float(r[col]), 2)
            sorted_drivers = sorted(sleeves_z.items(), key=lambda kv: abs(kv[1]), reverse=True)
            drivers = [
                {"key": sk, "label": sleeve_labels[sk], "z": zv, "aligned": zv > 0}
                for sk, zv in sorted_drivers[:3]
                if abs(zv) >= 0.15
            ]
            px = float(r["raw_close"])
            iv_2w = float(r["idio_vol_daily"]) * np.sqrt(10.0) * 100.0
            tv_2w = float(r["total_vol_daily"]) * np.sqrt(10.0) * 100.0

            tk_s = str(r["ticker"])
            if meta_h is not None:
                h_days = int(meta_h.get("holding_days", 0))
                ent_px = float(meta_h.get("entry_px", px))
                shares_held = int(meta_h.get("shares_held", 0))
                entry_cost = float(meta_h.get("entry_cost_usd", shares_held * ent_px))
                current_val = shares_held * px
                unreal_pnl = current_val - entry_cost
                ret_since = ((px / ent_px) - 1.0) * 100.0 if ent_px > 0 else 0.0
                if tk_s in today_new_adds:
                    status = "NEW_ADD"
                    status_label = f"NEW ADD ({entry_time_et})"
                    order_action = f"BUY {shares_held:,} sh"
                elif h_days < min_hold:
                    status = "HOLD_LOCKED"
                    status_label = f"HOLD · {h_days}/{min_hold} cal d"
                    order_action = f"HOLD {shares_held:,} sh"
                else:
                    status = "HOLD_ELIGIBLE"
                    status_label = f"HOLD · {h_days} cal d (Strong)"
                    order_action = f"HOLD {shares_held:,} sh"
                entry_date_str = str(meta_h["entry_date"])
            else:
                h_days = 0
                ent_px = px
                shares_held = int(np.floor(slot_budget_today / px)) if px > 0.0 else 0
                entry_cost = shares_held * px
                current_val = entry_cost
                unreal_pnl = 0.0
                ret_since = 0.0
                status = "CANDIDATE"
                status_label = "WATCHLIST"
                order_action = f"EST {shares_held:,} sh"
                entry_date_str = ""

            return {
                "ticker": tk_s,
                "sector": str(r["sector"]),
                "side": "LONG",
                "status": status,
                "status_label": status_label,
                "order_action": order_action,
                "entry_date": entry_date_str,
                "entry_px": round(ent_px, 2),
                "holding_days": h_days,
                "eligible_for_exit": h_days >= min_hold,
                "realized_since_entry_pct": round(ret_since, 2),
                "weight_pct": round(weight_dec * 100.0, 2),
                "shares_held": shares_held,
                "est_shares": shares_held,
                "entry_cost_usd": round(entry_cost, 2),
                "current_value_usd": round(current_val, 2),
                "unrealized_pnl_usd": round(unreal_pnl, 2),
                "notional": round(current_val, 2),
                "raw_close": round(px, 2),
                "max_gap_guard_pct": round(float(r["total_vol_daily"]) * 1.5 * 100.0, 2),
                "mdv_m": round(float(r["mdv_m"]), 1),
                "market_beta": round(float(r["market_beta"]), 2),
                "z_score": round(float(r["_conv_2w"]), 2),
                "alpha_2w_bps": round(float(r["alpha_orth_2w"]) * 1e4, 1),
                "idio_vol_2w_pct": round(iv_2w, 2),
                "total_vol_2w_pct": round(tv_2w, 2),
                "upside_p90_2w_pct": round(float(r["upside_p90_2w_pct"]), 1),
                "downside_cvar95_2w_pct": round(float(r["downside_cvar95_2w_pct"]), 1),
                "max_adverse_2w_pct": round(float(r["max_adverse_2w_pct"]), 1),
                "asymmetry_ratio": round(float(r["asymmetry_ratio"]), 2),
                "sleeves": sleeves_z,
                "drivers": drivers,
            }

        positions_items = [
            _format_long_row(row_map_final[tk], float(w_arr[i]), held_book[tk])
            for i, tk in enumerate(held_tks_sorted)
        ]

        # Accrued Book Factor, Industry & Latent Theme Exposure Diagnostics
        blotter_weights = {it["ticker"]: it["weight_pct"] / 100.0 for it in positions_items}
        net_beta = sum((it["weight_pct"] / 100.0) * it["market_beta"] for it in positions_items)
        est_2w_alpha_bps = sum((it["weight_pct"] / 100.0) * it["alpha_2w_bps"] for it in positions_items)
        mkt_vol_2w = (float(final_snap_row["mkt_vol_21d_ann"]) if is_fund and pd.notna(final_snap_row.get("mkt_vol_21d_ann")) else 0.16) * np.sqrt(10.0 / 252.0) * 100.0
        idio_var_2w = sum(((it["weight_pct"] / 100.0) * it["idio_vol_2w_pct"]) ** 2 for it in positions_items)
        est_2w_vol_pct = float(np.sqrt((net_beta * mkt_vol_2w) ** 2 + idio_var_2w))

        sector_alloc: dict[str, float] = {}
        for it in positions_items:
            sector_alloc[it["sector"]] = round(sector_alloc.get(it["sector"], 0.0) + it["weight_pct"], 2)
        sector_alloc_sorted = dict(sorted(sector_alloc.items(), key=lambda kv: -kv[1]))
        top_sector_name, top_sector_pct = next(iter(sector_alloc_sorted.items()), ("None", 0.0))

        style_exposures: list[dict[str, Any]] = []
        rmt_themes: list[dict[str, Any]] = []
        if blotter_weights:
            # Load full-universe loadings for resolved_date so RMT_STAT_* loadings are cross-sectionally z-scored!
            # (Raw RMT_STAT loadings scale as daily_vol/sqrt(N) ~ 0.0007, which previously rounded to 0.00!)
            uni_loadings = self._get_date_loadings(model_id, resolved_date)
            if not uni_loadings.empty:
                sec_map_uni = dict(zip(final_work["ticker"].astype(str).str.upper(), final_work["sector"].astype(str)))
                bl_set = set(blotter_weights.keys())
                for fname, u_grp in uni_loadings.groupby("factor_name"):
                    fs = str(fname)
                    if fs.startswith("SEC_"):
                        continue
                    is_rmt = "RMT" in fs.upper()
                    if is_rmt:
                        vals = pd.to_numeric(u_grp["loading"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                        mu_u = float(np.mean(vals))
                        sd_u = float(np.std(vals))
                        if sd_u <= 1e-12:
                            continue
                        u_z = u_grp.copy()
                        u_z["z_load"] = (vals - mu_u) / sd_u
                        u_z["sector"] = u_z["ticker"].astype(str).str.upper().map(sec_map_uni).fillna("Other")
                        top_uni = u_z.reindex(u_z["z_load"].abs().sort_values(ascending=False).index).head(25)
                        sec_counts_rmt = top_uni["sector"].value_counts().head(2).index.tolist()
                        theme_tag = " / ".join(sec_counts_rmt) if sec_counts_rmt else "Latent Cluster"

                        bl_sub = u_z[u_z["ticker"].astype(str).str.upper().isin(bl_set)].copy()
                        if bl_sub.empty:
                            continue
                        bl_sub["w"] = bl_sub["ticker"].astype(str).str.upper().map(blotter_weights).fillna(0.0)
                        bl_sub["contrib_z"] = bl_sub["w"] * bl_sub["z_load"]
                        exp_z = float(bl_sub["contrib_z"].sum())
                        gross_z = float(np.sum(bl_sub["w"] * bl_sub["z_load"].abs()))
                        top_anc = bl_sub.reindex(bl_sub["contrib_z"].abs().sort_values(ascending=False).index).head(3)
                        anchors = [
                            f"{str(ar.ticker)} ({'+' if float(ar.z_load) >= 0 else ''}{float(ar.z_load):.2f}σ)"
                            for ar in top_anc.itertuples(index=False)
                        ]
                        rmt_themes.append(
                            {
                                "factor": fs,
                                "theme_label": theme_tag,
                                "exposure": round(exp_z, 3),
                                "gross_exposure": round(gross_z, 3),
                                "top_anchors": anchors,
                            }
                        )
                    else:
                        bl_sub = u_grp[u_grp["ticker"].astype(str).str.upper().isin(bl_set)].copy()
                        if bl_sub.empty:
                            continue
                        bl_sub["w"] = bl_sub["ticker"].astype(str).str.upper().map(blotter_weights).fillna(0.0)
                        exp_val = float((bl_sub["w"] * pd.to_numeric(bl_sub["loading"], errors="coerce").fillna(0.0)).sum())
                        style_exposures.append(
                            {
                                "factor": fs,
                                "label": fs.replace("STYLE_", "").replace("_", " ").title(),
                                "exposure": round(exp_val, 3),
                            }
                        )
                style_exposures.sort(key=lambda x: abs(x["exposure"]), reverse=True)
                rmt_themes.sort(key=lambda x: abs(x["exposure"]), reverse=True)

        # Filtered Universe Screener (Long-Only top 120 candidates)
        q_search = (search or "").strip().upper()
        uni_f = final_work[final_work["mdv_m"] >= float(min_mdv_m)].copy()
        if float(max_tail_risk_pct) < 99.5:
            uni_f = uni_f[uni_f["downside_cvar95_2w_pct"] <= float(max_tail_risk_pct)]
        if sec_upper and sec_upper.upper() != "ALL":
            uni_f = uni_f[uni_f["sector"] == sec_upper]
        if q_search:
            uni_f = uni_f[uni_f["ticker"].str.contains(q_search, na=False)]
        top_uni = uni_f.sort_values("_conv_2w", ascending=False).head(120)

        screener_rows = []
        for _, r in top_uni.iterrows():
            tk = str(r["ticker"])
            in_b = tk in blotter_weights
            row_d = _format_long_row(r, blotter_weights.get(tk, 0.0), held_book.get(tk))
            row_d["in_blotter"] = in_b
            screener_rows.append(row_d)

        exec_dt, exit_dt, exec_ts_et, exit_ts_et = _compute_2w_exit_dates(
            resolved_date, entry_time_et=entry_time_et, exit_time_et=exit_time_et, hold_calendar_days=min_hold
        )

        today_new_deploy_usd = sum(float(p["entry_cost_usd"]) for p in positions_items if p["status"] == "NEW_ADD")
        today_new_deploy_pct = (100.0 * today_new_deploy_usd / float(capital)) if float(capital) > 0 else 0.0
        total_unrealized_pnl_usd = total_market_value_usd - total_entry_cost_usd

        return {
            "meta": {
                "model_id": model_id,
                "kind": "fundamental_active_ext" if is_fund else "stat_arb_price_flow",
                "as_of_date": resolved_date,
                "exec_date_vwap": exec_dt,
                "exit_date_2w": exit_dt,
                "entry_time_et": entry_time_et,
                "exit_time_et": exit_time_et,
                "entry_timestamp_et": exec_ts_et,
                "exit_timestamp_et": exit_ts_et,
                "horizon_days": min_hold,
                "available_dates": all_dates,
                "sectors": sorted(final_work["sector"].unique().tolist()),
                "sleeve_labels": sleeve_labels,
                "glossary": SIGNAL_GLOSSARY,
                "manual_rotation_factors": list(MANUAL_ROTATION_FACTORS),
                "data_version": self.data_version,
                "last_change_utc": self.last_change_utc,
                "snapshot": {
                    "n_universe": int(final_snap_row["n_universe"]),
                    "n_factors_total": int(final_snap_row["n_factors_total"]),
                    "n_factors_fund": int(final_snap_row["n_factors_fund"]),
                    "n_factors_rmt": int(final_snap_row["n_factors_rmt"]),
                    "beta_target": _sf(final_snap_row.get("beta_target", 0.90), 3),
                    "top1_var_share": _sf(final_snap_row.get("top1_var_share"), 4),
                    "mean_fund_cosine": _sf(final_snap_row.get("mean_fund_cosine"), 4),
                    "mean_rmt_cosine": _sf(final_snap_row.get("mean_rmt_matched_cosine"), 4),
                    "subspace_mean_cosine": _sf(final_snap_row.get("subspace_mean_cosine"), 4),
                    "edgar_coverage_pct": _sf(float(final_snap_row["edgar_coverage_ratio"]) * 100.0, 1)
                    if "edgar_coverage_ratio" in final_snap_row and pd.notna(final_snap_row["edgar_coverage_ratio"])
                    else None,
                    "sleeve_weights": final_eff_weights,
                },
            },
            "blotter": {
                "mode": eff_mode,
                "long_only": True,
                "capital": float(capital),
                "max_positions": max_pos,
                "max_adds": max_add_cap,
                "min_hold_days": min_hold,
                "entry_z_threshold": float(entry_z_threshold),
                "max_per_sector": sec_cap,
                "sleeve_focus": sleeve_focus,
                "positions": positions_items,
                "exits_today": today_exits,
                "longs": positions_items,  # backward-compatible alias
                "shorts": [],
                "summary": {
                    "n_positions": len(positions_items),
                    "n_new_adds": len(today_new_adds),
                    "n_exits": len(today_exits),
                    "n_locked": sum(1 for p in positions_items if p["status"] == "HOLD_LOCKED"),
                    "n_eligible_held": sum(1 for p in positions_items if p["status"] == "HOLD_ELIGIBLE"),
                    "qualifying_signals_count": int(qualifying_count_today),
                    "invested_pct": round(invested_pct_actual * 100.0, 1),
                    "cash_reserve_pct": round(cash_reserve_pct * 100.0, 1),
                    "cash_reserve_usd": round(cash_reserve_usd, 2),
                    "slot_budget_usd": round(slot_budget_today, 2),
                    "max_deploy_usd": round(max_deploy_usd, 2),
                    "max_deploy_pct": round(100.0 * float(max_add_cap) / float(max_pos), 1),
                    "today_new_deploy_usd": round(today_new_deploy_usd, 2),
                    "today_new_deploy_pct": round(today_new_deploy_pct, 1),
                    "total_entry_cost_usd": round(total_entry_cost_usd, 2),
                    "total_market_value_usd": round(total_market_value_usd, 2),
                    "total_unrealized_pnl_usd": round(total_unrealized_pnl_usd, 2),
                    "margin_used_pct": 0.0,
                    "net_beta": round(net_beta, 2),
                    "est_2w_vol_pct": round(est_2w_vol_pct, 2),
                    "est_2w_alpha_bps": round(est_2w_alpha_bps, 1),
                    "top_sector": top_sector_name,
                    "top_sector_pct": round(top_sector_pct, 1),
                    "sector_concentration_alert": top_sector_pct > 30.0,
                    "sector_alloc_pct": sector_alloc_sorted,
                    "style_exposures": style_exposures,
                    "rmt_themes": rmt_themes[:6],
                    "factor_exposures": style_exposures[:10],  # backward-compatible alias
                },
            },
            "universe_screener": screener_rows,
        }

    def build_ticker_detail(
        self,
        model_id: str,
        ticker: str,
        as_of_date: Optional[str] = None,
        entry_time_et: str = "09:40 ET",
        exit_time_et: str = "15:40 ET",
    ) -> dict[str, Any]:
        resolved_date, snaps = self.resolve_as_of_date(model_id, as_of_date)
        is_fund = "beta_target" in snaps.columns
        sleeve_labels = FUNDAMENTAL_SLEEVE_LABELS if is_fund else STATARB_SLEEVE_LABELS

        tk = ticker.strip().upper()
        assets = self._get_date_assets(model_id, resolved_date)
        sub = assets[assets["ticker"].astype(str).str.upper() == tk]
        if sub.empty:
            raise HTTPException(status_code=404, detail=f"Ticker {tk!r} not in {model_id} universe on {resolved_date}.")
        r = sub.iloc[0]

        load_df = self._get_date_loadings(model_id, resolved_date, tickers=[tk])
        factors_out: list[dict[str, Any]] = []
        if not load_df.empty:
            for lr in load_df.itertuples(index=False):
                fname = str(lr.factor_name)
                val = _sf(lr.loading, 4)
                if val is None or abs(val) < 1e-4:
                    continue
                if fname.startswith("SEC_") and abs(val) < 0.5:
                    continue
                kind = "RMT" if "RMT" in fname.upper() else ("SECTOR" if fname.startswith("SEC_") else "STYLE")
                factors_out.append({"factor": fname, "kind": kind, "loading": val})
            factors_out.sort(key=lambda x: (0 if x["kind"] == "STYLE" else (1 if x["kind"] == "RMT" else 2), -abs(x["loading"])))

        sleeves_out = []
        snap_row = snaps[snaps["as_of_date"].astype(str) == resolved_date].iloc[-1]
        for sk, slabel in sleeve_labels.items():
            z_val = _sf(r.get(f"z_{sk}"), 2)
            w_val = _sf(snap_row.get(f"w_sleeve_{sk}"), 3)
            sleeves_out.append(
                {
                    "key": sk,
                    "label": slabel,
                    "z_score": z_val if z_val is not None else 0.0,
                    "model_weight": w_val if w_val is not None else 0.0,
                }
            )

        exec_dt, exit_dt, exec_ts_et, exit_ts_et = _compute_2w_exit_dates(
            resolved_date, entry_time_et=entry_time_et, exit_time_et=exit_time_et, hold_calendar_days=10
        )
        return {
            "ticker": tk,
            "model_id": model_id,
            "as_of_date": resolved_date,
            "exec_date_vwap": exec_dt,
            "exit_date_2w": exit_dt,
            "entry_timestamp_et": exec_ts_et,
            "exit_timestamp_et": exit_ts_et,
            "max_gap_guard_pct": _sf(float(r.get("total_vol_daily", 0.0)) * 1.5 * 100.0, 2),
            "sector": str(r.get("sector", "Other")),
            "raw_close": _sf(r.get("raw_close"), 2),
            "mdv_m": _sf(float(r.get("mdv_63", 0.0)) / 1e6, 1),
            "market_cap_b": _sf(float(r.get("market_cap", 0.0)) / 1e9, 2),
            "market_beta": _sf(r.get("market_beta", 1.0), 2),
            "z_composite": _sf(r.get("z_composite", 0.0), 2),
            "alpha_2w_bps": _sf(float(r.get("alpha_orth_2w", 0.0)) * 1e4, 1),
            "idio_vol_2w_pct": _sf(float(r.get("idio_vol_daily", 0.0)) * np.sqrt(10.0) * 100.0, 2),
            "total_vol_2w_pct": _sf(float(r.get("total_vol_daily", 0.0)) * np.sqrt(10.0) * 100.0, 2),
            "sleeves": sleeves_out,
            "factor_loadings": factors_out,
            "fundamentals": {
                "days_since_filing": _sf(r.get("days_since_filing"), 0),
                "ocf_to_ev_pct": _sf(float(r["ocf_to_ev"]) * 100.0, 1) if pd.notna(r.get("ocf_to_ev")) else None,
                "gp_to_assets_pct": _sf(float(r["gp_to_assets"]) * 100.0, 1) if pd.notna(r.get("gp_to_assets")) else None,
                "book_to_market": _sf(r.get("book_to_market"), 2),
                "net_debt_to_assets_pct": _sf(float(r["net_debt_to_assets"]) * 100.0, 1) if pd.notna(r.get("net_debt_to_assets")) else None,
                "accruals_cash_conv_pct": _sf(float(r["accruals_cash_conv"]) * 100.0, 1) if pd.notna(r.get("accruals_cash_conv")) else None,
                "asset_growth_yoy_pct": _sf(float(r["asset_growth_yoy"]) * 100.0, 1) if pd.notna(r.get("asset_growth_yoy")) else None,
                "sue_score": _sf(r.get("sue_score"), 2),
                "sur_score": _sf(r.get("sur_score"), 2),
            }
            if is_fund
            else {
                "ou_half_life_days": _sf(r.get("ou_half_life_days"), 1),
                "ou_dickey_fuller_tstat": _sf(r.get("ou_dickey_fuller_tstat"), 2),
                "ou_s_score": _sf(r.get("ou_s_score"), 2),
                "ou_active": bool(r.get("ou_active", False)),
            },
        }

    def build_overview_response(self, model_id: str, as_of_date: Optional[str] = None) -> dict[str, Any]:
        resolved_date, snaps = self.resolve_as_of_date(model_id, as_of_date)
        oos = self._get_table(model_id, "oos_performance")
        spec = self._get_table(model_id, "eigen_spectrum")
        is_fund = "beta_target" in snaps.columns

        spec_rows = []
        if not spec.empty:
            s_sub = spec[spec["as_of_date"].astype(str) == resolved_date].sort_values("rank")
            spec_rows = [
                {
                    "rank": int(r.rank),
                    "ev": _sf(r.raw_eigenvalue, 3),
                    "mp": _sf(r.mp_threshold, 3),
                    "ne": _sf(r.effective_participation, 1),
                    "cls": str(r.regime_class),
                }
                for r in s_sub.itertuples(index=False)
            ]

        stab_series = {
            "dates": snaps["as_of_date"].astype(str).tolist(),
            "fund_cos": [_sf(x, 4) for x in snaps["mean_fund_cosine"]],
            "rmt_cos": [_sf(x, 4) for x in snaps["mean_rmt_matched_cosine"]],
            "subspace_cos": [_sf(x, 4) for x in snaps["subspace_mean_cosine"]],
            "beta_target": [_sf(x, 3) for x in snaps["beta_target"]] if is_fund else [],
            "top1_var_share": [_sf(x, 4) for x in snaps["top1_var_share"]],
        }

        oos_out: dict[str, Any] = {"dates": [], "kpis": {}}
        if not oos.empty:
            oos = oos.sort_values("trade_date").reset_index(drop=True)
            dates_o = oos["trade_date"].astype(str).tolist()
            # Stride to ~450 points max for silky-smooth Canvas rendering
            stride = max(1, len(dates_o) // 450)
            idx_keep = sorted(set(list(range(0, len(dates_o), stride)) + [len(dates_o) - 1]))

            n_arr = oos["net_pnl"].fillna(0.0).to_numpy(dtype=np.float64)
            oos_out["dates"] = [dates_o[i] for i in idx_keep]
            if is_fund and "net_pnl_mkt_1x" in oos.columns:
                w_ext = np.cumprod(1.0 + n_arr)
                w_mkt = np.cumprod(1.0 + oos["net_pnl_mkt_1x"].fillna(0.0).to_numpy(dtype=np.float64))
                w_beta = np.cumprod(1.0 + oos["net_pnl_beta_core"].fillna(0.0).to_numpy(dtype=np.float64))
                w_ls = np.cumprod(1.0 + oos["net_pnl_ls_funded"].fillna(0.0).to_numpy(dtype=np.float64))
                oos_out["curves"] = {
                    "Active Extension": [round(float(w_ext[i]), 4) for i in idx_keep],
                    "Static 1.0x Market": [round(float(w_mkt[i]), 4) for i in idx_keep],
                    "Quant Beta Core": [round(float(w_beta[i]), 4) for i in idx_keep],
                    "Zero-Beta L/S Funded": [round(float(w_ls[i]), 4) for i in idx_keep],
                }
                oos_out["curve_unit"] = "wealth"
                sleeve_curves = {}
                for sk, slabel in FUNDAMENTAL_SLEEVE_LABELS.items():
                    col = f"net_pnl_{sk}"
                    if col in oos.columns:
                        arr_s = np.cumsum(oos[col].fillna(0.0).to_numpy(dtype=np.float64)) * 100.0
                        sleeve_curves[slabel] = [round(float(arr_s[i]), 3) for i in idx_keep]
                oos_out["sleeve_curves"] = sleeve_curves
            else:
                cum_n = np.cumsum(n_arr) * 100.0
                cum_g = np.cumsum(oos["gross_pnl"].fillna(0.0).to_numpy(dtype=np.float64)) * 100.0
                oos_out["curves"] = {
                    "Composite Net (%)": [round(float(cum_n[i]), 3) for i in idx_keep],
                    "Composite Gross (%)": [round(float(cum_g[i]), 3) for i in idx_keep],
                }
                oos_out["curve_unit"] = "pct"
                sleeve_curves = {}
                for sk, slabel in STATARB_SLEEVE_LABELS.items():
                    col = f"net_pnl_{sk}"
                    if col in oos.columns:
                        arr_s = np.cumsum(oos[col].fillna(0.0).to_numpy(dtype=np.float64)) * 100.0
                        sleeve_curves[slabel] = [round(float(arr_s[i]), 3) for i in idx_keep]
                oos_out["sleeve_curves"] = sleeve_curves

            rf_arr = oos["rf_daily"].fillna(0.0).to_numpy(dtype=np.float64) if "rf_daily" in oos.columns else np.zeros_like(n_arr)
            ex = n_arr - rf_arr
            sr_ex = float(np.sqrt(252.0) * np.mean(ex) / max(np.std(ex, ddof=1), 1e-16))
            hac = newey_west_tstat(ex, holding_horizon_bars=10) if len(ex) >= 15 else None
            dsr = deflated_sharpe_ratio(ex, n_trials=6) if len(ex) >= 20 else None
            oos_out["kpis"] = {
                "excess_sharpe": round(sr_ex, 3),
                "nw_tstat": round(hac.t_stat, 2) if hac else 0.0,
                "dsr_prob": round(dsr.deflated_sharpe_prob, 3) if dsr else 0.0,
                "n_oos_days": int(len(oos)),
            }

        return {
            "model_id": model_id,
            "as_of_date": resolved_date,
            "spectrum": spec_rows,
            "stability": stab_series,
            "oos": oos_out,
        }

    def build_2w_vintage_realized_audit(
        self,
        model_id: str,
        as_of_date: Optional[str] = None,
        max_positions: int = 20,
        max_adds: int = 5,
        min_hold_days: int = 10,
        entry_z_threshold: float = 0.85,
        capital: float = 100_000.0,
        mode: str = "dynamic_beta_cash",
        max_per_sector: int = 4,
        min_mdv_m: float = 15.0,
        max_tail_risk_pct: float = 100.0,
        sector: str = "ALL",
        sleeve_focus: str = "composite",
        sleeve_weights_override: Optional[dict[str, float]] = None,
        factor_tilts_override: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        """Evaluate how the exact Long-Only Rolling Book recommended ~2 weeks ago realized up to as_of_date."""
        resolved_date, snaps = self.resolve_as_of_date(model_id, as_of_date)
        all_dates = snaps["as_of_date"].astype(str).tolist()
        eval_ts = pd.Timestamp(resolved_date)
        target_vintage_ts = eval_ts - pd.Timedelta(days=int(min_hold_days))

        prior_snaps = [d for d in all_dates if pd.Timestamp(d) <= target_vintage_ts]
        if not prior_snaps:
            return {"available": False, "reason": "Insufficient history (need >= 2 weeks of prior snapshots)."}

        vintage_date = prior_snaps[-1]
        vintage_sc = self.build_screener_response(
            model_id=model_id,
            as_of_date=vintage_date,
            max_positions=max_positions,
            max_adds=max_adds,
            min_hold_days=min_hold_days,
            entry_z_threshold=entry_z_threshold,
            capital=capital,
            mode=mode,
            max_per_sector=max_per_sector,
            min_mdv_m=min_mdv_m,
            max_tail_risk_pct=max_tail_risk_pct,
            sector=sector,
            sleeve_focus=sleeve_focus,
            sleeve_weights_override=sleeve_weights_override,
            factor_tilts_override=factor_tilts_override,
        )
        v_items = vintage_sc["blotter"]["positions"]
        if not v_items:
            return {"available": False, "reason": f"No blotter positions on vintage {vintage_date}."}

        open_piv, close_piv = self._get_trailing_bar_pivots(resolved_date, lookback_cal_days=45)
        if close_piv.empty:
            return {"available": False, "reason": "Daily adjusted market bars unavailable for realized audit."}

        v_ts = pd.Timestamp(vintage_date)
        window_dates = close_piv.index[(close_piv.index > v_ts) & (close_piv.index <= eval_ts)]
        if len(window_dates) < 1:
            return {"available": False, "reason": f"No realized trading days between {vintage_date} and {resolved_date}."}

        entry_dt = window_dates[0]
        end_dt = window_dates[-1]
        open_win = open_piv.loc[window_dates]
        close_win = close_piv.loc[window_dates]

        pos_rows: list[dict[str, Any]] = []
        n_days = len(window_dates)
        port_daily_cum = np.zeros(n_days + 1, dtype=np.float64)
        long_daily_cum = np.zeros(n_days + 1, dtype=np.float64)
        short_daily_cum = np.zeros(n_days + 1, dtype=np.float64)
        long_gross_tot = 0.0
        short_gross_tot = 0.0

        for it in v_items:
            tk = it["ticker"]
            w_dec = float(it["weight_pct"]) / 100.0
            sign = 1.0 if it["side"] == "LONG" else -1.0
            if tk not in close_win.columns:
                continue
            p_entry = float(open_win[tk].iloc[0]) if pd.notna(open_win[tk].iloc[0]) else float(close_win[tk].iloc[0])
            c_series = close_win[tk].ffill().to_numpy(dtype=np.float64)
            if not np.isfinite(p_entry) or p_entry <= 0.0 or not np.isfinite(c_series[-1]):
                continue

            raw_path = (c_series / p_entry) - 1.0
            dir_path = sign * raw_path
            realized_dir_ret = float(dir_path[-1])
            mae_pct = float(min(0.0, np.min(dir_path)) * 100.0)
            pnl_contrib_dec = w_dec * float(raw_path[-1])
            pnl_usd = pnl_contrib_dec * float(capital)

            port_daily_cum[1:] += w_dec * raw_path
            if sign > 0:
                long_daily_cum[1:] += abs(w_dec) * dir_path
                long_gross_tot += abs(w_dec)
            else:
                short_daily_cum[1:] += abs(w_dec) * dir_path
                short_gross_tot += abs(w_dec)

            pos_rows.append(
                {
                    "ticker": tk,
                    "side": it["side"],
                    "sector": it["sector"],
                    "weight_pct": it["weight_pct"],
                    "notional": it["notional"],
                    "entry_px": round(p_entry, 2),
                    "current_px": round(float(c_series[-1]), 2),
                    "realized_ret_pct": round(realized_dir_ret * 100.0, 2),
                    "pnl_bps": round(pnl_contrib_dec * 1e4, 1),
                    "pnl_usd": round(pnl_usd, 2),
                    "predicted_alpha_2w_bps": it["alpha_2w_bps"],
                    "mae_pct": round(mae_pct, 2),
                    "hit": realized_dir_ret > 0.0,
                    "drivers": it["drivers"],
                }
            )

        if not pos_rows:
            return {"available": False, "reason": "No matching price bars for vintage blotter tickers."}

        pos_rows.sort(key=lambda r: r["pnl_bps"], reverse=True)
        if long_gross_tot > 1e-8:
            long_daily_cum /= long_gross_tot
        if short_gross_tot > 1e-8:
            short_daily_cum /= short_gross_tot

        hits = sum(1 for r in pos_rows if r["hit"])
        total_ret_pct = float(port_daily_cum[-1] * 100.0)
        total_pnl_usd = float(port_daily_cum[-1] * float(capital))
        path_dates = [vintage_date] + [d.strftime("%Y-%m-%d") for d in window_dates]

        return {
            "available": True,
            "vintage_signal_date": vintage_date,
            "vintage_entry_date": entry_dt.strftime("%Y-%m-%d"),
            "eval_date": end_dt.strftime("%Y-%m-%d"),
            "days_elapsed": int(n_days),
            "summary": {
                "total_ret_pct": round(total_ret_pct, 2),
                "total_pnl_usd": round(total_pnl_usd, 2),
                "long_leg_ret_pct": round(float(long_daily_cum[-1] * 100.0), 2),
                "short_leg_ret_pct": round(float(short_daily_cum[-1] * 100.0), 2),
                "hit_rate_pct": round(100.0 * hits / max(1, len(pos_rows)), 1),
                "n_positions": len(pos_rows),
                "best_ticker": pos_rows[0]["ticker"],
                "best_pnl_bps": pos_rows[0]["pnl_bps"],
                "worst_ticker": pos_rows[-1]["ticker"],
                "worst_pnl_bps": pos_rows[-1]["pnl_bps"],
            },
            "path": {
                "dates": path_dates,
                "portfolio_pct": [round(float(x * 100.0), 3) for x in port_daily_cum],
                "long_leg_pct": [round(float(x * 100.0), 3) for x in long_daily_cum],
                "short_leg_pct": [round(float(x * 100.0), 3) for x in short_daily_cum],
            },
            "positions": pos_rows,
        }

    def build_factor_rotation_regime_audit(
        self, model_id: str, as_of_date: Optional[str] = None
    ) -> dict[str, Any]:
        """Measure portfolio & sleeve resilience across Stable vs. Factor-Rotation / Regime-Shift weeks."""
        resolved_date, snaps = self.resolve_as_of_date(model_id, as_of_date)
        oos = self._get_table(model_id, "oos_performance")
        if snaps.empty or oos.empty:
            return {"available": False, "reason": "Insufficient OOS or snapshot history."}

        is_fund = "beta_target" in snaps.columns
        sn = snaps[["as_of_date", "subspace_min_cosine", "mean_rmt_matched_cosine", "mean_fund_cosine", "top1_var_share"]].copy()
        sn["as_of_date"] = sn["as_of_date"].astype(str)

        sub_min = sn["subspace_min_cosine"].dropna()
        rmt_cos = sn["mean_rmt_matched_cosine"].dropna()
        q25_sub = float(sub_min.quantile(0.25)) if len(sub_min) >= 8 else 0.45
        q55_sub = float(sub_min.quantile(0.55)) if len(sub_min) >= 8 else 0.65
        q25_rmt = float(rmt_cos.quantile(0.25)) if len(rmt_cos) >= 8 else 0.72
        q55_rmt = float(rmt_cos.quantile(0.55)) if len(rmt_cos) >= 8 else 0.80

        def _classify_row(r: Any) -> str:
            sc = float(r.subspace_min_cosine) if pd.notna(r.subspace_min_cosine) else 0.7
            rc = float(r.mean_rmt_matched_cosine) if pd.notna(r.mean_rmt_matched_cosine) else 0.8
            t1 = float(r.top1_var_share) if pd.notna(r.top1_var_share) else 0.25
            if sc < q25_sub or rc < q25_rmt or t1 >= 0.38:
                return "high_rotation"
            if sc >= q55_sub and rc >= q55_rmt and t1 < 0.35:
                return "stable"
            return "moderate"

        sn["regime"] = [_classify_row(r) for r in sn.itertuples(index=False)]
        cur_row = sn[sn["as_of_date"] == resolved_date]
        cur_reg = str(cur_row["regime"].iloc[-1]) if not cur_row.empty else "moderate"
        cur_sub = _sf(cur_row["subspace_min_cosine"].iloc[-1], 3) if not cur_row.empty else None
        cur_rmt = _sf(cur_row["mean_rmt_matched_cosine"].iloc[-1], 3) if not cur_row.empty else None
        cur_t1 = _sf(cur_row["top1_var_share"].iloc[-1], 3) if not cur_row.empty else None

        oos_w = oos.copy()
        oos_w["rebalance_as_of"] = oos_w["rebalance_as_of"].astype(str) if "rebalance_as_of" in oos_w.columns else ""
        merged = oos_w.merge(sn[["as_of_date", "regime"]], left_on="rebalance_as_of", right_on="as_of_date", how="left")
        merged["regime"] = merged["regime"].fillna("moderate")

        if is_fund and "net_pnl_mkt_1x" in merged.columns:
            series_specs = [
                ("Active Extension (Combined)", "net_pnl", "Portfolio"),
                ("Quant Dynamic Beta Core", "net_pnl_beta_core", "Portfolio"),
                ("Static 1.0x Market", "net_pnl_mkt_1x", "Benchmark"),
                ("Zero-Beta Fundamental L/S", "net_pnl_ls_excess", "Portfolio"),
                ("Accrual Conservatism", "net_pnl_accrual_conservatism", "Sleeve"),
                ("Quality-Value", "net_pnl_quality_value", "Sleeve"),
                ("Peer Earnings Lead-Lag", "net_pnl_earnings_peer_lead_lag", "Sleeve"),
                ("SUE/SUR PEAD", "net_pnl_sue_pead", "Sleeve"),
            ]
        else:
            series_specs = [
                ("Composite Multi-Signal L/S", "net_pnl", "Portfolio"),
                ("OU Reversal", "net_pnl_ou_rev", "Sleeve"),
                ("Overnight/Intraday ToW", "net_pnl_tug_of_war", "Sleeve"),
                ("ETF Flow Reversion", "net_pnl_etf_flow", "Sleeve"),
                ("Subspace Peer Lead-Lag", "net_pnl_peer_lead_lag", "Sleeve"),
            ]

        def _regime_stats(arr: np.ndarray) -> dict[str, Any]:
            fin = arr[np.isfinite(arr)]
            if fin.size < 5:
                return {"ann_ret_pct": 0.0, "sharpe": 0.0, "ann_vol_pct": 0.0, "n_days": int(fin.size)}
            mu = float(np.mean(fin))
            sd = float(np.std(fin, ddof=1))
            return {
                "ann_ret_pct": round(mu * 252.0 * 100.0, 2),
                "ann_vol_pct": round(sd * np.sqrt(252.0) * 100.0, 2),
                "sharpe": round(float(np.sqrt(252.0) * mu / sd), 2) if sd > 1e-14 else 0.0,
                "n_days": int(fin.size),
            }

        scorecard = []
        for label, col, kind in series_specs:
            if col not in merged.columns:
                continue
            st_stable = _regime_stats(merged.loc[merged["regime"] == "stable", col].to_numpy(dtype=np.float64))
            st_mod = _regime_stats(merged.loc[merged["regime"] == "moderate", col].to_numpy(dtype=np.float64))
            st_rot = _regime_stats(merged.loc[merged["regime"] == "high_rotation", col].to_numpy(dtype=np.float64))
            scorecard.append(
                {
                    "name": label,
                    "kind": kind,
                    "stable": st_stable,
                    "moderate": st_mod,
                    "high_rotation": st_rot,
                    "rotation_resilience_delta": round(st_rot["sharpe"] - st_stable["sharpe"], 2),
                }
            )

        scorecard.sort(key=lambda r: (0 if r["kind"] != "Sleeve" else 1, -r["high_rotation"]["sharpe"]))

        reg_counts = {
            "stable_days": int((merged["regime"] == "stable").sum()),
            "moderate_days": int((merged["regime"] == "moderate").sum()),
            "high_rotation_days": int((merged["regime"] == "high_rotation").sum()),
        }
        return {
            "available": True,
            "current_regime": {
                "label": cur_reg,
                "display": (
                    "REGIME SHIFT / HIGH ROTATION"
                    if cur_reg == "high_rotation"
                    else ("STABLE FACTOR REGIME" if cur_reg == "stable" else "MODERATE ROTATION")
                ),
                "subspace_min_cosine": cur_sub,
                "mean_rmt_matched_cosine": cur_rmt,
                "top1_var_share": cur_t1,
                "thresholds": {
                    "q25_subspace_min_cos": round(q25_sub, 3),
                    "q25_rmt_cos": round(q25_rmt, 3),
                    "absorption_alert": 0.38,
                },
            },
            "regime_day_counts": reg_counts,
            "scorecard": scorecard,
        }

    def build_cluster_evolution(
        self,
        model_id: str,
        as_of_date: Optional[str] = None,
        held_tickers: Optional[list[str]] = None,
        n_weeks: int = 5,
        max_universe: int = 75,
    ) -> dict[str, Any]:
        """Compare RMT latent eigenportfolio groupings vs. audited DBSCAN return clusters over the last 4 weeks."""
        resolved_date, snaps = self.resolve_as_of_date(model_id, as_of_date)
        all_dates = snaps["as_of_date"].astype(str).tolist()
        pos_idx = all_dates.index(resolved_date)
        k_weeks = max(2, min(int(n_weeks), pos_idx + 1))
        week_dates = all_dates[pos_idx - k_weeks + 1 : pos_idx + 1]

        if len(week_dates) < 2:
            return {"available": False, "reason": "Need at least 2 weekly snapshots for cluster evolution."}

        held_set = {str(t).strip().upper() for t in (held_tickers or []) if str(t).strip()}
        cache_key = f"cl_evo:{model_id}:{resolved_date}:{k_weeks}:{max_universe}:{','.join(sorted(held_set))}"
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached

        final_assets = self._get_date_assets(model_id, resolved_date)
        if final_assets.empty:
            return {"available": False, "reason": f"No asset diagnostics for {resolved_date}."}

        fa = final_assets.copy()
        fa["ticker"] = fa["ticker"].astype(str).str.strip().str.upper()
        fa["sector"] = fa["sector"].fillna("Other").astype(str)
        fa["mdv_63"] = pd.to_numeric(fa["mdv_63"], errors="coerce").fillna(0.0)
        sec_map = dict(zip(fa["ticker"], fa["sector"]))

        _, close_piv = self._get_trailing_bar_pivots(resolved_date, lookback_cal_days=175)
        if close_piv.empty or len(close_piv) < 25:
            return {"available": False, "reason": "Insufficient daily return history for DBSCAN return clustering."}

        avail_bar_tks = {str(c).upper() for c in close_piv.columns}
        # Prioritize all held book tickers, then highest-liquidity names present in both bars and loadings
        ordered_cands = list(dict.fromkeys(
            [t for t in sorted(held_set) if t in avail_bar_tks]
            + [
                t
                for t in fa.sort_values("mdv_63", ascending=False)["ticker"].tolist()
                if t in avail_bar_tks
            ]
        ))[: max(15, int(max_universe))]

        # Keep tickers that have finite return coverage across the 4-week window
        ret_all = close_piv[[c for c in ordered_cands if c in close_piv.columns]].pct_change()
        valid_tks = [
            tk
            for tk in ret_all.columns
            if int(ret_all[tk].notna().sum()) >= 30
        ]
        if len(valid_tks) < 10:
            return {"available": False, "reason": "Fewer than 10 tickers with sufficient trailing returns."}

        def _align_cluster_ids(prev_lbls: Optional[np.ndarray], cur_lbls: np.ndarray) -> np.ndarray:
            """Greedily match non-noise cluster IDs to previous week so cluster colors stay consistent."""
            if prev_lbls is None:
                return cur_lbls.copy()
            out = np.full_like(cur_lbls, -1)
            cur_ids = sorted(int(c) for c in set(cur_lbls) if int(c) != -1)
            prev_ids = sorted(int(c) for c in set(prev_lbls) if int(c) != -1)
            used_prev: set[int] = set()
            next_new_id = (max(prev_ids) + 1) if prev_ids else 0
            # Rank current clusters by size descending
            cur_ids.sort(key=lambda c: int(np.sum(cur_lbls == c)), reverse=True)
            for cid in cur_ids:
                mask_c = cur_lbls == cid
                best_p = None
                best_ov = 0
                for pid in prev_ids:
                    if pid in used_prev:
                        continue
                    ov = int(np.sum(mask_c & (prev_lbls == pid)))
                    if ov > best_ov:
                        best_ov = ov
                        best_p = pid
                if best_p is not None and best_ov >= 2:
                    out[mask_c] = best_p
                    used_prev.add(best_p)
                else:
                    out[mask_c] = next_new_id
                    next_new_id += 1
            return out

        weeks_out: list[dict[str, Any]] = []
        prev_pts_ret: Optional[np.ndarray] = None
        prev_pts_rmt: Optional[np.ndarray] = None
        prev_ret_lbls: Optional[np.ndarray] = None
        prev_rmt_lbls: Optional[np.ndarray] = None
        prev_ret_names: dict[int, str] = {}
        prev_rmt_names: dict[int, str] = {}

        def _axis_pole_label(coords_1d: np.ndarray, sectors: list[str], fallback: str) -> tuple[str, str]:
            order = np.argsort(coords_1d)
            k = max(3, min(10, len(order) // 6))
            neg_secs = pd.Series([sectors[i] for i in order[:k]]).value_counts().head(2).index.tolist()
            pos_secs = pd.Series([sectors[i] for i in order[-k:]]).value_counts().head(2).index.tolist()
            neg_lbl = " / ".join(neg_secs) if neg_secs else f"{fallback} (-)"
            pos_lbl = " / ".join(pos_secs) if pos_secs else f"{fallback} (+)"
            return neg_lbl, pos_lbl

        def _summarize_groups(
            lbls: np.ndarray,
            pts_2d: np.ndarray,
            prefix: str,
            sectors: list[str],
            dom_rmts: Optional[list[str]] = None,
        ) -> tuple[list[dict[str, Any]], dict[int, str]]:
            groups: list[dict[str, Any]] = []
            name_map: dict[int, str] = {}
            uniq = sorted(int(c) for c in set(lbls) if int(c) != -1)
            uniq.sort(key=lambda c: int(np.sum(lbls == c)), reverse=True)
            for cid in uniq:
                idxs = np.where(lbls == cid)[0]
                top_secs = pd.Series([sectors[i] for i in idxs]).value_counts().head(2).index.tolist()
                sec_tag = " / ".join(top_secs) if top_secs else "Mixed"
                if dom_rmts is not None:
                    top_f = pd.Series([dom_rmts[i].split(" ")[0] for i in idxs if dom_rmts[i] != "NONE"]).value_counts().head(1).index.tolist()
                    f_tag = f" · {top_f[0].replace('RMT_STAT_', 'RMT#')}" if top_f else ""
                else:
                    f_tag = ""
                g_label = f"{prefix}{cid}: {sec_tag}{f_tag}"
                name_map[cid] = g_label
                h_tks = [valid_tks[i] for i in idxs if valid_tks[i] in held_set]
                groups.append(
                    {
                        "id": cid,
                        "short": f"{prefix}{cid}",
                        "label": g_label,
                        "count": int(len(idxs)),
                        "held_count": int(len(h_tks)),
                        "held_tickers": h_tks,
                        "cx": round(float(np.mean(pts_2d[idxs, 0])), 4),
                        "cy": round(float(np.mean(pts_2d[idxs, 1])), 4),
                    }
                )
            noise_idxs = np.where(lbls == -1)[0]
            name_map[-1] = "Idiosyncratic (Unclustered)"
            if len(noise_idxs) > 0:
                h_tks_n = [valid_tks[i] for i in noise_idxs if valid_tks[i] in held_set]
                groups.append(
                    {
                        "id": -1,
                        "short": "IDIO",
                        "label": "Unclustered / Idiosyncratic (Good Diversification)",
                        "count": int(len(noise_idxs)),
                        "held_count": int(len(h_tks_n)),
                        "held_tickers": h_tks_n,
                        "cx": 0.0,
                        "cy": 0.0,
                    }
                )
            return groups, name_map

        def _compute_migrations(
            prev_l: Optional[np.ndarray],
            cur_l: np.ndarray,
            prev_nm: dict[int, str],
            cur_nm: dict[int, str],
        ) -> list[dict[str, Any]]:
            if prev_l is None:
                return []
            migs: list[dict[str, Any]] = []
            for ii, tk in enumerate(valid_tks):
                p_id, c_id = int(prev_l[ii]), int(cur_l[ii])
                if p_id != c_id:
                    migs.append(
                        {
                            "ticker": tk,
                            "held": tk in held_set,
                            "from_id": p_id,
                            "to_id": c_id,
                            "from_label": prev_nm.get(p_id, str(p_id)),
                            "to_label": cur_nm.get(c_id, str(c_id)),
                        }
                    )
            migs.sort(key=lambda x: (0 if x["held"] else 1, x["ticker"]))
            return migs[:12]

        sec_list = [sec_map.get(tk, "Other") for tk in valid_tks]
        n_w = len(week_dates)
        for wi, step_d in enumerate(week_dates):
            w_ts = pd.Timestamp(step_d)
            sub_ret = ret_all.loc[ret_all.index <= w_ts, valid_tks].tail(63)
            rmat = sub_ret.fillna(0.0).to_numpy(dtype=np.float64)
            sd_cols = np.std(rmat, axis=0)
            rmat = np.where(sd_cols > 1e-12, rmat, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                c_ret = np.corrcoef(rmat.T)
            c_ret = np.where(np.isfinite(c_ret), c_ret, 0.0)
            np.fill_diagonal(c_ret, 1.0)

            ret_res = cluster_correlation_matrix(c_ret, min_samples=3, optimize=True)
            ret_lbls = _align_cluster_ids(prev_ret_lbls, np.asarray(ret_res["labels"], dtype=int))
            dist_ret = np.asarray(ret_res["dist_mat"], dtype=np.float64)

            # RMT eigenportfolio cosine-similarity clustering via audited DBSCANwrapper
            load_df = self._get_date_loadings(model_id, step_d)
            rmt_sub = (
                load_df[load_df["factor_name"].astype(str).str.upper().str.contains("RMT")]
                if not load_df.empty
                else pd.DataFrame()
            )
            dom_rmt_list = ["NONE"] * len(valid_tks)
            if not rmt_sub.empty:
                rmt_piv = (
                    rmt_sub.pivot_table(index="ticker", columns="factor_name", values="loading", aggfunc="last")
                    .reindex(valid_tks)
                    .fillna(0.0)
                )
                B_rmt = rmt_piv.to_numpy(dtype=np.float64)
                col_mu = np.mean(B_rmt, axis=0, keepdims=True)
                col_sd = np.std(B_rmt, axis=0, keepdims=True)
                B_z = np.where(col_sd > 1e-12, (B_rmt - col_mu) / np.maximum(col_sd, 1e-12), 0.0)
                rmt_cols = list(rmt_piv.columns)
                for ii in range(len(valid_tks)):
                    if len(rmt_cols) > 0:
                        j_dom = int(np.argmax(np.abs(B_z[ii])))
                        sgn = "+" if B_z[ii, j_dom] >= 0 else "-"
                        dom_rmt_list[ii] = f"{rmt_cols[j_dom]} ({sgn}{abs(B_z[ii, j_dom]):.1f}σ)"
                norms = np.linalg.norm(B_z, axis=1, keepdims=True)
                U_rmt = np.where(norms > 1e-12, B_z / np.maximum(norms, 1e-12), 0.0)
                c_rmt = U_rmt @ U_rmt.T
                c_rmt = np.clip(c_rmt, -1.0, 1.0)
                np.fill_diagonal(c_rmt, 1.0)
                rmt_res = cluster_correlation_matrix(c_rmt, min_samples=3, optimize=True)
                rmt_lbls = _align_cluster_ids(prev_rmt_lbls, np.asarray(rmt_res["labels"], dtype=int))
                dist_rmt = np.asarray(rmt_res["dist_mat"], dtype=np.float64)
            else:
                rmt_res = {"n_clusters": 0, "silhouette": None, "noise_frac": 1.0, "eps": 0.0}
                rmt_lbls = np.full(len(valid_tks), -1, dtype=int)
                dist_rmt = dist_ret

            # Matched 2D Classical MDS embeddings (Return space & RMT space), Procrustes-aligned week-to-week
            pts_ret = classical_mds_2d(dist_ret)
            if prev_pts_ret is not None:
                pts_ret = procrustes_align_2d(pts_ret, prev_pts_ret)
            rad_ret = float(np.max(np.linalg.norm(pts_ret, axis=1))) if pts_ret.size else 1.0
            pts_ret_norm = pts_ret / max(rad_ret, 1e-6)

            pts_rmt = classical_mds_2d(dist_rmt)
            if prev_pts_rmt is not None:
                pts_rmt = procrustes_align_2d(pts_rmt, prev_pts_rmt)
            rad_rmt = float(np.max(np.linalg.norm(pts_rmt, axis=1))) if pts_rmt.size else 1.0
            pts_rmt_norm = pts_rmt / max(rad_rmt, 1e-6)

            ret_x_neg, ret_x_pos = _axis_pole_label(pts_ret_norm[:, 0], sec_list, "Return Dim 1")
            ret_y_neg, ret_y_pos = _axis_pole_label(pts_ret_norm[:, 1], sec_list, "Return Dim 2")
            rmt_x_neg, rmt_x_pos = _axis_pole_label(pts_rmt_norm[:, 0], sec_list, "RMT Dim 1")
            rmt_y_neg, rmt_y_pos = _axis_pole_label(pts_rmt_norm[:, 1], sec_list, "RMT Dim 2")

            ret_groups, ret_name_map = _summarize_groups(ret_lbls, pts_ret_norm, "C", sec_list, None)
            rmt_groups, rmt_name_map = _summarize_groups(rmt_lbls, pts_rmt_norm, "R", sec_list, dom_rmt_list)
            ret_migs = _compute_migrations(prev_ret_lbls, ret_lbls, prev_ret_names, ret_name_map)
            rmt_migs = _compute_migrations(prev_rmt_lbls, rmt_lbls, prev_rmt_names, rmt_name_map)

            ari_cross = float(sk_metrics.adjusted_rand_score(rmt_lbls, ret_lbls))
            nmi_cross = float(sk_metrics.normalized_mutual_info_score(rmt_lbls, ret_lbls))
            ret_stab = float(sk_metrics.adjusted_rand_score(prev_ret_lbls, ret_lbls)) if prev_ret_lbls is not None else 1.0
            rmt_stab = float(sk_metrics.adjusted_rand_score(prev_rmt_lbls, rmt_lbls)) if prev_rmt_lbls is not None else 1.0

            w_label = "Now" if wi == n_w - 1 else f"W-{n_w - 1 - wi}"
            points_rows = []
            for ii, tk in enumerate(valid_tks):
                points_rows.append(
                    {
                        "ticker": tk,
                        "sector": sec_list[ii],
                        "held": tk in held_set,
                        "x": round(float(pts_ret_norm[ii, 0]), 4),
                        "y": round(float(pts_ret_norm[ii, 1]), 4),
                        "x_ret": round(float(pts_ret_norm[ii, 0]), 4),
                        "y_ret": round(float(pts_ret_norm[ii, 1]), 4),
                        "x_rmt": round(float(pts_rmt_norm[ii, 0]), 4),
                        "y_rmt": round(float(pts_rmt_norm[ii, 1]), 4),
                        "ret_cluster": int(ret_lbls[ii]),
                        "rmt_cluster": int(rmt_lbls[ii]),
                        "ret_group_label": ret_name_map.get(int(ret_lbls[ii]), "Idiosyncratic"),
                        "rmt_group_label": rmt_name_map.get(int(rmt_lbls[ii]), "Idiosyncratic"),
                        "dom_rmt": dom_rmt_list[ii],
                    }
                )

            weeks_out.append(
                {
                    "date": step_d,
                    "label": w_label,
                    "axes": {
                        "ret": {
                            "x_title": "63d Return Correlation Axis 1 (Primary Co-Movement)",
                            "y_title": "63d Return Correlation Axis 2 (Secondary Spread)",
                            "x_neg": ret_x_neg,
                            "x_pos": ret_x_pos,
                            "y_neg": ret_y_neg,
                            "y_pos": ret_y_pos,
                        },
                        "rmt": {
                            "x_title": "RMT Residual Factor Axis 1 (Top Latent Theme)",
                            "y_title": "RMT Residual Factor Axis 2 (2nd Latent Theme)",
                            "x_neg": rmt_x_neg,
                            "x_pos": rmt_x_pos,
                            "y_neg": rmt_y_neg,
                            "y_pos": rmt_y_pos,
                        },
                    },
                    "ret_groups": ret_groups,
                    "rmt_groups": rmt_groups,
                    "ret_migrations": ret_migs,
                    "rmt_migrations": rmt_migs,
                    "metrics": {
                        "ari_rmt_vs_ret": round(ari_cross, 3),
                        "nmi_rmt_vs_ret": round(nmi_cross, 3),
                        "ret_stability_ari": round(ret_stab, 3),
                        "rmt_stability_ari": round(rmt_stab, 3),
                        "ret_n_clusters": int(ret_res["n_clusters"]),
                        "rmt_n_clusters": int(rmt_res["n_clusters"]),
                        "ret_silhouette": ret_res["silhouette"],
                        "rmt_silhouette": rmt_res["silhouette"],
                        "ret_noise_pct": round(float(ret_res["noise_frac"]) * 100.0, 1),
                        "rmt_noise_pct": round(float(rmt_res["noise_frac"]) * 100.0, 1),
                    },
                    "points": points_rows,
                }
            )
            prev_pts_ret = pts_ret
            prev_pts_rmt = pts_rmt
            prev_ret_lbls = ret_lbls
            prev_rmt_lbls = rmt_lbls
            prev_ret_names = ret_name_map
            prev_rmt_names = rmt_name_map

        result = {
            "available": True,
            "model_id": model_id,
            "as_of_date": resolved_date,
            "n_tickers": len(valid_tks),
            "n_held_in_map": sum(1 for t in valid_tks if t in held_set),
            "weeks": weeks_out,
        }
        with self._lock:
            self._cache[cache_key] = result
        return result


def create_screener_app(
    lake_dir: Optional[str | Path] = None,
    poll_interval_sec: float = 5.0,
    start_watcher: bool = True,
) -> FastAPI:
    """Create the FastAPI Dark-Mode 2-Week Factor Screener & Observatory application."""
    from FactorModeling.screener_ui import render_live_screener_html

    cfg = StorageConfig.from_env()
    target_lake = Path(lake_dir) if lake_dir is not None else cfg.datalake_dir
    store = DataLakeScreenerStore(target_lake, poll_interval_sec=poll_interval_sec)

    app = FastAPI(
        title="QuantTrading 2-Week Factor Screener & Observatory",
        version="1.0.0",
    )
    app.state.store = store

    @app.on_event("startup")
    async def _on_startup() -> None:
        if start_watcher:
            store.start_watching()

    @app.on_event("shutdown")
    async def _on_shutdown() -> None:
        store.stop_watching()

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=render_live_screener_html(static_payload=None))

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "lake_dir": str(store.lake_dir),
                "data_version": store.data_version,
                "last_change_utc": store.last_change_utc,
                "listening": store._watcher_thread is not None and store._watcher_thread.is_alive(),
                "models": [m["model_id"] for m in store.list_models()],
            }
        )

    @app.get("/api/models")
    async def get_models() -> JSONResponse:
        return JSONResponse({"models": store.list_models(), "data_version": store.data_version})

    def _parse_json_float_map(raw: Optional[str]) -> Optional[dict[str, float]]:
        if not raw or not raw.strip():
            return None
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return {str(k): float(v) for k, v in obj.items()}
        except Exception:
            pass
        return None

    @app.get("/api/screener")
    async def get_screener(
        model_id: str = Query("hrt_fundamental_ls_ext"),
        as_of_date: Optional[str] = Query(None),
        max_positions: int = Query(20, ge=1, le=30),
        max_adds: int = Query(5, ge=1, le=15),
        min_hold_days: int = Query(10, ge=1, le=30),
        entry_z_threshold: float = Query(0.85, ge=0.0, le=3.0),
        capital: float = Query(100_000.0, ge=1_000.0),
        mode: str = Query("dynamic_beta_cash"),
        max_per_sector: int = Query(4, ge=1, le=10),
        min_mdv_m: float = Query(15.0, ge=0.0),
        max_tail_risk_pct: float = Query(100.0, ge=5.0, le=100.0),
        sector: str = Query("ALL"),
        search: str = Query(""),
        sleeve_focus: str = Query("composite"),
        sleeve_weights: Optional[str] = Query(None),
        factor_tilts: Optional[str] = Query(None),
        entry_time_et: str = Query("09:40 ET"),
        exit_time_et: str = Query("15:40 ET"),
    ) -> JSONResponse:
        payload = store.build_screener_response(
            model_id=model_id,
            as_of_date=as_of_date,
            max_positions=max_positions,
            max_adds=max_adds,
            min_hold_days=min_hold_days,
            entry_z_threshold=entry_z_threshold,
            capital=capital,
            mode=mode,
            max_per_sector=max_per_sector,
            min_mdv_m=min_mdv_m,
            max_tail_risk_pct=max_tail_risk_pct,
            sector=sector,
            search=search,
            sleeve_focus=sleeve_focus,
            sleeve_weights_override=_parse_json_float_map(sleeve_weights),
            factor_tilts_override=_parse_json_float_map(factor_tilts),
            entry_time_et=entry_time_et,
            exit_time_et=exit_time_et,
        )
        return JSONResponse(payload)

    @app.get("/api/ticker/{ticker}")
    async def get_ticker_detail(
        ticker: str,
        model_id: str = Query("hrt_fundamental_ls_ext"),
        as_of_date: Optional[str] = Query(None),
        entry_time_et: str = Query("09:40 ET"),
        exit_time_et: str = Query("15:40 ET"),
    ) -> JSONResponse:
        return JSONResponse(
            store.build_ticker_detail(
                model_id=model_id,
                ticker=ticker,
                as_of_date=as_of_date,
                entry_time_et=entry_time_et,
                exit_time_et=exit_time_et,
            )
        )

    @app.get("/api/overview")
    async def get_overview(
        model_id: str = Query("hrt_fundamental_ls_ext"),
        as_of_date: Optional[str] = Query(None),
    ) -> JSONResponse:
        return JSONResponse(store.build_overview_response(model_id=model_id, as_of_date=as_of_date))

    @app.get("/api/observatory_audit")
    async def get_observatory_audit(
        model_id: str = Query("hrt_fundamental_ls_ext"),
        as_of_date: Optional[str] = Query(None),
        max_positions: int = Query(20, ge=1, le=30),
        max_adds: int = Query(5, ge=1, le=15),
        min_hold_days: int = Query(10, ge=1, le=30),
        entry_z_threshold: float = Query(0.85, ge=0.0, le=3.0),
        capital: float = Query(100_000.0, ge=1_000.0),
        mode: str = Query("dynamic_beta_cash"),
        max_per_sector: int = Query(4, ge=1, le=10),
        min_mdv_m: float = Query(15.0, ge=0.0),
        max_tail_risk_pct: float = Query(100.0, ge=5.0, le=100.0),
        sector: str = Query("ALL"),
        sleeve_focus: str = Query("composite"),
        sleeve_weights: Optional[str] = Query(None),
        factor_tilts: Optional[str] = Query(None),
    ) -> JSONResponse:
        vintage = store.build_2w_vintage_realized_audit(
            model_id=model_id,
            as_of_date=as_of_date,
            max_positions=max_positions,
            max_adds=max_adds,
            min_hold_days=min_hold_days,
            entry_z_threshold=entry_z_threshold,
            capital=capital,
            mode=mode,
            max_per_sector=max_per_sector,
            min_mdv_m=min_mdv_m,
            max_tail_risk_pct=max_tail_risk_pct,
            sector=sector,
            sleeve_focus=sleeve_focus,
            sleeve_weights_override=_parse_json_float_map(sleeve_weights),
            factor_tilts_override=_parse_json_float_map(factor_tilts),
        )
        regimes = store.build_factor_rotation_regime_audit(model_id=model_id, as_of_date=as_of_date)
        return JSONResponse({"vintage_2w": vintage, "regime_rotation": regimes})

    @app.get("/api/cluster_evolution")
    async def get_cluster_evolution(
        model_id: str = Query("hrt_fundamental_ls_ext"),
        as_of_date: Optional[str] = Query(None),
        held_tickers: Optional[str] = Query(None),
        n_weeks: int = Query(5, ge=2, le=8),
        max_universe: int = Query(75, ge=15, le=120),
    ) -> JSONResponse:
        ht_list = [t.strip().upper() for t in (held_tickers or "").split(",") if t.strip()]
        payload = store.build_cluster_evolution(
            model_id=model_id,
            as_of_date=as_of_date,
            held_tickers=ht_list,
            n_weeks=n_weeks,
            max_universe=max_universe,
        )
        return JSONResponse(payload)

    @app.post("/api/refresh")
    async def post_refresh() -> JSONResponse:
        evt = store.force_refresh()
        return JSONResponse(evt)

    @app.get("/api/events")
    async def sse_events() -> StreamingResponse:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)
        store.register_sse_queue(loop, q)

        async def _gen():
            try:
                init_msg = {
                    "event": "connected",
                    "data_version": store.data_version,
                    "last_change_utc": store.last_change_utc,
                }
                yield f"data: {json.dumps(init_msg)}\n\n"
                while True:
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=20.0)
                        yield f"data: {json.dumps(msg)}\n\n"
                    except asyncio.TimeoutError:
                        yield f": heartbeat {int(time.time())}\n\n"
            finally:
                store.unregister_sse_queue(q)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app


def export_static_screener_html(
    lake_dir: Optional[str | Path] = None,
    model_id: str = "hrt_fundamental_ls_ext",
    out_path: Optional[str | Path] = None,
    max_positions: int = 20,
    max_adds: int = 5,
    capital: float = 100_000.0,
) -> str:
    """Compile a self-contained dark-mode static snapshot of the Long-Only 2-Week Rolling Screener."""
    from FactorModeling.screener_ui import render_live_screener_html

    cfg = StorageConfig.from_env()
    target_lake = Path(lake_dir) if lake_dir is not None else cfg.datalake_dir
    store = DataLakeScreenerStore(target_lake, poll_interval_sec=60.0)
    models = store.list_models()
    screener = store.build_screener_response(
        model_id=model_id,
        as_of_date="latest",
        max_positions=max_positions,
        max_adds=max_adds,
        capital=capital,
    )
    overview = store.build_overview_response(model_id=model_id, as_of_date="latest")
    vintage = store.build_2w_vintage_realized_audit(
        model_id=model_id,
        as_of_date="latest",
        max_positions=max_positions,
        max_adds=max_adds,
        capital=capital,
    )
    regimes = store.build_factor_rotation_regime_audit(model_id=model_id, as_of_date="latest")
    held_tks_static = [it["ticker"] for it in screener["blotter"]["positions"]]
    cluster_evo = store.build_cluster_evolution(
        model_id=model_id,
        as_of_date="latest",
        held_tickers=held_tks_static,
    )

    # Preload per-ticker factor loadings for the recommended blotter + top 40 screener rows
    tickers_preload = list(
        dict.fromkeys(
            held_tks_static
            + [it["ticker"] for it in screener["universe_screener"][:40]]
        )
    )
    ticker_details: dict[str, Any] = {}
    as_of = screener["meta"]["as_of_date"]
    for tk in tickers_preload:
        try:
            ticker_details[tk] = store.build_ticker_detail(model_id=model_id, ticker=tk, as_of_date=as_of)
        except Exception:
            continue

    static_bundle = {
        "models": models,
        "screener": screener,
        "overview": overview,
        "audit": {"vintage_2w": vintage, "regime_rotation": regimes},
        "cluster_evolution": cluster_evo,
        "ticker_details": ticker_details,
    }
    html = render_live_screener_html(static_payload=static_bundle)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
    return html


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Launch the Live Dark-Mode 2-Week Factor Screener & Observatory Server."
    )
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Parquet DataLake root")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8055, help="Bind port")
    parser.add_argument("--poll-sec", type=float, default=5.0, help="DataLake Parquet change poll interval (s)")
    parser.add_argument("--export-static", default=None, help="Optional path to export offline dark-mode HTML and exit")
    parser.add_argument("--model-id", default="hrt_fundamental_ls_ext", help="Model ID for --export-static")
    args = parser.parse_args()

    if args.export_static:
        html = export_static_screener_html(
            lake_dir=args.lake_dir,
            model_id=args.model_id,
            out_path=args.export_static,
        )
        print(json.dumps({"exported": args.export_static, "bytes": len(html)}, indent=2))
        return

    import uvicorn

    app = create_screener_app(lake_dir=args.lake_dir, poll_interval_sec=args.poll_sec, start_watcher=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
