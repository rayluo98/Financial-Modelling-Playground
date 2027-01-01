"""Automated Daily/Weekday Referential Bar Sync, Incremental Factor Population & Dashboard Job.

Orchestrates the end-to-end derived factor refresh cycle so scheduled jobs (e.g.
Windows Task Scheduler ``QuantTrading_FactorModelPipeline`` invoking
``deploy/run_factor_pipeline.ps1``) keep ``datalake/derived/factor_models/``
continuously populated without manual intervention:

  1. Syncs ``market_bars/timespan=day/adjusted=true`` across the broad ~1,800-equity
     constituent universe (2-month rolling incremental refresh for completed names +
     10-year backfill for newly added index constituents, with automatic Massive
     fallback if unattended Schwab 7-day OAuth expires).
  2. Incrementally refreshes trailing 21-day ``etf_nav_flows`` from Massive ETF Global
     and stale-filing (>70d) point-in-time SEC EDGAR XBRL ``fundamentals_pit`` rows
     (both best-effort; non-fatal if offline so derived factor generation never blocks).
  3. Runs ``FactorModeling.backfill.run_factor_backfill(..., incremental=True)`` for
     ``hrt_hybrid_2w`` AND ``FactorModeling.fundamental_ls.run_fundamental_active_extension_backfill(..., incremental=True)``
     for ``hrt_fundamental_ls_ext`` to atomically append newly realized OOS trading days
     and weekly factor snapshots.
  4. Recompiles ``<datalake>/derived/factor_models/model_id={model_id}/dashboard.html``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from configLoader import StorageConfig
from FactorModeling.backfill import FactorBackfillConfig, run_factor_backfill
from FactorModeling.dashboard import render_dashboard_html
from FactorModeling.universe import UniverseFilterConfig
from ReferentialData.dataLake import DataLake
from ReferentialData.massiveData import MASSIVE_BASE_URL, resolve_api_key
from ReferentialData.massiveEtfBackfill import fetch_nav_year

logger = logging.getLogger(__name__)


def _is_pid_running_local(pid_path: Path) -> bool:
    if not pid_path.is_file():
        return False
    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def sync_recent_etf_nav_flows(
    lake_dir: str | Path,
    lookback_days: int = 21,
    api_key: Optional[str] = None,
    session: Optional[requests.Session] = None,
) -> dict[str, Any]:
    """Best-effort incremental refresh of recent ``etf_nav_flows`` rows."""
    today = dt.date.today()
    start_str = (today - dt.timedelta(days=max(3, int(lookback_days)))).isoformat()
    end_str = today.isoformat()

    try:
        key = resolve_api_key(api_key)
    except ValueError as exc:
        logger.warning("Skipping ETF NAV flow incremental sync (no Massive API key): %s", exc)
        return {"status": "skipped_no_key", "rows_written": 0}

    owns_sess = session is None
    http = session or requests.Session()
    if owns_sess:
        http.headers.update({"Authorization": f"Bearer {key}", "Accept": "application/json"})

    try:
        df = fetch_nav_year(http, start_date=start_str, end_date=end_str, base_url=MASSIVE_BASE_URL)
        rows = len(df)
        if not df.empty:
            with DataLake(lake_dir) as lake:
                lake.write_etf_nav_flows(df)
        return {"status": "ok", "window": f"{start_str}..{end_str}", "rows_written": rows}
    except Exception as exc:
        logger.warning("Best-effort ETF NAV flow sync failed (%s); continuing with cached lake flows.", exc)
        return {"status": "warn_failed", "error": str(exc)[:250], "rows_written": 0}
    finally:
        if owns_sess:
            http.close()


def run_scheduled_factor_pipeline(
    lake_dir: Optional[str | Path] = None,
    logs_dir: Optional[str | Path] = None,
    model_id: str = "hrt_hybrid_2w",
    fundamental_model_id: Optional[str] = "hrt_fundamental_ls_ext",
    full_rebuild: bool = False,
    skip_bar_sync: bool = False,
    skip_etf_flow_sync: bool = False,
    skip_edgar_sync: bool = False,
    skip_dashboard: bool = False,
    bar_sync_fn: Optional[Callable[..., dict[str, Any]]] = None,
    etf_sync_fn: Callable[..., dict[str, Any]] = sync_recent_etf_nav_flows,
    edgar_sync_fn: Optional[Callable[..., dict[str, Any]]] = None,
    fundamental_update_fn: Optional[Callable[..., dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Execute one idempotent, PID-guarded factor & signal population run."""
    t0 = time.perf_counter()
    cfg = StorageConfig.from_env()
    target_lake = Path(lake_dir) if lake_dir is not None else cfg.datalake_dir
    target_logs = Path(logs_dir) if logs_dir is not None else cfg.logs_dir
    target_logs.mkdir(parents=True, exist_ok=True)

    pid_path = target_logs / "factor_pipeline.pid"
    if _is_pid_running_local(pid_path):
        existing_pid = pid_path.read_text(encoding="utf-8").strip()
        logger.info("Factor pipeline PID %s already running; skipping overlap.", existing_pid)
        return {"status": "skipped_already_running", "existing_pid": existing_pid}

    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    try:
        report: dict[str, Any] = {
            "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "model_id": model_id,
            "lake_dir": str(target_lake),
        }

        if not skip_bar_sync:
            actual_bar_fn = bar_sync_fn
            if actual_bar_fn is None:
                from ReferentialData.universeBarBackfill import run_universe_bar_backfill

                actual_bar_fn = run_universe_bar_backfill
            report["bar_sync"] = actual_bar_fn(
                lake_dir=target_lake,
                logs_dir=target_logs,
                incremental=not full_rebuild,
            )
        else:
            report["bar_sync"] = {"status": "skipped"}

        if not skip_etf_flow_sync:
            report["etf_flow_sync"] = etf_sync_fn(lake_dir=target_lake, lookback_days=21)
        else:
            report["etf_flow_sync"] = {"status": "skipped"}

        if not skip_edgar_sync and (target_lake / "fundamentals_pit").is_dir():
            try:
                actual_edgar_fn = edgar_sync_fn
                if actual_edgar_fn is None:
                    from ReferentialData.secEdgarPit import run_sec_edgar_backfill

                    actual_edgar_fn = run_sec_edgar_backfill
                report["sec_edgar_sync"] = actual_edgar_fn(
                    lake_dir=target_lake,
                    logs_dir=target_logs,
                    incremental=True,
                    stale_filing_age_days=70,
                )
            except Exception as exc:
                logger.warning("Best-effort SEC EDGAR incremental sync failed (%s); continuing with cached PIT filings.", exc)
                report["sec_edgar_sync"] = {"status": "warn_failed", "error": str(exc)[:250]}
        else:
            report["sec_edgar_sync"] = {"status": "skipped"}

        today_str = (dt.date.today() + dt.timedelta(days=1)).isoformat()
        bf_cfg = FactorBackfillConfig(
            model_id=model_id,
            start_date="2020-01-01",
            end_date=today_str,
            signal_mode="composite",
        )
        report["factor_update"] = run_factor_backfill(
            lake_dir=target_lake,
            bf_cfg=bf_cfg,
            uni_cfg=UniverseFilterConfig(),
            incremental=not full_rebuild,
            clear_existing=full_rebuild,
        )

        if fundamental_model_id and (target_lake / "fundamentals_pit").is_dir():
            try:
                if fundamental_update_fn is not None:
                    report["fundamental_ls_update"] = fundamental_update_fn(
                        lake_dir=target_lake,
                        model_id=fundamental_model_id,
                        incremental=not full_rebuild,
                    )
                else:
                    from FactorModeling.fundamental_ls import (
                        FundamentalActiveExtConfig,
                        run_fundamental_active_extension_backfill,
                    )

                    ext_cfg = FundamentalActiveExtConfig(
                        model_id=fundamental_model_id,
                        end_date=today_str,
                    )
                    report["fundamental_ls_update"] = run_fundamental_active_extension_backfill(
                        lake_dir=target_lake,
                        cfg=ext_cfg,
                        uni_cfg=UniverseFilterConfig(),
                        incremental=not full_rebuild,
                        clear_existing=full_rebuild,
                    )
            except Exception as exc:
                logger.warning("Fundamental active-extension incremental update failed (%s).", exc)
                report["fundamental_ls_update"] = {"status": "warn_failed", "error": str(exc)[:250]}
        else:
            report["fundamental_ls_update"] = {"status": "skipped"}

        if not skip_dashboard:
            dash_out = target_lake / "derived" / "factor_models" / f"model_id={model_id}" / "dashboard.html"
            html = render_dashboard_html(
                lake_dir=target_lake,
                model_id=model_id,
                out_path=dash_out,
            )
            report["dashboard"] = {
                "path": str(dash_out),
                "bytes": len(html),
            }
            if fundamental_model_id and (target_lake / "derived" / "factor_models" / f"model_id={fundamental_model_id}" / "snapshots").is_dir():
                try:
                    from FactorModeling.screener_app import export_static_screener_html

                    ext_dash_out = (
                        target_lake
                        / "derived"
                        / "factor_models"
                        / f"model_id={fundamental_model_id}"
                        / "dashboard.html"
                    )
                    ext_html = export_static_screener_html(
                        lake_dir=target_lake,
                        model_id=fundamental_model_id,
                        out_path=ext_dash_out,
                    )
                    report["fundamental_dashboard"] = {
                        "path": str(ext_dash_out),
                        "bytes": len(ext_html),
                    }
                except Exception as exc:
                    logger.warning("Fundamental dashboard render skipped (%s).", exc)

        report["status"] = "ok"
        report["elapsed_sec"] = round(time.perf_counter() - t0, 2)

        latest_json = target_logs / f"factor_pipeline_{model_id}_latest.json"
        tmp_json = latest_json.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        os.replace(tmp_json, latest_json)
        return report
    finally:
        pid_path.unlink(missing_ok=True)


def main() -> None:
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s: %(message)s",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    cfg = StorageConfig.from_env()
    parser = argparse.ArgumentParser(
        description="Automated incremental bar sync, derived factor population & dashboard updater."
    )
    parser.add_argument("--lake-dir", default=str(cfg.datalake_dir), help="Target Parquet DataLake directory")
    parser.add_argument("--logs-dir", default=str(cfg.logs_dir), help="Directory for PID lock & run summaries")
    parser.add_argument("--model-id", default="hrt_hybrid_2w", help="Derived factor model ID")
    parser.add_argument(
        "--fundamental-model-id",
        default="hrt_fundamental_ls_ext",
        help="Derived fundamental active-extension model ID (pass '' to skip)",
    )
    parser.add_argument("--full-rebuild", action="store_true", help="Force full 2020..present rebuild instead of incremental")
    parser.add_argument("--skip-bar-sync", action="store_true", help="Skip constituent daily bar refresh")
    parser.add_argument("--skip-etf-flow-sync", action="store_true", help="Skip incremental ETF NAV flow refresh")
    parser.add_argument("--skip-edgar-sync", action="store_true", help="Skip incremental SEC EDGAR PIT filing refresh")
    parser.add_argument("--skip-dashboard", action="store_true", help="Skip recompiling dashboard.html")
    args = parser.parse_args()

    res = run_scheduled_factor_pipeline(
        lake_dir=args.lake_dir,
        logs_dir=args.logs_dir,
        model_id=args.model_id,
        fundamental_model_id=(args.fundamental_model_id.strip() or None),
        full_rebuild=args.full_rebuild,
        skip_bar_sync=args.skip_bar_sync,
        skip_etf_flow_sync=args.skip_etf_flow_sync,
        skip_edgar_sync=args.skip_edgar_sync,
        skip_dashboard=args.skip_dashboard,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
