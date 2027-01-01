"""Unit tests for the Dark-Mode 2-Week Factor Screener Server, API & DataLake Watcher."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from FactorModeling.screener_app import (
    DataLakeScreenerStore,
    create_screener_app,
    export_static_screener_html,
)
from ReferentialData.dataLake import DataLake


def _seed_derived_model(lake_path: Path, model_id: str = "hrt_fundamental_ls_ext") -> None:
    rng = np.random.default_rng(11)
    sectors = ["Technology", "Financials", "HealthCare", "Industrials", "Energy"]
    tickers = [f"STK{i:02d}" for i in range(30)]
    as_of = "2026-12-30"

    snap_df = pd.DataFrame(
        [
            {
                "as_of_date": as_of,
                "n_universe": len(tickers),
                "n_factors_total": 12,
                "n_factors_fund": 9,
                "n_factors_rmt": 3,
                "n_glitches_filtered": 1,
                "t_raw": 252,
                "q_eff_residual": 0.4,
                "mp_sigma_noise_sq": 0.85,
                "mp_threshold": 2.45,
                "top1_eigenvalue": 10.5,
                "top1_var_share": 0.31,
                "explained_var_share": 0.55,
                "mean_fund_cosine": 0.96,
                "min_fund_cosine": 0.91,
                "mean_rmt_matched_cosine": 0.81,
                "min_rmt_matched_cosine": 0.65,
                "subspace_mean_cosine": 0.95,
                "subspace_min_cosine": 0.88,
                "universe_jaccard": 0.99,
                "beta_target": 0.85,
                "mkt_vol_21d_ann": 0.15,
                "edgar_coverage_ratio": 0.97,
                "w_sleeve_accrual_conservatism": 0.45,
                "w_sleeve_quality_value": 0.35,
                "w_sleeve_sue_pead": 0.10,
                "w_sleeve_earnings_peer_lead_lag": 0.10,
            }
        ]
    )

    z_comp = np.linspace(2.6, -2.6, len(tickers))
    asset_rows = []
    loading_rows = []
    for i, tk in enumerate(tickers):
        sec = sectors[i % len(sectors)]
        asset_rows.append(
            {
                "as_of_date": as_of,
                "ticker": tk,
                "sector": sec,
                "raw_close": 40.0 + 3.0 * i,
                "mdv_63": (25.0 + 2.0 * i) * 1e6,
                "market_cap": (10.0 + 1.5 * i) * 1e9,
                "market_beta": 0.8 + 0.02 * i,
                "idio_vol_daily": 0.014 + 0.0003 * (i % 7),
                "total_vol_daily": 0.021 + 0.0004 * (i % 7),
                "has_edgar_filing": True,
                "days_since_filing": 22.0,
                "book_to_market": 0.45,
                "ocf_to_ev": 0.08,
                "gp_to_assets": 0.32,
                "net_debt_to_assets": 0.12,
                "accruals_cash_conv": 0.05 if z_comp[i] > 0 else -0.06,
                "asset_growth_yoy": 0.04 if z_comp[i] > 0 else 0.25,
                "sue_score": 1.2 if z_comp[i] > 0 else -1.1,
                "sur_score": 0.9 if z_comp[i] > 0 else -0.8,
                "z_accrual_conservatism": float(z_comp[i] * 0.9),
                "z_quality_value": float(z_comp[i] * 0.7),
                "z_sue_pead": float(z_comp[i] * 0.4),
                "z_earnings_peer_lead_lag": float(z_comp[i] * 0.2),
                "z_composite": float(z_comp[i]),
                "alpha_orth_2w": float(z_comp[i] * 0.004),
                "target_weight": float(z_comp[i] * 0.01),
            }
        )
        for fname, val in (
            ("STYLE_VALUE", float(rng.normal(0.0, 1.0))),
            ("STYLE_PROFITABILITY", float(rng.normal(0.0, 1.0))),
            ("RMT_STAT_01", float(rng.normal(0.0, 0.5))),
        ):
            loading_rows.append(
                {"as_of_date": as_of, "ticker": tk, "factor_name": fname, "loading": val}
            )

    spec_df = pd.DataFrame(
        [
            {
                "as_of_date": as_of,
                "rank": rk,
                "raw_eigenvalue": max(0.5, 11.0 / rk),
                "variance_share": 0.03,
                "ipr": 0.02,
                "effective_participation": 50.0,
                "mp_threshold": 2.45,
                "regime_class": "rmt_signal" if rk <= 4 else "rmt_bulk",
            }
            for rk in range(1, 16)
        ]
    )

    oos_dates = pd.bdate_range("2026-11-02", periods=30)
    oos_df = pd.DataFrame(
        {
            "trade_date": [d.strftime("%Y-%m-%d") for d in oos_dates],
            "rf_daily": 0.04 / 252.0,
            "gross_pnl": rng.normal(0.0005, 0.008, len(oos_dates)),
            "net_pnl": rng.normal(0.0004, 0.008, len(oos_dates)),
            "net_pnl_mkt_1x": rng.normal(0.0005, 0.010, len(oos_dates)),
            "net_pnl_beta_core": rng.normal(0.0004, 0.008, len(oos_dates)),
            "net_pnl_ls_funded": rng.normal(0.0002, 0.002, len(oos_dates)),
            "net_pnl_accrual_conservatism": rng.normal(0.0001, 0.001, len(oos_dates)),
            "net_pnl_quality_value": rng.normal(0.0001, 0.001, len(oos_dates)),
            "net_pnl_sue_pead": rng.normal(-0.0001, 0.001, len(oos_dates)),
            "net_pnl_earnings_peer_lead_lag": rng.normal(0.0, 0.001, len(oos_dates)),
            "turnover": np.full(len(oos_dates), 0.05),
            "factor_tilt_pnl": np.zeros(len(oos_dates)),
            "idio_tilt_pnl": np.zeros(len(oos_dates)),
            "factor_timing_pnl": np.zeros(len(oos_dates)),
            "idio_timing_pnl": np.zeros(len(oos_dates)),
        }
    )

    with DataLake(lake_path) as lake:
        lake.write_derived_factor_table(model_id, "snapshots", snap_df)
        lake.write_derived_factor_table(model_id, "asset_diagnostics", pd.DataFrame(asset_rows))
        lake.write_derived_factor_table(model_id, "factor_loadings", pd.DataFrame(loading_rows))
        lake.write_derived_factor_table(model_id, "eigen_spectrum", spec_df)
        lake.write_derived_factor_table(model_id, "oos_performance", oos_df)


class TestScreenerApp(unittest.TestCase):
    def test_screener_api_blotter_caps_ticker_detail_and_watcher_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lake_path = Path(tmp) / "lake"
            _seed_derived_model(lake_path)

            app = create_screener_app(lake_dir=lake_path, poll_interval_sec=60.0, start_watcher=False)
            client = TestClient(app)

            # 1. HTML root serves dark-mode Long-Only Rolling UI
            r_root = client.get("/")
            self.assertEqual(r_root.status_code, 200)
            self.assertIn("2-Week Long-Only Rolling Factor Screener", r_root.text)
            self.assertIn('class="dark"', r_root.text)

            # 2. Health & Models
            r_h = client.get("/api/health").json()
            self.assertEqual(r_h["status"], "ok")
            self.assertIn("hrt_fundamental_ls_ext", r_h["models"])

            # 3. Rolling Long-Only blotter: 0 shorts, 0% margin, <= max_adds=5 new adds, <= max_positions=20
            r_sc = client.get(
                "/api/screener",
                params={
                    "model_id": "hrt_fundamental_ls_ext",
                    "max_positions": 20,
                    "max_adds": 5,
                    "capital": 200000,
                    "mode": "dynamic_beta_cash",
                    "max_per_sector": 4,
                    "sleeve_weights": '{"accrual_conservatism": 0.6, "quality_value": 0.4, "sue_pead": 0.0, "earnings_peer_lead_lag": 0.0}',
                    "factor_tilts": '{"STYLE_VALUE": -0.5}',
                },
            )
            self.assertEqual(r_sc.status_code, 200)
            payload = r_sc.json()
            self.assertEqual(payload["meta"]["horizon_days"], 10)
            self.assertIn("09:40 ET", payload["meta"]["entry_timestamp_et"])
            self.assertIn("15:40 ET", payload["meta"]["exit_timestamp_et"])
            self.assertIn("sue_pead", payload["meta"]["glossary"])
            self.assertTrue(payload["blotter"]["long_only"])
            self.assertEqual(len(payload["blotter"]["shorts"]), 0)
            self.assertEqual(payload["blotter"]["summary"]["margin_used_pct"], 0.0)
            self.assertLessEqual(len(payload["blotter"]["positions"]), 20)
            self.assertLessEqual(payload["blotter"]["summary"]["n_new_adds"], 5)
            self.assertGreater(len(payload["blotter"]["positions"]), 0)
            self.assertGreater(len(payload["blotter"]["positions"][0]["drivers"]), 0)
            self.assertGreater(len(payload["blotter"]["summary"]["style_exposures"]), 0)
            self.assertGreater(len(payload["blotter"]["summary"]["rmt_themes"]), 0)
            self.assertIn("theme_label", payload["blotter"]["summary"]["rmt_themes"][0])
            self.assertLessEqual(payload["blotter"]["summary"]["invested_pct"], 100.01)
            # Strict max_add / max_book dollar deployment cap & frozen whole shares
            self.assertAlmostEqual(payload["blotter"]["summary"]["max_deploy_usd"], 50000.0, places=2)
            self.assertLessEqual(
                payload["blotter"]["summary"]["today_new_deploy_usd"],
                payload["blotter"]["summary"]["max_deploy_usd"] + 1e-6,
            )
            pos0 = payload["blotter"]["positions"][0]
            self.assertIn("BUY ", pos0["order_action"])
            self.assertGreater(pos0["shares_held"], 0)
            self.assertAlmostEqual(pos0["entry_cost_usd"], pos0["shares_held"] * pos0["entry_px"], places=2)

            # 3b. Cluster evolution endpoint returns valid schema
            r_evo = client.get("/api/cluster_evolution", params={"model_id": "hrt_fundamental_ls_ext"})
            self.assertEqual(r_evo.status_code, 200)
            self.assertIn("available", r_evo.json())

            # 4. Per-ticker factor attribution drill-down
            top_tk = payload["blotter"]["positions"][0]["ticker"]
            r_tk = client.get(f"/api/ticker/{top_tk}", params={"model_id": "hrt_fundamental_ls_ext"})
            self.assertEqual(r_tk.status_code, 200)
            tk_data = r_tk.json()
            self.assertEqual(tk_data["ticker"], top_tk)
            self.assertGreaterEqual(len(tk_data["factor_loadings"]), 2)
            self.assertEqual(len(tk_data["sleeves"]), 4)

            # 5. Overview & Observatory Audit (2W Vintage + Factor-Rotation Regimes)
            r_ov = client.get("/api/overview", params={"model_id": "hrt_fundamental_ls_ext"})
            self.assertEqual(r_ov.status_code, 200)
            self.assertIn("Active Extension", r_ov.json()["oos"]["curves"])

            r_aud = client.get("/api/observatory_audit", params={"model_id": "hrt_fundamental_ls_ext"})
            self.assertEqual(r_aud.status_code, 200)
            aud_json = r_aud.json()
            self.assertIn("vintage_2w", aud_json)
            self.assertTrue(aud_json["regime_rotation"]["available"])
            self.assertGreater(len(aud_json["regime_rotation"]["scorecard"]), 0)
            self.assertIn("upside_p90_2w_pct", payload["blotter"]["longs"][0])
            self.assertIn("downside_cvar95_2w_pct", payload["blotter"]["longs"][0])

            # 6. Manual refresh bumps data_version
            v_before = client.get("/api/health").json()["data_version"]
            r_ref = client.post("/api/refresh").json()
            self.assertEqual(r_ref["data_version"], v_before + 1)

            # 7. Offline static dark-mode export works cleanly
            out_html = Path(tmp) / "static_dark.html"
            html_str = export_static_screener_html(lake_dir=lake_path, out_path=out_html)
            self.assertTrue(out_html.is_file())
            self.assertIn("STK00", html_str)


if __name__ == "__main__":
    unittest.main()
