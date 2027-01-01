"""Unit tests for SEC EDGAR PIT XBRL ingestion, KKT Active-Extension & Fundamental L/S."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from FactorModeling.fundamental_ls import (
    FundamentalActiveExtConfig,
    PitFundamentalsIndex,
    compute_compounding_metrics,
    compute_dynamic_beta_target,
    run_fundamental_active_extension_backfill,
)
from FactorModeling.hrt_linear_model import LinearFactorRiskModel
from FactorModeling.universe import UniverseFilterConfig
from ReferentialData.dataLake import DataLake
from ReferentialData.secEdgarPit import parse_companyfacts_pit


class TestSecEdgarPitAndFundamentalLS(unittest.TestCase):
    def test_parse_companyfacts_separates_qtr_from_ytd_and_preserves_restatements(self) -> None:
        payload = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                # Single-quarter Q2 (91d) and 6M YTD (182d) co-existing on same (filed, end)
                                {
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "filed": "2024-08-02",
                                    "start": "2024-04-01",
                                    "end": "2024-06-30",
                                    "val": 100.0e6,
                                },
                                {
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "filed": "2024-08-02",
                                    "start": "2024-01-01",
                                    "end": "2024-06-30",
                                    "val": 220.0e6,
                                },
                                # Later restatement (10-Q/A) filed 2024-11-15 must create a NEW row, not overwrite 2024-08-02
                                {
                                    "form": "10-Q/A",
                                    "fp": "Q2",
                                    "filed": "2024-11-15",
                                    "start": "2024-04-01",
                                    "end": "2024-06-30",
                                    "val": 95.0e6,
                                },
                            ]
                        }
                    },
                    "CostOfRevenue": {
                        "units": {
                            "USD": [
                                {
                                    "form": "10-Q",
                                    "fp": "Q2",
                                    "filed": "2024-08-02",
                                    "start": "2024-04-01",
                                    "end": "2024-06-30",
                                    "val": 40.0e6,
                                }
                            ]
                        }
                    },
                    "Assets": {
                        "units": {
                            "USD": [
                                {"form": "10-Q", "fp": "Q2", "filed": "2024-08-02", "end": "2024-06-30", "val": 500.0e6}
                            ]
                        }
                    },
                }
            }
        }
        df = parse_companyfacts_pit("ACME", "0000123456", payload, min_filed_date="2020-01-01")
        self.assertEqual(len(df), 2)
        orig = df[df["filed_date"] == "2024-08-02"].iloc[0]
        rest = df[df["filed_date"] == "2024-11-15"].iloc[0]

        self.assertAlmostEqual(float(orig["revenue_qtr"]), 100.0e6)
        self.assertAlmostEqual(float(orig["gross_profit_qtr"]), 60.0e6)  # revenue - cost_of_rev fallback
        # Annualized uses the longer 182d YTD window scaled by 365.25 / 181 (date diff 2024-01-01..2024-06-30)
        self.assertGreater(float(orig["revenue_ann"]), 400.0e6)
        self.assertAlmostEqual(float(rest["revenue_qtr"]), 95.0e6)

    def test_pit_index_strict_t_plus_1_causality_and_no_rollforward_overwrite(self) -> None:
        rows = [
            {
                "ticker": "ACME",
                "cik": "0000123456",
                "filed_date": "2024-02-01",
                "period_end": "2023-12-31",
                "form": "10-K",
                "fp": "FY",
                "revenue_qtr": 100.0,
                "net_income_qtr": 10.0,
                "revenue_ann": 400.0,
                "gross_profit_ann": 200.0,
                "operating_income_ann": 60.0,
                "net_income_ann": 40.0,
                "ocf_ann": 50.0,
                "total_assets": 1000.0,
                "total_equity": 500.0,
                "total_debt": 100.0,
                "cash_and_sti": 50.0,
            },
            # Q1 2024 comparative equity-only roll-forward row filed 2024-05-02 referencing 2023-12-31
            {
                "ticker": "ACME",
                "cik": "0000123456",
                "filed_date": "2024-05-02",
                "period_end": "2023-12-31",
                "form": "10-Q",
                "fp": "Q1",
                "total_equity": 505.0,
            },
            # Q1 2024 actual quarter filed 2024-05-02
            {
                "ticker": "ACME",
                "cik": "0000123456",
                "filed_date": "2024-05-02",
                "period_end": "2024-03-31",
                "form": "10-Q",
                "fp": "Q1",
                "revenue_qtr": 115.0,
                "net_income_qtr": 15.0,
                "revenue_ann": 460.0,
                "gross_profit_ann": 230.0,
                "operating_income_ann": 70.0,
                "net_income_ann": 60.0,
                "ocf_ann": 75.0,
                "total_assets": 1050.0,
                "total_equity": 520.0,
                "total_debt": 90.0,
                "cash_and_sti": 60.0,
            },
        ]
        idx = PitFundamentalsIndex(pd.DataFrame(rows))
        mcap = np.array([1000.0])

        # On 2024-02-01 (same day as filing), strict T+1 lag means NOT yet observable
        cs_same = idx.extract_cross_section("2024-02-01", ["ACME"], mcap)
        self.assertFalse(bool(cs_same.has_filing[0]))

        # On 2024-05-02 (day of Q1 filing), ONLY 2024-02-01 filing is observable!
        cs_pre = idx.extract_cross_section("2024-05-02", ["ACME"], mcap)
        self.assertTrue(bool(cs_pre.has_filing[0]))
        self.assertAlmostEqual(float(cs_pre.book_to_market[0]), 500.0 / 1000.0, places=6)
        self.assertAlmostEqual(float(cs_pre.gp_to_assets[0]), 200.0 / 1000.0, places=6)

        # On 2024-05-03 (T+1 after Q1 filing), Q1 2024 is observable
        cs_post = idx.extract_cross_section("2024-05-03", ["ACME"], mcap)
        self.assertTrue(bool(cs_post.has_filing[0]))
        self.assertAlmostEqual(float(cs_post.book_to_market[0]), 520.0 / 1000.0, places=6)
        self.assertAlmostEqual(float(cs_post.gp_to_assets[0]), 230.0 / 1050.0, places=6)

    def test_active_extension_kkt_sigma_orthogonality_and_soft_rmt_survival(self) -> None:
        rng = np.random.default_rng(7)
        n = 40
        # 4 Stage-1 factors (Sector A, Sector B, Size, Beta) + 2 Stage-2 RMT statistical factors
        sec_a = np.r_[np.ones(20), np.zeros(20)]
        sec_b = 1.0 - sec_a
        size = rng.normal(0.0, 1.0, n)
        rmt_1 = rng.normal(0.0, 1.0, n)
        rmt_2 = rng.normal(0.0, 1.0, n)
        b_mat = np.column_stack([sec_a, sec_b, size, rmt_1, rmt_2])
        sigma_f = np.diag([2e-4, 2e-4, 5e-5, 8e-5, 6e-5])
        idio_var = rng.uniform(1e-4, 4e-4, n)

        model = LinearFactorRiskModel(
            loadings=b_mat,
            factor_cov=sigma_f,
            idio_var=idio_var,
            factor_names=["SEC_A", "SEC_B", "SIZE", "RMT_01", "RMT_02"],
        )

        # Long-only dynamic-beta market core w_core + hard neutrality on Stage-1 ONLY (not RMT_01!)
        w_core = 0.85 * (np.ones(n) / n)
        c_hard = np.column_stack([np.ones(n), sec_a, sec_b, size])

        # Alpha deliberately aligned with RMT_01 + idiosyncratic term: soft RMT penalty must NOT zero it!
        alpha = 0.01 * rmt_1 + rng.normal(0.0, 0.005, n)

        res = model.optimal_active_extension_step(
            alpha=alpha,
            core_weights=w_core,
            overlay_neutral_c=c_hard,
            risk_aversion=1.0,
            overlay_target_gross=0.80,
            overlay_max_single_weight=0.04,
        )

        # Lean Theorem 7a invariants:
        self.assertLess(abs(res.core_overlay_covariance), 1e-13)
        self.assertAlmostEqual(res.var_total, res.var_core + res.var_overlay, places=12)
        self.assertLess(float(np.max(np.abs(c_hard.T @ res.w_overlay))), 1e-10)
        # Soft RMT preserves non-zero overlay exposure while respecting the 0.04 single-name cap
        self.assertGreater(float(np.sum(np.abs(res.w_overlay))), 0.65)
        self.assertLessEqual(float(np.max(np.abs(res.w_overlay))), 0.04 + 1e-12)

        # Also test explicit constraint mode (hard_constraints_c, target_exposures_b)
        betas = rng.uniform(0.7, 1.4, n)
        res_exp = model.optimal_active_extension_step(
            alpha=alpha,
            hard_constraints_c=betas[:, None],
            target_exposures_b=np.array([0.90]),
            risk_aversion=2.0,
        )
        self.assertAlmostEqual(float(betas @ res_exp.w_core), 0.90, places=10)
        self.assertAlmostEqual(float(betas @ res_exp.w_overlay), 0.0, places=10)
        self.assertAlmostEqual(float(betas @ res_exp.w_total), 0.90, places=10)
        self.assertLess(abs(res_exp.core_overlay_covariance), 1e-13)
        self.assertAlmostEqual(res_exp.var_total, res_exp.var_core + res_exp.var_overlay, places=12)

    def test_dynamic_beta_controller_bounds_and_stress_response(self) -> None:
        cfg = FundamentalActiveExtConfig()
        rng = np.random.default_rng(42)

        # Calm bull uptrend (~11% vol, +18% annual drift, low RMT absorption)
        r_calm = rng.normal(0.0007, 0.007, 252)
        dec_bull = compute_dynamic_beta_target(
            mkt_returns_window=r_calm,
            rf_annual=0.02,
            top1_var_share=0.22,
            subspace_min_cosine=0.80,
            prev_beta_target=0.90,
            cfg=cfg,
        )
        # Crash regime (~45% vol, -25% drawdown, high RMT absorption 0.58 + subspace break)
        r_crash = rng.normal(-0.0012, 0.028, 252)
        dec_crash = compute_dynamic_beta_target(
            mkt_returns_window=r_crash,
            rf_annual=0.03,
            top1_var_share=0.58,
            subspace_min_cosine=0.15,
            prev_beta_target=0.90,
            cfg=cfg,
        )
        self.assertGreaterEqual(dec_bull.beta_target, cfg.beta_min)
        self.assertLessEqual(dec_bull.beta_target, cfg.beta_max)
        self.assertGreaterEqual(dec_crash.beta_target, cfg.beta_min)
        self.assertLessEqual(dec_crash.beta_target, cfg.beta_max)
        self.assertGreater(dec_bull.beta_target, dec_crash.beta_target + 0.30)

    def test_synthetic_end_to_end_backfill_and_incremental_noop(self) -> None:
        rng = np.random.default_rng(123)
        n_tickers = 24
        tickers = [f"EQ{i:02d}" for i in range(n_tickers)]
        dates = pd.bdate_range("2022-01-03", periods=340, tz="America/New_York")

        # Synthetic 1-factor + idio returns + fundamentals
        mkt = rng.normal(0.0004, 0.01, len(dates))
        betas = rng.uniform(0.7, 1.3, n_tickers)
        bar_rows = []
        fund_rows = []
        sm_rows = []

        for j, tk in enumerate(tickers):
            r = betas[j] * mkt + rng.normal(0.0, 0.012, len(dates))
            px = 50.0 * np.cumprod(1.0 + r)
            vol = np.full(len(dates), 800_000.0)
            for dt_ts, p in zip(dates, px):
                bar_rows.append(
                    {
                        "ticker": tk,
                        "ts": dt_ts,
                        "open": p * 0.999,
                        "high": p * 1.01,
                        "low": p * 0.99,
                        "close": p,
                        "volume": 800_000.0,
                        "vwap": p * 1.0002,
                        "transactions": 1000.0,
                        "otc": False,
                    }
                )
            sm_rows.append({"ticker": tk, "asset_type": "CS", "sic_code": 7370 if j < 12 else 3670})
            gp_base = float(rng.uniform(35.0, 90.0))
            debt_base = float(rng.uniform(50.0, 350.0))
            ag_rate = float(rng.uniform(-0.05, 0.20))
            ocf_base = float(rng.uniform(40.0, 110.0))
            for q_idx, (f_d, e_d) in enumerate(
                [
                    ("2021-11-01", "2021-09-30"),
                    ("2022-02-01", "2021-12-31"),
                    ("2022-05-01", "2022-03-31"),
                    ("2022-08-01", "2022-06-30"),
                    ("2022-11-01", "2022-09-30"),
                    ("2023-02-01", "2022-12-31"),
                ]
            ):
                assets_q = (900.0 + 25.0 * j) * ((1.0 + ag_rate) ** (q_idx / 4.0)) * 1e6
                fund_rows.append(
                    {
                        "ticker": tk,
                        "cik": f"{j + 1:010d}",
                        "filed_date": f_d,
                        "period_end": e_d,
                        "form": "10-Q",
                        "fp": "Q1",
                        "revenue_qtr": (100.0 + 5.0 * j + 2.0 * q_idx) * 1e6,
                        "gross_profit_qtr": (gp_base * 0.25 + 1.0 * q_idx) * 1e6,
                        "operating_income_qtr": (20.0 + 1.5 * j) * 1e6,
                        "net_income_qtr": (12.0 + 1.0 * j + 0.5 * q_idx) * 1e6,
                        "revenue_ann": (400.0 + 20.0 * j) * 1e6,
                        "gross_profit_ann": (gp_base * 2.5) * 1e6,
                        "operating_income_ann": (80.0 + 6.0 * j) * 1e6,
                        "net_income_ann": (50.0 + 4.0 * j) * 1e6,
                        "ocf_ann": ocf_base * 1e6,
                        "capex_ann": 10.0e6,
                        "total_assets": assets_q,
                        "total_equity": (450.0 + 18.0 * j + 10.0 * (j % 5)) * 1e6,
                        "total_debt": debt_base * 1e6,
                        "cash_and_sti": 80.0e6,
                        "shares_diluted": 50.0e6,
                    }
                )

        with tempfile.TemporaryDirectory() as tmp:
            lake_path = Path(tmp) / "lake"
            with DataLake(lake_path) as lake:
                bars_df = pd.DataFrame(bar_rows)
                lake.write_bars(bars_df, timespan="day", adjusted=True)
                lake.write_bars(bars_df, timespan="day", adjusted=False)
                lake.write_security_master(pd.DataFrame(sm_rows))
                lake.write_fundamentals_pit(pd.DataFrame(fund_rows))

            ext_cfg = FundamentalActiveExtConfig(
                model_id="test_fund_ext",
                bar_load_start_date="2022-01-01",
                oos_start_date="2022-08-01",
                holdout_split_date="2023-03-01",
                end_date="2023-12-31",
                factor_lookback_days=120,
                rebalance_every_days=5,
                min_universe_size=12,
                store_loadings=False,
            )
            uni_cfg = UniverseFilterConfig(
                min_raw_price=1.0,
                entry_mdv_dollars=1_000_000.0,
                stay_mdv_dollars=500_000.0,
                min_seasoning_days=60,
            )
            res = run_fundamental_active_extension_backfill(
                lake_dir=lake_path,
                cfg=ext_cfg,
                uni_cfg=uni_cfg,
                clear_existing=True,
            )
            self.assertGreater(res["n_snapshots"], 10)
            self.assertGreater(res["n_oos_days"], 50)
            self.assertLess(res["max_abs_core_overlay_cov"], 1e-11)
            self.assertGreaterEqual(res["borrow_saved_vs_standalone_pct"], 0.0)
            self.assertIn("full_2020_2026_compounding", res)

            # Incremental re-run on identical bars must short-circuit cleanly
            res_inc = run_fundamental_active_extension_backfill(
                lake_dir=lake_path,
                cfg=ext_cfg,
                uni_cfg=uni_cfg,
                incremental=True,
            )
            self.assertEqual(res_inc["mode"], "incremental_noop")


if __name__ == "__main__":
    unittest.main()
