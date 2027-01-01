"""Unit tests for Factor Stability, Multi-Signal Suite, Broad Universe Sync & Scheduled Pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from FactorModeling.backfill import FactorBackfillConfig, run_factor_backfill
from FactorModeling.dashboard import build_dashboard_payload, render_dashboard_html
from FactorModeling.hrt_linear_model import LinearFactorRiskModel
from FactorModeling.pipeline import run_scheduled_factor_pipeline
from FactorModeling.signals import (
    MultiSignalConfig,
    PurgedSignalCombiner,
    build_point_in_time_etf_flow_panel,
    compute_peer_lead_lag_signal,
)
from FactorModeling.stability import (
    align_and_score_factors,
    cosine_similarity_matrix,
    principal_subspace_cosines,
)
from FactorModeling.stat_arb_2w import TwoWeekStatArbConfig
from FactorModeling.universe import (
    UniverseFilterConfig,
    is_likely_common_equity_symbol,
    select_point_in_time_universe,
    sic_to_sector,
)
from ReferentialData.dataLake import DataLake
from ReferentialData.universeBarBackfill import discover_broad_equity_universe, schwab_candles_to_bars_df


class TestFactorCosineAndSubspaceStability(unittest.TestCase):
    def test_grassmann_subspace_invariance_under_internal_eigen_rotation(self) -> None:
        rng = np.random.default_rng(42)
        n = 80
        tickers = [f"T{i:03d}" for i in range(n)]
        q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(n, 2)))

        theta = np.pi / 4.0
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        q_rot = q @ rot

        cos_mat, common_n, jac = cosine_similarity_matrix(q_rot, tickers, q, tickers)
        self.assertEqual(common_n, n)
        self.assertAlmostEqual(jac, 1.0, places=12)
        self.assertAlmostEqual(float(cos_mat[0, 0]), float(np.cos(theta)), places=12)

        sub_cos = principal_subspace_cosines(q_rot, tickers, q, tickers)
        np.testing.assert_allclose(sub_cos, np.ones(2), atol=1e-12)

    def test_hungarian_rmt_matching_sign_alignment_and_dynamic_universe_overlap(self) -> None:
        rng = np.random.default_rng(99)
        n = 60
        tickers_prev = [f"EQ_{i:02d}" for i in range(n)]
        tickers_curr = [f"EQ_{i:02d}" for i in range(5, n + 5)]

        b_full = rng.normal(0.0, 1.0, size=(n + 5, 4))
        f_names = ["MARKET", "STYLE_REV_2W", "RMT_STAT_01", "RMT_STAT_02"]

        m_prev = LinearFactorRiskModel(
            loadings=b_full[:n],
            factor_cov=1e-4 * np.eye(4),
            idio_var=np.full(n, 2e-4),
            tickers=tickers_prev,
            factor_names=f_names,
        )

        b_curr = b_full[5 : n + 5].copy()
        b_curr[:, 2] = -b_full[5 : n + 5, 3]
        b_curr[:, 3] = b_full[5 : n + 5, 2]
        m_curr_raw = LinearFactorRiskModel(
            loadings=b_curr,
            factor_cov=1e-4 * np.eye(4),
            idio_var=np.full(n, 2e-4),
            tickers=tickers_curr,
            factor_names=f_names,
        )

        aligned_m, rep = align_and_score_factors(m_curr_raw, m_prev, as_of_date="2025-06-06")
        self.assertEqual(rep.common_assets_n, 55)
        self.assertAlmostEqual(rep.universe_jaccard, 55.0 / 65.0, places=12)
        self.assertAlmostEqual(rep.mean_fund_cosine, 1.0, places=12)
        self.assertAlmostEqual(rep.mean_rmt_matched_cosine, 1.0, places=12)
        self.assertAlmostEqual(rep.subspace_mean_cosine, 1.0, places=12)
        np.testing.assert_allclose(aligned_m.loadings[:, 2], b_full[5 : n + 5, 3], atol=1e-12)


class TestMultiSignalOrthogonalityAndKnowledgeCausality(unittest.TestCase):
    def test_peer_lead_lag_zero_self_leakage_and_purged_combiner_horizon_lock(self) -> None:
        rng = np.random.default_rng(123)
        n = 30
        t_obs = 65
        b_mat = np.column_stack([np.ones(n), rng.normal(0.0, 1.0, size=(n, 3))])
        model = LinearFactorRiskModel(
            loadings=b_mat,
            factor_cov=np.diag([2e-4, 1e-4, 8e-5, 6e-5]),
            idio_var=rng.uniform(1e-4, 4e-4, size=n),
            tickers=[f"S{i:02d}" for i in range(n)],
            factor_names=["MARKET", "F1", "F2", "F3"],
        )

        cc_win = rng.normal(0.0, 0.015, size=(t_obs, n))
        peer_base = compute_peer_lead_lag_signal(cc_win[-10:], model, top_k=5)

        # Perturbing asset 0's own returns by +50% must leave raw peer_lead_lag[0] identically unchanged!
        cc_perturbed = cc_win.copy()
        cc_perturbed[-10:, 0] += 0.05
        peer_pert = compute_peer_lead_lag_signal(cc_perturbed[-10:], model, top_k=5)
        self.assertAlmostEqual(float(peer_base[0]), float(peer_pert[0]), places=14)

        # Verify PurgedSignalCombiner GLS orthogonality & strict s + 1 + H <= t purge lock
        ov_win = rng.normal(0.0, 0.008, size=(t_obs, n))
        in_win = rng.normal(0.0, 0.011, size=(t_obs, n))
        fl_win = rng.normal(0.0, 5e6, size=(t_obs, n))
        mdv = np.full(n, 30e6)
        exec_px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(t_obs + 25, n)), axis=0))

        cfg_ms = MultiSignalConfig(holding_horizon_days=10)
        combiner = PurgedSignalCombiner(cfg_ms)
        sel_idx = np.arange(n, dtype=np.int64)

        bundle = combiner.evaluate_and_combine(
            as_of_idx=50,
            sel_idx=sel_idx,
            model=model,
            cc_ret_win=cc_win,
            overnight_ret_win=ov_win,
            intraday_ret_win=in_win,
            etf_dollar_flow_win=fl_win,
            mdv_63_sel=mdv,
            exec_prices_mat=exec_px,
            stat_cfg=TwoWeekStatArbConfig(),
        )

        # Every active sleeve AND composite must be strictly GLS-orthogonal to B_t: B' Sigma_eps^{-1} alpha = 0
        wb = model.loadings * model.inv_idio_var[:, None]
        for s_name, vec in bundle.sleeve_orth_z.items():
            if bundle.sleeve_active[s_name]:
                np.testing.assert_allclose(wb.T @ vec, np.zeros(4), atol=1e-10)
        np.testing.assert_allclose(wb.T @ bundle.expected_2w_alpha_orth, np.zeros(4), atol=1e-10)

        # At bar 50 + 10 = 60 (< 50 + 1 + 10 = 61), snapshot 50 MUST NOT have matured yet!
        self.assertEqual(combiner.ingest_matured_snapshots(60, exec_px), 0)
        # At bar 61 (== 50 + 1 + 10), snapshot 50 matures cleanly!
        self.assertEqual(combiner.ingest_matured_snapshots(61, exec_px), 1)

    def test_etf_flow_panel_enforces_strict_knowledge_time_lag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lake_root = Path(tmpdir) / "lake"
            dates = pd.bdate_range("2024-03-01", "2024-03-15")
            equities = ["AAPL", "MSFT"]

            with DataLake(lake_root) as lake:
                # Constituents effective 2024-03-01, processed 2024-03-01
                lake.write_etf_constituents(
                    pd.DataFrame(
                        {
                            "composite_ticker": ["XLK", "XLK"],
                            "effective_date": ["2024-03-01", "2024-03-01"],
                            "processed_date": ["2024-03-01", "2024-03-01"],
                            "constituent_ticker": ["AAPL", "MSFT"],
                            "weight": [0.20, 0.25],
                        }
                    )
                )
                # Flow 1: effective 2024-03-05, processed 2024-03-05 -> known strictly T+1 (2024-03-06)
                # Flow 2: effective 2024-03-07, delayed processed 2024-03-11 -> known strictly 2024-03-11
                lake.write_etf_nav_flows(
                    pd.DataFrame(
                        {
                            "composite_ticker": ["XLK", "XLK"],
                            "effective_date": ["2024-03-05", "2024-03-07"],
                            "processed_date": ["2024-03-05", "2024-03-11"],
                            "nav": [200.0, 202.0],
                            "fund_flow": [100_000_000.0, -50_000_000.0],
                            "shares_outstanding": [10_000_000.0, 9_750_000.0],
                        }
                    )
                )

                panel = build_point_in_time_etf_flow_panel(
                    lake, dates, equities, start_date="2024-03-01", end_date="2024-03-15"
                )

            d_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(dates)}
            # Zero flow on T+0 (2024-03-05); exact projected flow on T+1 (2024-03-06)
            self.assertEqual(float(panel[d_idx["2024-03-05"], 0]), 0.0)
            self.assertAlmostEqual(float(panel[d_idx["2024-03-06"], 0]), 20_000_000.0, places=4)
            # Delayed processed_date (2024-03-11) blocked on 2024-03-08, arrives on 2024-03-11
            self.assertEqual(float(panel[d_idx["2024-03-08"], 1]), 0.0)
            self.assertAlmostEqual(float(panel[d_idx["2024-03-11"], 1]), -12_500_000.0, places=4)


class TestDerivedDataLakeUniverseAndBackfill(unittest.TestCase):
    def test_universe_hygiene_hysteresis_and_future_split_lookahead_guard(self) -> None:
        etfs = {"SPY", "XLK", "IWV"}
        sm_types = {"AAPL": "CS", "BAD_PFD": "PFD"}
        self.assertTrue(is_likely_common_equity_symbol("AAPL", etfs, sm_types))
        self.assertFalse(is_likely_common_equity_symbol("SPY", etfs, sm_types))
        self.assertFalse(is_likely_common_equity_symbol("AGTHX", etfs, sm_types))
        self.assertFalse(is_likely_common_equity_symbol("ACME.WS", etfs, sm_types))
        self.assertFalse(is_likely_common_equity_symbol("BAD_PFD", etfs, sm_types))
        self.assertEqual(sic_to_sector(7372), "Technology")
        self.assertEqual(sic_to_sector(6021), "Financials")

        t_obs = 50
        # Col 0: normal $25 stock; Col 1: hysteresis $12M MDV; Col 2: true $3.50 penny stock;
        # Col 3: $3.50 split-adjusted pre-split giant (has_raw_close=False, $40M split-invariant MDV)
        adj_c = np.array([25.0, 25.0, 3.50, 3.50])[None, :] * np.ones((t_obs, 1))
        raw_c = adj_c.copy()
        has_raw = np.array([[True, True, True, False]] * t_obs, dtype=bool)
        dvol = np.array([20e6, 12e6, 50e6, 40e6])[None, :] * np.ones((t_obs, 1))
        cfg = UniverseFilterConfig(
            min_raw_price=5.0,
            entry_mdv_dollars=15e6,
            stay_mdv_dollars=10e6,
            mdv_window_days=20,
            min_seasoning_days=30,
        )
        sel_fresh, _, _ = select_point_in_time_universe(
            49,
            adj_c,
            raw_c,
            dvol,
            ["A", "B", "PENNY", "SPLIT_GIANT"],
            set(),
            factor_lookback_days=30,
            cfg=cfg,
            has_raw_close_mat=has_raw,
        )
        self.assertEqual(sel_fresh.tolist(), [0, 3])

        sel_hyst, _, _ = select_point_in_time_universe(
            49,
            adj_c,
            raw_c,
            dvol,
            ["A", "B", "PENNY", "SPLIT_GIANT"],
            {"B"},
            factor_lookback_days=30,
            cfg=cfg,
            has_raw_close_mat=has_raw,
        )
        self.assertEqual(sel_hyst.tolist(), [0, 1, 3])

    def test_schwab_canonical_timestamp_dedup_and_broad_discovery(self) -> None:
        # 2024-06-10 05:00:00 UTC (00:00 CDT Schwab candle) -> 2024-06-10 00:00:00 America/New_York (04:00 UTC)
        dt_ms = int(pd.Timestamp("2024-06-10 05:00:00", tz="UTC").timestamp() * 1000)
        bars_df = schwab_candles_to_bars_df(
            "NVDA",
            [{"datetime": dt_ms, "open": 120.37, "high": 123.10, "low": 117.01, "close": 121.79, "volume": 314162650}],
        )
        self.assertEqual(len(bars_df), 1)
        expected_ts = pd.Timestamp("2024-06-10 00:00:00", tz="America/New_York").tz_convert("UTC")
        self.assertEqual(bars_df["ts"].iloc[0], expected_ts)

        with tempfile.TemporaryDirectory() as tmpdir:
            lake_root = Path(tmpdir) / "lake"
            with DataLake(lake_root) as lake:
                lake.write_etf_constituents(
                    pd.DataFrame(
                        {
                            "composite_ticker": ["IWB", "IWB", "XLK"],
                            "effective_date": ["2024-06-10"] * 3,
                            "constituent_ticker": ["NVDA", "XLK", "ADI"],
                            "country_of_exchange": ["US", "US", "US"],
                            "weight": [0.06, 0.01, 0.02],
                        }
                    )
                )
                univ = discover_broad_equity_universe(lake)
                # XLK is recognized as an ETF and excluded; NVDA and ADI are discovered!
                self.assertEqual(univ, ["ADI", "NVDA"])

    def test_derived_storage_incremental_backfill_pipeline_and_dashboard(self) -> None:
        rng = np.random.default_rng(777)
        with tempfile.TemporaryDirectory() as tmpdir:
            lake_root = Path(tmpdir) / "datalake"
            logs_root = Path(tmpdir) / "logs"
            n_stocks = 20
            tickers = [f"STK{i:02d}" for i in range(n_stocks)]
            bdates = pd.bdate_range("2024-01-02", periods=105)

            f_common = rng.normal(0.0, 0.01, size=(len(bdates), 2))
            b_load = rng.normal(0.0, 0.8, size=(n_stocks, 2))
            log_p = np.cumsum(f_common @ b_load.T + rng.normal(0.0, 0.012, size=(len(bdates), n_stocks)), axis=0)
            px_mat = 50.0 * np.exp(log_p)

            def _make_hourly_rows(day_indices: range) -> list[dict[str, object]]:
                out_rows: list[dict[str, object]] = []
                for d_i in day_indices:
                    dt_val = bdates[d_i]
                    ts_open = pd.Timestamp(dt_val).tz_localize("America/New_York") + pd.Timedelta(hours=10)
                    ts_close = pd.Timestamp(dt_val).tz_localize("America/New_York") + pd.Timedelta(hours=15)
                    for s_i, tkr in enumerate(tickers):
                        c_px = float(px_mat[d_i, s_i])
                        o_px = c_px * float(1.0 + rng.normal(0.0, 0.002))
                        out_rows.append(
                            {
                                "ticker": tkr,
                                "ts": ts_open.tz_convert("UTC"),
                                "open": o_px,
                                "high": max(o_px, c_px) * 1.003,
                                "low": min(o_px, c_px) * 0.997,
                                "close": 0.5 * (o_px + c_px),
                                "volume": 600_000.0,
                                "vwap": 0.5 * (o_px + c_px),
                                "transactions": 500.0,
                                "otc": False,
                            }
                        )
                        out_rows.append(
                            {
                                "ticker": tkr,
                                "ts": ts_close.tz_convert("UTC"),
                                "open": 0.5 * (o_px + c_px),
                                "high": max(o_px, c_px) * 1.004,
                                "low": min(o_px, c_px) * 0.996,
                                "close": c_px,
                                "volume": 900_000.0,
                                "vwap": c_px * 0.9995,
                                "transactions": 800.0,
                                "otc": False,
                            }
                        )
                return out_rows

            with DataLake(lake_root) as lake:
                lake.write_bars(pd.DataFrame(_make_hourly_rows(range(0, 90))), timespan="hour", adjusted=True)
                written = lake.materialize_daily_bars_from_hourly(adjusted=True)
                self.assertEqual(len(written), 1)

                with self.assertRaises(ValueError):
                    lake.write_derived_factor_table("../bad", "snapshots", pd.DataFrame({"as_of_date": ["2024-05-01"]}))

            bf_cfg = FactorBackfillConfig(
                model_id="unit_test_2w",
                start_date="2024-01-01",
                end_date="2024-12-31",
                rebalance_every_days=5,
                holding_horizon_days=10,
                factor_lookback_days=45,
                ou_lookback_days=30,
                min_universe_size=10,
            )
            uni_cfg = UniverseFilterConfig(
                min_raw_price=5.0,
                entry_mdv_dollars=1_000_000.0,
                stay_mdv_dollars=500_000.0,
                mdv_window_days=20,
                min_seasoning_days=35,
            )
            summary_init = run_factor_backfill(lake_dir=lake_root, bf_cfg=bf_cfg, uni_cfg=uni_cfg)
            n_snaps_init = int(summary_init["n_snapshots"])
            n_oos_init = int(summary_init["n_oos_days"])
            self.assertGreaterEqual(n_snaps_init, 8)
            self.assertIn("sleeve_net_sharpes_vwap_t1", summary_init)

            # Running incremental immediately with no new bars must no-op cleanly
            summary_noop = run_factor_backfill(
                lake_dir=lake_root, bf_cfg=bf_cfg, uni_cfg=uni_cfg, incremental=True
            )
            self.assertEqual(summary_noop["status"], "up_to_date")

            # Append 15 new trading days and run incremental append!
            with DataLake(lake_root) as lake:
                lake.write_bars(pd.DataFrame(_make_hourly_rows(range(90, 105))), timespan="hour", adjusted=True)
                lake.materialize_daily_bars_from_hourly(adjusted=True, overwrite_years=True)

            summary_inc = run_factor_backfill(
                lake_dir=lake_root, bf_cfg=bf_cfg, uni_cfg=uni_cfg, incremental=True
            )
            self.assertEqual(summary_inc["mode"], "incremental_append")
            self.assertGreater(int(summary_inc["n_snapshots"]), n_snaps_init)
            self.assertEqual(int(summary_inc["n_oos_days"]), n_oos_init + 15)

            # Verify automated scheduled pipeline orchestrator & dashboard compilation
            pipe_res = run_scheduled_factor_pipeline(
                lake_dir=lake_root,
                logs_dir=logs_root,
                model_id="unit_test_2w",
                skip_bar_sync=True,
                skip_etf_flow_sync=True,
                skip_dashboard=False,
            )
            self.assertEqual(pipe_res["status"], "ok")
            self.assertTrue(Path(pipe_res["dashboard"]["path"]).is_file())

            payload = build_dashboard_payload(lake_dir=lake_root, model_id="unit_test_2w")
            self.assertEqual(payload["model_id"], "unit_test_2w")
            self.assertIn("tug_of_war", payload["oos"]["sleeves"])
            out_html = Path(tmpdir) / "dash.html"
            html = render_dashboard_html(lake_dir=lake_root, model_id="unit_test_2w", out_path=out_html)
            self.assertTrue(out_html.is_file())
            self.assertIn("HRT Linear Factor, RMT Spectrum &amp; Mid-Frequency Alpha Observatory", html)


if __name__ == "__main__":
    unittest.main()
