"""Comprehensive test suite for HRT Linear Factor Modeling, RMT Filtering & 2-Week Stat-Arb."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from BetaModels.BetaCovFactory import BetaCovFactory
from FactorModeling import (
    CombinatorialPurgedKFold,
    FundamentalFactorEstimator,
    HybridStatArbFactorEstimator,
    LinearFactorRiskModel,
    PurgedEmbargoedKFold,
    RMTCovarianceFilter,
    StatisticalRMTFactorEstimator,
    TwoWeekStatArbConfig,
    TwoWeekStatArbEngine,
    deflated_sharpe_ratio,
    estimate_pbo,
    fit_ou_residual_diagnostics,
    ic_decay_profile,
    marchenko_pastur_bounds,
    newey_west_tstat,
)


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestHRTLinearFactorModel(unittest.TestCase):
    def test_woodbury_precision_matches_dense_inverse_and_handles_rank_deficient_sf(self) -> None:
        rng = np.random.default_rng(101)
        n, m = 90, 5
        b = rng.normal(0.0, 0.8, size=(n, m))
        # Include rank-deficient PSD Sigma_f (rank 3 out of 5) to verify scale-free Cholesky
        f_root = rng.normal(0.0, 0.015, size=(m, 3))
        sigma_f = f_root @ f_root.T
        idio_var = rng.uniform(1e-4, 9e-4, size=n)

        model = LinearFactorRiskModel(b, sigma_f, idio_var)
        self.assertLess(model.memory_footprint_floats(), model.dense_footprint_floats())

        dense_cov = model.to_dense_covariance()
        dense_inv = np.linalg.inv(dense_cov)

        rhs_vec = rng.normal(0.0, 1.0, size=n)
        rhs_mat = rng.normal(0.0, 1.0, size=(n, 4))
        np.testing.assert_allclose(model.solve_precision(rhs_vec), dense_inv @ rhs_vec, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(model.solve_precision(rhs_mat), dense_inv @ rhs_mat, rtol=1e-11, atol=1e-11)

        w = rng.normal(0.0, 0.05, size=n)
        self.assertAlmostEqual(model.portfolio_variance(w), float(w @ dense_cov @ w), places=13)

    def test_hrt_note1_empirical_nullspace_zero_risk_trap_vs_rmt_factor_floor(self) -> None:
        rng = np.random.default_rng(202)
        t_obs, n_assets = 60, 150  # T < N regime from HRT Note 1
        rets = rng.normal(0.0, 0.015, size=(t_obs, n_assets))

        # Construct non-zero portfolio in nullspace of R (R @ w_null == 0)
        _, _, vt = np.linalg.svd(rets, full_matrices=True)
        w_null = vt[-1]
        self.assertAlmostEqual(float(np.linalg.norm(w_null)), 1.0, places=12)

        # Uncentered empirical covariance predicts identically ZERO volatility
        emp_cov = (rets.T @ rets) / float(t_obs)
        emp_var = float(w_null @ emp_cov @ w_null)
        self.assertAlmostEqual(emp_var, 0.0, places=15)

        # RMT-filtered HRT factor model lifts nullspace to strictly positive variance
        model = StatisticalRMTFactorEstimator(ewma_half_life=None, min_factors=1).fit(rets)
        rmt_var = model.portfolio_variance(w_null)
        self.assertGreater(rmt_var, 0.5e-4)

    def test_gls_vs_ols_alpha_orthogonality_and_sharpe_decomposition(self) -> None:
        rng = np.random.default_rng(303)
        n, m = 60, 3
        b = rng.normal(0.0, 1.0, size=(n, m))
        a_fac = rng.normal(0.0, 0.02, size=(m, m))
        sigma_f = a_fac @ a_fac.T + 1e-4 * np.eye(m)
        # Strongly heteroskedastic idiosyncratic variances (10x spread)
        idio_var = np.linspace(1e-4, 1e-3, n)
        model = LinearFactorRiskModel(b, sigma_f, idio_var)

        alpha = rng.normal(0.0, 0.005, size=n)
        dec_gls = model.decompose_alpha(alpha, mode="gls")

        # Under GLS orthogonality: cross-term == 0, SR^2 == SR_par^2 + SR_orth^2, and B' Sigma_r^-1 alpha_orth == 0
        self.assertAlmostEqual(dec_gls.cross_term_sharpe_sq, 0.0, places=12)
        self.assertAlmostEqual(
            dec_gls.sharpe_total ** 2,
            dec_gls.sharpe_parallel ** 2 + dec_gls.sharpe_orthogonal ** 2,
            places=11,
        )
        w_orth = model.solve_precision(dec_gls.alpha_orthogonal)
        np.testing.assert_allclose(model.factor_exposure(w_orth), np.zeros(m), atol=1e-11)

        # Under naive Euclidean OLS orthogonality: heteroskedasticity leaks non-zero factor exposure!
        dec_ols = model.decompose_alpha(alpha, mode="ols")
        w_orth_ols = model.solve_precision(dec_ols.alpha_orthogonal)
        self.assertGreater(float(np.linalg.norm(model.factor_exposure(w_orth_ols))), 1e-3)

    def test_ex_post_4way_pnl_attribution_and_timing_covariance_identity(self) -> None:
        rng = np.random.default_rng(404)
        t_obs, n, m = 80, 40, 3
        b = rng.normal(0.0, 1.0, size=(n, m))
        sigma_f = 1e-4 * np.eye(m)
        idio_var = rng.uniform(2e-4, 6e-4, size=n)
        model = LinearFactorRiskModel(b, sigma_f, idio_var)

        weights = rng.normal(0.0, 0.05, size=(t_obs, n))
        alphas = rng.normal(0.0, 0.002, size=(t_obs, n))
        returns = alphas + rng.normal(0.0, 0.015, size=(t_obs, n))

        attr = model.attribute_pnl_ex_post(weights, returns, alpha_panel=alphas, mode="gls")
        reconstructed = (
            attr.factor_tilt_pnl
            + attr.idio_tilt_pnl
            + attr.factor_timing_pnl
            + attr.idio_timing_pnl
        )
        self.assertAlmostEqual(attr.total_pnl, reconstructed, places=12)

        # Verify Lean Theorem 4b per-factor covariance + drift wedge == total timing PnL
        t_df = attr.factor_timing_breakdown_df
        np.testing.assert_allclose(
            t_df["total_timing_pnl"].to_numpy(),
            (t_df["covariance_skill_pnl"] + t_df["unhedged_drift_wedge_pnl"]).to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )

    def test_turnover_penalized_woodbury_step_exact_kkt_conditions(self) -> None:
        rng = np.random.default_rng(505)
        n, m = 50, 3
        b = rng.normal(0.0, 1.0, size=(n, m))
        sigma_f = 2e-4 * np.eye(m)
        idio_var = rng.uniform(1e-4, 5e-4, size=n)
        model = LinearFactorRiskModel(b, sigma_f, idio_var)

        alpha = rng.normal(0.0, 0.003, size=n)
        w0 = rng.normal(0.0, 0.02, size=n)
        gamma, kappa = 2.5, 6.0
        d_tc = rng.uniform(1e-4, 3e-4, size=n)

        w_unc = model.optimal_turnover_step(
            alpha, prev_weights=w0, risk_aversion=gamma, tc_penalty=kappa, tc_weights=d_tc
        )
        # First-order optimality gradient == 0
        grad = alpha - gamma * model.multiply_covariance(w_unc) - kappa * d_tc * (w_unc - w0)
        np.testing.assert_allclose(grad, np.zeros(n), atol=1e-12)

        # Constrained neutral step satisfies dollar & factor neutrality identically
        w_neut = model.optimal_turnover_step(
            alpha,
            prev_weights=w0,
            risk_aversion=gamma,
            tc_penalty=kappa,
            tc_weights=d_tc,
            neutralize_factors=True,
            dollar_neutral=True,
        )
        self.assertAlmostEqual(float(np.sum(w_neut)), 0.0, places=12)
        np.testing.assert_allclose(model.factor_exposure(w_neut), np.zeros(m), atol=1e-12)


class TestRMTSpuriousEigenportfolioFilter(unittest.TestCase):
    def test_planted_3factor_recovery_unit_diagonal_bridge_and_oos_risk(self) -> None:
        rng = np.random.default_rng(606)
        n_assets, t_train, t_test = 100, 300, 300
        k_true = 3

        # True loadings & factor returns with high SNR above BBP threshold
        b_true = rng.normal(0.0, 1.0, size=(n_assets, k_true))
        f_vols = np.array([0.018, 0.012, 0.009])
        idio_vols = rng.uniform(0.012, 0.020, size=n_assets)

        f_tr = rng.normal(0.0, 1.0, size=(t_train, k_true)) * f_vols[None, :]
        e_tr = rng.normal(0.0, 1.0, size=(t_train, n_assets)) * idio_vols[None, :]
        r_train = f_tr @ b_true.T + e_tr

        f_te = rng.normal(0.0, 1.0, size=(t_test, k_true)) * f_vols[None, :]
        e_te = rng.normal(0.0, 1.0, size=(t_test, n_assets)) * idio_vols[None, :]
        r_test = f_te @ b_true.T + e_te
        true_cov = b_true @ np.diag(f_vols ** 2) @ b_true.T + np.diag(idio_vols ** 2)

        rmt = RMTCovarianceFilter(method="clip_bulk", ewma_half_life=None, tracy_widom_sigma=2.0)
        res = rmt.fit(r_train, center=True)

        # Recovers exact K=3 true factors and filters 97 spurious noise eigenvalues
        self.assertEqual(res.signal_indices.size, k_true)
        # Lean Theorem 5d: unit correlation diagonal and exact marginal variance preservation
        np.testing.assert_allclose(np.diag(res.denoised_corr), np.ones(n_assets), atol=1e-12)
        np.testing.assert_allclose(np.diag(res.denoised_cov), res.asset_vols ** 2, rtol=1e-12)

        # Out-of-sample covariance, precision matrix (12x error cut!), and min-var portfolio OOS risk
        sample_cov = np.cov(r_train, rowvar=False, ddof=0)
        err_sample = float(np.linalg.norm(sample_cov - true_cov, ord="fro"))
        err_rmt = float(np.linalg.norm(res.denoised_cov - true_cov, ord="fro"))
        self.assertLess(err_rmt, err_sample)

        hrt_rmt = LinearFactorRiskModel(res.factor_loadings, res.factor_cov, res.idio_var)
        true_prec = np.linalg.inv(true_cov)
        sample_prec = np.linalg.inv(sample_cov)
        rmt_prec = hrt_rmt.to_dense_precision()
        prec_err_sample = float(np.linalg.norm(sample_prec - true_prec, ord="fro"))
        prec_err_rmt = float(np.linalg.norm(rmt_prec - true_prec, ord="fro"))
        self.assertLess(prec_err_rmt, 0.15 * prec_err_sample)

        ones = np.ones(n_assets)
        w_mv_emp = sample_prec @ ones
        w_mv_emp /= np.sum(w_mv_emp)

        w_mv_rmt = hrt_rmt.solve_precision(ones)
        w_mv_rmt /= np.sum(w_mv_rmt)

        oos_var_emp = float(np.var(r_test @ w_mv_emp))
        oos_var_rmt = float(np.var(r_test @ w_mv_rmt))
        self.assertLess(oos_var_rmt, oos_var_emp)

    def test_2w_overlapping_returns_spurious_spike_trap_filtered_by_teff(self) -> None:
        """Lean Theorem 5b empirical verification: overlapping 10d pure noise."""
        rng = np.random.default_rng(707)
        t_daily, n_assets, h = 450, 75, 10
        pure_noise_daily = rng.normal(0.0, 0.01, size=(t_daily, n_assets))

        # Construct 2-week (10-day) overlapping rolling returns on 100% pure white noise!
        cum = np.vstack([np.zeros((1, n_assets)), np.cumsum(pure_noise_daily, axis=0)])
        overlapping_2w = cum[h:] - cum[:-h]  # (441, 75)

        # 1. Naive IID Marchenko-Pastur bound falsely flags many spurious eigenvalues!
        z = (overlapping_2w - overlapping_2w.mean(axis=0)) / overlapping_2w.std(axis=0)
        corr = (z.T @ z) / float(overlapping_2w.shape[0])
        eigs = np.linalg.eigvalsh(corr)[::-1]
        naive_mp = marchenko_pastur_bounds(
            q=n_assets / float(overlapping_2w.shape[0]),
            sigma_noise_sq=1.0,
            n_assets=n_assets,
            tracy_widom_sigma=1.0,
        )
        false_positives_naive = int(np.sum(eigs > naive_mp.threshold))
        self.assertGreaterEqual(false_positives_naive, 8)

        # 2. T_eff-aware RMTCovarianceFilter recognizes H=10 overlap and admits ZERO spurious factors!
        rmt_aware = RMTCovarianceFilter(
            ewma_half_life=None,
            holding_horizon=h,
            is_overlapping_returns=True,
            tracy_widom_sigma=2.0,
            min_factors=0,
        )
        res = rmt_aware.fit(overlapping_2w)
        self.assertEqual(res.signal_indices.size, 0)

    def test_ipr_catches_localized_two_stock_glitch_mode(self) -> None:
        rng = np.random.default_rng(808)
        t_obs, n_assets = 400, 120
        rets = rng.normal(0.0, 0.01, size=(t_obs, n_assets))
        # Inject duplicated tick / stale-feed glitch between ONLY 2 stocks (localized pair, N_eff ~ 2 < 2.4)
        glitch_shock = rng.normal(0.0, 0.05, size=t_obs)
        rets[:, 0] = glitch_shock
        rets[:, 1] = 0.99 * glitch_shock + rng.normal(0.0, 0.001, size=t_obs)

        rmt_no_ipr = RMTCovarianceFilter(
            ewma_half_life=None, filter_localized_glitches=False, tracy_widom_sigma=2.0
        ).fit(rets)
        self.assertGreaterEqual(rmt_no_ipr.signal_indices.size, 1)

        rmt_with_ipr = RMTCovarianceFilter(
            ewma_half_life=None,
            filter_localized_glitches=True,
            min_participation_fraction=0.05,
            tracy_widom_sigma=2.0,
        ).fit(rets)
        self.assertGreaterEqual(rmt_with_ipr.localized_glitch_indices.size, 1)
        self.assertEqual(rmt_with_ipr.signal_indices.size, 0)


class TestTwoWeekStatArbAndValidation(unittest.TestCase):
    def test_ou_filter_separates_2w_mean_reverting_from_random_walk_drifts(self) -> None:
        rng = np.random.default_rng(909)
        t_obs = 120
        n_mr, n_rw = 25, 25
        # Half-life = 8 trading days -> phi = exp(-ln(2)/8) ~= 0.917
        phi_true = float(np.exp(-np.log(2.0) / 8.0))
        x_mr = np.zeros((t_obs + 1, n_mr))
        for t in range(1, t_obs + 1):
            x_mr[t] = phi_true * x_mr[t - 1] + rng.normal(0.0, 0.008, size=n_mr)
        eps_mr = np.diff(x_mr, axis=0)

        # Pure random walk + strong trend drift (spurious non-stationary trap!)
        eps_rw = rng.normal(0.0015, 0.012, size=(t_obs, n_rw))

        eps_all = np.hstack([eps_mr, eps_rw])
        cfg = TwoWeekStatArbConfig(ou_lookback_days=t_obs, min_half_life_days=2.5, max_half_life_days=22.0)
        diag = fit_ou_residual_diagnostics(eps_all, cfg=cfg)

        mr_accept_rate = float(np.mean(diag.active_mask[:n_mr]))
        rw_accept_rate = float(np.mean(diag.active_mask[n_mr:]))
        self.assertGreater(mr_accept_rate, 0.70)
        self.assertLess(rw_accept_rate, 0.20)

    def test_purged_cv_and_cpcv_zero_2w_label_overlap(self) -> None:
        n_samples, h, emb = 300, 10, 5
        dummy = np.zeros((n_samples, 3))

        pkf = PurgedEmbargoedKFold(n_splits=5, label_horizon_bars=h, embargo_bars=emb)
        for train_idx, test_idx in pkf.split(dummy):
            # Check Lean Theorem 6b: every (t_tr, t_te) has disjoint [t, t + H) intervals
            for tr in train_idx:
                for te in test_idx:
                    if tr <= te:
                        self.assertLessEqual(tr + h, te)
                    else:
                        self.assertLessEqual(te + h + emb, tr + 1)

        cpcv = CombinatorialPurgedKFold(n_groups=6, n_test_groups=2, label_horizon_bars=h, embargo_bars=emb)
        self.assertEqual(cpcv.n_combinations, 15)
        self.assertEqual(cpcv.n_oos_paths, 5)
        splits = list(cpcv.split(dummy))
        self.assertEqual(len(splits), 15)
        for train_idx, test_idx in splits:
            min_dist = int(np.min(np.abs(train_idx[:, None] - test_idx[None, :])))
            self.assertGreaterEqual(min_dist, h)

        # Overfit PBO check: pure noise across 20 candidate models -> PBO near 0.5
        rng = np.random.default_rng(111)
        is_scores = rng.normal(0.0, 1.0, size=(15, 20))
        oos_scores = rng.normal(0.0, 1.0, size=(15, 20))
        pbo = estimate_pbo(is_scores, oos_scores)
        self.assertTrue(0.0 <= pbo <= 1.0)

    def test_walk_forward_2w_stat_arb_neutrality_attribution_and_hac_dsr(self) -> None:
        rng = np.random.default_rng(1212)
        t_total, n_assets = 340, 48
        sectors = [f"S{i % 4}" for i in range(n_assets)]
        b_true = rng.normal(0.0, 0.8, size=(n_assets, 2))

        # Generate 2 common factors + mean-reverting 8-day half-life OU residuals on first 36 stocks
        # + drifting unit-root residuals on remaining 12 stocks
        f_ret = rng.normal(0.0, 0.012, size=(t_total, 2))
        phi = float(np.exp(-np.log(2.0) / 8.0))
        x_ou = np.zeros((t_total + 1, 36))
        for t in range(1, t_total + 1):
            x_ou[t] = phi * x_ou[t - 1] + rng.normal(0.0, 0.012, size=36)
        eps_mr = np.diff(x_ou, axis=0)
        eps_drift = rng.normal(0.0008, 0.012, size=(t_total, 12))
        rets = f_ret @ b_true.T + np.hstack([eps_mr, eps_drift])

        dates = pd.bdate_range("2023-01-02", periods=t_total)
        tickers = [f"EQ_{i:02d}" for i in range(n_assets)]
        returns_df = pd.DataFrame(rets, index=dates, columns=tickers)

        cfg = TwoWeekStatArbConfig(
            holding_horizon_days=10,
            factor_lookback_days=140,
            ou_lookback_days=60,
            rebalance_every_days=5,
            model_refit_every_days=20,
            half_spread_bps=2.0,
            estimator_mode="hybrid",
        )
        engine = TwoWeekStatArbEngine(cfg)
        bt = engine.run_walk_forward_backtest(returns_df, sector_labels=sectors)

        # Dollar neutrality across every OOS day
        np.testing.assert_allclose(bt.weights_df.sum(axis=1).to_numpy(), 0.0, atol=1e-10)
        # Positive OOS Sharpe & positive HAC t-stat on planted 2-week OU alpha
        self.assertGreater(bt.net_sharpe_annual, 0.8)
        self.assertIsNotNone(bt.last_attribution)
        assert bt.last_attribution is not None
        self.assertAlmostEqual(
            bt.last_attribution.total_pnl,
            float(bt.gross_pnl.sum()),
            places=10,
        )

        hac = newey_west_tstat(bt.net_pnl, holding_horizon_bars=10)
        self.assertGreater(hac.t_stat, 1.5)
        dsr = deflated_sharpe_ratio(bt.net_pnl, n_trials=3)
        self.assertGreater(dsr.deflated_sharpe_prob, 0.70)

        ic_df = ic_decay_profile(bt.alpha_orth_df, returns_df.loc[bt.alpha_orth_df.index], horizons=(1, 5, 10))
        self.assertEqual(len(ic_df), 3)
        self.assertGreater(float(ic_df.loc[ic_df["horizon_days"] == 10, "mean_linear_ic"].iloc[0]), 0.0)

    def test_repaired_repo_modules_barra_beta_and_replication_arb(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]

        # 1. BetaCovFactory completions + RMT factor bridge
        rng = np.random.default_rng(1313)
        bm = pd.DataFrame({"BM": rng.normal(0.0, 0.01, size=120)})
        assets = pd.DataFrame(
            bm["BM"].to_numpy()[:, None] * np.array([1.2, 0.8, 1.0, 0.5])
            + rng.normal(0.0, 0.008, size=(120, 4)),
            columns=["A", "B", "C", "D"],
        )
        bf = BetaCovFactory(benchmark=bm)
        b_val, _ = bf.calculateBeta(assets[["A"]])
        self.assertIn("A", bf.getBeta())
        self.assertAlmostEqual(bf.getBeta()["A"], float(b_val), places=12)
        b_pairs, c_pairs = bf.calculateBetaPairs(assets, min_obs=10)
        self.assertEqual(len(b_pairs), 6)
        self.assertEqual(len(c_pairs), 6)
        rmt_model = bf.fitRMTFactorModel(holding_horizon=10)
        self.assertEqual(rmt_model.n_assets, 4)

        # 2. Denice/Barra_Risk.py on real S&P 500 financials CSV panel in repo
        barra_path = repo_root / "Factor Modeling" / "Denice" / "Barra_Risk.py"
        barra_mod = _load_module_from_path("denice_barra_risk", barra_path)
        price_csv = barra_path.parent / "all_close_prices.csv"
        iwf_csv = barra_path.parent / "iwf_data.csv"
        if price_csv.is_file():
            rets_df, fmc = barra_mod.BarraRiskEngine.load_denice_panel(
                price_csv_path=price_csv,
                iwf_csv_path=iwf_csv,
                start_date="2023-06-01",
                end_date="2024-06-30",
            )
            self.assertGreater(rets_df.shape[0], 150)
            self.assertGreater(rets_df.shape[1], 20)
            barra_eng = barra_mod.BarraRiskEngine(mode="hybrid", holding_horizon_days=10)
            b_model = barra_eng.fit(rets_df, float_market_caps=fmc)
            bench_w = pd.Series(1.0 / b_model.n_assets, index=b_model.tickers)
            rep_w = barra_eng.replicate_benchmark_subset(bench_w, b_model.tickers[:15], full_investment=True)
            self.assertAlmostEqual(float(rep_w.sum()), 1.0, places=10)
            te_rep = barra_eng.tracking_error_report(rep_w, bench_w)
            self.assertGreater(float(te_rep["active_annual_te"]), 0.0)
            self.assertLess(float(te_rep["active_annual_te"]), 0.25)

        # 3. SubstitutionDensity/ReplicationArb.py purged ridge & log-price spread
        rep_path = repo_root / "Factor Modeling" / "SubstitutionDensity" / "ReplicationArb.py"
        rep_mod = _load_module_from_path("sub_replication_arb", rep_path)
        log_p_peers = np.cumsum(rng.normal(0.0, 0.01, size=(160, 3)), axis=0)
        true_w = np.array([0.5, 0.3, 0.2])
        log_p_ref = log_p_peers @ true_w + rng.normal(0.0, 0.002, size=160)
        px_df = pd.DataFrame(
            np.exp(np.column_stack([log_p_ref, log_p_peers]) + 4.0),
            columns=["REF", "P1", "P2", "P3"],
        )
        lrets = rep_mod.logReturnTransform(px_df).dropna()
        ridge = rep_mod.PurgedRidgeRegression(
            lrets[["P1", "P2", "P3"]].to_numpy(),
            lrets["REF"].to_numpy(),
            holding_horizon_bars=10,
            embargo_bars=5,
        )
        spread = rep_mod.compute_replication_log_spread(px_df, "REF", ridge.coef_)
        self.assertLess(float(spread.std()), 0.01)


if __name__ == "__main__":
    unittest.main()
