#pragma once

#include <cstddef>

namespace quant_filtering {

// Exact 1D random-walk local-level Kalman filter with Joseph-form covariance update.
//
// Model:
//   theta_t = theta_{t-1} + w_t,   w_t ~ N(0, trans_cov)
//   y_t     = theta_t     + v_t,   v_t ~ N(0, obs_cov)
//
// Timing convention (matches pykalman):
//   t = 0: prior = (init_mu, init_cov), then update with y[0].
//   t > 0: predict (P + trans_cov), then update with y[t].
//
// Caller-owned buffers:
//   out_mean, out_cov         : length n (required when n > 0)
//   out_innov, out_innov_var  : length n or nullptr (optional)
//
// Returns the total Gaussian marginal log-likelihood.
double univariate_filter(
    const double* y,
    std::size_t n,
    double init_mu,
    double init_cov,
    double obs_cov,
    double trans_cov,
    double* out_mean,
    double* out_cov,
    double* out_innov = nullptr,
    double* out_innov_var = nullptr
);

// Exact 2D time-varying slope/intercept Kalman filter with Joseph-form covariance update.
//
// Model:
//   theta_t = [beta_t, alpha_t]^T
//   theta_t = theta_{t-1} + w_t,          w_t ~ N(0, Q), Q = (delta / (1 - delta)) * I_2
//   y_t     = beta_t * x_t + alpha_t + v_t,  v_t ~ N(0, obs_cov)
//
// Timing convention (matches pykalman):
//   t = 0: prior = (init_mean, init_cov), then update with (x[0], y[0]).
//   t > 0: predict (P + Q), then update with (x[t], y[t]).
//
// Caller-owned buffers:
//   init_mean                 : length 2 ([beta0, alpha0])
//   init_cov                  : length 4 row-major ([P00, P01, P10, P11])
//   out_means                 : length 2 * n row-major, shape (n, 2)
//   out_covs                  : length 4 * n row-major, shape (n, 2, 2)
//   out_innov, out_innov_var  : length n or nullptr (optional)
//
// Returns the total Gaussian marginal log-likelihood.
double pairs_slope_intercept_filter(
    const double* x,
    const double* y,
    std::size_t n,
    double delta,
    double obs_cov,
    const double init_mean[2],
    const double init_cov[4],
    double* out_means,
    double* out_covs,
    double* out_innov = nullptr,
    double* out_innov_var = nullptr
);

}  // namespace quant_filtering
