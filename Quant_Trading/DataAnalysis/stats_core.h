#pragma once

#include <cstddef>

namespace quant_stats {

// Estimate Hurst exponent via lagged-difference scaling:
//   tau(lag) = sqrt(std(x[lag:] - x[:-lag]))
//   H = 2 * slope(log(tau) ~ log(lag))   for lag in [min_lag, max_lag)
//
// Returns NaN if tau(lag) == 0 for any lag (e.g., constant series).
// Throws std::invalid_argument on invalid lag bounds, null input, or NaN/Inf.
double hurst_exponent(
    const double* x,
    std::size_t n,
    std::size_t min_lag = 2,
    std::size_t max_lag = 100
);

// Causal rolling Hurst exponent over trailing windows of length `window`.
// Writes length `n` into caller-owned `out`. Entries t < window - 1 and any
// window containing NaN/Inf are set to NaN.
void rolling_hurst(
    const double* x,
    std::size_t n,
    std::size_t window,
    std::size_t min_lag,
    std::size_t max_lag,
    double* out
);

// Pairwise beta and Pearson correlation matrices across a (T, N) row-major
// return panel, masking NaN/Inf independently per (i, j) pair.
//
//   out_beta[i * N + j] = cov(col_i, col_j) / var(col_i)   (slope of j on i)
//   out_corr[i * N + j] = cov(col_i, col_j) / sqrt(var(col_i) * var(col_j))
//
// Outputs are row-major (N, N). Pairs with fewer than `min_obs` jointly finite
// observations or zero variance are set to NaN.
void pairwise_beta_corr(
    const double* returns,
    std::size_t T,
    std::size_t N,
    std::size_t min_obs,
    double* out_beta,
    double* out_corr
);

// Causal rolling OLS slope and intercept (y = beta * x + alpha) over trailing
// windows of length `window`. Uses a shifted sliding window with periodic exact
// Welford refresh for full double precision on large-offset series.
void rolling_ols_beta(
    const double* x,
    const double* y,
    std::size_t n,
    std::size_t window,
    double* out_beta,
    double* out_alpha
);

}  // namespace quant_stats
