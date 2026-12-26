#include "stats_core.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace quant_stats {

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Compute Hurst exponent assuming x[0..n) has already been validated finite.
double hurst_unchecked(
    const double* x,
    std::size_t n,
    std::size_t min_lag,
    std::size_t max_lag
) {
    const std::size_t num_lags = max_lag - min_lag;
    double sum_lx = 0.0;
    double sum_ly = 0.0;
    std::vector<double> log_lags(num_lags);
    std::vector<double> log_taus(num_lags);

    for (std::size_t idx = 0; idx < num_lags; ++idx) {
        const std::size_t lag = min_lag + idx;
        const std::size_t m = n - lag;

        double mean = 0.0;
        double m2 = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            const double d = x[i + lag] - x[i];
            const double delta = d - mean;
            mean += delta / static_cast<double>(i + 1);
            const double delta2 = d - mean;
            m2 += delta * delta2;
        }
        const double variance = m2 / static_cast<double>(m);
        if (!(variance > 0.0) || !std::isfinite(variance)) {
            return kNaN;
        }
        const double tau = std::sqrt(std::sqrt(variance));
        const double lx = std::log(static_cast<double>(lag));
        const double ly = std::log(tau);
        log_lags[idx] = lx;
        log_taus[idx] = ly;
        sum_lx += lx;
        sum_ly += ly;
    }

    const double mean_lx = sum_lx / static_cast<double>(num_lags);
    const double mean_ly = sum_ly / static_cast<double>(num_lags);
    double sxx = 0.0;
    double sxy = 0.0;
    for (std::size_t idx = 0; idx < num_lags; ++idx) {
        const double dx = log_lags[idx] - mean_lx;
        const double dy = log_taus[idx] - mean_ly;
        sxx += dx * dx;
        sxy += dx * dy;
    }
    if (!(sxx > 0.0)) {
        return kNaN;
    }
    return 2.0 * (sxy / sxx);
}

// Exact Welford OLS for a single window [start, start + window).
void exact_window_ols(
    const double* x,
    const double* y,
    std::size_t start,
    std::size_t window,
    double& out_b,
    double& out_a,
    double& shift_x,
    double& shift_y,
    double& sum_dx,
    double& sum_dy,
    double& sum_dx2,
    double& sum_dxdy,
    std::size_t& bad_count
) {
    shift_x = 0.0;
    shift_y = 0.0;
    bad_count = 0;

    double mean_x = 0.0;
    double mean_y = 0.0;
    double m2_x = 0.0;
    double c_xy = 0.0;
    std::size_t good = 0;

    for (std::size_t k = 0; k < window; ++k) {
        const double xv = x[start + k];
        const double yv = y[start + k];
        if (!std::isfinite(xv) || !std::isfinite(yv)) {
            ++bad_count;
            continue;
        }
        ++good;
        const double dx = xv - mean_x;
        const double dy = yv - mean_y;
        mean_x += dx / static_cast<double>(good);
        mean_y += dy / static_cast<double>(good);
        const double dx2 = xv - mean_x;
        const double dy2 = yv - mean_y;
        m2_x += dx * dx2;
        c_xy += dx * dy2;
    }

    if (bad_count > 0 || good < window) {
        sum_dx = 0.0;
        sum_dy = 0.0;
        sum_dx2 = 0.0;
        sum_dxdy = 0.0;
        out_b = kNaN;
        out_a = kNaN;
        return;
    }

    // Re-anchor shift to the current window mean for optimal sliding-window conditioning.
    shift_x = mean_x;
    shift_y = mean_y;
    sum_dx = 0.0;
    sum_dy = 0.0;
    sum_dx2 = 0.0;
    sum_dxdy = 0.0;
    for (std::size_t k = 0; k < window; ++k) {
        const double dx = x[start + k] - shift_x;
        const double dy = y[start + k] - shift_y;
        sum_dx += dx;
        sum_dy += dy;
        sum_dx2 += dx * dx;
        sum_dxdy += dx * dy;
    }

    if (!(m2_x > 1e-15 * std::max(1.0, sum_dx2)) || !(m2_x > 0.0)) {
        out_b = kNaN;
        out_a = kNaN;
    } else {
        out_b = c_xy / m2_x;
        out_a = mean_y - out_b * mean_x;
    }
}

}  // namespace

double hurst_exponent(
    const double* x,
    std::size_t n,
    std::size_t min_lag,
    std::size_t max_lag
) {
    if (min_lag < 1 || max_lag <= min_lag + 1) {
        throw std::invalid_argument("Invalid lag range: require min_lag >= 1 and max_lag > min_lag + 1");
    }
    if (n <= max_lag) {
        throw std::invalid_argument("Series length must be greater than max_lag");
    }
    if (x == nullptr) {
        throw std::invalid_argument("Input pointer must not be null");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) {
            throw std::invalid_argument("Input series contains NaN or Inf");
        }
    }
    return hurst_unchecked(x, n, min_lag, max_lag);
}

void rolling_hurst(
    const double* x,
    std::size_t n,
    std::size_t window,
    std::size_t min_lag,
    std::size_t max_lag,
    double* out
) {
    if (min_lag < 1 || max_lag <= min_lag + 1) {
        throw std::invalid_argument("Invalid lag range: require min_lag >= 1 and max_lag > min_lag + 1");
    }
    if (window <= max_lag) {
        throw std::invalid_argument("window must be greater than max_lag");
    }
    if (n == 0) {
        return;
    }
    if (x == nullptr || out == nullptr) {
        throw std::invalid_argument("Input/output pointers must not be null for n > 0");
    }

    const std::size_t warmup = std::min(n, window - 1);
    for (std::size_t t = 0; t < warmup; ++t) {
        out[t] = kNaN;
    }
    if (n < window) {
        return;
    }

    // Track number of non-finite values in the trailing window in O(1) per step.
    std::size_t bad_count = 0;
    for (std::size_t i = 0; i < window; ++i) {
        if (!std::isfinite(x[i])) {
            ++bad_count;
        }
    }
    out[window - 1] = (bad_count == 0) ? hurst_unchecked(x, window, min_lag, max_lag) : kNaN;

    for (std::size_t t = window; t < n; ++t) {
        if (!std::isfinite(x[t - window])) {
            --bad_count;
        }
        if (!std::isfinite(x[t])) {
            ++bad_count;
        }
        out[t] = (bad_count == 0) ? hurst_unchecked(x + (t + 1 - window), window, min_lag, max_lag) : kNaN;
    }
}

void pairwise_beta_corr(
    const double* returns,
    std::size_t T,
    std::size_t N,
    std::size_t min_obs,
    double* out_beta,
    double* out_corr
) {
    if (min_obs < 2) {
        throw std::invalid_argument("min_obs must be >= 2");
    }
    if (N == 0) {
        return;
    }
    if (out_beta == nullptr || out_corr == nullptr || (T > 0 && returns == nullptr)) {
        throw std::invalid_argument("Input/output pointers must not be null");
    }

    // Transpose (T, N) row-major -> (N, T) contiguous columns for cache locality.
    std::vector<double> cols(N * T);
    for (std::size_t t = 0; t < T; ++t) {
        const double* row = returns + t * N;
        for (std::size_t j = 0; j < N; ++j) {
            cols[j * T + t] = row[j];
        }
    }

    // Diagonal entries
    for (std::size_t i = 0; i < N; ++i) {
        const double* ci = cols.data() + i * T;
        std::size_t count = 0;
        double mean = 0.0;
        double m2 = 0.0;
        for (std::size_t t = 0; t < T; ++t) {
            const double v = ci[t];
            if (!std::isfinite(v)) {
                continue;
            }
            ++count;
            const double d = v - mean;
            mean += d / static_cast<double>(count);
            m2 += d * (v - mean);
        }
        if (count >= min_obs && m2 > 0.0) {
            out_beta[i * N + i] = 1.0;
            out_corr[i * N + i] = 1.0;
        } else {
            out_beta[i * N + i] = kNaN;
            out_corr[i * N + i] = kNaN;
        }
    }

    // Upper-triangular pairwise Welford pass
    for (std::size_t i = 0; i < N; ++i) {
        const double* ci = cols.data() + i * T;
        for (std::size_t j = i + 1; j < N; ++j) {
            const double* cj = cols.data() + j * T;
            std::size_t count = 0;
            double mean_i = 0.0;
            double mean_j = 0.0;
            double m2_i = 0.0;
            double m2_j = 0.0;
            double c_ij = 0.0;

            for (std::size_t t = 0; t < T; ++t) {
                const double vi = ci[t];
                const double vj = cj[t];
                if (!std::isfinite(vi) || !std::isfinite(vj)) {
                    continue;
                }
                ++count;
                const double di = vi - mean_i;
                const double dj = vj - mean_j;
                mean_i += di / static_cast<double>(count);
                mean_j += dj / static_cast<double>(count);
                const double di2 = vi - mean_i;
                const double dj2 = vj - mean_j;
                m2_i += di * di2;
                m2_j += dj * dj2;
                c_ij += di * dj2;
            }

            if (count < min_obs) {
                out_beta[i * N + j] = kNaN;
                out_beta[j * N + i] = kNaN;
                out_corr[i * N + j] = kNaN;
                out_corr[j * N + i] = kNaN;
                continue;
            }

            out_beta[i * N + j] = (m2_i > 0.0) ? (c_ij / m2_i) : kNaN;
            out_beta[j * N + i] = (m2_j > 0.0) ? (c_ij / m2_j) : kNaN;

            if (m2_i > 0.0 && m2_j > 0.0) {
                double r = c_ij / std::sqrt(m2_i * m2_j);
                if (r > 1.0) {
                    r = 1.0;
                } else if (r < -1.0) {
                    r = -1.0;
                }
                out_corr[i * N + j] = r;
                out_corr[j * N + i] = r;
            } else {
                out_corr[i * N + j] = kNaN;
                out_corr[j * N + i] = kNaN;
            }
        }
    }
}

void rolling_ols_beta(
    const double* x,
    const double* y,
    std::size_t n,
    std::size_t window,
    double* out_beta,
    double* out_alpha
) {
    if (window < 2) {
        throw std::invalid_argument("window must be >= 2");
    }
    if (n == 0) {
        return;
    }
    if (x == nullptr || y == nullptr || out_beta == nullptr || out_alpha == nullptr) {
        throw std::invalid_argument("Input/output pointers must not be null for n > 0");
    }

    const std::size_t warmup = std::min(n, window - 1);
    for (std::size_t t = 0; t < warmup; ++t) {
        out_beta[t] = kNaN;
        out_alpha[t] = kNaN;
    }
    if (n < window) {
        return;
    }

    const double w = static_cast<double>(window);
    const std::size_t refresh_interval = std::max<std::size_t>(window, 256);

    double shift_x = 0.0;
    double shift_y = 0.0;
    double sum_dx = 0.0;
    double sum_dy = 0.0;
    double sum_dx2 = 0.0;
    double sum_dxdy = 0.0;
    std::size_t bad_count = 0;
    std::size_t since_refresh = 0;

    exact_window_ols(
        x, y, 0, window,
        out_beta[window - 1], out_alpha[window - 1],
        shift_x, shift_y, sum_dx, sum_dy, sum_dx2, sum_dxdy, bad_count
    );

    for (std::size_t t = window; t < n; ++t) {
        const std::size_t start = t + 1 - window;
        const double x_old = x[t - window];
        const double y_old = y[t - window];
        const double x_new = x[t];
        const double y_new = y[t];
        const bool old_ok = std::isfinite(x_old) && std::isfinite(y_old);
        const bool new_ok = std::isfinite(x_new) && std::isfinite(y_new);

        ++since_refresh;
        const bool need_refresh = (!old_ok && new_ok && bad_count == 1) || (since_refresh >= refresh_interval);

        if (need_refresh) {
            since_refresh = 0;
            exact_window_ols(
                x, y, start, window,
                out_beta[t], out_alpha[t],
                shift_x, shift_y, sum_dx, sum_dy, sum_dx2, sum_dxdy, bad_count
            );
            continue;
        }

        if (!old_ok) {
            --bad_count;
        }
        if (!new_ok) {
            ++bad_count;
        }

        if (bad_count > 0) {
            out_beta[t] = kNaN;
            out_alpha[t] = kNaN;
            continue;
        }

        const double dx_old = x_old - shift_x;
        const double dy_old = y_old - shift_y;
        const double dx_new = x_new - shift_x;
        const double dy_new = y_new - shift_y;

        sum_dx += dx_new - dx_old;
        sum_dy += dy_new - dy_old;
        sum_dx2 += dx_new * dx_new - dx_old * dx_old;
        sum_dxdy += dx_new * dy_new - dx_old * dy_old;

        const double sxx = sum_dx2 - (sum_dx * sum_dx) / w;
        const double sxy = sum_dxdy - (sum_dx * sum_dy) / w;

        if (!(sxx > 0.0) || sxx <= 1e-15 * std::max(1.0, sum_dx2)) {
            out_beta[t] = kNaN;
            out_alpha[t] = kNaN;
        } else {
            const double beta = sxy / sxx;
            const double mean_x = shift_x + sum_dx / w;
            const double mean_y = shift_y + sum_dy / w;
            out_beta[t] = beta;
            out_alpha[t] = mean_y - beta * mean_x;
        }
    }
}

}  // namespace quant_stats
