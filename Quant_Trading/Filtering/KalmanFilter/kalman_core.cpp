#include "kalman_core.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace quant_filtering {

namespace {

constexpr double kLog2Pi = 1.83787706640934548356;

inline void require_finite(double value, const char* msg) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(msg);
    }
}

}  // namespace

double univariate_filter(
    const double* y,
    std::size_t n,
    double init_mu,
    double init_cov,
    double obs_cov,
    double trans_cov,
    double* out_mean,
    double* out_cov,
    double* out_innov,
    double* out_innov_var
) {
    require_finite(init_mu, "init_mu must be finite");
    require_finite(init_cov, "init_cov must be finite");
    require_finite(obs_cov, "obs_cov must be finite");
    require_finite(trans_cov, "trans_cov must be finite");
    if (init_cov < 0.0 || obs_cov < 0.0 || trans_cov < 0.0) {
        throw std::invalid_argument("init_cov, obs_cov, and trans_cov must be >= 0");
    }

    if (n == 0) {
        return 0.0;
    }
    if (y == nullptr || out_mean == nullptr || out_cov == nullptr) {
        throw std::invalid_argument("Input/output pointers must not be null for n > 0");
    }

    double mu = init_mu;
    double P = init_cov;
    double log_lik = 0.0;

    for (std::size_t t = 0; t < n; ++t) {
        const double yt = y[t];
        if (!std::isfinite(yt)) {
            throw std::invalid_argument("Input series y contains NaN or Inf");
        }

        const double mu_pred = mu;
        const double P_pred = (t == 0) ? P : (P + trans_cov);

        const double S = P_pred + obs_cov;
        if (!(S > 0.0) || !std::isfinite(S)) {
            throw std::invalid_argument("Degenerate innovation variance S <= 0");
        }

        const double innov = yt - mu_pred;
        const double K = P_pred / S;

        mu = mu_pred + K * innov;
        // Scalar Joseph form: (1 - K)^2 * P_pred + K^2 * R
        const double omk = 1.0 - K;
        P = omk * P_pred * omk + K * obs_cov * K;
        if (P < 0.0) {
            P = 0.0;
        }

        out_mean[t] = mu;
        out_cov[t] = P;
        if (out_innov != nullptr) {
            out_innov[t] = innov;
        }
        if (out_innov_var != nullptr) {
            out_innov_var[t] = S;
        }
        log_lik += -0.5 * (kLog2Pi + std::log(S) + (innov * innov) / S);
    }

    return log_lik;
}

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
    double* out_innov,
    double* out_innov_var
) {
    require_finite(delta, "delta must be finite");
    require_finite(obs_cov, "obs_cov must be finite");
    if (delta < 0.0 || delta >= 1.0) {
        throw std::invalid_argument("delta must satisfy 0.0 <= delta < 1.0");
    }
    if (obs_cov < 0.0) {
        throw std::invalid_argument("obs_cov must be >= 0");
    }
    if (init_mean == nullptr || init_cov == nullptr) {
        throw std::invalid_argument("init_mean and init_cov must not be null");
    }

    double b = init_mean[0];
    double a = init_mean[1];
    double P00 = init_cov[0];
    double P01 = init_cov[1];
    double P10 = init_cov[2];
    double P11 = init_cov[3];

    require_finite(b, "init_mean[0] must be finite");
    require_finite(a, "init_mean[1] must be finite");
    require_finite(P00, "init_cov[0,0] must be finite");
    require_finite(P01, "init_cov[0,1] must be finite");
    require_finite(P10, "init_cov[1,0] must be finite");
    require_finite(P11, "init_cov[1,1] must be finite");

    if (std::abs(P01 - P10) > 1e-12) {
        throw std::invalid_argument("init_cov must be symmetric");
    }
    P01 = 0.5 * (P01 + P10);
    P10 = P01;

    const double det = P00 * P11 - P01 * P10;
    if (P00 < -1e-12 || P11 < -1e-12 || det < -1e-12) {
        throw std::invalid_argument("init_cov must be positive semidefinite");
    }

    if (n == 0) {
        return 0.0;
    }
    if (x == nullptr || y == nullptr || out_means == nullptr || out_covs == nullptr) {
        throw std::invalid_argument("Input/output pointers must not be null for n > 0");
    }

    const double q_diag = delta / (1.0 - delta);
    double log_lik = 0.0;

    for (std::size_t t = 0; t < n; ++t) {
        const double xt = x[t];
        const double yt = y[t];
        if (!std::isfinite(xt) || !std::isfinite(yt)) {
            throw std::invalid_argument("Input series x or y contains NaN or Inf");
        }

        // Predict step (F = I_2, Q = q_diag * I_2)
        const double pp00 = (t == 0) ? P00 : (P00 + q_diag);
        const double pp01 = P01;
        const double pp10 = P10;
        const double pp11 = (t == 0) ? P11 : (P11 + q_diag);

        // Innovation: y_t - H_t * theta_pred, where H_t = [x_t, 1]
        const double innov = yt - (xt * b + a);

        // P_pred * H_t^T
        const double ph0 = pp00 * xt + pp01;
        const double ph1 = pp10 * xt + pp11;

        // Innovation variance: S = H_t * P_pred * H_t^T + R
        const double S = xt * ph0 + ph1 + obs_cov;
        if (!(S > 0.0) || !std::isfinite(S)) {
            throw std::invalid_argument("Degenerate innovation variance S <= 0");
        }

        // Kalman gain K = (P_pred * H_t^T) / S
        const double inv_s = 1.0 / S;
        const double k0 = ph0 * inv_s;
        const double k1 = ph1 * inv_s;

        // State update
        b += k0 * innov;
        a += k1 * innov;

        // Exact 2x2 Joseph-form covariance update:
        //   A = I - K * H_t = [[1 - k0*xt, -k0], [-k1*xt, 1 - k1]]
        //   P = A * P_pred * A^T + R * K * K^T
        const double a00 = 1.0 - k0 * xt;
        const double a01 = -k0;
        const double a10 = -k1 * xt;
        const double a11 = 1.0 - k1;

        const double ap00 = a00 * pp00 + a01 * pp10;
        const double ap01 = a00 * pp01 + a01 * pp11;
        const double ap10 = a10 * pp00 + a11 * pp10;
        const double ap11 = a10 * pp01 + a11 * pp11;

        double np00 = ap00 * a00 + ap01 * a01 + obs_cov * k0 * k0;
        double np01 = ap00 * a10 + ap01 * a11 + obs_cov * k0 * k1;
        double np10 = ap10 * a00 + ap11 * a01 + obs_cov * k1 * k0;
        double np11 = ap10 * a10 + ap11 * a11 + obs_cov * k1 * k1;

        // Enforce exact symmetry and non-negative diagonal
        const double sym01 = 0.5 * (np01 + np10);
        P00 = (np00 < 0.0) ? 0.0 : np00;
        P01 = sym01;
        P10 = sym01;
        P11 = (np11 < 0.0) ? 0.0 : np11;

        const std::size_t m_off = t * 2;
        out_means[m_off] = b;
        out_means[m_off + 1] = a;

        const std::size_t c_off = t * 4;
        out_covs[c_off] = P00;
        out_covs[c_off + 1] = P01;
        out_covs[c_off + 2] = P10;
        out_covs[c_off + 3] = P11;

        if (out_innov != nullptr) {
            out_innov[t] = innov;
        }
        if (out_innov_var != nullptr) {
            out_innov_var[t] = S;
        }
        log_lik += -0.5 * (kLog2Pi + std::log(S) + (innov * innov) / S);
    }

    return log_lik;
}

}  // namespace quant_filtering
