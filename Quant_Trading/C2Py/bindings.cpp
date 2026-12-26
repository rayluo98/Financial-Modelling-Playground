#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <stdexcept>

#include "DataAnalysis/stats_core.h"
#include "Filtering/KalmanFilter/kalman_core.h"
#include "PathSignatures/p_metric.h"

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// ---------------------------------------------------------------------------
// path_signatures bindings
// ---------------------------------------------------------------------------
double pvar_1d(const FloatArray& arr, double p) {
    const py::buffer_info info = arr.request();
    if (info.ndim != 1) {
        throw std::invalid_argument("Expected a 1D array for pvar");
    }
    const auto* ptr = static_cast<const double*>(info.ptr);
    const auto n = static_cast<std::size_t>(info.shape[0]);

    py::gil_scoped_release release;
    return p_var_real::pvar(ptr, n, p);
}

double pvar_norm_1d(const FloatArray& arr, double p) {
    const py::buffer_info info = arr.request();
    if (info.ndim != 1) {
        throw std::invalid_argument("Expected a 1D array for pvar_norm");
    }
    const auto* ptr = static_cast<const double*>(info.ptr);
    const auto n = static_cast<std::size_t>(info.shape[0]);

    py::gil_scoped_release release;
    return p_var_real::pvar_norm(ptr, n, p);
}

py::array_t<double> pvar_batch_2d(const FloatArray& arr, double p, bool return_norm) {
    const py::buffer_info info = arr.request();
    if (info.ndim != 2) {
        throw std::invalid_argument("Expected a 2D array for pvar_batch");
    }
    const auto rows = static_cast<std::size_t>(info.shape[0]);
    const auto cols = static_cast<std::size_t>(info.shape[1]);
    const auto* in_ptr = static_cast<const double*>(info.ptr);

    py::array_t<double> out(static_cast<py::ssize_t>(rows));
    auto* out_ptr = static_cast<double*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        for (std::size_t r = 0; r < rows; ++r) {
            const double* row_ptr = in_ptr + r * cols;
            out_ptr[r] = return_norm
                             ? p_var_real::pvar_norm(row_ptr, cols, p)
                             : p_var_real::pvar(row_ptr, cols, p);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// filtering bindings (Kalman filters)
// ---------------------------------------------------------------------------
py::tuple py_univariate_filter(
    const FloatArray& y,
    double init_mu,
    double init_cov,
    double obs_cov,
    double trans_cov
) {
    const py::buffer_info y_info = y.request();
    if (y_info.ndim != 1) {
        throw std::invalid_argument("Expected a 1D array for y");
    }
    const auto n = static_cast<std::size_t>(y_info.shape[0]);
    const auto* y_ptr = static_cast<const double*>(y_info.ptr);

    py::array_t<double> means(static_cast<py::ssize_t>(n));
    py::array_t<double> covs(static_cast<py::ssize_t>(n));
    auto* m_ptr = static_cast<double*>(means.request().ptr);
    auto* c_ptr = static_cast<double*>(covs.request().ptr);

    {
        py::gil_scoped_release release;
        quant_filtering::univariate_filter(
            y_ptr, n, init_mu, init_cov, obs_cov, trans_cov, m_ptr, c_ptr
        );
    }
    return py::make_tuple(means, covs);
}

py::dict py_univariate_filter_diagnostics(
    const FloatArray& y,
    double init_mu,
    double init_cov,
    double obs_cov,
    double trans_cov
) {
    const py::buffer_info y_info = y.request();
    if (y_info.ndim != 1) {
        throw std::invalid_argument("Expected a 1D array for y");
    }
    const auto n = static_cast<std::size_t>(y_info.shape[0]);
    const auto* y_ptr = static_cast<const double*>(y_info.ptr);

    py::array_t<double> means(static_cast<py::ssize_t>(n));
    py::array_t<double> covs(static_cast<py::ssize_t>(n));
    py::array_t<double> innov(static_cast<py::ssize_t>(n));
    py::array_t<double> innov_var(static_cast<py::ssize_t>(n));
    auto* m_ptr = static_cast<double*>(means.request().ptr);
    auto* c_ptr = static_cast<double*>(covs.request().ptr);
    auto* i_ptr = static_cast<double*>(innov.request().ptr);
    auto* s_ptr = static_cast<double*>(innov_var.request().ptr);

    double log_lik = 0.0;
    {
        py::gil_scoped_release release;
        log_lik = quant_filtering::univariate_filter(
            y_ptr, n, init_mu, init_cov, obs_cov, trans_cov, m_ptr, c_ptr, i_ptr, s_ptr
        );
    }

    py::dict res;
    res["means"] = means;
    res["covs"] = covs;
    res["innovations"] = innov;
    res["innovation_vars"] = innov_var;
    res["log_likelihood"] = log_lik;
    return res;
}

void parse_init_2d(
    const py::object& init_mean_obj,
    const py::object& init_cov_obj,
    double out_mean[2],
    double out_cov[4]
) {
    if (init_mean_obj.is_none()) {
        out_mean[0] = 0.0;
        out_mean[1] = 0.0;
    } else {
        FloatArray m_arr = init_mean_obj.cast<FloatArray>();
        const py::buffer_info m_info = m_arr.request();
        if (m_info.ndim != 1 || m_info.shape[0] != 2) {
            throw std::invalid_argument("init_mean must have shape (2,)");
        }
        const auto* mp = static_cast<const double*>(m_info.ptr);
        out_mean[0] = mp[0];
        out_mean[1] = mp[1];
    }

    if (init_cov_obj.is_none()) {
        out_cov[0] = 1.0;
        out_cov[1] = 0.0;
        out_cov[2] = 0.0;
        out_cov[3] = 1.0;
    } else {
        FloatArray c_arr = init_cov_obj.cast<FloatArray>();
        const py::buffer_info c_info = c_arr.request();
        if (c_info.ndim != 2 || c_info.shape[0] != 2 || c_info.shape[1] != 2) {
            throw std::invalid_argument("init_cov must have shape (2, 2)");
        }
        const auto* cp = static_cast<const double*>(c_info.ptr);
        out_cov[0] = cp[0];
        out_cov[1] = cp[1];
        out_cov[2] = cp[2];
        out_cov[3] = cp[3];
    }
}

py::tuple py_pairs_slope_intercept_filter(
    const FloatArray& x,
    const FloatArray& y,
    double delta,
    double obs_cov,
    const py::object& init_mean,
    const py::object& init_cov
) {
    const py::buffer_info x_info = x.request();
    const py::buffer_info y_info = y.request();
    if (x_info.ndim != 1 || y_info.ndim != 1) {
        throw std::invalid_argument("Expected 1D arrays for x and y");
    }
    if (x_info.shape[0] != y_info.shape[0]) {
        throw std::invalid_argument("x and y must have the same length");
    }

    double m0[2];
    double p0[4];
    parse_init_2d(init_mean, init_cov, m0, p0);

    const auto n = static_cast<std::size_t>(x_info.shape[0]);
    const auto* x_ptr = static_cast<const double*>(x_info.ptr);
    const auto* y_ptr = static_cast<const double*>(y_info.ptr);

    py::array_t<double> means({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(2)});
    py::array_t<double> covs({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(2), static_cast<py::ssize_t>(2)});
    auto* m_ptr = static_cast<double*>(means.request().ptr);
    auto* c_ptr = static_cast<double*>(covs.request().ptr);

    {
        py::gil_scoped_release release;
        quant_filtering::pairs_slope_intercept_filter(
            x_ptr, y_ptr, n, delta, obs_cov, m0, p0, m_ptr, c_ptr
        );
    }
    return py::make_tuple(means, covs);
}

py::dict py_pairs_slope_intercept_diagnostics(
    const FloatArray& x,
    const FloatArray& y,
    double delta,
    double obs_cov,
    const py::object& init_mean,
    const py::object& init_cov
) {
    const py::buffer_info x_info = x.request();
    const py::buffer_info y_info = y.request();
    if (x_info.ndim != 1 || y_info.ndim != 1) {
        throw std::invalid_argument("Expected 1D arrays for x and y");
    }
    if (x_info.shape[0] != y_info.shape[0]) {
        throw std::invalid_argument("x and y must have the same length");
    }

    double m0[2];
    double p0[4];
    parse_init_2d(init_mean, init_cov, m0, p0);

    const auto n = static_cast<std::size_t>(x_info.shape[0]);
    const auto* x_ptr = static_cast<const double*>(x_info.ptr);
    const auto* y_ptr = static_cast<const double*>(y_info.ptr);

    py::array_t<double> means({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(2)});
    py::array_t<double> covs({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(2), static_cast<py::ssize_t>(2)});
    py::array_t<double> innov(static_cast<py::ssize_t>(n));
    py::array_t<double> innov_var(static_cast<py::ssize_t>(n));
    auto* m_ptr = static_cast<double*>(means.request().ptr);
    auto* c_ptr = static_cast<double*>(covs.request().ptr);
    auto* i_ptr = static_cast<double*>(innov.request().ptr);
    auto* s_ptr = static_cast<double*>(innov_var.request().ptr);

    double log_lik = 0.0;
    {
        py::gil_scoped_release release;
        log_lik = quant_filtering::pairs_slope_intercept_filter(
            x_ptr, y_ptr, n, delta, obs_cov, m0, p0, m_ptr, c_ptr, i_ptr, s_ptr
        );
    }

    py::dict res;
    res["means"] = means;
    res["covs"] = covs;
    res["innovations"] = innov;
    res["innovation_vars"] = innov_var;
    res["log_likelihood"] = log_lik;
    return res;
}

}  // namespace

PYBIND11_MODULE(_quant_core, m) {
    m.doc() = "Native C++17 numerical kernels for Quant_Trading.";

    auto ps = m.def_submodule("path_signatures", "Path signature & p-variation numerical kernels.");
    ps.def(
        "pvar",
        &pvar_1d,
        py::arg("x"),
        py::arg("p"),
        "Compute the p-variation V_p(x)^p of a 1D float64 array (zero-copy when contiguous, GIL released)."
    );
    ps.def(
        "pvar_norm",
        &pvar_norm_1d,
        py::arg("x"),
        py::arg("p"),
        "Compute the p-variation norm V_p(x) = pvar(x, p)^(1/p) of a 1D float64 array."
    );
    ps.def(
        "pvar_batch",
        &pvar_batch_2d,
        py::arg("x"),
        py::arg("p"),
        py::arg("return_norm") = false,
        "Compute p-variation for each row of a 2D (M, N) array in a single GIL-free C++ call."
    );

    auto flt = m.def_submodule("filtering", "Native C++17 Kalman filtering kernels.");
    flt.def(
        "univariate_filter",
        &py_univariate_filter,
        py::arg("y"),
        py::arg("init_mu") = 0.0,
        py::arg("init_cov") = 1.0,
        py::arg("obs_cov") = 1.0,
        py::arg("trans_cov") = 1.0,
        "Run exact 1D random-walk Kalman filter (Joseph form, GIL released)."
    );
    flt.def(
        "univariate_filter_diagnostics",
        &py_univariate_filter_diagnostics,
        py::arg("y"),
        py::arg("init_mu") = 0.0,
        py::arg("init_cov") = 1.0,
        py::arg("obs_cov") = 1.0,
        py::arg("trans_cov") = 1.0,
        "Run exact 1D Kalman filter returning means, covs, innovations, innovation_vars, and log_likelihood."
    );
    flt.def(
        "pairs_slope_intercept_filter",
        &py_pairs_slope_intercept_filter,
        py::arg("x"),
        py::arg("y"),
        py::arg("delta") = 1e-5,
        py::arg("obs_cov") = 1.0,
        py::arg("init_mean") = py::none(),
        py::arg("init_cov") = py::none(),
        "Run exact 2D time-varying slope/intercept Kalman filter (Joseph form, GIL released)."
    );
    flt.def(
        "pairs_slope_intercept_diagnostics",
        &py_pairs_slope_intercept_diagnostics,
        py::arg("x"),
        py::arg("y"),
        py::arg("delta") = 1e-5,
        py::arg("obs_cov") = 1.0,
        py::arg("init_mean") = py::none(),
        py::arg("init_cov") = py::none(),
        "Run exact 2D pairs Kalman filter returning means, covs, innovations, innovation_vars, and log_likelihood."
    );

    auto st = m.def_submodule("stats", "Native C++17 statistical & cross-sectional kernels.");
    st.def(
        "hurst_exponent",
        [](const FloatArray& x, std::size_t min_lag, std::size_t max_lag) {
            const py::buffer_info info = x.request();
            if (info.ndim != 1) {
                throw std::invalid_argument("Expected a 1D array for x");
            }
            const auto* ptr = static_cast<const double*>(info.ptr);
            const auto n = static_cast<std::size_t>(info.shape[0]);
            py::gil_scoped_release release;
            return quant_stats::hurst_exponent(ptr, n, min_lag, max_lag);
        },
        py::arg("x"),
        py::arg("min_lag") = 2,
        py::arg("max_lag") = 100,
        "Estimate Hurst exponent via lagged-difference scaling (GIL released)."
    );
    st.def(
        "rolling_hurst",
        [](const FloatArray& x, std::size_t window, std::size_t min_lag, std::size_t max_lag) {
            const py::buffer_info info = x.request();
            if (info.ndim != 1) {
                throw std::invalid_argument("Expected a 1D array for x");
            }
            const auto n = static_cast<std::size_t>(info.shape[0]);
            const auto* ptr = static_cast<const double*>(info.ptr);
            py::array_t<double> out(static_cast<py::ssize_t>(n));
            auto* out_ptr = static_cast<double*>(out.request().ptr);
            {
                py::gil_scoped_release release;
                quant_stats::rolling_hurst(ptr, n, window, min_lag, max_lag, out_ptr);
            }
            return out;
        },
        py::arg("x"),
        py::arg("window"),
        py::arg("min_lag") = 2,
        py::arg("max_lag") = 20,
        "Causal rolling Hurst exponent over trailing windows (GIL released)."
    );
    st.def(
        "pairwise_beta_corr",
        [](const FloatArray& returns, std::size_t min_obs) {
            const py::buffer_info info = returns.request();
            if (info.ndim != 2) {
                throw std::invalid_argument("Expected a 2D (T, N) array for returns");
            }
            const auto T = static_cast<std::size_t>(info.shape[0]);
            const auto N = static_cast<std::size_t>(info.shape[1]);
            const auto* ptr = static_cast<const double*>(info.ptr);
            py::array_t<double> beta({static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(N)});
            py::array_t<double> corr({static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(N)});
            auto* b_ptr = static_cast<double*>(beta.request().ptr);
            auto* c_ptr = static_cast<double*>(corr.request().ptr);
            {
                py::gil_scoped_release release;
                quant_stats::pairwise_beta_corr(ptr, T, N, min_obs, b_ptr, c_ptr);
            }
            return py::make_tuple(beta, corr);
        },
        py::arg("returns"),
        py::arg("min_obs") = 2,
        "Compute pairwise (N, N) beta and Pearson correlation matrices with NaN masking (GIL released)."
    );
    st.def(
        "rolling_ols_beta",
        [](const FloatArray& x, const FloatArray& y, std::size_t window) {
            const py::buffer_info x_info = x.request();
            const py::buffer_info y_info = y.request();
            if (x_info.ndim != 1 || y_info.ndim != 1) {
                throw std::invalid_argument("Expected 1D arrays for x and y");
            }
            if (x_info.shape[0] != y_info.shape[0]) {
                throw std::invalid_argument("x and y must have the same length");
            }
            const auto n = static_cast<std::size_t>(x_info.shape[0]);
            const auto* x_ptr = static_cast<const double*>(x_info.ptr);
            const auto* y_ptr = static_cast<const double*>(y_info.ptr);
            py::array_t<double> beta(static_cast<py::ssize_t>(n));
            py::array_t<double> alpha(static_cast<py::ssize_t>(n));
            auto* b_ptr = static_cast<double*>(beta.request().ptr);
            auto* a_ptr = static_cast<double*>(alpha.request().ptr);
            {
                py::gil_scoped_release release;
                quant_stats::rolling_ols_beta(x_ptr, y_ptr, n, window, b_ptr, a_ptr);
            }
            return py::make_tuple(beta, alpha);
        },
        py::arg("x"),
        py::arg("y"),
        py::arg("window"),
        "Causal O(n) rolling OLS slope and intercept with shifted Welford precision (GIL released)."
    );
}
