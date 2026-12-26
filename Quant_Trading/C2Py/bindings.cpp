#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstddef>
#include <stdexcept>

#include "PathSignatures/p_metric.h"

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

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
}
