#pragma once

#include <cstddef>
#include <vector>

namespace p_var_real {

using NumericVector = std::vector<double>;

// Compute p-variation of contiguous array x[0..n), raised to the power p.
// Throws std::invalid_argument if p is non-finite or < 1.0, if any x[i] is
// non-finite (NaN/Inf), or if n >= UINT32_MAX.
double pvar(const double* x, std::size_t n, double p);

// Compute the p-variation norm V_p(x) = pvar(x, n, p)^(1/p).
double pvar_norm(const double* x, std::size_t n, double p);

// Convenience std::vector overloads (zero-overhead forward to pointer API).
double pvar(const NumericVector& x, double p);
double pvar_norm(const NumericVector& x, double p);

}  // namespace p_var_real
