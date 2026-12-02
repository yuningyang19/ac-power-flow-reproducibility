// Componentwise bounds for sparse triangular substitutions (CSC storage).
#include <cmath>
#include <cstdint>

extern "C" void comparison_solve(
    const std::int32_t n, const std::int32_t *lp, const std::int32_t *li,
    const double *lv, const std::int32_t *up, const std::int32_t *ui,
    const double *uv, double *x
) {
    // SuperLU supplies a unit lower triangular factor.
    for (std::int32_t j = 0; j < n; ++j) {
        for (auto p = lp[j] + 1; p < lp[j + 1]; ++p)
            x[li[p]] += std::abs(lv[p]) * x[j];
    }
    for (std::int32_t j = n - 1; j >= 0; --j) {
        x[j] /= std::abs(uv[up[j + 1] - 1]);
        for (auto p = up[j]; p < up[j + 1] - 1; ++p)
            x[ui[p]] += std::abs(uv[p]) * x[j];
    }
}

// Keep the inverse in permuted solution rows and original right-hand columns.
extern "C" void inverse_rows(
    const std::int32_t n, const std::int32_t *lp, const std::int32_t *li,
    const double *lv, const std::int32_t *up, const std::int32_t *ui,
    const double *uv, const std::int32_t *rhs_order, double *inverse
) {
    for (std::int32_t j = 0; j < n; ++j)
        inverse[static_cast<std::int64_t>(n) * j + rhs_order[j]] = 1.;
    for (std::int32_t j = 0; j < n; ++j) {
        const double *source = inverse + static_cast<std::int64_t>(n) * j;
        for (auto p = lp[j] + 1; p < lp[j + 1]; ++p) {
            double *row = inverse + static_cast<std::int64_t>(n) * li[p];
            const double multiple = lv[p];
            for (std::int32_t k = 0; k < n; ++k) row[k] -= multiple * source[k];
        }
    }
    for (std::int32_t j = n - 1; j >= 0; --j) {
        double *source = inverse + static_cast<std::int64_t>(n) * j;
        const double scale = 1. / uv[up[j + 1] - 1];
        for (std::int32_t k = 0; k < n; ++k) source[k] *= scale;
        for (auto p = up[j]; p < up[j + 1] - 1; ++p) {
            double *row = inverse + static_cast<std::int64_t>(n) * ui[p];
            const double multiple = uv[p];
            for (std::int32_t k = 0; k < n; ++k) row[k] -= multiple * source[k];
        }
    }
}
