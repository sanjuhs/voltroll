// Experimental KLU plugin for VoltRoll, Linux with SuiteSparse KLU.
// Build: c++ -O3 -std=c++17 -fPIC -shared -I/usr/include/suitesparse refine.cpp -lklu -o refine.so
// Use only with a host that validates the original residual and falls back to
// a fresh CPU solve. Real, canonical, zero-based, square CSC only.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>
#include <klu.h>

namespace {
using std::vector;
struct Reuse {
    klu_common common{};
    klu_symbolic *symbolic = nullptr;
    klu_numeric *numeric = nullptr;
    vector<int> ptr, row;
    vector<double> residual, scale;
    unsigned long long reused = 0, fresh = 0;

    Reuse(int n, int nz, const int *p, const int *r)
        : ptr(p, p + static_cast<size_t>(n) + 1), row(r, r + nz), residual(n), scale(n) {
        if (klu_defaults(&common)) symbolic = klu_analyze(n, ptr.data(), row.data(), &common);
    }

    ~Reuse() {
        if (numeric) klu_free_numeric(&numeric, &common);
        if (symbolic) klu_free_symbolic(&symbolic, &common);
        std::fprintf(stderr, "voltroll_reuse reused=%llu fresh=%llu\n", reused, fresh);
    }

    bool matches(int n, int nz, const int *p, const int *r) const {
        return ptr.size() == static_cast<size_t>(n)+1 && row.size() == static_cast<size_t>(nz)
            && std::equal(ptr.begin(), ptr.end(), p) && std::equal(row.begin(), row.end(), r);
    }

    bool triangular(int n, double *x) {
        return klu_solve(symbolic, numeric, n, 1, x, &common) && common.status == KLU_OK;
    }

    bool try_previous(int n, const double *a, const double *b, double *x) {
        if (!numeric) return false;
        std::copy_n(b, n, x);
        if (!triangular(n, x)) return false;
        // Fixed-point correction with the most recent factorization M:
        //   x <- x + M^-1 (b - A x)
        // Both settings are stricter than the host residual threshold.
#ifdef VR_REFINE_STRICT
        constexpr double bound = 0.0005;
#else
        constexpr double bound = 0.5;
#endif
        for (int pass = 0; pass <= 4; ++pass) {
            std::copy_n(b, n, residual.begin());
            for (int k = 0; k < n; ++k) scale[k] = std::abs(b[k]);
            for (int k = 0; k < n; ++k) {
                for (int t = ptr[k]; t < ptr[k+1]; ++t) {
                    int r = row[t];
                    double product = a[t] * x[k];
                    residual[r] -= product;
                    scale[r] += std::abs(product);
                }
            }
            double worst = 0;
            for (int k = 0; k < n; ++k) {
                const double ratio = std::abs(residual[k]) / (1e-16 + 1e-10 * scale[k]);
                if (!std::isfinite(scale[k]) || !std::isfinite(ratio)) return false;
                worst = std::max(worst, ratio);
            }
            if (worst <= bound) return true;
            if (pass == 4 || worst > 1e8 || !triangular(n, residual.data())) return false;
            for (int k = 0; k < n; ++k) x[k] += residual[k];
        }
        return false;
    }

    bool run(int n, const double *a, const double *b, double *x, bool allow_reuse) {
        if (!symbolic) return false;
        if (allow_reuse && try_previous(n, a, b, x)) { ++reused; return true; }
        // KLU's C API uses non-const pointers for read-only input arrays.
        auto ax = const_cast<double *>(a);
        if (numeric && (!klu_refactor(ptr.data(), row.data(), ax, symbolic, numeric,
                                      &common) || common.status != KLU_OK))
            klu_free_numeric(&numeric, &common);
        if (!numeric) {
            numeric = klu_factor(ptr.data(), row.data(), ax, symbolic, &common);
            if (!numeric || common.status != KLU_OK) return false;
        }
        ++fresh;
        std::copy_n(b, n, x);
        return triangular(n, x);
    }
};
}

extern "C" int vr_solve_csc_v1(int n, int nz, const int *ap, const int *ai,
                              const double *ax, const double *rhs, double *x) {
    if (n <= 0 || nz <= 0 || !ap || !ai || !ax || !rhs || !x || x == rhs ||
        ap[0] || ap[n] != nz) return 0;
    // Tiny or zero RHS can make an absolute residual check vacuous.
    // Request fresh factors there. The host repeats the finite-value and
    // backward-error checks on every proposed solution.
    double norm = 0;
    for (int k = 0; k < n; ++k) {
        if (!std::isfinite(rhs[k])) return 0;
        norm = std::max(norm, std::abs(rhs[k]));
    }
    for (int p = 0; p < nz; ++p)
        if (!std::isfinite(ax[p])) return 0;
    static thread_local std::unique_ptr<Reuse> plan;
    try {
        if (!plan || !plan->matches(n, nz, ap, ai)) {
            for (int j = 0; j < n; ++j) {
                if (ap[j] >= ap[j+1] || ap[j+1] > nz) return 0;
                int last = -1;
                for (int p = ap[j]; p < ap[j+1]; ++p) {
                    if (ai[p] <= last || ai[p] >= n) return 0;
                    last = ai[p];
                }
            }
            plan = std::make_unique<Reuse>(n, nz, ap, ai);
        }
        if (plan->run(n, ax, rhs, x, norm > 1e-12)) return 1;
    } catch (...) { /* return to the validated stock path */ }
    plan.reset();
    return 0;
}
