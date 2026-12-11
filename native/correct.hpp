// Try a previous LU as a preconditioner for a *new* CSC matrix. Only the
// caller can guarantee that the old and current patterns are identical.
#pragma once
#include "pattern.hpp"
#include <cmath>

namespace voltroll {
struct Correction {
    std::vector<double> residual, scale, delta;
    explicit Correction(size_t n) : residual(n), scale(n), delta(n) {}

    // solve(rhs,x) uses old factors without changing them or rhs. A miss
    // requires a fresh numerical factorization of the actual matrix.
    template<class Solve>
    bool attempt(const Pattern &p, const double *ax, const double *rhs,
                 double *x, Solve solve) {
        const int n = static_cast<int>(residual.size());
        double norm = 0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(rhs[i])) return false;
            norm = std::max(norm, std::abs(rhs[i]));
        }
        if (norm <= 1.e-12) return false;
        solve(rhs, x);
        double previous = 1e8;
        for (int step = 0; step <= 4; ++step) {
            for (int r = 0; r < n; ++r) {
                residual[r] = rhs[r];
                scale[r] = std::abs(rhs[r]);
            }
            for (int c = 0; c < n; ++c) {
                if (!std::isfinite(x[c])) return false;
                for (int k = p.ap[c]; k < p.ap[c+1]; ++k) {
                    const int r = p.ai[k];
                    double prod = ax[k]*x[c];
                    residual[r] -= prod;
                    scale[r] += std::abs(prod);
                }
            }
            double worst = 0;
            for (int r = 0; r < n; ++r) {
                if (!std::isfinite(residual[r]) || !std::isfinite(scale[r])) return false;
                double ratio = std::abs(residual[r])/(1.e-16 + 1.e-10*scale[r]);
                worst = std::max(worst, ratio);
            }
            if (worst <= 0.5) return true;
            if (step == 4 || worst >= previous) return false;
            previous = worst;
            solve(residual.data(), delta.data());
            for (int r = 0; r < n; ++r) x[r] += delta[r];
        }
        return false;
    }
};
}
