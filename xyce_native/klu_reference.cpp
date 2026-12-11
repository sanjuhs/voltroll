// CPU-only diagnostic for large matrices via SuiteSparse KLU. This exercises
// the same host ABI as cuDSS, including recovery on failed numeric factors.
#include <algorithm>
#include <vector>
#include <klu.h>

namespace {
struct Context {
    klu_common common;
    klu_symbolic *symbolic = nullptr;
    std::vector<int> p, i;
    std::vector<double> values;

    Context() { klu_defaults(&common); }
    ~Context() { if (symbolic) klu_free_symbolic(&symbolic, &common); }

    bool solve(int n, int nz, const int *ap, const int *ai, const double *ax,
               const double *rhs, double *x) {
        if (!symbolic || p.size() != size_t(n) + 1 || i.size() != size_t(nz) ||
            !std::equal(p.begin(), p.end(), ap) || !std::equal(i.begin(), i.end(), ai)) {
            if (symbolic) klu_free_symbolic(&symbolic, &common);
            p.assign(ap, ap + n + 1);
            i.assign(ai, ai + nz);
            symbolic = klu_analyze(n, p.data(), i.data(), &common);
            if (!symbolic) return false;
        }
        values.assign(ax, ax + nz);
        klu_numeric *numeric = klu_factor(p.data(), i.data(), values.data(), symbolic, &common);
        if (!numeric) return false;
        std::copy(rhs, rhs + n, x);
        const int ok = klu_solve(symbolic, numeric, n, 1, x, &common);
        klu_free_numeric(&numeric, &common);
        return ok == 1;
    }
};
} // namespace

extern "C" int vr_solve_csc_v1(int n, int nz, const int *ap, const int *ai,
                               const double *ax, const double *rhs, double *x) {
    static Context ctx; // one solver thread per simulator process
    try {
        return ctx.solve(n, nz, ap, ai, ax, rhs, x);
    } catch (...) {
        return 0;
    }
}
