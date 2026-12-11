// CPU-only test double to exercise the simulation hook without a GPU.
// Small dense LU with partial row pivoting. Deliberately limited to 32 rows.
#include "pattern.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>

extern "C" int vr_solve_csc_v1(int n, int nz, const int *ap, const int *ai,
                               const double *ax, const double *rhs, double *x) {
    if (n < 1 || n > 32) return 0;
    const char *fault = std::getenv("VR_TEST_INJECT");
    static int calls = 0;
    if (fault && std::strcmp(fault, "refuse") == 0) return 0;
    if (fault && std::strcmp(fault, "alternate") == 0 && ++calls % 2 == 0) return 0;
    double a[32][32] = {};
    voltroll::Pattern pat(n, nz, ap, ai);
    pat.update(ax);
    for (int i = 0; i < n; ++i) {
        x[i] = rhs[i];
        for (int k = pat.rows[i]; k < pat.rows[i+1]; ++k)
            a[i][pat.cols[k]] = pat.values[k];
    }
    for (int j = 0; j < n; ++j) {
        int pivot = j;
        for (int i = j+1; i < n; ++i)
            if (std::abs(a[i][j]) > std::abs(a[pivot][j])) pivot = i;
        if (a[pivot][j] == 0) return 0;
        if (j != pivot) {
            std::swap(a[j], a[pivot]);
            std::swap(x[j], x[pivot]);
        }
        for (int i = j+1; i < n; ++i) {
            double factor = a[i][j] / a[j][j];
            for (int k = j+1; k < n; ++k) a[i][k] -= factor * a[j][k];
            x[i] -= factor * x[j];
        }
    }
    for (int i = n-1; i >= 0; --i) {
        for (int j = i+1; j < n; ++j) x[i] -= a[i][j] * x[j];
        x[i] /= a[i][i];
    }
    if (fault && std::strcmp(fault, "wrong") == 0) x[0] += 1.0;
    if (fault && std::strcmp(fault, "nan") == 0) x[0] = NAN;
    return 1;
}
