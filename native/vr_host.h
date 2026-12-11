/* Single simulation thread per process. Include in one translation unit.
 * This file is independent of both ngspice and CUDA. Link with -ldl. */
#ifndef VOLTROLL_VR_HOST_H
#define VOLTROLL_VR_HOST_H

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ABI v1 uses zero-based, real, square CSC and one contiguous right-hand
 * side. A trusted plugin must leave the input intact on every return path.
 * x is separate output storage. Returning 1 requests residual validation. */
typedef int (*vr_solver_t)(int, int, const int *, const int *,
                           const double *, const double *, double *);

static vr_solver_t vr_solver;
static unsigned long long vr_accepted, vr_fallback, vr_rejected;
static double *vr_scratch;
static int vr_capacity;

static void vr_report(void)
{
    fprintf(stderr, "voltroll_linear accepted=%llu fallback=%llu rejected=%llu\n",
            vr_accepted, vr_fallback, vr_rejected);
    free(vr_scratch);
}

/* Settings are read once per process. The plugin path is trusted administrator
 * configuration. Never copy it from candidate input or load from the deck dir. */
static int vr_enabled(void)
{
    static int state;
    if (!state) {
        const char *path = getenv("VOLTROLL_LINEAR");
        state = -1;
        if (path && *path) {
            void *handle;
            state = 1;
            atexit(vr_report);
            if (*path != '/') {
                fprintf(stderr, "voltroll_linear requires an absolute plugin path\n");
            } else if ((handle = dlopen(path, RTLD_NOW | RTLD_LOCAL)) == NULL) {
                fprintf(stderr, "voltroll_linear dlopen failed: %s\n", dlerror());
            } else {
                vr_solver = (vr_solver_t)dlsym(handle, "vr_solve_csc_v1");
                if (!vr_solver)
                    fprintf(stderr, "voltroll_linear missing vr_solve_csc_v1\n");
            }
        }
    }
    return state > 0;
}

/* Componentwise backward error. The small absolute term avoids rejecting
 * tiny round-off in ideal-voltage constraints. Keep fast-math disabled. */
static int vr_residual(int n, const int *ap, const int *ai,
                       const double *ax, const double *rhs, const double *x)
{
    int i, j, k;
    double *r, *s;
    if (vr_capacity < n) {
        double *p;
        if ((size_t)n > SIZE_MAX / (2 * sizeof(double))) return 0;
        p = (double *)realloc(vr_scratch, 2 * sizeof(double) * (size_t)n);
        if (!p) return 0;
        vr_scratch = p;
        vr_capacity = n;
    }
    r = vr_scratch;
    s = r + n;
    for (i = 0; i < n; ++i) {
        if (!isfinite(x[i]) || !isfinite(rhs[i])) return 0;
        r[i] = -rhs[i];
        s[i] = fabs(rhs[i]);
    }
    for (j = 0; j < n; ++j) {
        for (k = ap[j]; k < ap[j+1]; ++k) {
            double product = ax[k] * x[j];
            i = ai[k];
            r[i] += product;
            s[i] += fabs(product);
        }
    }
    for (i = 0; i < n; ++i)
        if (!isfinite(r[i]) || !isfinite(s[i]) ||
            fabs(r[i]) > 1e-16 + 1e-10 * s[i]) return 0;
    return 1;
}

static int vr_try_solve(int n, int nz, const int *ap, const int *ai,
                        const double *ax, const double *rhs, double *x)
{
    int j, k;
    if (!vr_enabled()) return 0;
    ++vr_fallback;
    if (!vr_solver || n <= 0 || nz <= 0 || !ap || !ai || !ax || !rhs ||
        !x || x == rhs || ap[0] != 0 || ap[n] != nz) return 0;
    for (j = 0; j < n; ++j) {
        if (!isfinite(rhs[j]) || ap[j] >= ap[j+1] || ap[j+1] > nz) return 0;
        for (k = ap[j]; k < ap[j+1]; ++k) {
            if (ai[k] < 0 || ai[k] >= n || !isfinite(ax[k])) return 0;
        }
        x[j] = NAN;
    }
    if (vr_solver(n, nz, ap, ai, ax, rhs, x) != 1) return 0;
    if (!vr_residual(n, ap, ai, ax, rhs, x)) {
        ++vr_rejected;
        return 0;
    }
    --vr_fallback;
    ++vr_accepted;
    return 1;
}

#endif
