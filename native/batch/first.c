/* Standalone matrix capture only. Exit 78 distinguishes a truncated fixture
 * from any completed solve. The reader checks length, layout and numbers. */
#define vr_solve_csc_v1 capture_one
#include "../../scripts/capture-mna.c"
#undef vr_solve_csc_v1

int vr_solve_csc_v1(int n, int nz, const int *p, const int *i, const double *a,
                    const double *b, double *x) {
    capture_one(n, nz, p, i, a, b, x);
    fprintf(stderr, "voltroll_matrix_only n=%d nz=%d\n", n, nz);
    fflush(NULL);
    _exit(78);
}
