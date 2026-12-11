// Compile as an executable, and as a shared object with -DPLUGIN.
#ifdef PLUGIN
#include <cstdlib>
extern "C" int vr_solve_csc_v1(int n, int nz, const int *p, const int *i, const double *a,
                               const double *b, double *x) {
    if (n != 2 || nz != 4 || p[0] || p[1] != 2 || p[2] != 4 ||
        i[0] || i[1] != 1 || i[2] || i[3] != 1) return 0;
    const double det = a[0] * a[3] - a[1] * a[2];
    x[0] = (a[3] * b[0] - a[2] * b[1]) / det;
    x[1] = (a[0] * b[1] - a[1] * b[0]) / det;
    if (std::getenv("VOLTROLL_TEST_BAD")) x[0] += 42;
    return 1;
}
#else
#include "epetra_solve.hpp"
#include <cassert>
#include <cstdlib>
#include <Epetra_SerialComm.h>

int main() {
    Epetra_SerialComm comm;
    Epetra_Map map(2, 0, comm);
    Epetra_CrsMatrix a(Copy, map, 2);
    Epetra_MultiVector b(map, 1), x(map, 1);
    Epetra_LinearProblem problem(&a, &x, &b);
    int cols[] = {0, 1};
    double rows[][2] = {{3, -1}, {2, 4}};
    for (int r = 0; r < 2; ++r) assert(a.InsertGlobalValues(r, 2, rows[r], cols) == 0);
    assert(a.FillComplete() == 0);
    b.Values()[0] = 1;
    b.Values()[1] = 10;
    assert(voltroll::solve(problem));
    assert(x.Values()[0] == 1 && x.Values()[1] == 2);
    double updated[] = {1, 2};
    assert(a.ReplaceMyValues(1, 2, updated, cols) == 0);
    assert(voltroll::solve(problem));
    assert(x.Values()[0] == 12.0 / 7 && x.Values()[1] == 29.0 / 7);
    setenv("VOLTROLL_TEST_BAD", "1", 1);
    x.PutScalar(-33);
    assert(!voltroll::solve(problem));
    assert(x.Values()[0] == -33 && x.Values()[1] == -33);
    assert(vr_accepted == 2 && vr_rejected == 1 && vr_fallback == 1);
    Epetra_MultiVector two(map, 2);
    problem.SetRHS(&two);
    assert(!voltroll::solve(problem));
}
#endif
