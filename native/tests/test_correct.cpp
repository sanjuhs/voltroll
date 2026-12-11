#include "correct.hpp"
#include <cassert>

int main() {
    // Invert old nonsymmetric A = [2 1; 0 3] exactly as the test preconditioner.
    const int ap[] = {0, 1, 3}, ai[] = {0, 0, 1};
    const double b[] = {4., 6.};
    double x[2], a[] = {2., 1., 3.};
    const double tiny[] = {0., 1.e-16};
    int calls = 0;
    const auto solve = [&](const double *r, double *y) {
        ++calls;
        y[1] = r[1]/3.;
        y[0] = (r[0] - y[1])/2.;
    };
    voltroll::Pattern pattern(2, 3, ap, ai);
    voltroll::Correction correction(2);
    assert(correction.attempt(pattern, a, b, x, solve));
    assert(!correction.attempt(pattern, a, tiny, x, solve));
    assert(calls == 1 && x[0] == 1. && x[1] == 2.);
    calls = 0;
    a[0] += 0.002;
    assert(correction.attempt(pattern, a, b, x, solve));
    assert(calls > 1 && calls <= 5 && std::abs(x[0] - 2./a[0]) < 1.e-10);
    a[0] = 1.e5;
    assert(!correction.attempt(pattern, a, b, x, solve));
    a[0] = NAN;
    assert(!correction.attempt(pattern, a, b, x, solve));
    a[0] = 2.;
    assert(!correction.attempt(pattern, a, b, x, [](const double *, double *y) {
        y[0] = y[1] = INFINITY;
    }));
    assert(b[0] == 4. && b[1] == 6.);
}
