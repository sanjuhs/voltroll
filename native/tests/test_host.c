#include "vr_host.h"
#include <assert.h>

/* Non-symmetric voltage-source MNA system with no diagonal for row 2.
 * Exercise symbolic reuse and a structural change of equal dimension. */
int main(int argc, char **argv)
{
    int ap[] = {0, 3, 5, 6};
    int ai[] = {0, 1, 2, 0, 1, 0};
    double ax[] = {2, -1, 1, -3, 2, 1};
    double b[] = {0, 3, 1}, x[3];
    int expect = argc == 1;
    assert(vr_try_solve(3, 6, ap, ai, ax, b, x) == expect);
    if (expect) {
        assert(fabs(x[0]-1) < 1e-10 && fabs(x[1]-2) < 1e-10 && fabs(x[2]-4) < 1e-10);
        ax[0] = 5;
        assert(vr_try_solve(3, 6, ap, ai, ax, b, x));
        assert(fabs(x[2]-1) < 1e-10);
        ai[5] = 1;
        assert(vr_try_solve(3, 6, ap, ai, ax, b, x));
        assert(fabs(x[1]-5.0/3) < 1e-10 && fabs(x[2]-2.0/3) < 1e-10);
        assert(vr_accepted == 3 && !vr_fallback && !vr_rejected);
    } else {
        assert(vr_fallback == 1 && vr_rejected == (unsigned)atoi(argv[1]));
        assert(b[0] == 0 && b[1] == 3 && b[2] == 1);
    }
    return 0;
}
