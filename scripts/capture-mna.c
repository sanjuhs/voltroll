/* Capture one private matrix from the optional ngspice hook, then use KLU.
 * Build with cc -O2 -fPIC -shared -o capture.so capture-mna.c
 * Set VOLTROLL_CAPTURE to a new path in a private directory on a little-endian
 * Linux system. No solver result is returned by this diagnostic plugin.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int vr_solve_csc_v1(int n, int nz, const int *ap, const int *ai,
                    const double *ax, const double *rhs, double *x)
{
    (void)x;
    static int attempted;
    const char *name = getenv("VOLTROLL_CAPTURE");
    if (attempted || !name || !*name) return 0;
    attempted = 1;
    int fd = open(name, O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) { perror("MNA capture"); return 0; }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) { close(fd); perror("MNA capture"); return 0; }
    _Static_assert(sizeof(int)==4 && sizeof(double)==8, "Unsupported capture ABI");
    int ok = fwrite("MNA1", 1, 4, fp) == 4 &&
             fwrite(&n, 4, 1, fp) == 1 &&
             fwrite(&nz, 4, 1, fp) == 1 &&
             fwrite(ap, 4, n+1, fp) == (size_t)n+1 &&
             fwrite(ai, 4, nz, fp) == (size_t)nz &&
             fwrite(ax, 8, nz, fp) == (size_t)nz &&
             fwrite(rhs, 8, n, fp) == (size_t)n;
    if (fclose(fp) != 0 || !ok) fprintf(stderr, "Incomplete MNA capture\n");
    return 0;
}
