/* Compare the scan with individual lookups on sparse and dense patterns. */
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define KLU 1
#define SP_CURRENT 2
typedef struct {
    int *KLUmatrixAp, *KLUmatrixAi;
    double *KLUmatrixAx;
    unsigned int KLUmatrixN, KLUmatrixNrhs, KLUmatrixNZ;
    unsigned int *KLUmatrixNodeCollapsingNewToOld;
    double **KLUmatrixDiag;
    int KLUmatrixIsComplex;
} KLUmatrix;
typedef struct { int CKTkluMODE; KLUmatrix *SMPkluMatrix; } SMPmatrix;
typedef struct node {
    int number, type, icGiven, nsGiven;
    double *ptr;
    struct node *next;
} CKTnode;
#include "vr_rows.h"

enum { N = 37 };
static uint32_t rng = 61721;
static uint32_t draw(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

static void check(int ic, int run)
{
    int ap[N+1], ai[N*N], nz = 0;
    unsigned int map[N+1];
    double ax[N*N], original[N*N], expected[N*N], *diag[N];
    CKTnode nodes[N+1] = {{0}};
    int has[N+1] = {0};
    for (int c = 0; c < N; c++) {
        ap[c] = nz;
        map[c+1] = c+1;
        for (int r = 0; r < N; r++) {
            if (c != r && (draw() % 40) >= (unsigned)(run % 40)) continue;
            if (c == r) diag[c] = ax+nz;
            ai[nz] = r;
            original[nz] = ax[nz] = expected[nz] = (double)draw() - 2000000.;
            nz++;
        }
        nodes[c+1] = (CKTnode){c+1, draw()%7 == 0 ? SP_CURRENT : 1,
                               c < 4 || draw()%3 == 0, c < 4 || draw()%4 == 0,
                               diag[c], nodes+c};
    }
    ap[N] = nz;
    KLUmatrix a = {ap, ai, ax, N, N+1, nz, map, diag, 0};
    SMPmatrix m = {1, &a};
    size_t bytes = nz * sizeof(double);
    for (CKTnode *p = nodes+N; p; p = p->next) {
        if (!(ic ? p->icGiven : p->nsGiven)) continue;
        for (int c = 0; c < N; c++)
            for (int k = ap[c]; k < ap[c+1]; k++)
                if (ai[k]+1 == p->number) {
                    if (nodes[c+1].type == SP_CURRENT) has[p->number] = 1;
                    else expected[k] = 0.;
                    break;
                }
    }
    unsigned char *found = vr_clear_rows(&m, nodes+N, ic);
    assert(found && !memcmp(ax, expected, bytes));
    for (int i = 1; i <= N; ++i) assert(!!found[i] == has[i]);
    free(found);
    memcpy(ax, original, bytes);
#define REFUSE() do { assert(!vr_clear_rows(&m, nodes+N, ic)); \
                      assert(!memcmp(ax, original, bytes)); } while (0)
    m.CKTkluMODE = 0; REFUSE(); m.CKTkluMODE = 1;
    a.KLUmatrixIsComplex = 1; REFUSE(); a.KLUmatrixIsComplex = 0;
    map[N] = N-1; REFUSE(); map[N] = N;
    nodes[1].ptr = diag[1]; REFUSE(); nodes[1].ptr = diag[0];
    nodes[2].number = N+1; REFUSE(); nodes[2].number = 2;
    int old = ai[nz-1];
    ai[nz-1] = -1; REFUSE(); ai[nz-1] = old;
    if (ap[N] - ap[N-1] > 1) {
        ai[nz-1] = ai[nz-2]; REFUSE(); ai[nz-1] = old;
    }
    for (int i = 4; i <= N; i++) nodes[i].icGiven = nodes[i].nsGiven = 0;
    REFUSE();
#undef REFUSE
}
int main(void)
{
    for (int i = 0; i < 300; ++i) {
        check(0, i);
        check(1, i);
    }
    return 0;
}
