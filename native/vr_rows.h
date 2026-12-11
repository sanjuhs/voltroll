/* Batched real KLU initial-condition row clearing for ngspice 47.
 * Include only from the patched cktload.c. Returns NULL for the stock walk.
 * No simulator-owned pointer or numeric result is cached across loads.
 */
#ifndef VOLTROLL_ROWS_H
#define VOLTROLL_ROWS_H
#include <limits.h>
#include <stdlib.h>

static unsigned char *vr_clear_rows(SMPmatrix *matrix, CKTnode *head, int ic)
{
#ifdef KLU
    enum { PRESENT = 1, BRANCH = 2, SELECTED = 4, FOUND_CURRENT = 8 };
    KLUmatrix *a;
    int n, nz, c, k, hits = 0;
    CKTnode *p;
    unsigned char *flags;
    if (!matrix || !matrix->CKTkluMODE || !matrix->SMPkluMatrix)
        return NULL;
    a = matrix->SMPkluMatrix;
    if (a->KLUmatrixIsComplex || !a->KLUmatrixN || a->KLUmatrixN >= INT_MAX ||
        a->KLUmatrixNZ > INT_MAX || !a->KLUmatrixAp || !a->KLUmatrixAi ||
        !a->KLUmatrixAx || !a->KLUmatrixNodeCollapsingNewToOld ||
        a->KLUmatrixNrhs != a->KLUmatrixN + 1)
        return NULL;
    for (p = head; p; p = p->next)
        if ((ic ? p->icGiven : p->nsGiven) && ++hits >= 4) break;
    if (hits < 4) return NULL;
    n = (int)a->KLUmatrixN;
    nz = (int)a->KLUmatrixNZ;
    if (a->KLUmatrixAp[0] != 0 || a->KLUmatrixAp[n] != nz) return NULL;
    flags = (unsigned char *)calloc((size_t)n + 1, 1);
    if (!flags) return NULL;

    /* Validate all assumptions before mutating anything. The old walk looks
     * up just the first occurrence of a (row,col), so refuse duplicates.
     */
    for (p = head; p; p = p->next) {
        int i = p->number;
        int wanted = ic ? p->icGiven : p->nsGiven;
        if (!i && !wanted) continue;
        if (i <= 0 || i > n || flags[i]) goto original;
        flags[i] = PRESENT | (p->type == SP_CURRENT ? BRANCH : 0);
        if (wanted) {
            /* The writes following ZeroNoncurRow must affect only this row. */
            if (!p->ptr || !a->KLUmatrixDiag ||
                a->KLUmatrixDiag[i - 1] != p->ptr) goto original;
            flags[i] |= SELECTED;
        }
    }
    for (c = 0; c < n; c++) {
        int last = -1;
        if (!flags[c + 1] || a->KLUmatrixNodeCollapsingNewToOld[c+1] != (unsigned)(c+1) ||
            a->KLUmatrixAp[c] >= a->KLUmatrixAp[c+1] || a->KLUmatrixAp[c+1] > nz)
            goto original;
        for (k = a->KLUmatrixAp[c]; k < a->KLUmatrixAp[c+1]; ++k) {
            int r = a->KLUmatrixAi[k];
            if (r <= last || r >= n) goto original;
            last = r;
        }
    }
    for (c = 0; c < n; ++c) {
        for (k = a->KLUmatrixAp[c]; k < a->KLUmatrixAp[c+1]; ++k) {
            int i = a->KLUmatrixAi[k] + 1;
            if (!(flags[i] & SELECTED)) continue;
            if (flags[c+1] & BRANCH) flags[i] |= FOUND_CURRENT;
            else a->KLUmatrixAx[k] = 0.0;
        }
    }
    for (c = 1; c <= n; ++c) flags[c] &= FOUND_CURRENT;
    return flags;
original:
    free(flags);
#else
    (void)matrix; (void)head; (void)ic;
#endif
    return NULL;
}
#endif
