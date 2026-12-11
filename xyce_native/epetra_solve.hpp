// Included in one Xyce Amesos solver translation unit. Single simulation thread.
#pragma once

#include <algorithm>
#include <climits>
#include <memory>
#include <vector>
#include <Epetra_Comm.h>
#include <Epetra_CrsMatrix.h>
#include <Epetra_LinearProblem.h>
#include <Epetra_MultiVector.h>

#include "vr_host.h"
#include "pattern.hpp"

namespace voltroll {

struct Workspace {
    std::vector<int> rows, cols;
    std::vector<double> values, x;
    std::unique_ptr<Pattern> transposition;

    bool solve(Epetra_CrsMatrix &matrix, const double *rhs, double *out) {
        const int n = matrix.NumMyRows(), nnz = matrix.NumMyNonzeros();
        if (n <= 0 || n == INT_MAX || n != matrix.NumMyCols() || nnz <= 0) return false;
        int *rp, *ci;
        double *a;
        if (matrix.ExtractCrsDataPointers(rp, ci, a)) {
            // For segmented storage, collect local rows into reusable buffers.
            rows.resize(n + 1);
            cols.resize(nnz);
            values.resize(nnz);
            rows[0] = 0;
            for (int r = 0; r < n; ++r) {
                double *v;
                int *j, len;
                if (matrix.ExtractMyRowView(r, len, v, j) || len <= 0 || len > nnz - rows[r])
                    return false;
                std::copy(j, j + len, cols.begin() + rows[r]);
                std::copy(v, v + len, values.begin() + rows[r]);
                rows[r + 1] = rows[r] + len;
            }
            if (rows[n] != nnz) return false;
            rp = rows.data();
            ci = cols.data();
            a = values.data();
        }
        if (!rp || !ci || !a) return false;
        // Treat the Epetra CSR as CSC of A^T. Pattern's conversion then
        // yields CSR of A^T, which is the plugin's required CSC of A.
        if (!transposition || !transposition->same(n, nnz, rp, ci))
            transposition.reset(new Pattern(n, nnz, rp, ci));
        Pattern &p = *transposition;
        p.update(a);
        x.resize(n);
        if (!vr_try_solve(n, nnz, p.rows.data(), p.cols.data(), p.values.data(), rhs, x.data()))
            return false;
        std::copy(x.begin(), x.end(), out);
        return true;
    }
};

inline bool solve(Epetra_LinearProblem &problem) {
    if (!vr_enabled()) return false;
    Epetra_CrsMatrix *a = dynamic_cast<Epetra_CrsMatrix *>(problem.GetMatrix());
    Epetra_MultiVector *b = problem.GetRHS(), *x = problem.GetLHS();
    // Never attempt a local solve on one partition of a distributed system.
    if (!a || a->Comm().NumProc() != 1 || !a->Filled() || !a->IndicesAreLocal()
        || a->UseTranspose() || !b || !x || b->NumVectors() != 1 || x->NumVectors() != 1
        || !a->RowMap().SameAs(a->RangeMap()) || !a->ColMap().SameAs(a->DomainMap())
        || !a->RowMap().SameAs(b->Map()) || !a->ColMap().SameAs(x->Map())
        || b->Values() == x->Values()) return false;

    static Workspace buffers;
    try {
        return buffers.solve(*a, b->Values(), x->Values());
    } catch (const std::exception &) {
        return false;
    }
}

} // namespace voltroll
