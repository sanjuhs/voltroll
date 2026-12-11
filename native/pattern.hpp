// Keep a full copy of the sparsity pattern. Values vary on every Newton
// iteration. A pointer comparison cannot detect an in-place topology change.
#pragma once
#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace voltroll {
struct Pattern {
    std::vector<int> ap, ai, rows, cols, slots;
    std::vector<double> values;

    Pattern(int n, int nz, const int *ptr, const int *idx)
        : ap(ptr, ptr + n + 1), ai(idx, idx + nz), rows(n+1), cols(nz),
          slots(nz), values(nz) {
        if (ap.front() != 0 || ap.back() != nz)
            throw std::invalid_argument("invalid CSC extent");
        for (int row : ai) {
            if (row < 0 || row >= n) throw std::invalid_argument("invalid row");
            ++rows[row+1];
        }
        std::partial_sum(rows.begin(), rows.end(), rows.begin());
        auto next = rows;
        for (int col = 0; col < n; ++col) {
            if (ap[col] >= ap[col+1] || ap[col+1] > nz)
                throw std::invalid_argument("empty or invalid CSC column");
            for (int k = ap[col]; k < ap[col+1]; ++k) {
                int row = ai[k];
                int t = next[row]++;
                if (t > rows[row] && cols[t-1] == col)
                    throw std::invalid_argument("unmerged duplicate coefficient");
                cols[t] = col;
                slots[t] = k;
            }
        }
        for (int i = 0; i < n; ++i)
            if (rows[i] == rows[i+1]) throw std::invalid_argument("empty row");
    }

    bool same(int n, int nz, const int *ptr, const int *idx) const {
        return ap.size() == static_cast<size_t>(n) + 1 &&
               ai.size() == static_cast<size_t>(nz) &&
               std::equal(ap.begin(), ap.end(), ptr) &&
               std::equal(ai.begin(), ai.end(), idx);
    }

    void update(const double *ax) {
        for (size_t t = 0; t < slots.size(); ++t) values[t] = ax[slots[t]];
    }
};
}
