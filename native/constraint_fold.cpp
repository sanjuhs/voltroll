// Optional VoltRoll v1 adapter. The host validates the recovered solution
// against the entire original matrix before accepting any transient step.
// See docs/constraints.md for build options and the source elimination proof.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#ifdef VR_FOLD_KLU
#include <klu.h>
#else
#include <dlfcn.h>
#endif

namespace {
using std::vector;
struct Offset {
    int p, g, k; // positive parent, negative gate, branch current
    std::array<int, 4> stamp;
    int dest = -1;
};
struct Term { int dest, entry, variable; };

struct Plan {
    vector<int> old_ptr, old_row, keep, ptr, row;
    vector<Offset> offsets;
    vector<Term> shifts, currents;
    vector<std::array<int, 2>> stamps;
    vector<double> val, rhs, y;
    int m = 0;
#ifdef VR_FOLD_KLU
    klu_common common{};
    klu_symbolic *symbolic = nullptr;
    klu_numeric *numeric = nullptr;

    ~Plan() {
        if (numeric) klu_free_numeric(&numeric, &common);
        if (symbolic) klu_free_symbolic(&symbolic, &common);
    }

    bool solve_reduced() {
        if (!symbolic) {
            klu_defaults(&common);
            symbolic = klu_analyze(m, ptr.data(), row.data(), &common);
            if (!symbolic) return false;
        }
        if (numeric && (!klu_refactor(ptr.data(), row.data(), val.data(),
                                     symbolic, numeric, &common) || common.status != KLU_OK)) {
            klu_free_numeric(&numeric, &common);
        }
        if (!numeric) {
            numeric = klu_factor(ptr.data(), row.data(), val.data(), symbolic, &common);
            if (!numeric || common.status != KLU_OK) return false;
        }
        y = rhs;
        return klu_solve(symbolic, numeric, m, 1, y.data(), &common) && common.status == KLU_OK;
    }
#else
    using Solver = int (*)(int, int, const int*, const int*, const double*, const double*, double*);
    bool solve_reduced() {
        static Solver solver = []() -> Solver {
            const char *path = std::getenv("VOLTROLL_FOLDED_SOLVER");
            if (!path || *path != '/') return nullptr;
            void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
            return handle ? reinterpret_cast<Solver>(dlsym(handle, "vr_solve_csc_v1")) : nullptr;
        }();
        std::fill(y.begin(), y.end(), NAN);
        return solver && solver(m, static_cast<int>(row.size()), ptr.data(), row.data(),
                                val.data(), rhs.data(), y.data()) == 1;
    }
#endif

    bool matches(int n, int nz, const int *ap, const int *ai) const {
        return old_ptr.size() == static_cast<size_t>(n)+1 &&
            old_row.size() == static_cast<size_t>(nz) &&
            std::equal(old_ptr.begin(), old_ptr.end(), ap) &&
            std::equal(old_row.begin(), old_row.end(), ai);
    }

    Plan(int n, int nz, const int *ap, const int *ai, const double *ax)
        : old_ptr(ap, ap + (static_cast<size_t>(n) + 1)), old_row(ai, ai+nz) {
        vector<int> count(n), used(n), gate(n, -1), index(n, -1);
        for (int j = 0; j < n; ++j) {
            if (ap[j] >= ap[j+1] || ap[j+1] > nz) return;
            int last = -1;
            for (int t = ap[j]; t < ap[j+1]; ++t) {
                if (ai[t] <= last || ai[t] >= n) return;
                ++count[ai[t]];
                last = ai[t];
            }
        }
        // Exactly two entries in BOTH row and column, exact +/-1. Shared
        // positive nodes are fine. Leave chains, loops, and extra loads alone.
        auto locate = [=](int j, int k, double sign) {
            const int *it = std::lower_bound(ai+ap[j], ai+ap[j+1], k);
            return it != ai+ap[j+1] && *it == k && ax[it-ai] == sign
                 ? static_cast<int>(it-ai) : -1;
        };
        for (int k = 0; k < n; ++k) {
            if (count[k] != 2 || ap[k+1]-ap[k] != 2 || used[k]) continue;
            int pos = ap[k], neg = pos+1;
            if (ax[pos] < 0) std::swap(pos, neg);
            if (ax[pos] != 1 || ax[neg] != -1) continue;
            int p = ai[pos], g = ai[neg];
            if (p == k || g == k || used[p] > 1 || used[g]) continue;
            int rp = locate(p, k, 1), rg = locate(g, k, -1);
            if (rp < 0 || rg < 0) continue;
            offsets.push_back({p, g, k, {pos, neg, rp, rg}});
            gate[g] = k;
            used[p] = 1;
            used[g] = used[k] = 2;
        }
        if (offsets.empty()) return;
        for (int i = 0; i < n; ++i) if (used[i] < 2) {
            index[i] = m++;
            keep.push_back(i);
        }
        for (auto &s : offsets) s.dest = index[s.g] = index[s.p];

        // Map the original CSC slots to T'AT once. Multiple entries may
        // accumulate at the same reduced slot, preserving structural zeros.
        vector<std::array<int, 3>> entries;
        for (int j = 0; j < n; ++j) if (index[j] >= 0) {
            for (int t = ap[j]; t < ap[j+1]; ++t) {
                int i = ai[t];
                if (index[i] < 0) continue;
                entries.push_back({index[j], index[i], t});
                if (gate[j] >= 0) shifts.push_back({index[i], t, gate[j]});
                if (gate[i] >= 0) currents.push_back({gate[i], t, j});
            }
        }
        std::sort(entries.begin(), entries.end());
        ptr.resize(static_cast<size_t>(m)+1);
        int prev = -1;
        for (const auto &e : entries) {
            if (prev != e[0] || row.back() != e[1]) {
                ++ptr[e[0]+1];
                row.push_back(e[1]);
                prev = e[0];
            }
            stamps.push_back({static_cast<int>(row.size())-1, e[2]});
        }
        for (int j = 0; j < m; ++j) {
            if (!ptr[j+1]) { m = 0; return; }
            ptr[j+1] += ptr[j];
        }
        val.resize(row.size());
        rhs.resize(m);
        y.resize(m);
        std::fprintf(stderr, "voltroll_fold full_n=%d reduced_n=%d sources=%zu\n", n, m, offsets.size());
    }

    bool apply(const double *ax, const double *b, double *x) {
        if (!m) return false;
        for (int i = 0; i < m; ++i) rhs[i] = b[keep[i]];
        for (const auto &s : offsets) {
            const auto &t = s.stamp;
            if (ax[t[0]] != 1 || ax[t[1]] != -1 || ax[t[2]] != 1 || ax[t[3]] != -1)
                return false;
            rhs[s.dest] += b[s.g];
            x[s.k] = -b[s.g];
        }
        std::fill(val.begin(), val.end(), 0.0);
        for (const auto &s : stamps) val[s[0]] += ax[s[1]];
        for (const auto &s : shifts) rhs[s.dest] += ax[s.entry] * b[s.variable];
        for (double v : val) if (!std::isfinite(v)) return false;
        for (double v : rhs) if (!std::isfinite(v)) return false;
        if (!solve_reduced()) return false;
        for (int i = 0; i < m; ++i) x[keep[i]] = y[i];
        for (const auto &s : offsets) x[s.g] = x[s.p] - b[s.k];
        for (const auto &s : currents) x[s.dest] += ax[s.entry] * x[s.variable];
        return true;
    }
};
} // namespace

extern "C" int vr_solve_csc_v1(int n, int nz, const int *ap, const int *ai,
                              const double *ax, const double *rhs, double *x)
{
    if (n <= 0 || nz <= 0 || !ap || !ai || !ax || !rhs || !x || x == rhs ||
        ap[0] || ap[n] != nz) return 0;
    static thread_local std::unique_ptr<Plan> plan;
    static thread_local bool busy;
    if (busy) return 0; // invalid recursive plugin configuration
    busy = true;
    int accepted = 0;
    try {
        if (!plan || !plan->matches(n, nz, ap, ai))
            plan = std::make_unique<Plan>(n, nz, ap, ai, ax);
        accepted = plan->apply(ax, rhs, x);
    } catch (...) {
        plan.reset();
    }
    busy = false;
    return accepted;
}
