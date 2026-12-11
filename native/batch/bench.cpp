/* NVIDIA cuDSS disclaimer and government end-user notice
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
 * SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE.  IT IS
 * PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
 * NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
 * DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THESE LICENSED DELIVERABLES.
 *
 * U.S. Government End Users.  These Licensed Deliverables are a
 * "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
 * 1995), consisting of "commercial computer software" and "commercial
 * computer software documentation" as such terms are used in 48
 * C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
 * only as a commercial end item.  Consistent with 48 C.F.R.12.212 and
 * 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
 * U.S. Government End Users acquire the Licensed Deliverables with
 * only those rights set forth herein.
 */
// Standalone numerical benchmark of one cohort of real Newton matrices.
// Use with capture.py. Host-only mode uses the ngspice 47 KLU archive.
#include "../pattern.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <klu.h>
#ifndef VR_BATCH_CPU_ONLY
#include <cuda_runtime.h>
#include <cudss.h>
#if CUDSS_VERSION != 701
#error "The uniform-batch runner targets cuDSS 0.7.1"
#endif
#endif

namespace {
using std::vector;
using std::runtime_error;
using Values = vector<double>;
using Clock = std::chrono::steady_clock;
using Pattern = voltroll::Pattern;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void require(bool ok, const char *message) {
    if (!ok) throw runtime_error(message);
}

struct Sample {
    int n, nz;
    vector<int> ptr, row;
    Values a, b;
};

Sample read_one(const char *path) {
    static_assert(sizeof(int) == 4 && sizeof(double) == 8, "unsupported capture ABI");
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    auto bytes = input.tellg();
    input.seekg(0);
    char magic[4];
    Sample s{};
    input.read(magic, 4);
    input.read(reinterpret_cast<char *>(&s.n), 4);
    input.read(reinterpret_cast<char *>(&s.nz), 4);
    require(input && std::string(magic, 4) == "MNA1" && s.n > 0 && s.nz > 0 &&
            10LL * s.n + s.nz < std::numeric_limits<int>::max() &&
            bytes == 16LL + 12LL * (s.n + s.nz), "invalid MNA1 capture");
    auto read = [&](auto &v, size_t count) {
        v.resize(count);
        input.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(v[0]));
        require(static_cast<bool>(input), "short MNA1 capture");
    };
    read(s.ptr, s.n+1);
    read(s.row, s.nz);
    read(s.a, s.nz);
    read(s.b, s.n);
    return s;
}

void validate(const Sample &s, const Pattern &p) {
    require(p.same(s.n, s.nz, s.ptr.data(), s.row.data()), "different CSC patterns");
    for (int j = 0; j < s.n; ++j) {
        require(std::isfinite(s.b[j]), "nonfinite RHS");
        int last = -1;
        for (int t = s.ptr[j]; t < s.ptr[j+1]; ++t) {
            require(s.row[t] > last && std::isfinite(s.a[t]), "invalid CSC entries");
            last = s.row[t];
        }
    }
}

// Independent residual in original CSC coordinates. The bound is the same
// as in vr_host.h. No averaging across rows or Monte Carlo members.
double residual(const Sample &s, const double *x, double *r, double *scale) {
    for (int i = 0; i < s.n; ++i) {
        require(std::isfinite(x[i]), "nonfinite result");
        r[i] = s.b[i];
        scale[i] = std::abs(s.b[i]);
    }
    for (int j = 0; j < s.n; ++j) {
        for (int t = s.ptr[j]; t < s.ptr[j+1]; ++t) {
            const double term = s.a[t] * x[j];
            r[s.row[t]] -= term;
            scale[s.row[t]] += std::abs(term);
        }
    }
    double worst = 0;
    for (int i = 0; i < s.n; ++i) {
        require(std::isfinite(r[i]) && std::isfinite(scale[i]), "nonfinite residual");
        worst = std::max(worst, std::abs(r[i]) / (1e-16 + 1e-10 * scale[i]));
    }
    return worst;
}

struct Klu {
    klu_common options{};
    klu_symbolic *symbolic = nullptr;
    klu_numeric *numeric = nullptr;
    vector<int> ptr, row;
    Values scale, r;
    double worst = 0;
    int corrections = 0;

    explicit Klu(const Sample &s)
        : ptr(s.ptr), row(s.row), scale(s.n), r(s.n) {
        require(klu_defaults(&options), "KLU defaults failed");
        symbolic = klu_analyze(s.n, ptr.data(), row.data(), &options);
        require(symbolic != nullptr, "KLU analysis failed");
    }
    ~Klu() {
        if (numeric) klu_free_numeric(&numeric, &options);
        if (symbolic) klu_free_symbolic(&symbolic, &options);
    }
    Klu(const Klu &) = delete;

    void factor(const Sample &s, bool force_fresh) {
        // These three arrays are read-only in KLU's non-const C API.
        auto ax = const_cast<double *>(s.a.data());
        if (numeric && (force_fresh ||
            !klu_refactor(ptr.data(), row.data(), ax, symbolic, numeric, &options) ||
            options.status != KLU_OK)) klu_free_numeric(&numeric, &options);
        if (!numeric) {
            numeric = klu_factor(ptr.data(), row.data(), ax, symbolic, &options);
            require(numeric && options.status == KLU_OK && options.numerical_rank == s.n,
                    "KLU singular or factorization failure");
        }
    }

    void solve(const Sample &s, double *x, bool force_fresh = false) {
        factor(s, force_fresh);
        std::copy(s.b.begin(), s.b.end(), x);
        require(klu_solve(symbolic, numeric, s.n, 1, x, &options) &&
                options.status == KLU_OK, "KLU solve failed");
        for (int attempt = 0; ; ++attempt) {
            const double peak = residual(s, x, r.data(), scale.data());
            if (peak <= 1) { worst = std::max(worst, peak); break; }
            require(attempt < 2, "KLU residual failure after two corrections");
            require(klu_solve(symbolic, numeric, s.n, 1, r.data(), &options) &&
                    options.status == KLU_OK, "KLU correction failed");
            for (int j = 0; j < s.n; ++j) x[j] += r[j];
            ++corrections;
        }
    }
};

template<class F> void must_reject(F test) {
    try { test(); }
    catch (const runtime_error &) { return; }
    throw runtime_error("negative control unexpectedly accepted");
}

void negative_controls() {
    Sample s{2, 4, {0, 2, 4}, {0, 1, 0, 1}, {1, 2, 2, 4}, {1, 3}};
    Pattern p(2, 4, s.ptr.data(), s.row.data());
    validate(s, p);
    double x[2] = {}, r[2], scale[2];
    must_reject([&] { Klu k(s); k.solve(s, x); });
    s.a.front() = NAN;
    must_reject([&] { validate(s, p); });
    s.a.front() = 3;
    s.b.front() = INFINITY;
    must_reject([&] { validate(s, p); });
    s.b.front() = 1;
    x[0] = x[1] = 0;
    require(residual(s, x, r, scale) > 1, "incorrect solution passed");
    s.row.front() = 1;
    must_reject([&] { validate(s, p); });
}

// For this fixture every zero diagonal belongs to an independent voltage
// source. Exchange its constraint and private-node KCL equations. The two
// unit entries become pivots. Unknowns and their order are unchanged.
// cuDSS 0.7.1 rejects its built-in matching on uniform batches.
struct Layout {
    vector<int> order, rows, cols, slots;
    int swaps = 0;

    Layout(const Sample &s, const Pattern &p, bool exchange) : order(s.n) {
        std::iota(order.begin(), order.end(), 0);
        auto coeff = [&](int row, int col) {
            auto last = p.cols.begin()+p.rows[row+1];
            auto it = std::lower_bound(p.cols.begin()+p.rows[row], last, col);
            return it != last && *it == col ? s.a[p.slots[it-p.cols.begin()]] : 0.0;
        };
        if (exchange) {
            for (int row = 0; row < s.n; ++row) {
                if (coeff(row, row) != 0) continue;
                const int size = p.rows[row+1] - p.rows[row];
                require(size == 1 || size == 2, "unexpected zero diagonal");
                int selected = -1;
                for (int j = p.rows[row]; j < p.rows[row+1]; ++j) {
                    const int col = p.cols[j];
                    const double value = s.a[p.slots[j]];
                    if (size == 1 || value == -1) selected = col;
                    require(std::abs(value) == 1 && coeff(col, row) == value,
                            "unexpected source stamp");
                }
                require(selected >= 0 && selected != row && order[row] == row &&
                        order[selected] == selected, "ambiguous source exchange");
                std::swap(order[row], order[selected]);
                ++swaps;
            }
        }
        rows.reserve(s.n+1);
        cols.reserve(s.nz);
        slots.reserve(s.nz);
        for (int row : order) {
            rows.push_back(int(slots.size()));
            for (int t = p.rows[row]; t < p.rows[row+1]; ++t) {
                cols.push_back(p.cols[t]);
                slots.push_back(p.slots[t]);
            }
        }
        rows.push_back(int(slots.size()));
    }
    // One large CSR with no coupling between independent systems. Values
    // are still packed in the exact same matrix-major order as UBATCH.
    void block(int count, vector<int> &rp, vector<int> &ci) const {
        const int n = int(order.size()), nz = int(slots.size());
        require((10LL*n+nz)*count < std::numeric_limits<int>::max(),
                "block matrix too large for cuDSS matching");
        rp.resize(size_t(count)*n+1);
        ci.resize(size_t(count)*nz);
        for (int k = 0; k < count; ++k) {
            for (int row = 0; row < n; ++row)
                rp[k*n+row] = rows[row] + k*nz;
            for (int t = 0; t < nz; ++t)
                ci[k*nz+t] = cols[t] + k*n;
        }
        rp.back() = count*nz;
    }
    void reorder(const double *src, double *dst) const {
        for (size_t i = 0; i < order.size(); ++i) dst[i] = src[order[i]];
    }
};

#ifndef VR_BATCH_CPU_ONLY
void verify_call(cudaError_t status, const char *call) {
    if (status != cudaSuccess)
        throw runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}
void verify_call(cudssStatus_t status, const char *call) {
    if (status != CUDSS_STATUS_SUCCESS)
        throw runtime_error(std::string(call) + ": cuDSS status " + std::to_string(status));
}
#define check(call) verify_call((call), #call)

template<class T> struct Device {
    T *ptr = nullptr;
    size_t bytes;
    explicit Device(size_t length) : bytes(length * sizeof(T)) {
        check(cudaMalloc(reinterpret_cast<void **>(&ptr), bytes));
    }
    Device(const Device &) = delete;
    ~Device() { cudaFree(ptr); }
    void put(const T *src) { check(cudaMemcpy(ptr, src, bytes, cudaMemcpyHostToDevice)); }
    void get(T *dst) { check(cudaMemcpy(dst, ptr, bytes, cudaMemcpyDeviceToHost)); }
};

struct Gpu {
    int count, n, nz, mode, blocks;
    const Layout &pattern;
    Device<int> rows, cols;
    Device<double> values, rhs, solution;
    Values packed, host_rhs, result, r, scale, correction;
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t data = nullptr;
    cudssMatrix_t a = nullptr, b = nullptr, x = nullptr;
    bool factored = false;
    double worst = 0, delta = 0;
    int corrections = 0;

    int klu_corrections = 0;
    double initial_peak = 0;
    std::unique_ptr<Klu> repair;

    Gpu(int batch, const Sample &sample, const Layout &p, int config_mode)
        : count(batch), n(sample.n), nz(sample.nz), mode(config_mode),
          blocks(mode >= 3 ? count : 1), pattern(p),
          rows(size_t(n)*blocks+1), cols(size_t(nz)*blocks),
          values(size_t(nz)*count), rhs(size_t(n)*count), solution(size_t(n)*count),
          packed(size_t(nz)*count), host_rhs(size_t(n)*count), result(host_rhs.size()),
          r(host_rhs.size()), scale(n), correction(host_rhs.size()) {}
    Gpu(const Gpu &) = delete;

    void phase(cudssPhase_t stage) try {
        check(cudssExecute(handle, stage, config, data, a, x, b));
        check(cudaStreamSynchronize(nullptr));
        int info = -1;
        size_t bytes = 0;
        check(cudssDataGet(handle, data, CUDSS_DATA_INFO, &info, sizeof(info), &bytes));
        if (info != 0 || bytes != sizeof(info))
            throw runtime_error("cuDSS device status " + std::to_string(info));
    } catch (const runtime_error &err) {
        const char *name = stage == CUDSS_PHASE_ANALYSIS ? "analysis" :
                           stage == CUDSS_PHASE_FACTORIZATION ? "factor" :
                           stage == CUDSS_PHASE_REFACTORIZATION ? "refactor" : "solve";
        throw runtime_error(std::string(name) + " count=" + std::to_string(count)
                            + ": " + err.what());
    }

    void upload(const vector<Sample> &samples, int first) {
        for (int k = 0; k < count; ++k) {
            const auto &s = samples[(first+k) % samples.size()];
            double *dst = packed.data() + size_t(k)*nz;
            for (int t = 0; t < nz; ++t) dst[t] = s.a[pattern.slots[t]];
            pattern.reorder(s.b.data(), host_rhs.data() + size_t(k)*n);
        }
        values.put(packed.data());
        rhs.put(host_rhs.data());
    }

    void setup(const vector<Sample> &samples) {
        vector<int> rp, ci;
        pattern.block(blocks, rp, ci);
        rows.put(rp.data());
        cols.put(ci.data());
        const int dim = n*blocks;
        if (mode == 4) repair = std::make_unique<Klu>(samples[0]);
        upload(samples, 0);
        check(cudssCreate(&handle));
        check(cudssConfigCreate(&config));
        check(cudssDataCreate(handle, &data));
        int yes = 1;
        double epsilon = 0;
        if (mode < 3) {
            check(cudssConfigSet(config, CUDSS_CONFIG_UBATCH_SIZE, &count, sizeof(count)));
        } else if (mode == 5) {
            // Global pivoting is incompatible with deterministic mode
            // and with matching. The matrix is a single general CSR.
            cudssAlgType_t alg = CUDSS_ALG_1;
            check(cudssConfigSet(config, CUDSS_CONFIG_REORDERING_ALG, &alg, sizeof(alg)));
        } else {
            check(cudssConfigSet(config, CUDSS_CONFIG_USE_MATCHING, &yes, sizeof(yes)));
        }
        if (mode != 5)
            check(cudssConfigSet(config, CUDSS_CONFIG_DETERMINISTIC_MODE, &yes, sizeof(yes)));
        if (mode == 0 || mode >= 3)
            check(cudssConfigSet(config, CUDSS_CONFIG_PIVOT_EPSILON, &epsilon, sizeof(epsilon)));
        check(cudssMatrixCreateCsr(&a, dim, dim, nz*blocks, rows.ptr, nullptr, cols.ptr, values.ptr,
            CUDA_R_32I, CUDA_R_64F, CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        check(cudssMatrixCreateDn(&b, dim, 1, dim, rhs.ptr, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
        check(cudssMatrixCreateDn(&x, dim, 1, dim, solution.ptr, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
        phase(CUDSS_PHASE_ANALYSIS);
    }

    void solve(const vector<Sample> &samples, const Values &oracle, int first) {
        upload(samples, first);
        phase(factored ? CUDSS_PHASE_REFACTORIZATION : CUDSS_PHASE_FACTORIZATION);
        factored = true;
        phase(CUDSS_PHASE_SOLVE);
        solution.get(result.data());
        double first_peak = 0;
        const int limit = repair ? 3 : 6;
        for (int attempt = 0; ; ++attempt) {
            double peak = 0;
            int worst_lane = 0;
            for (int k = 0; k < count; ++k) {
                size_t off = size_t(k)*n;
                const double score = residual(samples[(first+k) % samples.size()],
                    result.data()+off, r.data()+off, scale.data());
                if (score > peak) { peak = score; worst_lane = k; }
            }
            if (!attempt) {
                first_peak = peak;
                initial_peak = std::max(initial_peak, peak);
            }
            if (peak <= 1) { worst = std::max(worst, peak); break; }
            if (attempt >= limit) {
                char message[240];
                std::snprintf(message, sizeof(message),
                    "residual count=%d first=%d lane=%d initial=%g peak=%g corrections=%d cpu=%d",
                    count, first, worst_lane, first_peak, peak, attempt, int(bool(repair)));
                throw runtime_error(message);
            }
            if (repair) {
                // Explicit hybrid control. Use actual current coefficients
                // and b-Ax. Neither the KLU oracle nor its factors are used.
                for (int k = 0; k < count; ++k) {
                    const auto &member = samples[(first+k) % samples.size()];
                    const size_t off = size_t(k)*n;
                    repair->factor(member, true);
                    std::copy_n(r.data()+off, n, correction.data()+off);
                    require(klu_solve(repair->symbolic, repair->numeric, n, 1,
                                     correction.data()+off, &repair->options) &&
                            repair->options.status == KLU_OK, "hybrid KLU solve failed");
                    ++klu_corrections;
                }
            } else {
                for (int k = 0; k < count; ++k) {
                    const size_t off = size_t(k)*n;
                    pattern.reorder(r.data()+off, host_rhs.data()+off);
                }
                rhs.put(host_rhs.data());
                phase(CUDSS_PHASE_SOLVE);
                solution.get(correction.data());
                ++corrections;
            }
            for (size_t j = 0; j < result.size(); ++j) result[j] += correction[j];
        }
        for (int k = 0; k < count; ++k) {
            const double *ref = oracle.data() + ((first+k) % samples.size()) * n;
            for (int j = 0; j < n; ++j) {
                double error = std::abs(result[size_t(k)*n+j] - ref[j]);
                if (error > 1e-10 + 1e-8 * std::abs(ref[j])) {
                    char message[240];
                    std::snprintf(message, sizeof(message),
                        "KLU mismatch count=%d first=%d lane=%d j=%d err=%g reference=%g",
                        count, first, k, j, error, ref[j]);
                    throw runtime_error(message);
                }
                delta = std::max(delta, error);
            }
        }
    }

    ~Gpu() {
        if (x) cudssMatrixDestroy(x);
        if (b) cudssMatrixDestroy(b);
        if (a) cudssMatrixDestroy(a);
        if (data) cudssDataDestroy(handle, data);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
    }
};
#endif

double median(Values v) {
    std::sort(v.begin(), v.end());
    return v.at(v.size()/2);
}

int run(int argc, char **argv) {
    constexpr int batch = 8, repeats = 9;
    require(argc == batch + 1, "expected eight distinct MNA1 capture paths");
    negative_controls();
    vector<Sample> samples;
    for (int i = 1; i < argc; ++i) samples.push_back(read_one(argv[i]));
    auto &s = samples.front();
    Pattern pattern(s.n, s.nz, s.ptr.data(), s.row.data());
    Values oracle(size_t(s.n)*batch);
    Klu reference(s);
    for (int k = 0; k < batch; ++k) {
        validate(samples[k], pattern);
        for (int j = 0; j < k; ++j) {
            require(samples[k].a != samples[j].a && samples[k].b != samples[j].b,
                    "duplicate matrix values or RHS");
        }
        // Fresh pivot selection checks rank and supplies the control per seed.
        reference.solve(samples[k], oracle.data()+size_t(k)*s.n, true);
    }

    reference.corrections = 0;
    Values temp(s.n), cpu_times;
    auto cpu = [&](int offset) {
        auto start = Clock::now();
        for (int i = 0; i < batch; ++i) {
            const int k = (i+offset)%batch;
            reference.solve(samples[k], temp.data());
            for (int j = 0; j < s.n; ++j) {
                const double value = oracle[size_t(k)*s.n+j];
                require(std::abs(value-temp[j]) <= 1e-10 + 1e-8*std::abs(value),
                        "KLU refactor differs from fresh factors");
            }
        }
        return ms(start);
    };
#ifdef VR_BATCH_CPU_ONLY
    cpu(0);
#endif
#ifndef VR_BATCH_CPU_ONLY
    cudaDeviceProp prop{};
    int id;
    check(cudaGetDevice(&id));
    check(cudaGetDeviceProperties(&prop, id));
    check(cudaFree(nullptr));
    for (int mode : {3, 5, 0, 1, 2, 4}) try {
    // Retry the full comparison with fresh handles, never individual lanes.
    cpu_times.clear();
    reference.corrections = 0;
    cpu(0);
    auto start = Clock::now();
    Layout layout(s, pattern, mode < 2);
    const double layout_ms = ms(start);
    start = Clock::now();
    Gpu serial(1, s, layout, mode);
    serial.setup(samples);
    const double serial_setup = ms(start);
    start = Clock::now();
    Gpu grouped(batch, s, layout, mode);
    grouped.setup(samples);
    const double batch_setup = ms(start);
    Values serial_times, batch_times;
    auto gpu = [&](Gpu &engine, int offset) {
        auto begin = Clock::now();
        for (int i = 0; i < batch; i += engine.count)
            engine.solve(samples, oracle, (i+offset)%batch);
        return ms(begin);
    };
    gpu(serial, 0);
    gpu(grouped, 0);
#else
    // Exercise permutation, RHS packing and original-equation equivalence
    // without a GPU. No substitute GPU timings are reported.
    for (bool exchange : {false, true}) {
    Layout layout(s, pattern, exchange);
    vector<int> rp, ci;
    layout.block(batch, rp, ci);
    Values b(s.n);
    for (int k = 0; k < batch; ++k) {
        const auto &member = samples[k];
        layout.reorder(member.b.data(), b.data());
        for (int row = 0; row < s.n; ++row) {
            double v = b[row], scale = std::abs(v);
            const int i = k*s.n+row;
            for (int t = rp[i]; t < rp[i+1]; ++t) {
                require(ci[t]/s.n == k, "coupled CSR blocks");
                double term = member.a[layout.slots[t-k*s.nz]] * oracle[ci[t]];
                v -= term;
                scale += std::abs(term);
            }
            require(std::isfinite(v) && std::abs(v) <= 1e-16 + 1e-10*scale,
                    "row permutation changed equations");
        }
    }
    }
#endif
    // Rotate inputs each round to change each lane's matrix and RHS. Rotate
    // engine order as well. Each recorded duration covers all eight systems.
    for (int j = 0; j < repeats; ++j) {
        for (int i = 0; i < 3; ++i) {
            switch ((j+i)%3) {
                case 0: cpu_times.push_back(cpu(j+1)); break;
#ifndef VR_BATCH_CPU_ONLY
                case 1: serial_times.push_back(gpu(serial, j+1)); break;
                case 2: batch_times.push_back(gpu(grouped, j+1)); break;
#endif
            }
        }
    }
    std::printf("{\"benchmark\":\"sky130_6t_batch_fp64\",\"systems\":%d,\"n\":%d,"
                "\"nnz\":%d,\"repeats\":%d,\"negative_controls\":5,\"klu_ms\":%.6g,"
                "\"klu_residual_ratio\":%.6g", batch, s.n, s.nz, repeats, median(cpu_times),
                reference.worst);
    std::printf(",\"klu_corrections\":%d", reference.corrections);
#ifdef VR_BATCH_CPU_ONLY
    std::printf(",\"cuda\":false");
#else
    std::printf(",\"packing\":\"%s\",\"hybrid\":%s,"
                "\"serial_klu_corrections\":%d,\"batch_klu_corrections\":%d,"
                "\"serial_initial_ratio\":%.6g,\"batch_initial_ratio\":%.6g",
                mode >= 3 ? "block_diagonal" : "uniform", mode == 4 ? "true" : "false",
                serial.klu_corrections, grouped.klu_corrections,
                serial.initial_peak, grouped.initial_peak);
    std::printf(",\"mode\":%d,\"row_swaps\":%d,\"layout_ms\":%.6g", mode, layout.swaps, layout_ms);
    std::printf(",\"cuda\":true,\"gpu\":\"%s\",\"serial_setup_ms\":%.6g,"
                "\"batch_setup_ms\":%.6g,\"serial_ms\":%.6g,\"batch_ms\":%.6g,"
                "\"serial_max_abs_diff\":%.6g,\"batch_max_abs_diff\":%.6g,"
                "\"serial_residual_ratio\":%.6g,\"batch_residual_ratio\":%.6g,"
                "\"serial_corrections\":%d,\"batch_corrections\":%d",
                prop.name, serial_setup, batch_setup, median(serial_times),
                median(batch_times), serial.delta, grouped.delta, serial.worst, grouped.worst,
                serial.corrections, grouped.corrections);
#endif
    std::printf("}\n");
    return 0;
#ifndef VR_BATCH_CPU_ONLY
    } catch (const runtime_error &e) {
        std::fprintf(stderr, "cuDSS mode=%d refused: %s\n", mode, e.what());
        if (mode == 4) throw;
    }
    throw runtime_error("no checked batch configuration");
#endif
}
} // namespace

int main(int argc, char **argv) {
    try { return run(argc, argv); }
    catch (const std::exception &e) {
        std::fprintf(stderr, "batch refused: %s\n", e.what());
        return 1;
    }
}
