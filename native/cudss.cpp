// Experimental real FP64 solver. cuDSS is a separate NVIDIA dependency.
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
#include "pattern.hpp"
#ifdef VR_CUDSS_CORRECT
#include "correct.hpp"
#endif
#include <cuda_runtime.h>
#include <cudss.h>
#include <cstdio>
#include <memory>

#if CUDSS_VERSION != 701
#error "This backend targets cuDSS 0.7.1"
#endif

namespace {
void checked(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
void checked(cudssStatus_t err) {
    if (err != CUDSS_STATUS_SUCCESS)
        throw std::runtime_error("cuDSS status " + std::to_string(int(err)));
}

template<typename T> struct Device {
    T *ptr = nullptr;
    size_t bytes;
    explicit Device(size_t n) : bytes(n * sizeof(T)) {
        checked(cudaMalloc(reinterpret_cast<void **>(&ptr), bytes));
    }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    void put(const T *host) {
        checked(cudaMemcpy(ptr, host, bytes, cudaMemcpyHostToDevice));
    }
    void get(T *host) {
        checked(cudaMemcpy(host, ptr, bytes, cudaMemcpyDeviceToHost));
    }
    ~Device() { cudaFree(ptr); }
};

struct Plan {
    voltroll::Pattern pattern;
    Device<int> rows, cols;
    Device<double> values, rhs, solution;
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t data = nullptr;
    cudssMatrix_t a = nullptr, b = nullptr, x = nullptr;
    bool analyzed = false;
#ifdef VR_CUDSS_CORRECT
    voltroll::Correction correction{rhs.bytes/sizeof(double)};
    unsigned long long hits = 0, misses = 0;
#endif

    Plan(int n, int nz, const int *ap, const int *ai)
        : pattern(n, nz, ap, ai), rows(n+1), cols(nz), values(nz),
          rhs(n), solution(n) {}

    void setup(int n, int nz) {
        rows.put(pattern.rows.data());
        cols.put(pattern.cols.data());
        checked(cudssCreate(&handle));
        checked(cudssConfigCreate(&config));
        checked(cudssDataCreate(handle, &data));
        int enabled = 1;
        checked(cudssConfigSet(config, CUDSS_CONFIG_DETERMINISTIC_MODE,
                               &enabled, sizeof(enabled)));
        // MNA systems frequently have zero diagonal entries for ideal sources.
        checked(cudssConfigSet(config, CUDSS_CONFIG_USE_MATCHING,
                               &enabled, sizeof(enabled)));
        double epsilon = 0;
        checked(cudssConfigSet(config, CUDSS_CONFIG_PIVOT_EPSILON,
                               &epsilon, sizeof(epsilon)));
        checked(cudssMatrixCreateCsr(&a, n, n, nz, rows.ptr, nullptr, cols.ptr,
                                      values.ptr, CUDA_R_32I, CUDA_R_64F,
                                      CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO));
        checked(cudssMatrixCreateDn(&b, n, 1, n, rhs.ptr,
                                     CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
        checked(cudssMatrixCreateDn(&x, n, 1, n, solution.ptr,
                                     CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    }

    void phase(cudssPhase_t stage) {
        checked(cudssExecute(handle, stage, config, data, a, x, b));
        checked(cudaStreamSynchronize(nullptr));
        int info = -1;
        size_t bytes = 0;
        checked(cudssDataGet(handle, data, CUDSS_DATA_INFO, &info, sizeof(info), &bytes));
        if (info != 0 || bytes != sizeof(info))
            throw std::runtime_error("cuDSS device info " + std::to_string(info));
    }

    void solve(const double *ax, const double *input, double *output) {
#ifdef VR_CUDSS_CORRECT
        if (analyzed) {
            auto old_lu = [&](const double *src, double *dst) {
                rhs.put(src);
                phase(CUDSS_PHASE_SOLVE);
                solution.get(dst);
            };
            if (correction.attempt(pattern, ax, input, output, old_lu)) {
                ++hits;
                return;
            }
            ++misses;
        }
#endif
        pattern.update(ax);
        values.put(pattern.values.data());
        rhs.put(input);
        if (!analyzed) phase(CUDSS_PHASE_ANALYSIS);
        phase(analyzed ? CUDSS_PHASE_REFACTORIZATION : CUDSS_PHASE_FACTORIZATION);
        analyzed = true;
        phase(CUDSS_PHASE_SOLVE);
        solution.get(output);
    }

    ~Plan() {
#ifdef VR_CUDSS_CORRECT
        std::fprintf(stderr, "voltroll_cudss_reuse hits=%llu misses=%llu\n", hits, misses);
#endif
        if (x) cudssMatrixDestroy(x);
        if (b) cudssMatrixDestroy(b);
        if (a) cudssMatrixDestroy(a);
        if (data) cudssDataDestroy(handle, data);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
    }
};
}

// One simulation thread per process. Fail closed to the host solver if a
// library/device error occurs, keeping the original RHS intact for KLU.
extern "C" int vr_solve_csc_v1(int n, int nz, const int *ap, const int *ai,
                               const double *ax, const double *rhs, double *x) {
    static std::unique_ptr<Plan> plan;
    static bool disabled = false;
    if (disabled || n <= 0 || nz <= 0 || 10LL * n + nz >= INT32_MAX ||
        !ap || !ai || !ax || !rhs || !x || rhs == x) return 0;
    try {
        if (!plan || !plan->pattern.same(n, nz, ap, ai)) {
            plan.reset();
            plan = std::make_unique<Plan>(n, nz, ap, ai);
            plan->setup(n, nz);
        }
        plan->solve(ax, rhs, x);
        return 1;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "voltroll_cudss disabled: %s\n", ex.what());
        plan.reset();
        disabled = true;
        return 0;
    }
}
