// CUDA spellings for the OpenCL double4 operations in the shared SRAM kernel.
__device__ inline double4 operator+(double4 a, double4 b) {
    return make_double4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w);
}
__device__ inline double4 operator-(double4 a) {
    return make_double4(-a.x,-a.y,-a.z,-a.w);
}
__device__ inline double4 operator-(double4 a, double4 b) { return a + (-b); }
__device__ inline double4 operator*(double4 a, double4 b) {
    return make_double4(a.x*b.x,a.y*b.y,a.z*b.z,a.w*b.w);
}
__device__ inline bool finite4(double4 a) {
    return isfinite(a.x) && isfinite(a.y) && isfinite(a.z) && isfinite(a.w);
}
__device__ inline bool small4(double4 a) {
    return fabs(a.x)<=1.e-10 && fabs(a.y)<=1.e-10 && fabs(a.z)<=1.e-10 && fabs(a.w)<=1.e-10;
}
__device__ inline double clamp(double a,double lo,double hi) { return fmin(fmax(a,lo),hi); }
#define VR_INLINE __device__ inline
#define VR_KERNEL extern "C" __global__
#define VR_CONST __device__ __constant__
#define VR_PTR
#define VR_VEC make_double4
#define VR_INDEX (blockIdx.x * blockDim.x + threadIdx.x)
