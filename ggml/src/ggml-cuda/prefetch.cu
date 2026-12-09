#include "prefetch.cuh"

// reads every 16 bytes of p once with an L2 evict_last policy, so that a later kernel finds the data in L2
// the loaded values must reach a (never taken) store, else ptxas drops the loads
static __global__ void prefetch_l2(const int4 * p, const size_t n, int * never) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    int acc = 0;
    for (size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x*blockDim.x) {
        int4 v;
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i), "l"(pol));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x5eed5eed && threadIdx.x == blockDim.x) {
        *never = acc;
    }
#else
    GGML_UNUSED(p);
    GGML_UNUSED(n);
    GGML_UNUSED(never);
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

void ggml_cuda_op_prefetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[1];
    size_t n_bytes;
    memcpy(&n_bytes, dst->op_params, sizeof(n_bytes));

    // whole 16-byte words inside a: the data of a tensor is at least 16-byte aligned
    const size_t n = n_bytes/sizeof(int4);
    if (n == 0 || ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_AMPERE) {
        return;
    }
    const int n_sm = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_blocks = (int) std::min<size_t>((size_t) 4*n_sm, (n + 255)/256);
    // threadIdx.x never equals blockDim.x: the store into dst never happens
    prefetch_l2<<<n_blocks, 256, 0, ctx.stream()>>>((const int4 *) a->data, n, (int *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}
