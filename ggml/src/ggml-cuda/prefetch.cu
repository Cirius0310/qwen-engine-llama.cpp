#include "prefetch.cuh"

// reads every 16 bytes of p once with an L2 evict_last policy, so that a later kernel finds the data in L2
// the loaded values must reach a (never taken) store, else ptxas drops the loads
static __global__ void prefetch_l2(
        const int4    * p,
        const size_t    n,
        int           * never,
        const int32_t * slots,
        const int       n_ids,
        const int       valid_limit,
        const size_t    cum_bytes,
        const size_t    bytes_per_miss,
        const int       min_misses) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    size_t n_eff = n;
    if (slots != nullptr && min_misses > 0) {
        int n_miss = 0;
        for (int k = 0; k < n_ids; ++k) {
            const int32_t id = slots[k];
            if (id < 0 || id >= valid_limit) {
                n_miss++;
            }
        }
        if (n_miss < min_misses) {
            return;
        }
        if (bytes_per_miss > 0) {
            const size_t budget = (size_t) (n_miss - min_misses + 1) * bytes_per_miss;
            if (cum_bytes >= budget) {
                return;
            }
            const size_t rem = (budget - cum_bytes) / sizeof(int4);
            if (rem < n_eff) {
                n_eff = rem;
            }
        }
    }
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    int acc = 0;
    for (size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x; i < n_eff; i += (size_t) gridDim.x*blockDim.x) {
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
    GGML_UNUSED(slots);
    GGML_UNUSED(n_ids);
    GGML_UNUSED(valid_limit);
    GGML_UNUSED(cum_bytes);
    GGML_UNUSED(bytes_per_miss);
    GGML_UNUSED(min_misses);
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

void ggml_cuda_op_prefetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a     = dst->src[1];
    const ggml_tensor * slots = dst->src[2];
    struct {
        uint64_t n_bytes;
        uint64_t cum_bytes;
        uint64_t bytes_per_miss;
        int32_t  min_misses;
        int32_t  valid_limit;
    } params;
    static_assert(sizeof(params) <= GGML_MAX_OP_PARAMS, "prefetch params overflow op_params");
    memcpy(&params, dst->op_params, sizeof(params));

    // whole 16-byte words inside a: the data of a tensor is at least 16-byte aligned
    const size_t n = (size_t) params.n_bytes / sizeof(int4);
    if (n == 0 || ggml_cuda_info().devices[ctx.device].cc < GGML_CUDA_CC_AMPERE) {
        return;
    }
    GGML_ASSERT(slots == nullptr || (slots->type == GGML_TYPE_I32 && ggml_is_contiguous(slots)));
    const int32_t * slots_d = slots ? (const int32_t *) slots->data : nullptr;
    const int       n_ids   = slots ? (int) ggml_nelements(slots) : 0;
    const int n_sm = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_blocks = (int) std::min<size_t>((size_t) 4*n_sm, (n + 255)/256);
    // threadIdx.x never equals blockDim.x: the store into dst never happens
    prefetch_l2<<<n_blocks, 256, 0, ctx.stream()>>>(
        (const int4 *) a->data, n, (int *) dst->data,
        slots_d, n_ids, params.valid_limit,
        (size_t) params.cum_bytes, (size_t) params.bytes_per_miss, params.min_misses);
    CUDA_CHECK(cudaGetLastError());
}
