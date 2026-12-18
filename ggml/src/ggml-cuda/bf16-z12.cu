#include "bf16-z12.cuh"
#include "ggml-bf16-z12.h"

#include <cstdlib>

namespace {

struct bf16_z12_pal_arg {
    uint8_t e[16];
};

static __device__ __forceinline__ float4 load_y4(const float * __restrict__ y_col, int vec_idx) {
    return reinterpret_cast<const float4 *>(y_col)[vec_idx];
}

static __device__ __forceinline__ float4 load_y4(const nv_bfloat16 * __restrict__ y_col, int vec_idx) {
    const uint2 v = reinterpret_cast<const uint2 *>(y_col)[vec_idx];
    return make_float4(
        __uint_as_float((v.x & 0x0000FFFFu) << 16),
        __uint_as_float( v.x & 0xFFFF0000u       ),
        __uint_as_float((v.y & 0x0000FFFFu) << 16),
        __uint_as_float( v.y & 0xFFFF0000u       )
    );
}

static __device__ __forceinline__ float load_y1(const float * __restrict__ y_col, uint32_t col) {
    return y_col[col];
}

static __device__ __forceinline__ float load_y1(const nv_bfloat16 * __restrict__ y_col, uint32_t col) {
    const uint16_t raw = reinterpret_cast<const uint16_t *>(y_col)[col];
    return __uint_as_float(((uint32_t) raw) << 16);
}

// -----------------------------------------------------------------------------
// Bit-exact decompression to BF16 (prefill / fallback path)
// -----------------------------------------------------------------------------

static __global__ void k_bf16_z12_dequant_blocks(
        const block_bf16_z12 * __restrict__ src,
        nv_bfloat16          * __restrict__ dst,
        const bf16_z12_pal_arg              pal,
        const int64_t                       total_blocks) {
    const int64_t blk_idx = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk_idx >= total_blocks) {
        return;
    }

    const int lane = threadIdx.x;
    const uint32_t my_pal = (lane < 15) ? (((uint32_t) pal.e[lane]) << 7) : 0u;

    const block_bf16_z12 & blk = src[blk_idx];
    const uint32_t sm4 = blk.sm[lane];
    const uint32_t ex4 = blk.exp4[lane];

    const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4      ) & 0xFu);
    const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >>  4) & 0xFu);
    const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >>  8) & 0xFu);
    const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >> 12) & 0xFu);

    const uint32_t b0 = p0 | ((sm4 & 0x00000080u) <<  8) | ((sm4 & 0x0000007Fu)      );
    const uint32_t b1 = p1 | ((sm4 & 0x00008000u)      ) | ((sm4 & 0x00007F00u) >>  8);
    const uint32_t b2 = p2 | ((sm4 & 0x00800000u) >>  8) | ((sm4 & 0x007F0000u) >> 16);
    const uint32_t b3 = p3 | ((sm4 & 0x80000000u) >> 16) | ((sm4 & 0x7F000000u) >> 24);

    uint2 out;
    out.x = b0 | (b1 << 16);
    out.y = b2 | (b3 << 16);
    reinterpret_cast<uint2 *>(dst + blk_idx * QK_BF16_Z12)[lane] = out;
}

static __global__ void k_bf16_z12_patch_escapes(
        nv_bfloat16    * __restrict__ dst,
        const uint32_t * __restrict__ row_esc_off,
        const uint32_t * __restrict__ esc_entries,
        const int64_t                 ne0,
        const int64_t                 ne1) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= ne1) {
        return;
    }
    const uint32_t e0 = row_esc_off[r];
    const uint32_t e1 = row_esc_off[r + 1];
    uint16_t * row_dst = reinterpret_cast<uint16_t *>(dst) + r * ne0;
    for (uint32_t e = e0; e < e1; ++e) {
        const uint32_t packed = esc_entries[e];
        const uint32_t col    = packed & 0xFFFFu;
        const uint16_t raw    = (uint16_t) (packed >> 16);
        row_dst[col] = raw;
    }
}

// -----------------------------------------------------------------------------
// Fused GEMV: Regime 1 (1 warp per output row, 4 warps/block)
// -----------------------------------------------------------------------------

template <typename T_y, int ncols_dst>
static __global__ void k_mul_mat_vec_bf16_z12_warp(
        const block_bf16_z12 * __restrict__ x,
        const T_y            * __restrict__ y,
        float                * __restrict__ dst,
        const bf16_z12_pal_arg              pal,
        const uint32_t       * __restrict__ row_esc_off,
        const uint32_t       * __restrict__ esc_entries,
        const int                           n_blocks,
        const int                           ne01,
        const int64_t                       stride_col_y,
        const int64_t                       stride_ch_y,
        const int64_t                       stride_s_y,
        const int64_t                       stride_col_dst,
        const int64_t                       stride_ch_dst,
        const int64_t                       stride_s_dst) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= ne01) {
        return;
    }

    const int lane = threadIdx.x;
    const uint32_t my_pal = (lane < 15) ? (((uint32_t) pal.e[lane]) << 23) : 0u;

    const block_bf16_z12 * row_x = x + (int64_t) row * n_blocks;
    const T_y * y_base   = y   + (int64_t) blockIdx.z * stride_s_y   + (int64_t) blockIdx.y * stride_ch_y;
    float     * dst_base = dst + (int64_t) blockIdx.z * stride_s_dst + (int64_t) blockIdx.y * stride_ch_dst;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

#pragma unroll 2
    for (int b = 0; b < n_blocks; ++b) {
        const uint32_t sm4 = row_x[b].sm[lane];
        const uint32_t ex4 = row_x[b].exp4[lane];

        const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4      ) & 0xFu);
        const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >>  4) & 0xFu);
        const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >>  8) & 0xFu);
        const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >> 12) & 0xFu);

        const float w0 = __uint_as_float(p0 | ((sm4 & 0x00000080u) << 24) | ((sm4 & 0x0000007Fu) << 16));
        const float w1 = __uint_as_float(p1 | ((sm4 & 0x00008000u) << 16) | ((sm4 & 0x00007F00u) <<  8));
        const float w2 = __uint_as_float(p2 | ((sm4 & 0x00800000u) <<  8) | ((sm4 & 0x007F0000u)      ));
        const float w3 = __uint_as_float(p3 | ((sm4 & 0x80000000u)      ) | ((sm4 & 0x7F000000u) >>  8));

        const int vec_idx = b * 32 + lane;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 y4 = load_y4(y_base + j * stride_col_y, vec_idx);
            sumf[j] = fmaf(w0, y4.x, sumf[j]);
            sumf[j] = fmaf(w1, y4.y, sumf[j]);
            sumf[j] = fmaf(w2, y4.z, sumf[j]);
            sumf[j] = fmaf(w3, y4.w, sumf[j]);
        }
    }

    if (row_esc_off != nullptr) {
        const uint32_t e0 = row_esc_off[row];
        const uint32_t e1 = row_esc_off[row + 1];
        for (uint32_t e = e0 + lane; e < e1; e += 32) {
            const uint32_t packed = esc_entries[e];
            const uint32_t col    = packed & 0xFFFFu;
            const float    w      = __uint_as_float(packed & 0xFFFF0000u);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = fmaf(w, load_y1(y_base + j * stride_col_y, col), sumf[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float val = warp_reduce_sum(sumf[j]);
        if (lane == 0) {
            dst_base[j * stride_col_dst + row] = val;
        }
    }
}

// -----------------------------------------------------------------------------
// Fused GEMV: Regime 2 (4 warps per output row for small M, large K)
// -----------------------------------------------------------------------------

template <typename T_y, int ncols_dst>
static __global__ void k_mul_mat_vec_bf16_z12_block(
        const block_bf16_z12 * __restrict__ x,
        const T_y            * __restrict__ y,
        float                * __restrict__ dst,
        const bf16_z12_pal_arg              pal,
        const uint32_t       * __restrict__ row_esc_off,
        const uint32_t       * __restrict__ esc_entries,
        const int                           n_blocks,
        const int64_t                       stride_col_y,
        const int64_t                       stride_ch_y,
        const int64_t                       stride_s_y,
        const int64_t                       stride_col_dst,
        const int64_t                       stride_ch_dst,
        const int64_t                       stride_s_dst) {
    const int row     = blockIdx.x;
    const int lane    = threadIdx.x;
    const int warp_id = threadIdx.y;

    const uint32_t my_pal = (lane < 15) ? (((uint32_t) pal.e[lane]) << 23) : 0u;

    const block_bf16_z12 * row_x = x + (int64_t) row * n_blocks;
    const T_y * y_base   = y   + (int64_t) blockIdx.z * stride_s_y   + (int64_t) blockIdx.y * stride_ch_y;
    float     * dst_base = dst + (int64_t) blockIdx.z * stride_s_dst + (int64_t) blockIdx.y * stride_ch_dst;

    float sumf[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        sumf[j] = 0.0f;
    }

    for (int b = warp_id; b < n_blocks; b += 4) {
        const uint32_t sm4 = row_x[b].sm[lane];
        const uint32_t ex4 = row_x[b].exp4[lane];

        const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4      ) & 0xFu);
        const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >>  4) & 0xFu);
        const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >>  8) & 0xFu);
        const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, my_pal, (ex4 >> 12) & 0xFu);

        const float w0 = __uint_as_float(p0 | ((sm4 & 0x00000080u) << 24) | ((sm4 & 0x0000007Fu) << 16));
        const float w1 = __uint_as_float(p1 | ((sm4 & 0x00008000u) << 16) | ((sm4 & 0x00007F00u) <<  8));
        const float w2 = __uint_as_float(p2 | ((sm4 & 0x00800000u) <<  8) | ((sm4 & 0x007F0000u)      ));
        const float w3 = __uint_as_float(p3 | ((sm4 & 0x80000000u)      ) | ((sm4 & 0x7F000000u) >>  8));

        const int vec_idx = b * 32 + lane;
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float4 y4 = load_y4(y_base + j * stride_col_y, vec_idx);
            sumf[j] = fmaf(w0, y4.x, sumf[j]);
            sumf[j] = fmaf(w1, y4.y, sumf[j]);
            sumf[j] = fmaf(w2, y4.z, sumf[j]);
            sumf[j] = fmaf(w3, y4.w, sumf[j]);
        }
    }

    if (warp_id == 0 && row_esc_off != nullptr) {
        const uint32_t e0 = row_esc_off[row];
        const uint32_t e1 = row_esc_off[row + 1];
        for (uint32_t e = e0 + lane; e < e1; e += 32) {
            const uint32_t packed = esc_entries[e];
            const uint32_t col    = packed & 0xFFFFu;
            const float    w      = __uint_as_float(packed & 0xFFFF0000u);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                sumf[j] = fmaf(w, load_y1(y_base + j * stride_col_y, col), sumf[j]);
            }
        }
    }

    __shared__ float smem[4][ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        const float val = warp_reduce_sum(sumf[j]);
        if (lane == 0) {
            smem[warp_id][j] = val;
        }
    }

    __syncthreads();

    if (warp_id == 0 && lane < ncols_dst) {
        dst_base[lane * stride_col_dst + row] =
            smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    }
}

template <typename T_y, int ncols_dst>
static void launch_mul_mat_vec_bf16_z12(
        const block_bf16_z12 * x,
        const T_y            * y,
        float                * dst,
        const bf16_z12_pal_arg & pal,
        const uint32_t       * row_esc_off,
        const uint32_t       * esc_entries,
        const int              n_blocks,
        const int              ne01,
        const int              ne12,
        const int              ne13,
        const int64_t          stride_col_y,
        const int64_t          stride_ch_y,
        const int64_t          stride_s_y,
        const int64_t          stride_col_dst,
        const int64_t          stride_ch_dst,
        const int64_t          stride_s_dst,
        cudaStream_t           stream) {
    const dim3 block(32, 4, 1);
    if (ne01 < 1024 && n_blocks >= 8) {
        const dim3 grid((uint32_t) ne01, (uint32_t) ne12, (uint32_t) ne13);
        k_mul_mat_vec_bf16_z12_block<T_y, ncols_dst><<<grid, block, 0, stream>>>(
            x, y, dst, pal, row_esc_off, esc_entries, n_blocks,
            stride_col_y, stride_ch_y, stride_s_y,
            stride_col_dst, stride_ch_dst, stride_s_dst);
    } else {
        const dim3 grid((uint32_t) ((ne01 + 3) / 4), (uint32_t) ne12, (uint32_t) ne13);
        k_mul_mat_vec_bf16_z12_warp<T_y, ncols_dst><<<grid, block, 0, stream>>>(
            x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01,
            stride_col_y, stride_ch_y, stride_s_y,
            stride_col_dst, stride_ch_dst, stride_s_dst);
    }
}

template <typename T_y>
static void dispatch_ncols_bf16_z12(
        const block_bf16_z12 * x,
        const T_y            * y,
        float                * dst,
        const bf16_z12_pal_arg & pal,
        const uint32_t       * row_esc_off,
        const uint32_t       * esc_entries,
        const int              n_blocks,
        const int              ne01,
        const int              ne11,
        const int              ne12,
        const int              ne13,
        const int64_t          stride_col_y,
        const int64_t          stride_ch_y,
        const int64_t          stride_s_y,
        const int64_t          stride_col_dst,
        const int64_t          stride_ch_dst,
        const int64_t          stride_s_dst,
        cudaStream_t           stream) {
    switch (ne11) {
        case 1: launch_mul_mat_vec_bf16_z12<T_y, 1>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        case 2: launch_mul_mat_vec_bf16_z12<T_y, 2>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        case 3: launch_mul_mat_vec_bf16_z12<T_y, 3>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        case 4: launch_mul_mat_vec_bf16_z12<T_y, 4>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        case 5: launch_mul_mat_vec_bf16_z12<T_y, 5>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        case 6: launch_mul_mat_vec_bf16_z12<T_y, 6>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        case 7: launch_mul_mat_vec_bf16_z12<T_y, 7>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        case 8: launch_mul_mat_vec_bf16_z12<T_y, 8>(x, y, dst, pal, row_esc_off, esc_entries, n_blocks, ne01, ne12, ne13, stride_col_y, stride_ch_y, stride_s_y, stride_col_dst, stride_ch_dst, stride_s_dst, stream); break;
        default: GGML_ABORT("unreachable ne11 in dispatch_ncols_bf16_z12");
    }
}

} // namespace

void ggml_cuda_dequantize_bf16_z12_to_bf16(
        const ggml_tensor * src0,
        nv_bfloat16       * dst,
        cudaStream_t        stream) {
    GGML_ASSERT(src0->type == GGML_TYPE_BF16_Z12);
    GGML_ASSERT(src0->ne[0] % QK_BF16_Z12 == 0);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const ggml_bf16_z12_meta * meta = ggml_get_bf16_z12_meta(src0);
    GGML_ASSERT(meta != nullptr);

    bf16_z12_pal_arg pal;
    memcpy(pal.e, meta->pal, sizeof(pal.e));

    const int64_t total_blocks = (src0->ne[0] / QK_BF16_Z12) * src0->ne[1];
    const dim3 block(32, 4, 1);
    const dim3 grid((uint32_t) ((total_blocks + 3) / 4), 1, 1);

    k_bf16_z12_dequant_blocks<<<grid, block, 0, stream>>>(
        (const block_bf16_z12 *) src0->data,
        dst,
        pal,
        total_blocks);

    if (meta->n_escapes > 0) {
        const uint32_t p_threads = 128;
        const uint32_t p_blocks  = (uint32_t) ((src0->ne[1] + p_threads - 1) / p_threads);
        k_bf16_z12_patch_escapes<<<p_blocks, p_threads, 0, stream>>>(
            dst,
            meta->row_esc_off,
            meta->esc_entries,
            src0->ne[0],
            src0->ne[1]);
    }
}

bool ggml_cuda_mul_mat_bf16_z12(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst) {
    static const int gemv_max = [] {
        const char * env = getenv("GGML_CUDA_BF16_Z12_GEMV_MAX");
        if (!env || !*env) {
            return 8;
        }
        const int v = atoi(env);
        return v < 0 ? 0 : (v > 8 ? 8 : v);
    }();

    if (src1->ne[1] < 1 || src1->ne[1] > gemv_max) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || !ggml_is_contiguous(src0)) {
        return false;
    }
    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const size_t ts_y   = ggml_type_size(src1->type);
    const size_t ts_dst = sizeof(float);
    if (src1->nb[0] != ts_y || dst->nb[0] != ts_dst) {
        return false;
    }
    const size_t y_vec_align = (src1->type == GGML_TYPE_F32) ? 16 : 8;
    if (((uintptr_t) src1->data & (y_vec_align - 1)) != 0 ||
        (src1->nb[1] & (y_vec_align - 1)) != 0 ||
        (src1->nb[2] & (y_vec_align - 1)) != 0 ||
        (src1->nb[3] & (y_vec_align - 1)) != 0) {
        return false;
    }

    const ggml_bf16_z12_meta * meta = ggml_get_bf16_z12_meta(src0);
    GGML_ASSERT(meta != nullptr);

    bf16_z12_pal_arg pal;
    memcpy(pal.e, meta->pal, sizeof(pal.e));

    const int n_blocks = (int) (src0->ne[0] / QK_BF16_Z12);
    const int ne01     = (int) src0->ne[1];
    const int ne11     = (int) src1->ne[1];
    const int ne12     = (int) src1->ne[2];
    const int ne13     = (int) src1->ne[3];

    const int64_t stride_col_y   = src1->nb[1] / ts_y;
    const int64_t stride_ch_y    = src1->nb[2] / ts_y;
    const int64_t stride_s_y     = src1->nb[3] / ts_y;
    const int64_t stride_col_dst = dst->nb[1] / ts_dst;
    const int64_t stride_ch_dst  = dst->nb[2] / ts_dst;
    const int64_t stride_s_dst   = dst->nb[3] / ts_dst;

    const uint32_t * row_esc_off = meta->n_escapes > 0 ? meta->row_esc_off : nullptr;
    const uint32_t * esc_entries = meta->n_escapes > 0 ? meta->esc_entries : nullptr;

    if (src1->type == GGML_TYPE_F32) {
        dispatch_ncols_bf16_z12<float>(
            (const block_bf16_z12 *) src0->data,
            (const float *) src1->data,
            (float *) dst->data,
            pal, row_esc_off, esc_entries,
            n_blocks, ne01, ne11, ne12, ne13,
            stride_col_y, stride_ch_y, stride_s_y,
            stride_col_dst, stride_ch_dst, stride_s_dst,
            ctx.stream());
    } else {
        dispatch_ncols_bf16_z12<nv_bfloat16>(
            (const block_bf16_z12 *) src0->data,
            (const nv_bfloat16 *) src1->data,
            (float *) dst->data,
            pal, row_esc_off, esc_entries,
            n_blocks, ne01, ne11, ne12, ne13,
            stride_col_y, stride_ch_y, stride_s_y,
            stride_col_dst, stride_ch_dst, stride_s_dst,
            ctx.stream());
    }

    return true;
}
