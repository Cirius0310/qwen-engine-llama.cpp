#include "set-rows.cuh"
#include "cpy-utils.cuh"
#include "ggml-cuda-kv-tier.h"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

// Step 1 for multi-row host-tiered KV writes: claim Tier-0 GPU tag slots so if multiple rows
// in the same ubatch hash to the same ring slot, strictly one winner mirrors into gpu_data.
template <typename idx_t>
static __global__ void k_kv_tier_claim_tags(
        const idx_t * __restrict__ src1,
        const int64_t ne01,
        const int64_t s10,
        int32_t * __restrict__ gpu_tags,
        const uint32_t w_prefix,
        const uint32_t w_ring) {
    const int64_t row_idx = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (row_idx >= ne01) {
        return;
    }
    const int64_t c = *(src1 + row_idx * s10);
    if (c < 0) {
        return;
    }
    if ((uint64_t) c < w_prefix) {
        gpu_tags[c] = (int32_t) c;
    } else if (w_ring > 0) {
        const uint32_t slot = w_prefix + (uint32_t) (((uint64_t) c - w_prefix) % w_ring);
        gpu_tags[slot] = (int32_t) c;
    }
}

// Fast coalesced 128-bit warp-per-row Q8_0 set_rows for host-tiered KV caches (ne02 == 1 && ne03 == 1, row_bytes % 16 == 0).
template <typename src_t, typename idx_t, bool single_row>
static __global__ void k_set_rows_q8_0_tiered_vec(
        const src_t * __restrict__ src0,
        const idx_t * __restrict__ src1,
        char * __restrict__ dst_host,
        char * __restrict__ dst_gpu,
        int32_t * __restrict__ gpu_tags,
        const uint32_t w_prefix,
        const uint32_t w_ring,
        const int64_t ne00,
        const int64_t ne01,
        const int64_t s01,
        const int64_t s10,
        const int64_t s1) {
#if !defined(GGML_USE_HIP)
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x / 32;
    const int lane    = threadIdx.x % 32;
    const int64_t row_idx = int64_t(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row_idx >= ne01) {
        return;
    }

    const int64_t dst_row = *(src1 + row_idx * s10);
    const src_t * src0_row = src0 + row_idx * s01;

    extern __shared__ uint4 s_all[];
    const int n_u4     = (int) (s1 / 16);
    const int n_blocks = (int) (ne00 / QK8_0);
    uint4 * s_row      = s_all + warp_id * n_u4;
    block_q8_0 * s_blk = (block_q8_0 *) s_row;

    for (int ib = lane; ib < n_blocks; ib += 32) {
        const src_t * src_block = src0_row + ib * QK8_0;
        if constexpr (std::is_same_v<src_t, float>) {
            quantize_f32_q8_0_block(src_block, &s_blk[ib]);
        } else {
            float src_block_f32[QK8_0];
#pragma unroll
            for (int j = 0; j < QK8_0; ++j) {
                src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
            }
            quantize_f32_q8_0_block(src_block_f32, &s_blk[ib]);
        }
    }
    __syncwarp();

    uint4 * host_u4 = (uint4 *) (dst_host + dst_row * s1);
    uint4 * gpu_u4  = nullptr;
    if (dst_gpu != nullptr && gpu_tags != nullptr && dst_row >= 0) {
        uint32_t slot = UINT32_MAX;
        if ((uint64_t) dst_row < w_prefix) {
            slot = (uint32_t) dst_row;
        } else if (w_ring > 0) {
            slot = w_prefix + (uint32_t) (((uint64_t) dst_row - w_prefix) % w_ring);
        }
        if (slot != UINT32_MAX) {
            if constexpr (single_row) {
                if (lane == 0) {
                    gpu_tags[slot] = (int32_t) dst_row;
                }
                gpu_u4 = (uint4 *) (dst_gpu + (int64_t) slot * s1);
            } else if (gpu_tags[slot] == (int32_t) dst_row) {
                gpu_u4 = (uint4 *) (dst_gpu + (int64_t) slot * s1);
            }
        }
    }

    for (int j = lane; j < n_u4; j += 32) {
        const uint4 v = s_row[j];
        host_u4[j] = v;
        if (gpu_u4 != nullptr) {
            gpu_u4[j] = v;
        }
    }
#else
    GGML_UNUSED_VARS(src0, src1, dst_host, dst_gpu, gpu_tags, w_prefix, w_ring, ne00, ne01, s01, s10, s1);
    NO_DEVICE_CODE;
#endif
}

template <typename src_t, typename idx_t, bool single_row>
static __global__ void k_set_rows_q8_0_tiered_generic(
        const src_t * __restrict__ src0,
        const idx_t * __restrict__ src1,
        block_q8_0 * __restrict__ dst_host,
        block_q8_0 * __restrict__ dst_gpu,
        int32_t * __restrict__ gpu_tags,
        const uint32_t w_prefix,
        const uint32_t w_ring,
        const int64_t ne_total,
        const int64_t s01,
        const int64_t s10,
        const int64_t s1,
        const uint3   ne00_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= ne_total) {
        return;
    }
    const int64_t i_base = i * QK8_0;
    const uint2 dm = fast_div_modulo((uint32_t) i_base, ne00_fd);
    const int64_t i00 = dm.y;
    const int64_t i01 = dm.x;

    const int64_t dst_row = *(src1 + i01 * s10);
    const src_t * src_block = src0 + i01 * s01 + i00;

    block_q8_0 blk;
    if constexpr (std::is_same_v<src_t, float>) {
        quantize_f32_q8_0_block(src_block, &blk);
    } else {
        float src_block_f32[QK8_0];
#pragma unroll
        for (int j = 0; j < QK8_0; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_f32_q8_0_block(src_block_f32, &blk);
    }

    const int64_t ib = i00 / QK8_0;
    block_q8_0 * host_block = dst_host + (dst_row * s1) / sizeof(block_q8_0) + ib;
    *host_block = blk;

    if (dst_gpu != nullptr && gpu_tags != nullptr && dst_row >= 0) {
        uint32_t slot = UINT32_MAX;
        if ((uint64_t) dst_row < w_prefix) {
            slot = (uint32_t) dst_row;
        } else if (w_ring > 0) {
            slot = w_prefix + (uint32_t) (((uint64_t) dst_row - w_prefix) % w_ring);
        }
        if (slot != UINT32_MAX) {
            if constexpr (single_row) {
                if (ib == 0) {
                    gpu_tags[slot] = (int32_t) dst_row;
                }
                *(dst_gpu + ((int64_t) slot * s1) / sizeof(block_q8_0) + ib) = blk;
            } else if (gpu_tags[slot] == (int32_t) dst_row) {
                *(dst_gpu + ((int64_t) slot * s1) / sizeof(block_q8_0) + ib) = blk;
            }
        }
    }
}

template <typename src_t, typename idx_t>
static void set_rows_cuda_q8_0_tiered(
        const src_t * src0_d, const idx_t * src1_d, void * dst_d,
        const ggml_cuda_kv_tier * tier,
        const int64_t ne00, const int64_t ne01,
        const size_t nb01, const size_t nb10, const size_t nb1,
        cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK8_0 == 0);
    if (ne00 <= 0 || ne01 <= 0) {
        return;
    }
    const int64_t s01 = nb01 / sizeof(src_t);
    const int64_t s10 = nb10 / sizeof(idx_t);
    const int64_t s1  = nb1;

    char    * dst_gpu  = (char *) tier->gpu_data;
    int32_t * gpu_tags = tier->gpu_tags;
    const uint32_t w_prefix = tier->w_prefix;
    const uint32_t w_ring   = tier->w_ring;

    if (ne01 > 1 && dst_gpu != nullptr && gpu_tags != nullptr) {
        const int blocks = (int) ((ne01 + 255) / 256);
        k_kv_tier_claim_tags<idx_t><<<blocks, 256, 0, stream>>>(src1_d, ne01, s10, gpu_tags, w_prefix, w_ring);
    }

#if !defined(GGML_USE_HIP)
    const size_t row_bytes = (size_t) (ne00 / QK8_0) * sizeof(block_q8_0);
    if (s1 == (int64_t) row_bytes && (row_bytes % 16) == 0 && ne00 <= 2048 &&
            ((uintptr_t) dst_d % 16) == 0 && (dst_gpu == nullptr || ((uintptr_t) dst_gpu % 16) == 0)) {
        constexpr int WARPS_PER_BLOCK = 4;
        const int blocks = (int) ((ne01 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        const size_t smem = WARPS_PER_BLOCK * row_bytes;
        if (ne01 == 1) {
            k_set_rows_q8_0_tiered_vec<src_t, idx_t, true><<<blocks, WARPS_PER_BLOCK * 32, smem, stream>>>(
                src0_d, src1_d, (char *) dst_d, dst_gpu, gpu_tags, w_prefix, w_ring, ne00, ne01, s01, s10, s1);
        } else {
            k_set_rows_q8_0_tiered_vec<src_t, idx_t, false><<<blocks, WARPS_PER_BLOCK * 32, smem, stream>>>(
                src0_d, src1_d, (char *) dst_d, dst_gpu, gpu_tags, w_prefix, w_ring, ne00, ne01, s01, s10, s1);
        }
        return;
    }
#endif

    const int64_t ne_total = (ne00 * ne01) / QK8_0;
    const int blocks = (int) ((ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE);
    const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
    if (ne01 == 1) {
        k_set_rows_q8_0_tiered_generic<src_t, idx_t, true><<<blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, stream>>>(
            src0_d, src1_d, (block_q8_0 *) dst_d, (block_q8_0 *) dst_gpu, gpu_tags, w_prefix, w_ring,
            ne_total, s01, s10, s1, ne00_fd);
    } else {
        k_set_rows_q8_0_tiered_generic<src_t, idx_t, false><<<blocks, CUDA_SET_ROWS_BLOCK_SIZE, 0, stream>>>(
            src0_d, src1_d, (block_q8_0 *) dst_d, (block_q8_0 *) dst_gpu, gpu_tags, w_prefix, w_ring,
            ne_total, s01, s10, s1, ne00_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
static __global__ void k_set_rows(const src_t * src0_ptr,
                                  const idx_t * src1_ptr,
                                  dst_t * dst_ptr,
                                  const int64_t ne_total,
                                  const int64_t ne10,
                                  const int64_t ne11,
                                  const int64_t ne12,
                                  const int64_t ne13,
                                  const int64_t s01,
                                  const int64_t s02,
                                  const int64_t s03,
                                  const int64_t s10,
                                  const int64_t s11,
                                  const int64_t s12,
                                  const int64_t s1,
                                  const int64_t s2,
                                  const int64_t s3,
                                  const uint3   ne00,
                                  const uint3   ne01,
                                  const uint3   ne02,
                                  const uint3   ne11_fd,
                                  const uint3   ne12_fd) {
    const src_t * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const idx_t * GGML_CUDA_RESTRICT src1 = src1_ptr;
    dst_t       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    dst_t * dst_row_ptr    = dst + dst_row*s1 + i02*s2 + i03*s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template<typename src_t, typename idx_t, typename dst_t>
static void set_rows_cuda(
        const src_t * src0_d, const idx_t * src1_d, dst_t * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);


    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1/sizeof(dst_t);
    const int64_t s2  = nb2/sizeof(dst_t);
    const int64_t s3  = nb3/sizeof(dst_t);

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_size, block_size, 0, stream);
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t>, launch_params,
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01,
            s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd, ne01_fd, ne02_fd,
            ne11_fd, ne12_fd);
    }
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda(
            src0_d, src1_d, (float*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda(
            src0_d, src1_d, (nv_bfloat16*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda(
            src0_d, src1_d, (ggml_fp8_e4m3_t *) dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        const ggml_cuda_kv_tier * tier = ggml_cuda_get_kv_tier(dst);
        if (tier != nullptr && ne02 == 1 && ne03 == 1 && ne11 == 1 && ne12 == 1) {
            set_rows_cuda_q8_0_tiered<src_t, idx_t>(
                src0_d, src1_d, dst->data, tier,
                ne00, ne01, nb01, nb10, nb1, stream);
        } else {
            set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
                src0_d, src1_d, (block_q8_0*)dst->data,
                ne00, ne01, ne02, ne03,
                ne10, ne11, ne12, ne13,
                nb01, nb02, nb03,
                nb10, nb11, nb12,
                nb1, nb2, nb3,
                stream
            );
        }
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int32_t * src1_d = (const int32_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const half    * src0_d = (const half *)src0->data;
    const int64_t * src1_d = (const int64_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();


    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda(
            src0_d, src1_d, (half*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}
