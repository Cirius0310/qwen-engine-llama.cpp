#pragma once

#include "common.cuh"

// Decompress a contiguous GGML_TYPE_BF16_Z12 tensor bit-identically into BF16.
void ggml_cuda_dequantize_bf16_z12_to_bf16(
        const ggml_tensor * src0,
        nv_bfloat16       * dst,
        cudaStream_t        stream);

// Fused GEMV for GGML_TYPE_BF16_Z12 (ne11 <= gemv_max).
// Returns true if executed, or false if caller should fall back to dequantize + BF16 matmul.
bool ggml_cuda_mul_mat_bf16_z12(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst);
