#pragma once

#include "common.cuh"
#include "ggml-cuda-kv-tier.h"

// Dequantizes Q8_0 rows from a host-tiered KV tensor into F16, fetching cached prefix/ring rows
// from Tier-0 GPU VRAM (`tier->gpu_data` verified via `tier->gpu_tags`) and spilling older rows
// to Tier-1 zero-copy host-mapped memory (`vx`) via coalesced 128-bit loads.
//
// Modes:
//   rows == nullptr                  : linear conversion of rows [0..ne01) into y[0..ne01)
//   rows != nullptr && !compact      : sparse conversion of rows[0..n_rows) + row 0 into y[row]
//   rows != nullptr &&  compact      : sparse compact conversion of rows[0..n_rows) into y[0..n_rows) (zeros for row < 0)
void ggml_cuda_dequantize_q8_0_f16_tiered(
        const void * vx,
        half * y,
        int64_t ne00,
        int64_t ne01,
        const int32_t * rows,
        int64_t n_rows,
        bool compact,
        const ggml_cuda_kv_tier * tier,
        cudaStream_t stream);
