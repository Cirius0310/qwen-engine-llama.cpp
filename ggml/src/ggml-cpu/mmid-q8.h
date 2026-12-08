#pragma once

// Q8_0 x Q8_0 GEMM for the experts of MUL_MAT_ID on AVX2 (see arch/x86/mmid-q8.cpp)

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// bytes of per-thread scratch for weights of nb blocks per row
size_t ggml_mmid_q8_0_scratch_size(int nb);

// C[j*ldc + i] = row i of A . column j of B, for rows [r0, r1) (multiples of 8) and n columns
// A: rows of nb Q8_0 blocks, lda bytes apart; B: column j is Bq[j*nb*32 ...] (int8) with scales Bd[j*nb ...]
// scratch: ggml_mmid_q8_0_scratch_size(nb) bytes, 64-aligned
void ggml_mmid_q8_0_gemm(const void * A, size_t lda, int nb, int64_t r0, int64_t r1,
                         const int8_t * Bq, const float * Bd, int n, float * C, int64_t ldc, void * scratch);

#ifdef __cplusplus
}
#endif
