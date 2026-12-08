// Q8_0 x Q8_0 GEMM for the experts of MUL_MAT_ID on AVX2 (Zen 3: no VNNI)
//
// Eight weight rows at a time are repacked, block by block, into an L1 buffer where 32-bit lane r holds four
// bytes of row r. Four activation bytes are broadcast to all lanes, so one maddubs/madd step advances eight rows
// against one token, the 32-value block sums stay exact in int32, and each block costs one convert, one scale
// multiply and one FMA per token. The results of a column are eight consecutive rows of the output.
//
// tinyBLAS (llamafile) spends two sign ops, a scalar fp16 scale and a broadcast per row/token/block, and its
// 32-byte loads from 34-byte blocks often split cache lines: this kernel runs ~1.5x its speed once an expert has
// a dozen tokens or more, and the same at a few tokens, where reading the weights from DRAM sets the pace.

#include "../../mmid-q8.h"

#include <immintrin.h>
#include <string.h>

#if defined(__AVX2__) && defined(__F16C__)

namespace {

struct bq8 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(bq8) == 34, "Q8_0 block");

inline const bq8 * row(const void * A, size_t lda, int64_t r) {
    return (const bq8 *) ((const char *) A + r*lda);
}

// 8 rows: buf[b*256 + s*32] lane r = bytes 4s..4s+3 of block b of row r; bd[b*8 + r] = its scale
void pack8(const void * A, size_t lda, int nb, int8_t * buf, float * bd) {
    const bq8 * a0 = row(A, lda, 0), * a1 = row(A, lda, 1), * a2 = row(A, lda, 2), * a3 = row(A, lda, 3);
    const bq8 * a4 = row(A, lda, 4), * a5 = row(A, lda, 5), * a6 = row(A, lda, 6), * a7 = row(A, lda, 7);
    for (int b = 0; b < nb; ++b) {
        const __m256i v0 = _mm256_loadu_si256((const __m256i *) a0[b].qs);
        const __m256i v1 = _mm256_loadu_si256((const __m256i *) a1[b].qs);
        const __m256i v2 = _mm256_loadu_si256((const __m256i *) a2[b].qs);
        const __m256i v3 = _mm256_loadu_si256((const __m256i *) a3[b].qs);
        const __m256i v4 = _mm256_loadu_si256((const __m256i *) a4[b].qs);
        const __m256i v5 = _mm256_loadu_si256((const __m256i *) a5[b].qs);
        const __m256i v6 = _mm256_loadu_si256((const __m256i *) a6[b].qs);
        const __m256i v7 = _mm256_loadu_si256((const __m256i *) a7[b].qs);
        // 8x8 transpose of 32-bit elements
        const __m256i t0 = _mm256_unpacklo_epi32(v0, v1), t1 = _mm256_unpackhi_epi32(v0, v1);
        const __m256i t2 = _mm256_unpacklo_epi32(v2, v3), t3 = _mm256_unpackhi_epi32(v2, v3);
        const __m256i t4 = _mm256_unpacklo_epi32(v4, v5), t5 = _mm256_unpackhi_epi32(v4, v5);
        const __m256i t6 = _mm256_unpacklo_epi32(v6, v7), t7 = _mm256_unpackhi_epi32(v6, v7);
        const __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
        const __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
        const __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
        const __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);
        __m256i * o = (__m256i *) (buf + b*256);
        _mm256_store_si256(o + 0, _mm256_permute2x128_si256(u0, u4, 0x20));
        _mm256_store_si256(o + 1, _mm256_permute2x128_si256(u1, u5, 0x20));
        _mm256_store_si256(o + 2, _mm256_permute2x128_si256(u2, u6, 0x20));
        _mm256_store_si256(o + 3, _mm256_permute2x128_si256(u3, u7, 0x20));
        _mm256_store_si256(o + 4, _mm256_permute2x128_si256(u0, u4, 0x31));
        _mm256_store_si256(o + 5, _mm256_permute2x128_si256(u1, u5, 0x31));
        _mm256_store_si256(o + 6, _mm256_permute2x128_si256(u2, u6, 0x31));
        _mm256_store_si256(o + 7, _mm256_permute2x128_si256(u3, u7, 0x31));
        const __m128i dh = _mm_set_epi16(a7[b].d, a6[b].d, a5[b].d, a4[b].d, a3[b].d, a2[b].d, a1[b].d, a0[b].d);
        _mm256_store_ps(bd + b*8, _mm256_cvtph_ps(dh));
    }
}

// RN (1..4) columns against the packed rows; named accumulators, and a step loop that is not unrolled:
// GCC spills arrays of vectors, and hoists the products of an unrolled block until they spill
template <int RN>
inline void cols(const int8_t * buf, const float * bd, int nb, const int8_t * Bq, const float * Bd, float * C, int64_t ldc) {
    const int64_t ldq = (int64_t) nb*32;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    for (int b = 0; b < nb; ++b) {
        __m256i is0 = _mm256_setzero_si256(), is1 = is0, is2 = is0, is3 = is0;
        const __m256i * a = (const __m256i *) (buf + b*256);
        const int8_t * q = Bq + b*32;
#pragma GCC unroll 1
        for (int s = 0; s < 8; ++s) {
            const __m256i av = _mm256_load_si256(a + s);
            const __m256i ua = _mm256_sign_epi8(av, av);
            int32_t w;
#define MMID_Q8_COL(j, is)                                                                                    \
            memcpy(&w, q + (j)*ldq + 4*s, 4);                                                                 \
            is = _mm256_add_epi32(is, _mm256_madd_epi16(_mm256_maddubs_epi16(ua, _mm256_sign_epi8(_mm256_set1_epi32(w), av)), ones));
            MMID_Q8_COL(0, is0)
            if (RN > 1) { MMID_Q8_COL(1, is1) }
            if (RN > 2) { MMID_Q8_COL(2, is2) }
            if (RN > 3) { MMID_Q8_COL(3, is3) }
#undef MMID_Q8_COL
        }
        const __m256 dv = _mm256_load_ps(bd + b*8);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is0), _mm256_mul_ps(dv, _mm256_broadcast_ss(Bd + b)), acc0);
        if (RN > 1) acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is1), _mm256_mul_ps(dv, _mm256_broadcast_ss(Bd + 1*nb + b)), acc1);
        if (RN > 2) acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is2), _mm256_mul_ps(dv, _mm256_broadcast_ss(Bd + 2*nb + b)), acc2);
        if (RN > 3) acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(is3), _mm256_mul_ps(dv, _mm256_broadcast_ss(Bd + 3*nb + b)), acc3);
    }
    _mm256_storeu_ps(C, acc0);
    if (RN > 1) _mm256_storeu_ps(C + 1*ldc, acc1);
    if (RN > 2) _mm256_storeu_ps(C + 2*ldc, acc2);
    if (RN > 3) _mm256_storeu_ps(C + 3*ldc, acc3);
}

} // namespace

extern "C" size_t ggml_mmid_q8_0_scratch_size(int nb) {
    return (size_t) nb*256 + (size_t) nb*8*sizeof(float) + 64;
}

extern "C" void ggml_mmid_q8_0_gemm(const void * A, size_t lda, int nb, int64_t r0, int64_t r1,
                                    const int8_t * Bq, const float * Bd, int n, float * C, int64_t ldc, void * scratch) {
    int8_t * buf = (int8_t *) scratch;
    float  * bd  = (float *) (buf + (size_t) nb*256);
    const int64_t ldq = (int64_t) nb*32;
    for (int64_t g = r0; g < r1; g += 8) {
        pack8((const char *) A + g*lda, lda, nb, buf, bd);
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            cols<4>(buf, bd, nb, Bq + j*ldq, Bd + (int64_t) j*nb, C + j*ldc + g, ldc);
        }
        switch (n - j) {
            case 3: cols<3>(buf, bd, nb, Bq + j*ldq, Bd + (int64_t) j*nb, C + j*ldc + g, ldc); break;
            case 2: cols<2>(buf, bd, nb, Bq + j*ldq, Bd + (int64_t) j*nb, C + j*ldc + g, ldc); break;
            case 1: cols<1>(buf, bd, nb, Bq + j*ldq, Bd + (int64_t) j*nb, C + j*ldc + g, ldc); break;
        }
    }
}

#endif // __AVX2__ && __F16C__
