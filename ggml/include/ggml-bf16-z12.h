#pragma once

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Lossless BF16 exponent-palette compression (128 weights -> 192 bytes, exact 0.75x of BF16):
//   sm[32]   : 128 bytes = 32 x uint32_t; lane l owns weights [4*l .. 4*l+3],
//              byte k holds ((raw >> 8) & 0x80) | (raw & 0x7F), or 0 when escaped.
//   exp4[32] :  64 bytes = 32 x uint16_t; lane l owns 4 packed 4-bit palette codes
//              (nibble k at bits [4*k+3 : 4*k]). Code 0..14 -> pal[code]; code 15 -> escaped.
// Escaped weights (~0.05% globally) are stored losslessly in per-tensor CSR escape lists
// (packed uint32_t: col | (raw_bf16 << 16)) attached via tensor->extra.
#define QK_BF16_Z12 128
#define GGML_BF16_Z12_MAGIC 0x425A3132u /* "BZ12" */

typedef struct {
    uint32_t sm[32];
    uint16_t exp4[32];
} block_bf16_z12;

#ifdef __cplusplus
static_assert(sizeof(block_bf16_z12) == 192, "block_bf16_z12 size must be 192 bytes");
#else
_Static_assert(sizeof(block_bf16_z12) == 192, "block_bf16_z12 size must be 192 bytes");
#endif

struct ggml_bf16_z12_meta {
    uint32_t         magic;
    uint8_t          pal[16];      // pal[0..14] = top-15 8-bit BF16 exponents; pal[15] = 0
    const uint32_t * row_esc_off;  // device ptr: [ne1 + 1] prefix-sum offsets into esc_entries (NULL if n_escapes == 0)
    const uint32_t * esc_entries;  // device ptr: [n_escapes] packed (uint32_t(col) | (uint32_t(raw_bf16) << 16))
    uint32_t         n_escapes;    // total escaped weights in tensor
    uint32_t         _pad;
};

static inline const struct ggml_bf16_z12_meta * ggml_get_bf16_z12_meta(const struct ggml_tensor * t) {
    while (t != NULL) {
        if (t->extra != NULL) {
            const struct ggml_bf16_z12_meta * m = (const struct ggml_bf16_z12_meta *) t->extra;
            if (m->magic == GGML_BF16_Z12_MAGIC) {
                return m;
            }
        }
        if (t->view_src != NULL && t->data == t->view_src->data) {
            t = t->view_src;
        } else {
            break;
        }
    }
    return NULL;
}

#ifdef __cplusplus
}
#endif
