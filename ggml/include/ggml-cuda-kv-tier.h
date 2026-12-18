#pragma once

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#define GGML_CUDA_KV_TIER_MAGIC 0x4B565431u /* "KVT1" */

// Attached to a KV cache base tensor's `extra` field when authoritative KV storage lives in
// CUDA zero-copy mapped host memory (Tier 1, tensor->data) with an optional write-through
// GPU VRAM prefix + sliding-ring mirror (Tier 0, gpu_data + gpu_tags).
//
// Layout of `gpu_data` (same row byte stride `nb[1]` as host tensor):
//   rows [0, w_prefix)               -> mirror of cell c in [0, w_prefix)
//   rows [w_prefix, w_prefix+w_ring) -> mirror of cell c >= w_prefix at slot w_prefix + ((c - w_prefix) % w_ring)
//
// Per-slot device tag table `gpu_tags[w_prefix + w_ring]` in GPU VRAM:
//   gpu_tags[slot] == c   iff gpu_data[slot] holds bit-identical bytes to host_data[c]
//   gpu_tags[slot] == -1  when empty / invalidated
struct ggml_cuda_kv_tier {
    uint32_t  magic;     // GGML_CUDA_KV_TIER_MAGIC
    uint32_t  w_prefix;  // prefix rows in gpu_data
    uint32_t  w_ring;    // ring rows in gpu_data
    uint32_t  reserved;
    void    * gpu_data;  // Tier-0 GPU VRAM data pointer (nullptr if w_prefix + w_ring == 0)
    int32_t * gpu_tags;  // Tier-0 GPU VRAM tag array [w_prefix + w_ring] (nullptr if w_prefix + w_ring == 0)
};

static inline const struct ggml_cuda_kv_tier * ggml_cuda_get_kv_tier(const struct ggml_tensor * t) {
    size_t offs = 0;
    while (t != NULL) {
        offs += t->view_offs;
        if (t->extra != NULL) {
            const struct ggml_cuda_kv_tier * tier = (const struct ggml_cuda_kv_tier *) t->extra;
            if (tier->magic == GGML_CUDA_KV_TIER_MAGIC && offs == 0) {
                return tier;
            }
            return NULL;
        }
        t = t->view_src;
    }
    return NULL;
}
