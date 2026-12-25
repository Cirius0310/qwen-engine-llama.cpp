#pragma once

#include "ggml-backend.h"
#include "llama.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

enum llama_moe_cache_bank {
    LLAMA_MOE_CACHE_BANK_HOST    = 0,
    LLAMA_MOE_CACHE_BANK_HOT     = 1,
    LLAMA_MOE_CACHE_BANK_SCRATCH = 2,
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il            = -1;
    ggml_tensor * slots         = nullptr; // [n_expert_used, n_tokens] slots in the hot cache bank, or nullptr
    ggml_tensor * scratch_slots = nullptr; // [n_expert_used, n_tokens] slots in the temporary scratch bank (selective prefill), or nullptr
    ggml_tensor * cpu_ids       = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the selected bank: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, llama_moe_cache_bank bank, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            ggml_backend_buffer_t reserve = nullptr);
    ~llama_moe_cache();

    // hot mode (reserve != nullptr): the slots live in the layer-major prefill buffer of the model, every miss is
    // computed on the CPU, and the cached experts are the most used ones by decayed counts, swapped in a few at a time
    // the buffer is lent to prefills: hot_invalidate before it is overwritten, the next lookup refills the slots
    bool hot() const;
    bool hot_reserve_valid() const;
    void hot_invalidate();
    // while held, graphs get no lookups: a prefill that stages its experts in the buffer can end with a ubatch of a few tokens
    void hot_hold(bool hold);
    // hot mode: the memory of the compute buffer buf from offset to its end is free in the graphs that read the cache, put
    // the last layers there in a lent group identified by lend_id (0 = target, 1 = MTP); lender is the backend owning buf
    void hot_lend(ggml_backend_buffer_t buf, size_t offset, uint32_t lend_id = 0, ggml_backend_t lender = nullptr);
    // before each graph build of the context that owns the hot cache: forgets what the last graph looked up
    void hot_build_begin();
    // before a graph planned in the compute buffer buf runs: peak is its end in buf
    // a graph that overwrites the lent memory empties it, and no refill writes it while that graph may run; the next
    // lookup of a later graph refills it
    // returns false if the graph looks up the lent group and overlaps it (a prompt whose last layer is cut to the
    // output rows looks up with a few tokens): rebuild it, the rebuilt graph computes those layers without the cache
    bool hot_guard(ggml_backend_buffer_t buf, size_t peak, uint32_t lend_id = 0);
    // hot mode: a group of the hot experts in a new device buffer of at most size bytes (VRAM freed elsewhere, e.g. by
    // the projector weights in host memory); the layers are split again between the groups, which are emptied
    bool hot_extend(size_t size);
    bool hot_can_extend() const;
    // hot mode: a group of the hot experts in the K/V memory of the cells that are not used yet (see
    // llama_context::hot_lend_kv); alias maps the chunks that can be lent one after the other, depth[i] is the first cell
    // whose row is in chunk i (non-increasing); the group uses the chunks whose depth leaves room to grow beyond need
    // takes alias, also if it returns false; called again with more chunks (another context's K/V), it moves the group
    // to the new alias and frees the old one; the caller zeroes the rows of the cells [*z0, *z1), which left the group
    bool hot_kv_lend(ggml_backend_buffer_t alias, std::vector<uint32_t> depth, size_t chunk, uint32_t n_cells, uint32_t need,
        uint32_t * z0, uint32_t * z1);
    // before the K/V cache reads or writes cells [0, need): true if the group must change first
    bool hot_kv_check(uint32_t need) const;
    // with no graph running that reads the group: shrink or grow it for need; the caller zeroes the rows of the cells
    // [*z0, *z1), which left the group, before the K/V cache reads them
    void hot_kv_resize(uint32_t need, uint32_t * z0, uint32_t * z1);
    // fills the hot_* fields
    void get_engine_stats(llama_engine_stats & st) const;
    // hot mode: serialize/restore decayed per-(layer, expert) counts across server restarts (~40 KiB)
    size_t hot_state_get(uint8_t * dst, size_t size) const;
    bool   hot_state_set(const uint8_t * src, size_t size);
    bool   hot_counts_save_file() const;

    // hot mode: borrow an idle external device buffer (e.g. mtmd's compute buffer) as a per-layer temporary scratch
    // bank for selective hybrid prefill (hot GPU + heavy-miss scratch GPU + light-miss CPU); pass buf == nullptr to detach
    bool hot_set_scratch(ggml_backend_buffer_t buf, ggml_backend_t owner_backend);
    // hot mode: synchronize any pending scratch uploads/compute before the owner reuses its buffer
    void hot_release_scratch();
    // hot mode: true if selective hybrid prefill should handle a prompt batch of n_tokens tokens (instead of layer-major)
    bool hot_selective_batch(uint32_t n_tokens) const;
    // hot mode (test only): allocate an internal device scratch buffer of size bytes for perplexity/KLD testing
    bool hot_set_scratch_owned(size_t size);

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;
    // the experts of w in the temporary scratch bank, nullptr if no scratch bank is attached
    ggml_tensor * get_scratch_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    // hot mode (layer-major staging): copy intact OWN cached experts of w via D2D on copy_backend and upload the rest
    // via pinned double-buffered H2D; returns host bytes uploaded over PCIe
    size_t stage_tensor(ggml_backend_t copy_backend, const ggml_tensor * w, ggml_tensor * dst, const void * host_src);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
