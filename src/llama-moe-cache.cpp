#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__) && TARGET_OS_IOS
#include <fcntl.h>
#include <mach/mach.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached (-1 when neg_id is enabled)
    bool    neg_id   = false;

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, bool neg_id = false) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->neg_id   = neg_id;
        this->empty    = neg_id ? -1 : n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // a new slot count, every slot and slot map empty; the CRF and the clocks stay
    void resize(int32_t n) {
        n_slots = n;
        empty   = neg_id ? -1 : n;
        prev.resize(n);
        next.resize(n);
        reset_slots();
    }

    // empty every slot and every slot map, the CRF and the clocks stay
    void reset_slots() {
        key_of.assign(n_slots, -1);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
        for (int32_t * slots : slot_map) {
            if (slots != nullptr) {
                std::fill(slots, slots + n_expert, empty);
            }
        }
    }

    // put the expert with key into the empty, reserved (-2), or evicted slot s
    void assign(int32_t s, int32_t key) {
        if (key_of[s] >= 0) {
            slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
        } else if (key_of[s] == -1) {
            n_filled++;
        }
        key_of[s] = key;
        slot_map[key_layer(key)][key_expert(key)] = s;
        move(s, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        const float v = crf[key];
        if (!(v > 1.0f)) {
            return 0;
        }
        if (!std::isfinite(v)) {
            return n_class - 1;
        }
        return std::clamp((int) std::log2(v), 0, n_class - 1);
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        const int64_t dt = clock[il] - last_use[key];
        return dt > 0 ? crf[key]*std::exp2(-(float) dt/crf_half_life) : crf[key];
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool allow_overflow = false, int64_t clock_step = -1) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots && !allow_overflow) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] >= 0 && slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            if (neg_id) {
                if (n_c < misses.size()) {
                    std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                        const float crf_a = crf[make_key(il, a)];
                        const float crf_b = crf[make_key(il, b)];
                        return crf_a != crf_b ? crf_a < crf_b : a < b;
                    });
                }
                for (size_t i = 0; i < n_c; ++i) {
                    const int32_t e = misses[i];
                    slots[e] = -1;
                    cpu.push_back({ e, -1 });
                }
                misses.erase(misses.begin(), misses.begin() + n_c);
            } else {
                std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                    const float crf_a = crf[make_key(il, a)];
                    const float crf_b = crf[make_key(il, b)];
                    return crf_a != crf_b ? crf_a < crf_b : a < b;
                });
                GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
                token_zero.assign(n_tokens, 0);
                size_t n_keep = n_c;
                for (size_t i = 0; i < n_keep; ) {
                    const int32_t e = misses[i];
                    uint64_t used = 0;
                    for (int64_t it = 0; it < n_tokens; ++it) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[it*n_used + k] == e) {
                                used |= token_zero[it];
                            }
                        }
                    }
                    int32_t z = 0;
                    while (z < 64 && (used >> z & 1)) {
                        z++;
                    }
                    if (z >= n_zero) {
                        std::swap(misses[i], misses[--n_keep]);
                        continue;
                    }
                    for (int64_t it = 0; it < n_tokens; ++it) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[it*n_used + k] == e) {
                                token_zero[it] |= 1ull << z;
                            }
                        }
                    }
                    slots[e] = n_slots + z;
                    cpu.push_back({ e, n_slots + z });
                    i++;
                }
                misses.erase(misses.begin(), misses.begin() + n_keep);
            }
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += clock_step >= 0 ? clock_step : n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__) && TARGET_OS_IOS
    // free pages, plus the file pages and purgeable pages that can be reclaimed
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vm, &count) != KERN_SUCCESS) {
        return 0;
    }
    const size_t pages = (size_t) vm.free_count + vm.speculative_count + vm.external_page_count + vm.purgeable_count;
    return pages*(size_t) sysconf(_SC_PAGESIZE);
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
#if defined(__APPLE__) && TARGET_OS_IOS
            // no O_DIRECT: F_NOCACHE skips the page cache, the reads stay page aligned
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", false);
            const size_t align  = (size_t) sysconf(_SC_PAGESIZE);
            const bool   direct = fcntl(f->file_id(), F_NOCACHE, 1) != -1;
#else
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align  = f->read_alignment();
            const bool   direct = f->has_direct_io();
#endif
            if (!direct || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            size_t pad = 0;
#if defined(__APPLE__) && TARGET_OS_IOS
            // unified memory: no pinned host buffer type, the device reads a CPU buffer directly
            if (buft == nullptr) {
                buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
                pad  = align_max;
            }
#endif
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size + pad) : nullptr);
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base != nullptr && pad > 0) {
                base = (uint8_t *) GGML_PAD((uintptr_t) base, align_max);
            }
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || (defined(__APPLE__) && TARGET_OS_IOS)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and non-view cached weight handles pointing at them
        ggml_context_ptr ctx;
        ggml_context_ptr ctx_cached;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
        size_t hot_size = 0; // hot mode: the bytes of the banks in the reserve, not counted in buf_size
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        moe_cache_lru lru;

        // hot mode
        bool ok = false; // the slots hold what the slot maps say
        // where the banks are: the layer-major reserve, memory lent by a compute buffer (hot_lend), or a buffer of the
        // group (hot_extend); the banks and views of the last two are in ctx, on buf
        // or the K/V memory of the cells that are not used yet (hot_kv_lend), also in ctx, on an alias of kv_alias
        enum { IN_RESERVE, LENT, OWN, KV } where = IN_RESERVE;
        bool active = true; // false while the lent memory is gone: the group has no layers
        // per graph of the owning context, from hot_build_begin to the next one
        bool looked_up  = false; // set by build_lookup: the graph reads the slots
        bool overlapped = false; // set by guard: the graph's tensors overlap the banks, so no refill may write them
        bool skip       = false; // the graph gets no lookups into the group (rebuilt after a conflict)
        bool skip_next  = false;
        // [n_layer][expert tensor] the view of the banks for each hot layer, so that layers can move between groups
        std::vector<std::vector<ggml_tensor *>> views;
        ggml_context_ptr ctx;
        ggml_backend_buffer_t buf    = nullptr; // with weights usage, so that the scheduler keeps the bank ops on the device;
                                                // for LENT an alias of parent
        ggml_backend_buffer_t parent = nullptr;
        void * parent_base = nullptr; // a new buffer can reuse the address of a freed one: its memory tells them apart
        size_t parent_size = 0;
        size_t offset = 0; // of the lent memory in parent
        uint32_t       lend_id        = 0;       // LENT: 0 = target compute buffer, 1 = MTP compute buffer
        ggml_backend_t lender_backend = nullptr; // LENT: backend owning parent (may differ from devices[id].backend)
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        ggml_tensor * sel_hot_map   = nullptr; // selective prefill: Split B lookup when hot group is active
        ggml_tensor * sel_nohot_map = nullptr; // selective prefill: Split B trigger when hot group is skipped (overlapped LENT)
        ggml_tensor * scratch_map   = nullptr; // selective prefill: Split D scratch-bank slot map
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
        ggml_tensor * scratch = nullptr; // temporary scratch bank handle for selective prefill
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    ggml_backend_buffer_ptr ids_pin; // pinned staging of ids: the copy to pageable memory blocks for longer
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0;   // zero slots per group
    bool     use_neg_id = false; // hot mode: negative slot id (-1) skips misses in GPU kernels instead of zero slots

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // hot mode, see llama_moe_cache::hot
    ggml_backend_buffer_t reserve = nullptr;
    size_t  hot_lend_drops = 0;    // the lent memory was overwritten by a larger graph
    size_t  hot_lend_skips = 0;    // a graph that looked up the lent group overlapped it and was built again without
    bool    hot_held    = false;  // the buffer is lent to a prefill, see hot_hold
    std::vector<uint8_t> hot_seen; // count(): the experts already counted in a lookup
    float   hot_half    = 500.0f;  // half-life of the counts in tokens of the layer
    int64_t hot_period  = 16;      // swap every this many lookups of the first cached layer
    int32_t hot_swaps   = 20;      // at most this many experts per swap (total across groups in async mode; fits in 64 MiB staging),
                                   // unlimited at lookups 16, 32, ..., 512 where counts are new and first ranks are poor
    int32_t hot_fill    = INT32_MAX; // at most this many experts into empty slots per swap
    float   hot_margin  = 1.1f;    // a swap needs this much more count than the expert it evicts
    int64_t hot_prefill_max     = 2048; // hot-cache + CPU misses prefill limit (<= 16 disables)
    int64_t hot_prefill_cpu_max = 1650; // allow CPU-pinned misses above GGML_OP_OFFLOAD_MIN_BATCH when warm
    int32_t hot_first   = -1;      // first cached layer
    int64_t hot_lookups = 0;
    bool    hot_prefill_counted = false; // true after at least one prefill pass populated hot_cnt while cold
    stats   stats_prefill;         // pair-level hits/misses on hot prefill batches (n_tokens > 16)
    std::vector<float>   hot_cnt;   // [n_layer*n_expert] decayed count, as of hot_last
    std::vector<int64_t> hot_last;  // [n_layer*n_expert] layer clock of hot_cnt
    std::vector<int64_t> hot_clock; // [n_layer] global per-layer token clock (invariant across group repartitions)
    size_t  hot_swapped = 0;
    size_t  hot_refills = 0;
    size_t  hot_refill_bytes = 0;
    ggml_backend_buffer_ptr hot_pin; // pinned double buffer of the refills, see upload_pinned
    size_t  hot_lookups_all = 0;   // one per cached layer
    int64_t hot_refill_us   = 0;
    int64_t hot_swap_us     = 0;

    struct hot_piece {
        ggml_tensor   * bank;
        size_t          offs; // in bank
        const uint8_t * src;  // host memory
        size_t          size;
    };
    std::vector<hot_piece> hot_uploads; // queued host->device pieces for sched_copy_experts in hot mode

    struct pending_swap {
        size_t  ig;
        int32_t slot;
        int32_t key;
    };

    // hot mode: asynchronous pinned hot-expert swaps on a secondary GPU stream
    ggml_backend_t            swap_backend    = nullptr;
    ggml_backend_event_t      swap_ev         = nullptr;
    ggml_backend_buffer_ptr   swap_pin;
    std::vector<pending_swap> pending_swaps;
    std::vector<hot_piece>    swap_pieces;
    std::thread               swap_thread;
    std::mutex                swap_mtx;
    std::condition_variable   swap_cv;
    bool                      swap_busy       = false;
    bool                      swap_ev_pending = false;
    bool                      swap_stop       = false;
    bool                      swap_async_on   = false;
    bool                      swap_async_init = false;

    // hot mode: per-expert selective GPU/CPU hybrid prefill using a borrowed idle device buffer (e.g. mtmd compute buffer)
    enum sel_map_kind { SEL_MAP_HOT, SEL_MAP_NOHOT, SEL_MAP_SCRATCH };
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, sel_map_kind>> sel_map_of;

    bool    sel_enabled    = true;  // LLAMA_HOT_SELECTIVE_PREFILL
    int32_t sel_min_tok    = 0;     // LLAMA_HOT_SELECTIVE_MIN_TOK: 0 = dynamic per-layer GPU/CPU equilibrium; >0 = fixed min tokens
    int64_t sel_min_ubatch = 128;   // LLAMA_HOT_SELECTIVE_MIN_UBATCH: min ubatch size to activate selective scratch
    int64_t sel_max_batch  = 3650;  // LLAMA_HOT_SELECTIVE_MAX_BATCH: exact crossover vs layer-major (1080p..1440p selective, >=2 full ubatches layer-major)
    bool    sel_async      = true;  // LLAMA_HOT_SELECTIVE_ASYNC: overlap scratch H2D upload behind e_hot + e_cpu
    bool    sel_debug_log  = false; // LLAMA_HOT_SELECTIVE_LOG: log per-ubatch selective stats

    ggml_context_ptr          ctx_scratch;
    ggml_backend_buffer_t     scratch_buf         = nullptr; // alias of scratch_parent (or scratch_owned_buf), USAGE_WEIGHTS
    ggml_backend_buffer_ptr   scratch_owned_buf;             // owned buffer (test only: LLAMA_HOT_SCRATCH_TEST_MIB)
    ggml_backend_buffer_t     scratch_parent      = nullptr;
    void *                    scratch_parent_base = nullptr;
    size_t                    scratch_parent_size = 0;
    ggml_backend_t            scratch_owner       = nullptr;
    int32_t                   scratch_n_slots     = 0;
    std::vector<ggml_tensor *> scratch_banks;
    bool                      scratch_pad_dirty      = true;
    bool                      scratch_upload_pending = false;
    int32_t                   scratch_planned_il     = -1;

    ggml_context_ptr          ctx_scratch_host;
    ggml_backend_buffer_ptr   buf_scratch_host;
    std::vector<int32_t>      sel_neg_map;
    std::vector<int32_t>      sel_cnt;
    std::vector<std::pair<int32_t, int32_t>> sel_cands;
    std::vector<hot_piece>    sel_pieces;

    size_t  sel_layers_run   = 0;
    size_t  sel_pairs_hot    = 0;
    size_t  sel_pairs_scr    = 0;
    size_t  sel_pairs_cpu    = 0;
    size_t  sel_experts_scr  = 0;
    size_t  sel_upload_bytes = 0;
    int64_t sel_wait_us      = 0;

    // hot mode: the expert routing of one generation step in routing_every, see LLAMA_ROUTING_LOG
    FILE *  routing       = nullptr;
    int64_t routing_every = 4;
    int64_t routing_steps = 0;
    bool    routing_on    = false; // the current step is written
    std::string hot_counts_path;   // LLAMA_HOT_COUNTS_FILE: persisted hot-expert counts across restarts

    static constexpr uint32_t HOT_STATE_MAGIC   = 0x43544F48u; // "HOTC"
    static constexpr uint32_t HOT_STATE_VERSION = 1u;

    struct hot_state_header {
        uint32_t magic;
        uint32_t version;
        uint32_t n_layer;
        uint32_t n_expert;
        int64_t  hot_lookups;
    };

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
            ggml_backend_buffer_t reserve) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(reserve ? 1.0f : cpu_share, 0.0f, 1.0f)), reserve(reserve) {
        if (reserve != nullptr) {
            GGML_ASSERT(!no_alloc);
            auto env = [](const char * name, double def) { const char * v = getenv(name); return v && *v ? atof(v) : def; };
            hot_half   = (float)   env("LLAMA_HOT_HALF_LIFE", hot_half);
            hot_period = (int64_t) env("LLAMA_HOT_PERIOD",    (double) hot_period);
            hot_swaps  = (int32_t) env("LLAMA_HOT_SWAPS",     hot_swaps);
            hot_fill   = (int32_t) env("LLAMA_HOT_FILL",      hot_fill);
            hot_margin = (float)   env("LLAMA_HOT_MARGIN",    hot_margin);
            hot_prefill_max     = std::max<int64_t>(16, (int64_t) env("LLAMA_HOT_PREFILL_MAX",     (double) hot_prefill_max));
            hot_prefill_cpu_max = std::max<int64_t>(16, (int64_t) env("LLAMA_HOT_PREFILL_CPU_MAX", (double) hot_prefill_cpu_max));
            sel_enabled    = env("LLAMA_HOT_SELECTIVE_PREFILL",    1.0) != 0.0;
            sel_min_tok    = std::max<int32_t>(0,  (int32_t) env("LLAMA_HOT_SELECTIVE_MIN_TOK",    (double) sel_min_tok));
            sel_min_ubatch = std::max<int64_t>(17, (int64_t) env("LLAMA_HOT_SELECTIVE_MIN_UBATCH", (double) sel_min_ubatch));
            sel_max_batch  = std::max<int64_t>(0,  (int64_t) env("LLAMA_HOT_SELECTIVE_MAX_BATCH",  (double) sel_max_batch));
            sel_async      = env("LLAMA_HOT_SELECTIVE_ASYNC",      1.0) != 0.0;
            sel_debug_log  = env("LLAMA_HOT_SELECTIVE_LOG",        0.0) != 0.0;
            if (const char * path = getenv("LLAMA_ROUTING_LOG"); path != nullptr && *path) {
                routing = fopen(path, "ab");
                if (routing == nullptr) {
                    LLAMA_LOG_WARN("%s: cannot open the routing log %s: %s\n", __func__, path, strerror(errno));
                }
                routing_every = std::max<int64_t>(1, (int64_t) env("LLAMA_ROUTING_EVERY", (double) routing_every));
            }
            if (const char * path = getenv("LLAMA_HOT_COUNTS_FILE"); path != nullptr && *path && strcmp(path, "0") != 0) {
                hot_counts_path = path;
            }
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (reserve != nullptr && bufts[i] != ggml_backend_buffer_get_type(reserve)) {
                continue;
            }
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            // hot mode: the trunk layers, the MTP context has no MoE cache
            if (reserve != nullptr && il >= (size_t) model.hparams.n_layer()) {
                continue;
            }
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, either negative slot ids (-1) skip them in the GPU matmul kernels (hot mode)
        // or the n_zero slots after the cached ones stay zero so the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        static const bool neg_id_env = [] {
            const char * env = getenv("LLAMA_HOT_NEG_ID");
            return env == nullptr || atoi(env) != 0;
        }();
        use_neg_id = reserve != nullptr && cpu_share > 0.0f && neg_id_env;
        n_zero = (cpu_share > 0.0f && !use_neg_id) ? std::min<int32_t>(reserve ? 2*n_expert_used : n_expert_used, 64) : 0;
        const bool has_cpu_maps = n_zero > 0 || use_neg_id;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        std::vector<size_t> n_tensors_cached(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = reserve ? ggml_backend_buffer_get_size(reserve) - ggml_backend_buffer_get_alignment(reserve) :
                                                (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots, use_neg_id);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id]        += g.ref.size() + n_scales*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_cached[g.id] += g.ref.size()*g.layers.size();
            n_tensors_host         += g.layers.size()*(has_cpu_maps ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx        = init_ctx(n_tensors[id]);
                devices[id].ctx_cached = init_ctx(n_tensors_cached[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = !no_alloc && !devices.empty()
            ? ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[0].backend))
            : nullptr;
        if (buft_host == nullptr) {
            buft_host = ggml_backend_cpu_buffer_type();
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    // non-view weight leaf sharing bank storage so no GGML_OP_VIEW node separates gate and up in cgraph
                    ggml_tensor * cached = ggml_new_tensor_3d(devices[g.id].ctx_cached.get(), bank->type, bank->ne[0], bank->ne[1], g.n_slots + n_zero);
                    GGML_ASSERT(cached->nb[1] == bank->nb[1] && cached->nb[2] == bank->nb[2]);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                    if (reserve != nullptr) {
                        g.views.resize(layers.size());
                        g.views[il].push_back(cached);
                    }
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (has_cpu_maps) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            if (reserve != nullptr) {
                // the banks in the reserve, the views after them; the reserve is counted by the context that owns it
                ggml_tallocr talloc = ggml_tallocr_new(reserve);
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    if (t->view_src == nullptr) {
                        GGML_ASSERT(ggml_tallocr_alloc(&talloc, t) == GGML_STATUS_SUCCESS);
                    }
                }
                for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                    if (t->view_src != nullptr) {
                        ggml_backend_view_init(t);
                    }
                }
                d.buf_size = 0;
                d.hot_size = talloc.offset;
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        // bind the non-view cached weight handles to their allocated banks
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = bindings.at(l.experts[ip]).cached;
                    cached->data   = bank->data;
                    cached->buffer = bank->buffer;
                }
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB%s for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), (reserve ? d.hot_size : d.buf_size)/1024.0/1024.0, reserve ? " (hot, in the layer-major buffer)" : "",
                d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }

        if (reserve != nullptr) {
            GGML_ASSERT(groups.size() == 1 || std::count_if(groups.begin(), groups.end(), [](const group & g) { return g.n_slots > 0; }) == 1);
            hot_cnt.assign(layers.size()*model.hparams.n_expert, 0.0f);
            hot_last.assign(layers.size()*model.hparams.n_expert, 0);
            hot_clock.assign(layers.size(), 0);
            for (size_t il = 0; il < layers.size() && hot_first < 0; ++il) {
                if (layers[il].ig >= 0 && groups[layers[il].ig].n_slots > 0) {
                    hot_first = (int32_t) il;
                }
            }
            if (!hot_counts_path.empty()) {
                hot_counts_load_file();
            }
        }

        if (!no_alloc && reserve == nullptr) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t)) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
                bool direct_io = mem_after > 0 && (double) mapped > 1.2*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        hot_swap_stop();
        if (!hot_counts_path.empty()) {
            hot_counts_save_file();
        }
        log_stats();
        for (group & g : groups) {
            if (g.buf != nullptr) {
                ggml_backend_buffer_free(g.buf);
            }
        }
        if (scratch_buf != nullptr && scratch_buf != scratch_owned_buf.get()) {
            ggml_backend_buffer_free(scratch_buf);
            scratch_buf = nullptr;
        }
        if (kv_alias != nullptr) {
            ggml_backend_buffer_free(kv_alias);
        }
        if (trace != nullptr) {
            fclose(trace);
        }
        if (routing != nullptr) {
            fclose(routing);
        }
    }

    // routing log format, little endian int16 records: layer, n_tokens, n_used, then n_tokens*n_used expert ids
    // (the format of GGML_CPU_EXPERT_LOG); each written step starts with layer -1, 1, 4 and the wall clock in
    // microseconds since the epoch as an int64 in the place of the 4 ids
    void write_routing_step() {
        const int64_t t_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        const int16_t rec[3] = { -1, 1, 4 };
        fwrite(rec, sizeof(int16_t), 3, routing);
        fwrite(&t_us, sizeof(t_us), 1, routing);
        if (++routing_steps % 64 == 0) {
            fflush(routing);
        }
    }

    void write_routing(int32_t il, int64_t n_tokens, int32_t n_used) {
        const int16_t rec[3] = { (int16_t) il, (int16_t) n_tokens, (int16_t) n_used };
        fwrite(rec, sizeof(int16_t), 3, routing);
        routing_buf.resize(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            routing_buf[i] = (int16_t) ids[i];
        }
        fwrite(routing_buf.data(), sizeof(int16_t), routing_buf.size(), routing);
    }
    std::vector<int16_t> routing_buf;

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];
        if (hot_held || !groups[l.ig].active || groups[l.ig].skip) {
            return nullptr;
        }

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // in hot mode with -1 skip (use_neg_id) and CPU misses, the cache does not evict and serves hot pairs on GPU up to hot_prefill_max
        const bool hot_overflow = reserve != nullptr && use_neg_id;
        const int64_t limit = reserve ? (hot_overflow && cpu_part ? hot_prefill_max : 16) : max_batch;
        if (n_tokens == 0 || n_tokens > limit ||
                (!hot_overflow && std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots)) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // in hot mode with -1 skip, once the cache has warm routing counts, the CPU branch only
        // computes the ~25-40% misses while GPU computes the ~60-75% hits in VRAM, beating full PCIe upload up to hot_prefill_cpu_max
        if (reserve != nullptr && use_neg_id && n_tokens > 16 && n_tokens <= hot_prefill_cpu_max &&
                (hot_lookups >= 16 || hot_prefill_counted)) {
            return layers[il].cpu_map;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_scratch_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scratch : nullptr;
    }

    bool selective_batch(uint32_t n_tokens) const {
        return reserve != nullptr && use_neg_id && sel_enabled && !hot_held &&
            scratch_n_slots > 0 && scratch_buf != nullptr &&
            n_tokens > 0 && (int64_t) n_tokens <= sel_max_batch;
    }

    bool can_selective_prefill(int32_t il, int64_t n_tokens) const {
        if (!sel_enabled || reserve == nullptr || !use_neg_id || hot_held ||
                scratch_n_slots <= 0 || scratch_buf == nullptr) {
            return false;
        }
        if (n_tokens < sel_min_ubatch || n_tokens > hot_prefill_max) {
            return false;
        }
        if (il < 0 || il >= (int32_t) layers.size()) {
            return false;
        }
        const layer & l = layers[il];
        return l.ig >= 0 && l.cpu_map != nullptr && l.scratch_map != nullptr &&
            l.sel_hot_map != nullptr && l.sel_nohot_map != nullptr;
    }

    bool can_selective_hot(int32_t il) const {
        const layer & l = layers[il];
        return l.ig >= 0 && groups[l.ig].active && !groups[l.ig].skip;
    }

    bool set_scratch(ggml_backend_buffer_t buf, ggml_backend_t owner_backend) {
        if (reserve == nullptr || devices.empty()) {
            return false;
        }
        if (buf != nullptr && buf == scratch_parent &&
                ggml_backend_buffer_get_base(buf) == scratch_parent_base &&
                ggml_backend_buffer_get_size(buf) == scratch_parent_size &&
                owner_backend == scratch_owner) {
            // owner reused its buffer without reallocating: just re-zero the +1 MMQ pad slot before next use
            scratch_pad_dirty = true;
            return false;
        }
        const bool had_scratch = scratch_n_slots > 0;
        hot_swap_sync(/*publish=*/true);
        ggml_backend_synchronize(devices[0].backend);
        if (scratch_owner != nullptr && scratch_owner != devices[0].backend) {
            ggml_backend_synchronize(scratch_owner);
        }
        if (scratch_buf != nullptr && scratch_buf != scratch_owned_buf.get()) {
            ggml_backend_buffer_free(scratch_buf);
        }
        scratch_buf            = nullptr;
        scratch_banks.clear();
        scratch_n_slots        = 0;
        scratch_parent         = nullptr;
        scratch_parent_base    = nullptr;
        scratch_parent_size    = 0;
        scratch_owner          = nullptr;
        scratch_upload_pending = false;
        scratch_planned_il     = -1;
        scratch_pad_dirty      = true;
        for (auto & [w, b] : bindings) {
            b.scratch = nullptr;
        }
        ctx_scratch.reset();

        if (buf == nullptr || !can_add_group() || !sel_enabled || !use_neg_id) {
            return had_scratch;
        }
        if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) != ggml_backend_get_device(devices[0].backend)) {
            LLAMA_LOG_WARN("%s: scratch buffer is not on the hot-cache device, selective prefill disabled\n", __func__);
            return had_scratch;
        }

        const auto ia = std::find_if(groups.begin(), groups.end(), [](const group & g) {
            return g.where == group::IN_RESERVE && g.n_slots > 0;
        });
        if (ia == groups.end()) {
            return had_scratch;
        }
        const size_t align    = ggml_backend_buffer_get_alignment(buf);
        const size_t buf_size = ggml_backend_buffer_get_size(buf);
        const int32_t n_slots = std::min<int32_t>(128, slots_in(buf_size, align));
        if (n_slots < 32) {
            LLAMA_LOG_INFO("%s: %.1f MiB scratch buffer is too small (%d slots < 32)\n",
                __func__, buf_size / 1048576.0, n_slots);
            return had_scratch;
        }

        const std::vector<int32_t> hot = hot_layers();
        const size_t n_tensors = ia->ref.size() * (1 + layers.size());
        ggml_init_params params = {
            /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_scratch.reset(ggml_init(params));
        GGML_ASSERT(ctx_scratch);

        scratch_buf = (buf == scratch_owned_buf.get()) ? buf : ggml_backend_buffer_init_alias(buf);
        ggml_backend_buffer_set_usage(scratch_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_tallocr talloc = ggml_tallocr_new(scratch_buf);
        for (const ggml_tensor * t : ia->ref) {
            ggml_tensor * bank = ggml_new_tensor_3d(ctx_scratch.get(), t->type, t->ne[0], t->ne[1], n_slots + n_zero + 1);
            ggml_format_name(bank, "moe_scratch.%s", t->name);
            GGML_ASSERT(ggml_tallocr_alloc(&talloc, bank) == GGML_STATUS_SUCCESS);
            scratch_banks.push_back(bank);
        }
        for (int32_t il : hot) {
            const layer & l = layers[il];
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                ggml_tensor * bank = scratch_banks[ip];
                ggml_tensor * view = ggml_new_tensor_3d(ctx_scratch.get(), bank->type, bank->ne[0], bank->ne[1], n_slots + n_zero);
                GGML_ASSERT(view->nb[1] == bank->nb[1] && view->nb[2] == bank->nb[2]);
                ggml_format_name(view, "moe_scratch.%s", l.experts[ip]->name);
                view->data   = bank->data;
                view->buffer = bank->buffer;
                bindings.at(l.experts[ip]).scratch = view;
            }
        }

        // lazily allocate host maps (3 per hot layer, ~120 KiB total)
        if (!buf_scratch_host) {
            const int32_t n_expert = ia->lru.n_expert;
            sel_neg_map.assign(n_expert, -1);
            sel_cnt.assign(n_expert, 0);
            sel_cands.reserve(n_expert);
            ggml_init_params hparams = {
                /*.mem_size   =*/ (hot.size() * 3 + 4) * ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctx_scratch_host.reset(ggml_init(hparams));
            GGML_ASSERT(ctx_scratch_host);
            for (int32_t il : hot) {
                layer & l = layers[il];
                l.sel_hot_map   = ggml_new_tensor_2d(ctx_scratch_host.get(), GGML_TYPE_I32, 1, n_expert);
                l.sel_nohot_map = ggml_new_tensor_2d(ctx_scratch_host.get(), GGML_TYPE_I32, 1, n_expert);
                l.scratch_map   = ggml_new_tensor_2d(ctx_scratch_host.get(), GGML_TYPE_I32, 1, n_expert);
                ggml_format_name(l.sel_hot_map,   "moe_sel_hot_map.%d",   il);
                ggml_format_name(l.sel_nohot_map, "moe_sel_nohot_map.%d", il);
                ggml_format_name(l.scratch_map,   "moe_scratch_map.%d",   il);
                sel_map_of.emplace(l.sel_hot_map,   std::make_pair(il, SEL_MAP_HOT));
                sel_map_of.emplace(l.sel_nohot_map, std::make_pair(il, SEL_MAP_NOHOT));
                sel_map_of.emplace(l.scratch_map,   std::make_pair(il, SEL_MAP_SCRATCH));
            }
            ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
            buf_scratch_host = llama_memory_bufs::alloc_buf(ctx_scratch_host.get(), buft_host, false, "MoE scratch maps");
            ggml_backend_buffer_clear(buf_scratch_host.get(), 0xff); // all -1
            ggml_backend_buffer_set_usage(buf_scratch_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        scratch_n_slots     = n_slots;
        scratch_parent      = buf;
        scratch_parent_base = ggml_backend_buffer_get_base(buf);
        scratch_parent_size = buf_size;
        scratch_owner       = owner_backend;
        scratch_pad_dirty   = true;

        LLAMA_LOG_INFO("llama_moe_cache: selective prefill scratch bank: %.1f MiB -> %d temporary GPU expert slots "
            "(min_tok=%d, min_ubatch=%lld, max_batch=%lld, async=%d)\n",
            buf_size / 1048576.0, n_slots, sel_min_tok, (long long) sel_min_ubatch, (long long) sel_max_batch, (int) sel_async);
        return true;
    }

    bool set_scratch_owned(size_t size) {
        if (!can_add_group() || devices.empty() || size == 0) {
            return false;
        }
        ggml_backend_buffer_type_t buft = devices[0].buft;
        scratch_owned_buf.reset(ggml_backend_buft_alloc_buffer(buft, size));
        if (!scratch_owned_buf) {
            return false;
        }
        return set_scratch(scratch_owned_buf.get(), nullptr);
    }

    void release_scratch() {
        if (scratch_n_slots <= 0) {
            return;
        }
        hot_swap_sync(/*publish=*/true);
        if (!devices.empty()) {
            ggml_backend_synchronize(devices[0].backend);
        }
        scratch_upload_pending = false;
        scratch_planned_il     = -1;
        scratch_pad_dirty      = true;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] < 0 || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] >= 0 && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy_selective(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph,
            int32_t il, sel_map_kind kind) {
        GGML_UNUSED(src);
        layer & l = layers[il];
        group & g = groups[l.ig];
        GGML_ASSERT(backend == devices[g.id].backend);

        if (kind == SEL_MAP_SCRATCH) {
            GGML_ASSERT(scratch_planned_il == il);
            if (scratch_upload_pending) {
                const int64_t tw0 = ggml_time_us();
                {
                    std::unique_lock<std::mutex> lock(swap_mtx);
                    swap_cv.wait(lock, [this] { return !swap_busy; });
                }
                ggml_backend_event_wait(backend, swap_ev);
                scratch_upload_pending = false;
                sel_wait_us += ggml_time_us() - tw0;
            }
            ggml_backend_tensor_set_async(backend, dst, l.scratch_map->data, 0, ggml_nbytes(l.scratch_map));
            return true;
        }

        // SEL_MAP_HOT or SEL_MAP_NOHOT: Split B trigger
        const bool has_hot = (kind == SEL_MAP_HOT);

        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE selective lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel) / n_used;

        ids.resize(ggml_nelements(sel));
        if (!ids_pin || ggml_backend_buffer_get_size(ids_pin.get()) < ggml_nbytes(sel)) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            ids_pin.reset(buft != nullptr ? ggml_backend_buft_alloc_buffer(buft, std::max<size_t>(ggml_nbytes(sel), 4096)) : nullptr);
        }
        void * ids_dst = ids_pin ? ggml_backend_buffer_get_base(ids_pin.get()) : (void *) ids.data();
        ggml_backend_tensor_get_async(backend, sel, ids_dst, 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        if (ids_dst != (void *) ids.data()) {
            memcpy(ids.data(), ids_dst, ggml_nbytes(sel));
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // refill non-overlapped hot groups if empty (e.g. after a >4500-tok layer-major prefill)
        if (has_hot && !g.ok && !g.overlapped) {
            refill(backend);
        }
        if (il == hot_first && hot_prefill_counted) {
            bool any_empty = false;
            for (const group & gr : groups) {
                if (gr.n_slots > 0 && gr.active && gr.ok && !gr.overlapped && gr.lru.n_filled == 0) {
                    any_empty = true;
                    break;
                }
            }
            if (any_empty) {
                swap(backend, INT32_MAX);
            }
        }
        count_prefill(il, n_tokens, n_used);
        if (il != hot_first) {
            hot_prefill_counted = true;
        }
        const int64_t clock_step = std::min<int64_t>(n_tokens, 32);
        hot_clock[il] += clock_step;
        g.lru.clock[il] += clock_step;
        static const int verify = [] { const char * e = getenv("LLAMA_HOT_VERIFY"); return e ? atoi(e) : 0; }();
        if (verify > 0 && il == hot_first) {
            hot_verify(backend);
        }

        if (scratch_pad_dirty) {
            // ensure the +1 MMQ padding slot after scratch_n_slots is zeroed after mtmd used the buffer
            for (ggml_tensor * bank : scratch_banks) {
                ggml_backend_tensor_memset(bank, 0, (size_t) scratch_n_slots * bank->nb[2], (bank->ne[2] - scratch_n_slots) * bank->nb[2]);
            }
            scratch_pad_dirty = false;
        }

        const int32_t n_expert = g.lru.n_expert;
        std::fill(sel_cnt.begin(), sel_cnt.end(), 0);
        for (int32_t e : ids) {
            GGML_ASSERT(e >= 0 && e < n_expert);
            sel_cnt[e]++;
        }

        const int32_t * hot_slots = (has_hot && g.ok && !g.overlapped) ? g.lru.slot_map[il] : nullptr;

        sel_cands.clear();
        size_t pairs_hot = 0;
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t c = sel_cnt[e];
            if (c == 0) {
                continue;
            }
            if (hot_slots != nullptr && hot_slots[e] >= 0 && hot_slots[e] < g.n_slots) {
                pairs_hot += (size_t) c;
            } else if (sel_min_tok == 0 || c >= sel_min_tok) {
                sel_cands.emplace_back(c, e);
            }
        }

        if (sel_min_tok == 0 && !sel_cands.empty()) {
            // Dynamic per-layer equilibrium: sort misses by token count descending and pick prefix k*
            // that minimizes max(t_h2d(k), head_start + t_cpu(k..M-1)) + t_scr_gpu(k)
            std::sort(sel_cands.begin(), sel_cands.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            size_t expert_bytes = 0;
            for (const ggml_tensor * w : l.experts) {
                expert_bytes += w->nb[2];
            }
            // Calibrated for PCIe 3.0 x16 (~11.0 GiB/s effective with 8 MiB ping-pong) vs 8-core AVX2 CPU
            const double t_h2d_per_exp = (double) expert_bytes / (11.0 * 1024.0 * 1024.0 * 1024.0) * 1000.0; // ~0.29 ms for 3.19 MiB
            const double t_cpu_per_exp = 0.08;  // ms/expert DDR4 read overhead
            const double t_cpu_per_tok = 0.012; // ms/pair AVX2 Q8_0 compute
            const double t_gpu_per_exp = 0.03;  // ms/expert incremental GPU MMQ compute
            // GPU Split B (e_hot + shared expert + cur D2H) gives swap_thread a head start over e_cpu
            const double head_start = (hot_slots != nullptr ? 3.5 : 1.0) * std::min(1.0, (double) n_tokens / 2048.0);

            double rem_cpu = 0.0;
            for (const auto & ce : sel_cands) {
                rem_cpu += t_cpu_per_exp + t_cpu_per_tok * (double) ce.first;
            }
            const int32_t k_max = std::min<int32_t>((int32_t) sel_cands.size(), scratch_n_slots);
            int32_t best_k    = 0;
            double  best_cost = head_start + rem_cpu;
            double  h2d       = 0.0;
            for (int32_t k = 1; k <= k_max; ++k) {
                const int32_t cnt = sel_cands[k - 1].first;
                h2d     += t_h2d_per_exp;
                rem_cpu -= t_cpu_per_exp + t_cpu_per_tok * (double) cnt;
                const double cost = std::max(h2d, head_start + std::max(0.0, rem_cpu)) + k * t_gpu_per_exp;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_k    = k;
                }
            }
            sel_cands.resize(best_k);
        } else if ((int32_t) sel_cands.size() > scratch_n_slots) {
            std::partial_sort(sel_cands.begin(), sel_cands.begin() + scratch_n_slots, sel_cands.end(),
                [](const auto & a, const auto & b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            sel_cands.resize(scratch_n_slots);
        }
        // sort by expert id ascending so adjacent experts coalesce into single DMA transfers
        std::sort(sel_cands.begin(), sel_cands.end(), [](const auto & a, const auto & b) {
            return a.second < b.second;
        });

        int32_t * scr_map = (int32_t *) l.scratch_map->data;
        std::fill(scr_map, scr_map + n_expert, -1);

        size_t pairs_scr = 0;
        for (int32_t s = 0; s < (int32_t) sel_cands.size(); ++s) {
            const int32_t e = sel_cands[s].second;
            scr_map[e] = s;
            pairs_scr += (size_t) sel_cands[s].first;
        }

        // remaining misses go to CPU
        int32_t * cpu_map = (int32_t *) l.cpu_map->data;
        for (int32_t e : l.cpu_experts) {
            cpu_map[e] = -1;
        }
        l.cpu_experts.clear();
        size_t pairs_cpu = 0;
        for (int32_t e = 0; e < n_expert; ++e) {
            const int32_t c = sel_cnt[e];
            if (c == 0) {
                continue;
            }
            const bool is_hot = hot_slots != nullptr && hot_slots[e] >= 0 && hot_slots[e] < g.n_slots;
            if (!is_hot && scr_map[e] < 0) {
                cpu_map[e] = e;
                l.cpu_experts.push_back(e);
                pairs_cpu += (size_t) c;
            }
        }

        // build scratch upload pieces (bank by bank, ascending slot order)
        sel_pieces.clear();
        size_t bytes = 0;
        if (!sel_cands.empty()) {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = scratch_banks[ip];
                const size_t expert_size = w->nb[2];
                for (size_t i = 0; i < sel_cands.size(); ) {
                    size_t n = 1;
                    while (i + n < sel_cands.size() && sel_cands[i + n].second == sel_cands[i].second + (int32_t) n) {
                        n++;
                    }
                    const uint8_t * hsrc = (const uint8_t *) w->data + (size_t) sel_cands[i].second * expert_size;
                    sel_pieces.push_back({ bank, i * expert_size, hsrc, n * expert_size });
                    bytes += n * expert_size;
                    i += n;
                }
            }
        }

        scratch_upload_pending = false;
        scratch_planned_il     = il;

        if (!sel_pieces.empty()) {
            if (sel_async) {
                hot_swap_init();
                hot_swap_sync(/*publish=*/true);
                if (swap_async_on) {
                    swap_pieces = sel_pieces;
                    {
                        std::lock_guard<std::mutex> lock(swap_mtx);
                        swap_busy = true;
                    }
                    scratch_upload_pending = true;
                    swap_cv.notify_one();
                } else {
                    upload_pinned(backend, sel_pieces, /*count_refill=*/false);
                }
            } else {
                upload_pinned(backend, sel_pieces, /*count_refill=*/false);
            }
        }

        sel_layers_run++;
        sel_pairs_hot    += pairs_hot;
        sel_pairs_scr    += pairs_scr;
        sel_pairs_cpu    += pairs_cpu;
        sel_experts_scr  += sel_cands.size();
        sel_upload_bytes += bytes;

        stats_prefill.hits   += pairs_hot + pairs_scr;
        stats_prefill.misses += pairs_cpu;
        stats_prefill.cpu    += pairs_cpu;
        stats_prefill.bytes  += bytes;

        if (sel_debug_log && (il == hot_first || il == (int32_t) layers.size() - 2)) {
            LLAMA_LOG_INFO("selective[il=%d, tok=%lld, hot=%d]: pairs hot=%zu scr=%zu cpu=%zu | scr_exps=%zu (%.1f MiB) cpu_exps=%zu\n",
                il, (long long) n_tokens, (int) (hot_slots != nullptr),
                pairs_hot, pairs_scr, pairs_cpu, sel_cands.size(), bytes / 1048576.0, l.cpu_experts.size());
        }

        const void * hot_src = (hot_slots != nullptr) ? (const void *) hot_slots : (const void *) sel_neg_map.data();
        ggml_backend_tensor_set_async(backend, dst, hot_src, 0, ggml_nbytes(dst));
        return true;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        if (!sel_map_of.empty()) {
            const auto sit = sel_map_of.find(src);
            if (sit != sel_map_of.end()) {
                return copy_selective(backend, src, dst, graph, sit->second.first, sit->second.second);
            }
        }
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        // this also waits for the backend to finish using dst, see ggml_backend_sched_copy_callback
        ids.resize(ggml_nelements(sel));
        if (!ids_pin || ggml_backend_buffer_get_size(ids_pin.get()) < ggml_nbytes(sel)) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            ids_pin.reset(buft != nullptr ? ggml_backend_buft_alloc_buffer(buft, std::max<size_t>(ggml_nbytes(sel), 4096)) : nullptr);
        }
        void * ids_dst = ids_pin ? ggml_backend_buffer_get_base(ids_pin.get()) : (void *) ids.data();
        ggml_backend_tensor_get_async(backend, sel, ids_dst, 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        if (ids_dst != (void *) ids.data()) {
            memcpy(ids.data(), ids_dst, ggml_nbytes(sel));
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        const bool is_hot_prefill = reserve != nullptr && n_tokens > 16;
        if (reserve != nullptr) {
            // defer refilling the compute-buffer LENT tail during prompt prefills (e.g. a small tail ubatch
            // right before MTP prefill would otherwise refill 1.2 GiB only to be immediately overwritten)
            if (!g.ok && !g.overlapped && !(is_hot_prefill && g.where == group::LENT)) {
                refill(backend);
            }
            if (is_hot_prefill) {
                if (il == hot_first && hot_prefill_counted) {
                    bool any_empty = false;
                    for (const group & gr : groups) {
                        if (gr.n_slots > 0 && gr.active && gr.ok && !gr.overlapped && gr.lru.n_filled == 0) {
                            any_empty = true;
                            break;
                        }
                    }
                    if (any_empty) {
                        swap(backend, INT32_MAX);
                    }
                }
                count_prefill(il, n_tokens, n_used);
                if (il != hot_first) {
                    hot_prefill_counted = true;
                }
                static const int verify = [] { const char * e = getenv("LLAMA_HOT_VERIFY"); return e ? atoi(e) : 0; }();
                if (verify > 0 && il == hot_first) {
                    hot_verify(backend);
                }
            } else {
                count(il, n_tokens);
                hot_lookups_all++;
                if (il == hot_first) {
                    ++hot_lookups;
                    const bool rerank = hot_lookups >= 16 && hot_lookups <= 512 && (hot_lookups & (hot_lookups - 1)) == 0;
                    if (rerank || hot_lookups % hot_period == 0) {
                        swap(backend, rerank ? INT32_MAX : hot_swaps);
                    }
                    // test only: every this many steps, the filled slots must hold their experts and the zero slots zeros
                    static const int verify = [] { const char * e = getenv("LLAMA_HOT_VERIFY"); return e ? atoi(e) : 0; }();
                    if (verify > 0 && hot_lookups % verify == 0) {
                        hot_verify(backend);
                    }
                }
                if (routing != nullptr) {
                    if (il == hot_first) {
                        routing_on = (hot_lookups - 1) % routing_every == 0;
                        if (routing_on) {
                            write_routing_step();
                        }
                    }
                    if (routing_on) {
                        write_routing(il, n_tokens, n_used);
                    }
                }
            }
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        // in hot mode all of them, the slots change only in swap()
        const uint32_t share_q = has_cpu && (reserve != nullptr || g.lru.n_filled == g.lru.n_slots) ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        const bool allow_overflow = reserve != nullptr && use_neg_id && has_cpu;
        const int64_t clock_step  = is_hot_prefill ? std::min<int64_t>(n_tokens, 32) : n_tokens;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit, allow_overflow, clock_step)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (reserve != nullptr) {
            hot_clock[il] += clock_step;
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                if (use_reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }

        if (is_hot_prefill) {
            const int32_t * slots = g.lru.slot_map[il];
            size_t pair_hits = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t e = ids[i];
                if (e >= 0 && e < g.lru.n_expert && slots[e] >= 0 && slots[e] < g.n_slots) {
                    pair_hits++;
                }
            }
            stats_prefill.hits   += pair_hits;
            stats_prefill.misses += ids.size() - pair_hits;
            stats_prefill.cpu    += ids.size() - pair_hits;
            stats_prefill.bytes  += bytes;
        } else {
            stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
            st.hits   += n_hit;
            st.misses += fills.size() + cpu.size();
            st.cpu    += cpu.size();
            st.bytes  += bytes;
        }

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    // hot mode: the decayed count of key in layer il, as of the clock of the layer
    float hot_value(int32_t il, int32_t key) const {
        const int64_t dt = hot_clock[il] - hot_last[key];
        return dt > 0 ? hot_cnt[key]*std::exp2(-(float) dt/hot_half) : hot_cnt[key];
    }

    size_t hot_state_get(uint8_t * dst, size_t size) const {
        if (reserve == nullptr || layers.empty() || hot_cnt.empty()) {
            return 0;
        }
        if (hot_lookups == 0 && !hot_prefill_counted) {
            return 0;
        }
        const uint32_t n_layer  = (uint32_t) layers.size();
        const uint32_t n_expert = (uint32_t) (hot_cnt.size() / layers.size());
        const size_t   need     = sizeof(hot_state_header) + (size_t) n_layer * n_expert * sizeof(float);
        if (dst == nullptr) {
            return need;
        }
        if (size < need) {
            return 0;
        }
        const hot_state_header hdr = {
            HOT_STATE_MAGIC,
            HOT_STATE_VERSION,
            n_layer,
            n_expert,
            hot_lookups,
        };
        memcpy(dst, &hdr, sizeof(hdr));
        float * out = reinterpret_cast<float *>(dst + sizeof(hdr));
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (uint32_t e = 0; e < n_expert; ++e) {
                const int32_t key = (int32_t) (il * n_expert + e);
                float v = hot_value((int32_t) il, key);
                if (!std::isfinite(v) || v < 0.0f) {
                    v = 0.0f;
                }
                out[key] = v;
            }
        }
        return need;
    }

    bool hot_state_set(const uint8_t * src, size_t size) {
        if (reserve == nullptr || layers.empty() || hot_cnt.empty() || src == nullptr || size < sizeof(hot_state_header)) {
            return false;
        }
        hot_state_header hdr = {};
        memcpy(&hdr, src, sizeof(hdr));
        const uint32_t n_layer  = (uint32_t) layers.size();
        const uint32_t n_expert = (uint32_t) (hot_cnt.size() / layers.size());
        const size_t   expected = sizeof(hot_state_header) + (size_t) n_layer * n_expert * sizeof(float);
        if (hdr.magic != HOT_STATE_MAGIC || hdr.version != HOT_STATE_VERSION ||
                hdr.n_layer != n_layer || hdr.n_expert != n_expert || size != expected) {
            LLAMA_LOG_WARN("llama_moe_cache: ignoring mismatched hot-expert state (size=%zu, expected=%zu)\n", size, expected);
            return false;
        }
        const float * in = reinterpret_cast<const float *>(src + sizeof(hdr));
        std::vector<float> next_cnt(hot_cnt.size(), 0.0f);
        size_t n_nonzero = 0;
        for (size_t i = 0; i < next_cnt.size(); ++i) {
            const float v = in[i];
            if (std::isfinite(v) && v > 0.0f) {
                next_cnt[i] = v;
                n_nonzero++;
            }
        }
        if (n_nonzero == 0) {
            return false;
        }
        hot_swap_sync(false);
        for (const auto & d : devices) {
            ggml_backend_synchronize(d.backend);
        }
        hot_cnt = std::move(next_cnt);
        hot_last.assign(hot_cnt.size(), 0);
        hot_clock.assign(layers.size(), 0);
        hot_lookups = std::max<int64_t>(0, hdr.hot_lookups);
        hot_prefill_counted = true;
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            g.lru.reset_slots();
            std::fill(g.lru.clock.begin(), g.lru.clock.end(), 0);
            g.ok = false;
        }
        LLAMA_LOG_INFO("llama_moe_cache: restored hot-expert counts (%zu nonzero entries, lookups = %lld)\n",
            n_nonzero, (long long) hot_lookups);
        return true;
    }

    bool hot_counts_save_file() const {
        if (hot_counts_path.empty()) {
            return false;
        }
        const size_t need = hot_state_get(nullptr, 0);
        if (need == 0) {
            return false;
        }
        std::vector<uint8_t> buf(need);
        if (hot_state_get(buf.data(), buf.size()) != need) {
            return false;
        }
        const std::string tmp = hot_counts_path + ".tmp." + std::to_string((long) getpid());
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs || !ofs.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize) buf.size())) {
                std::remove(tmp.c_str());
                LLAMA_LOG_WARN("llama_moe_cache: failed to write hot-expert counts to '%s'\n", tmp.c_str());
                return false;
            }
        }
        if (std::rename(tmp.c_str(), hot_counts_path.c_str()) != 0) {
            std::remove(tmp.c_str());
            LLAMA_LOG_WARN("llama_moe_cache: failed to rename hot-expert counts to '%s': %s\n", hot_counts_path.c_str(), strerror(errno));
            return false;
        }
        return true;
    }

    bool hot_counts_load_file() {
        if (hot_counts_path.empty()) {
            return false;
        }
        std::ifstream ifs(hot_counts_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            return false;
        }
        const std::streampos end = ifs.tellg();
        if (end <= 0) {
            return false;
        }
        std::vector<uint8_t> buf((size_t) end);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char *>(buf.data()), end)) {
            LLAMA_LOG_WARN("llama_moe_cache: failed to read hot-expert counts from '%s'\n", hot_counts_path.c_str());
            return false;
        }
        return hot_state_set(buf.data(), buf.size());
    }

    // hot mode: count the distinct experts in ids (the lookup of layer il)
    void count(int32_t il, int64_t n_tokens) {
        group & g = groups[layers[il].ig];
        GGML_UNUSED(n_tokens);
        hot_seen.assign(g.lru.n_expert, 0);
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= g.lru.n_expert || hot_seen[e]) {
                continue;
            }
            hot_seen[e] = 1;
            const int32_t key = g.lru.make_key(il, e);
            hot_cnt[key]  = hot_value(il, key) + 1.0f;
            hot_last[key] = hot_clock[il];
        }
    }

    // hot mode (prefill > 16 tokens): weight by frequency over the tail tokens without flattening prior counts
    void count_prefill(int32_t il, int64_t n_tokens, int32_t n_used) {
        group & g = groups[layers[il].ig];
        const int64_t tail = std::min<int64_t>(n_tokens, 64);
        const size_t  i0   = (size_t) (n_tokens - tail) * n_used;
        std::vector<int32_t> occ(g.lru.n_expert, 0);
        for (size_t i = i0; i < ids.size(); ++i) {
            const int32_t e = ids[i];
            if (e >= 0 && e < g.lru.n_expert) {
                occ[e]++;
            }
        }
        // ~3 tokens per decode step -> dividing by 3 gives the equivalent weight of a decode window of tail/3 steps
        const float w = 1.0f / 3.0f;
        for (int32_t e = 0; e < g.lru.n_expert; ++e) {
            if (occ[e] > 0) {
                const int32_t key = g.lru.make_key(il, e);
                hot_cnt[key]  = hot_value(il, key) + occ[e]*w;
                hot_last[key] = hot_clock[il];
            }
        }
    }

    // hot mode: upload expert e of layer il into slot s of the banks
    void upload_slot(ggml_backend_t backend, int32_t il, int32_t e, int32_t s) {
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w = l.experts[ip];
            const size_t size = w->nb[2];
            ggml_backend_tensor_set_async(backend, g.banks[ip], (const uint8_t *) w->data + e*size, s*size, size);
        }
    }

    // hot mode: async pinned hot-expert swap worker and barriers
    void swap_worker_loop() {
        std::unique_lock<std::mutex> lock(swap_mtx);
        for (;;) {
            swap_cv.wait(lock, [this] { return swap_stop || swap_busy; });
            if (swap_stop) {
                return;
            }
            lock.unlock();

            const size_t pin_cap = ggml_backend_buffer_get_size(swap_pin.get());
            // Use 8 MiB ping-pong halves so PCIe DMA begins within ~0.6 ms instead of waiting to copy 32 MiB
            const size_t half    = std::min<size_t>(pin_cap / 2, 8u << 20);
            uint8_t * pin        = (uint8_t *) ggml_backend_buffer_get_base(swap_pin.get());
            std::vector<size_t> offs;
            int h = 0;
            bool prev_in_flight = false;
            for (size_t i = 0; i < swap_pieces.size(); ) {
                if (swap_pieces[i].size > half) {
                    if (prev_in_flight) {
                        ggml_backend_synchronize(swap_backend);
                        prev_in_flight = false;
                    }
                    ggml_backend_tensor_set_async(swap_backend, swap_pieces[i].bank, swap_pieces[i].src, swap_pieces[i].offs, swap_pieces[i].size);
                    ggml_backend_synchronize(swap_backend);
                    i++;
                    continue;
                }
                size_t j = i;
                size_t used = 0;
                offs.clear();
                while (j < swap_pieces.size() && used + swap_pieces[j].size <= half) {
                    offs.push_back(used);
                    used += swap_pieces[j].size;
                    j++;
                }
                uint8_t * dst = pin + (size_t) h * half;
                for (size_t k = i; k < j; ++k) {
                    memcpy(dst + offs[k - i], swap_pieces[k].src, swap_pieces[k].size);
                }
                if (prev_in_flight) {
                    ggml_backend_synchronize(swap_backend);
                }
                for (size_t k = i; k < j; ) {
                    size_t m = k + 1;
                    size_t size = swap_pieces[k].size;
                    while (m < j && swap_pieces[m].bank == swap_pieces[k].bank && swap_pieces[m].offs == swap_pieces[k].offs + size) {
                        size += swap_pieces[m].size;
                        m++;
                    }
                    ggml_backend_tensor_set_async(swap_backend, swap_pieces[k].bank, dst + offs[k - i], swap_pieces[k].offs, size);
                    k = m;
                }
                prev_in_flight = true;
                h ^= 1;
                i = j;
            }
            ggml_backend_event_record(swap_ev, swap_backend);

            lock.lock();
            swap_ev_pending = true;
            swap_busy = false;
            swap_cv.notify_all();
        }
    }

    void hot_swap_init() {
        if (swap_async_init) {
            return;
        }
        swap_async_init = true;
        const char * env = getenv("LLAMA_HOT_ASYNC_SWAP");
        if ((env != nullptr && atoi(env) == 0) || devices.empty()) {
            return;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(devices[0].backend);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (host_buft == nullptr) {
            return;
        }
        swap_backend = ggml_backend_dev_init(dev, nullptr);
        swap_ev      = swap_backend != nullptr ? ggml_backend_event_new(dev) : nullptr;
        swap_pin.reset(swap_ev != nullptr ? ggml_backend_buft_alloc_buffer(host_buft, 64u << 20) : nullptr);
        if (!swap_pin) {
            if (swap_ev != nullptr) {
                ggml_backend_event_free(swap_ev);
                swap_ev = nullptr;
            }
            if (swap_backend != nullptr) {
                ggml_backend_free(swap_backend);
                swap_backend = nullptr;
            }
            return;
        }
        swap_thread = std::thread([this] { swap_worker_loop(); });
        swap_async_on = true;
        LLAMA_LOG_INFO("llama_moe_cache: async pinned hot swaps enabled (64 MiB staging buffer)\n");
    }

    void hot_swap_sync(bool publish) {
        if (swap_async_on) {
            std::unique_lock<std::mutex> lock(swap_mtx);
            swap_cv.wait(lock, [this] { return !swap_busy; });
            if (swap_ev_pending) {
                ggml_backend_event_synchronize(swap_ev);
                swap_ev_pending = false;
            }
        }
        if (!pending_swaps.empty()) {
            for (const pending_swap & p : pending_swaps) {
                if (p.ig >= groups.size()) {
                    continue;
                }
                group & g = groups[p.ig];
                if (p.slot < 0 || p.slot >= g.n_slots) {
                    continue;
                }
                if (publish && g.active && g.ok) {
                    g.lru.assign(p.slot, p.key);
                } else if (g.lru.key_of[p.slot] == -2) {
                    g.lru.key_of[p.slot] = -1;
                    g.lru.n_filled--;
                }
            }
            pending_swaps.clear();
        }
    }

    void hot_swap_stop() {
        hot_swap_sync(false);
        if (swap_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lock(swap_mtx);
                swap_stop = true;
            }
            swap_cv.notify_all();
            swap_thread.join();
        }
        if (swap_ev != nullptr) {
            ggml_backend_event_free(swap_ev);
            swap_ev = nullptr;
        }
        swap_pin.reset();
        if (swap_backend != nullptr) {
            ggml_backend_free(swap_backend);
            swap_backend = nullptr;
        }
        swap_async_on = false;
    }

    // hot mode: the most used experts by decayed count go into the slots, after a prefill overwrote the reserve
    void refill(ggml_backend_t backend) {
        hot_swap_sync(false);
        const int64_t t0 = ggml_time_us();
        std::vector<hot_piece> pieces;
        for (group & g : groups) {
            if (g.n_slots == 0 || !g.active || g.ok || g.overlapped) {
                continue;
            }
            // wait for another context's stream (e.g. MTP) before refilling its lent compute buffer
            if (g.where == group::LENT && g.lender_backend != nullptr && g.lender_backend != backend) {
                ggml_backend_synchronize(g.lender_backend);
            }
            g.ok = true;
            g.lru.reset_slots();
            // the zero slots and the extra slot read by MMQ past the last expert
            for (ggml_tensor * bank : g.banks) {
                ggml_backend_tensor_memset(bank, 0, g.n_slots*bank->nb[2], (bank->ne[2] - g.n_slots)*bank->nb[2]);
            }
            std::vector<std::pair<float, int32_t>> keys;
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < g.lru.n_expert; ++e) {
                    const int32_t key = g.lru.make_key(il, e);
                    const float v = hot_value(il, key);
                    if (v > 0.0f) {
                        keys.emplace_back(v, key);
                    }
                }
            }
            const size_t n = std::min(keys.size(), (size_t) g.n_slots);
            std::partial_sort(keys.begin(), keys.begin() + n, keys.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            keys.resize(n);
            std::sort(keys.begin(), keys.end(), [](const auto & a, const auto & b) { return a.second < b.second; });
            for (size_t i = 0; i < n; ++i) {
                g.lru.assign((int32_t) i, keys[i].second);
            }
            // bank by bank, so that consecutive slots make one upload
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                for (size_t i = 0; i < n; ++i) {
                    const int32_t key = keys[i].second;
                    const ggml_tensor * w = layers[g.lru.key_layer(key)].experts[ip];
                    const size_t size = w->nb[2];
                    pieces.push_back({ g.banks[ip], i*size, (const uint8_t *) w->data + g.lru.key_expert(key)*size, size });
                }
            }
        }
        if (pieces.empty()) {
            return;
        }
        upload_pinned(backend, pieces, /*count_refill=*/true);
        hot_refills++;
        hot_refill_us += ggml_time_us() - t0;
    }

    // hot mode (layer-major staging): D2D-copy intact OWN cached experts and pinned-upload the remaining gaps
    size_t stage_tensor(ggml_backend_t copy_backend, const ggml_tensor * w, ggml_tensor * dst, const void * host_src) {
        const size_t total_bytes = ggml_nbytes(w);
        const size_t chunk_max   = 8u << 20;
        std::vector<hot_piece> pieces;
        size_t host_bytes = 0;

        auto push_host = [&](size_t off, size_t sz) {
            host_bytes += sz;
            const uint8_t * base = (const uint8_t *) host_src + off;
            for (size_t done = 0; done < sz; ) {
                const size_t n = std::min(chunk_max, sz - done);
                pieces.push_back({ dst, off + done, base + done, n });
                done += n;
            }
        };

        const auto it = bindings.find(w);
        bool can_d2d = false;
        const binding * bp = nullptr;
        const group   * gp = nullptr;
        if (it != bindings.end()) {
            bp = &it->second;
            const int32_t ig = layers[bp->il].ig;
            if (ig >= 0) {
                gp = &groups[ig];
                // OWN groups are immutable while hot_held == true (RESERVE is overwritten by lm_stager, LENT/KV can change during apply/plan)
                can_d2d = gp->where == group::OWN && gp->active && gp->ok && gp->lru.slot_map[bp->il] != nullptr;
            }
        }

        if (!can_d2d) {
            push_host(0, total_bytes);
        } else {
            const int32_t * slots       = gp->lru.slot_map[bp->il];
            const int64_t   n_expert    = w->ne[2];
            const size_t    expert_size = w->nb[2];
            ggml_tensor   * bank        = gp->banks[bp->ip];
            int64_t next = 0;
            for (int64_t e = 0; e < n_expert; ) {
                if (slots[e] < 0 || slots[e] >= gp->n_slots) {
                    e++;
                    continue;
                }
                int64_t n = 1;
                while (e + n < n_expert && slots[e + n] == slots[e] + n && slots[e + n] < gp->n_slots) {
                    n++;
                }
                if (next < e) {
                    push_host((size_t) next * expert_size, (size_t) (e - next) * expert_size);
                }
                ggml_reset(ctx_views.get());
                ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], (size_t) slots[e] * bank->nb[2]);
                ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  (size_t) e        * dst->nb[2]);
                ggml_backend_view_init(src_view);
                ggml_backend_view_init(dst_view);
                ggml_backend_tensor_copy_async(copy_backend, copy_backend, src_view, dst_view);
                e   += n;
                next = e;
            }
            const size_t tail_off = (size_t) next * expert_size;
            if (tail_off < total_bytes) {
                push_host(tail_off, total_bytes - tail_off);
            }
        }

        if (!pieces.empty()) {
            upload_pinned(copy_backend, pieces, /*count_refill=*/false);
        } else {
            ggml_backend_synchronize(copy_backend);
        }
        return host_bytes;
    }

    // hot mode: uploads of small pieces from pageable memory run at ~7.5 GiB/s, from pinned memory at the PCIe rate:
    // a few threads gather the pieces into one half of a pinned buffer while the other half uploads
    // (LLAMA_HOT_PIN=0: from the source)
    void upload_pinned(ggml_backend_t backend, const std::vector<hot_piece> & pieces, bool count_refill = true) {
        static const bool enabled = [] { const char * env = getenv("LLAMA_HOT_PIN"); return env == nullptr || atoi(env) != 0; }();
        const size_t half      = 32u << 20;
        const int    n_threads = 4;
        if (enabled && !hot_pin) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            if (buft != nullptr) {
                hot_pin.reset(ggml_backend_buft_alloc_buffer(buft, 2*half));
            }
        }
        if (count_refill) {
            for (const hot_piece & p : pieces) {
                hot_refill_bytes += p.size;
            }
        }
        if (!hot_pin) {
            for (const hot_piece & p : pieces) {
                ggml_backend_tensor_set_async(backend, p.bank, p.src, p.offs, p.size);
            }
            return;
        }
        uint8_t * pin = (uint8_t *) ggml_backend_buffer_get_base(hot_pin.get());
        std::vector<size_t> offs;
        int h = 0;
        for (size_t i = 0; i < pieces.size(); ) {
            if (pieces[i].size > half) {
                ggml_backend_tensor_set_async(backend, pieces[i].bank, pieces[i].src, pieces[i].offs, pieces[i].size);
                i++;
                continue;
            }
            size_t j = i;
            size_t used = 0;
            offs.clear();
            while (j < pieces.size() && used + pieces[j].size <= half) {
                offs.push_back(used);
                used += pieces[j].size;
                j++;
            }
            // half h last uploaded two rounds ago, the synchronize of the last round waited for it
            uint8_t * dst = pin + h*half;
            std::vector<std::thread> workers;
            for (int it = 0; it < n_threads; ++it) {
                workers.emplace_back([&, it]() {
                    for (size_t k = i + it; k < j; k += n_threads) {
                        memcpy(dst + offs[k - i], pieces[k].src, pieces[k].size);
                    }
                });
            }
            for (auto & w : workers) {
                w.join();
            }
            // the other half is uploaded
            ggml_backend_synchronize(backend);
            for (size_t k = i; k < j; ) {
                // the next pieces of the same bank that follow in it go in the same upload
                size_t m = k + 1;
                size_t size = pieces[k].size;
                while (m < j && pieces[m].bank == pieces[k].bank && pieces[m].offs == pieces[k].offs + size) {
                    size += pieces[m].size;
                    m++;
                }
                ggml_backend_tensor_set_async(backend, pieces[k].bank, dst + offs[k - i], pieces[k].offs, size);
                k = m;
            }
            h ^= 1;
            i = j;
        }
        ggml_backend_synchronize(backend);
    }

    // hot mode: fill empty slots with the most used uncached experts, and swap a few cached experts for hotter ones
    void swap(ggml_backend_t backend, int32_t max_swaps) {
        const int64_t t0 = ggml_time_us();
        hot_swap_sync(/*publish=*/true);
        if (max_swaps != INT32_MAX) {
            hot_swap_init();
        }
        if (max_swaps != INT32_MAX && swap_async_on) {
            swap_groups_async(max_swaps);
        } else {
            swap_groups(backend, max_swaps);
        }
        hot_swap_us += ggml_time_us() - t0;
    }

    void swap_groups_async(int32_t max_swaps) {
        struct cand {
            float   gain;
            size_t  ig;
            int32_t slot;
            int32_t key_in;
        };
        std::vector<cand> empty_fills;
        std::vector<cand> repl_cands;

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0 || !g.active || !g.ok) {
                continue;
            }
            const int32_t n_empty = std::max<int32_t>(0, g.n_slots - g.lru.n_filled);
            const int32_t n_in = std::max(max_swaps, std::min(hot_fill, n_empty));
            std::vector<std::pair<float, int32_t>> in;  // uncached, hottest first
            std::vector<std::pair<float, int32_t>> out; // cached, coldest first
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < g.lru.n_expert; ++e) {
                    const int32_t key = g.lru.make_key(il, e);
                    const float v = hot_value(il, key);
                    if (g.lru.slot_map[il][e] >= 0 && g.lru.slot_map[il][e] < g.n_slots) {
                        out.emplace_back(v, key);
                    } else if (v > 0.0f) {
                        in.emplace_back(v, key);
                    }
                }
            }
            const size_t n_in_all = std::min(in.size(), (size_t) n_in);
            std::partial_sort(in.begin(), in.begin() + n_in_all, in.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            in.resize(n_in_all);
            size_t i = 0;
            for (int32_t s = 0; s < g.n_slots && i < in.size() && (int32_t) i < hot_fill; ++s) {
                if (g.lru.key_of[s] == -1) {
                    empty_fills.push_back({ in[i].first, ig, s, in[i].second });
                    i++;
                }
            }
            const size_t n_out = std::min(out.size(), (size_t) max_swaps);
            std::partial_sort(out.begin(), out.begin() + n_out, out.end());
            for (size_t j = 0; j < n_out && i < in.size(); ++j, ++i) {
                if (in[i].first <= out[j].first*hot_margin) {
                    break;
                }
                const int32_t key_out = out[j].second;
                const int32_t s = g.lru.slot_map[g.lru.key_layer(key_out)][g.lru.key_expert(key_out)];
                repl_cands.push_back({ in[i].first - out[j].first, ig, s, in[i].second });
            }
        }

        if (repl_cands.size() > (size_t) max_swaps) {
            std::partial_sort(repl_cands.begin(), repl_cands.begin() + max_swaps, repl_cands.end(),
                [](const cand & a, const cand & b) { return a.gain > b.gain; });
            repl_cands.resize(max_swaps);
        }

        swap_pieces.clear();
        auto enqueue = [&](const cand & c) {
            group & g = groups[c.ig];
            const int32_t old_key = g.lru.key_of[c.slot];
            if (old_key >= 0) {
                g.lru.slot_map[g.lru.key_layer(old_key)][g.lru.key_expert(old_key)] = g.lru.empty;
            } else if (old_key == -1) {
                g.lru.n_filled++;
            }
            g.lru.key_of[c.slot] = -2;
            pending_swaps.push_back({ c.ig, c.slot, c.key_in });
            const int32_t il = g.lru.key_layer(c.key_in);
            const int32_t e  = g.lru.key_expert(c.key_in);
            const layer & l  = layers[il];
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t size = w->nb[2];
                swap_pieces.push_back({ g.banks[ip], (size_t) c.slot*size, (const uint8_t *) w->data + (size_t) e*size, size });
            }
            hot_swapped++;
        };
        for (const cand & c : empty_fills) {
            enqueue(c);
        }
        for (const cand & c : repl_cands) {
            enqueue(c);
        }
        if (swap_pieces.empty()) {
            return;
        }
        std::sort(swap_pieces.begin(), swap_pieces.end(), [](const hot_piece & a, const hot_piece & b) {
            return a.bank != b.bank ? a.bank < b.bank : a.offs < b.offs;
        });
        {
            std::lock_guard<std::mutex> lock(swap_mtx);
            swap_busy = true;
        }
        swap_cv.notify_one();
    }

    void swap_groups(ggml_backend_t backend, int32_t max_swaps) {
        std::vector<hot_piece> pieces;
        for (group & g : groups) {
            if (g.n_slots == 0 || !g.active || !g.ok) {
                continue;
            }
            const int32_t n_in = std::max(max_swaps, std::min(hot_fill, g.n_slots - g.lru.n_filled));
            std::vector<std::pair<float, int32_t>> in;  // uncached, hottest first
            std::vector<std::pair<float, int32_t>> out; // cached, coldest first
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < g.lru.n_expert; ++e) {
                    const int32_t key = g.lru.make_key(il, e);
                    const float v = hot_value(il, key);
                    if (g.lru.slot_map[il][e] >= 0 && g.lru.slot_map[il][e] < g.n_slots) {
                        out.emplace_back(v, key);
                    } else if (v > 0.0f) {
                        in.emplace_back(v, key);
                    }
                }
            }
            const size_t n_in_all = std::min(in.size(), (size_t) n_in);
            std::partial_sort(in.begin(), in.begin() + n_in_all, in.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            in.resize(n_in_all);
            auto push_slot = [&](int32_t s, int32_t key) {
                g.lru.assign(s, key);
                const int32_t il = g.lru.key_layer(key);
                const int32_t e  = g.lru.key_expert(key);
                const layer & l  = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t size = w->nb[2];
                    pieces.push_back({ g.banks[ip], (size_t) s*size, (const uint8_t *) w->data + (size_t) e*size, size });
                }
                hot_swapped++;
            };
            size_t i = 0;
            // empty slots first
            for (int32_t s = 0; s < g.n_slots && i < in.size() && (int32_t) i < hot_fill; ++s) {
                if (g.lru.key_of[s] == -1) {
                    push_slot(s, in[i].second);
                    i++;
                }
            }
            const size_t n_out = std::min(out.size(), (size_t) max_swaps);
            std::partial_sort(out.begin(), out.begin() + n_out, out.end());
            for (size_t j = 0; j < n_out && i < in.size(); ++j, ++i) {
                if (in[i].first <= out[j].first*hot_margin) {
                    break;
                }
                const int32_t key_out = out[j].second;
                const int32_t s = g.lru.slot_map[g.lru.key_layer(key_out)][g.lru.key_expert(key_out)];
                push_slot(s, in[i].second);
            }
        }
        if (!pieces.empty()) {
            std::sort(pieces.begin(), pieces.end(), [](const hot_piece & a, const hot_piece & b) {
                return a.bank != b.bank ? a.bank < b.bank : a.offs < b.offs;
            });
            upload_pinned(backend, pieces, /*count_refill=*/false);
        }
    }

    // test only (LLAMA_HOT_VERIFY): compare the slots of every filled group with the host experts
    void hot_verify(ggml_backend_t backend) {
        hot_swap_sync(/*publish=*/true);
        ggml_backend_synchronize(backend);
        std::vector<uint8_t> dev;
        size_t n_slots = 0;
        size_t n_bad   = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots == 0 || !g.active || !g.ok) {
                continue;
            }
            for (int32_t s = 0; s < g.n_slots + n_zero + 1; ++s) {
                const int32_t key = s < g.n_slots ? g.lru.key_of[s] : -2;
                if (key == -1) {
                    continue;
                }
                n_slots++;
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    const size_t size = g.banks[ip]->nb[2];
                    dev.resize(size);
                    ggml_backend_tensor_get(g.banks[ip], dev.data(), s*size, size);
                    bool ok;
                    if (key >= 0) {
                        const ggml_tensor * w = layers[g.lru.key_layer(key)].experts[ip];
                        ok = memcmp(dev.data(), (const uint8_t *) w->data + g.lru.key_expert(key)*size, size) == 0;
                    } else {
                        ok = std::all_of(dev.begin(), dev.end(), [](uint8_t b) { return b == 0; });
                    }
                    if (!ok) {
                        n_bad++;
                        LLAMA_LOG_ERROR("%s: group %zu (%d) slot %d bank %zu: %s\n", __func__, ig, (int) g.where, s, ip,
                            key >= 0 ? "differs from the host expert" : "zero slot is not zero");
                    }
                }
            }
        }
        LLAMA_LOG_INFO("%s: %zu slots checked, %zu bad\n", __func__, n_slots, n_bad);
    }

    // hot mode: the bytes of the banks of g with n_slots slots
    size_t group_bytes(const group & g, int32_t n_slots, size_t alignment) const {
        size_t res = 0;
        for (const ggml_tensor * t : g.ref) {
            res += GGML_PAD(t->nb[2]*(n_slots + n_zero + 1), alignment);
        }
        return res;
    }

    // hot mode: the most slots of the hot group in size bytes
    int32_t slots_in(size_t size, size_t alignment) const {
        const auto it = std::find_if(groups.begin(), groups.end(), [](const group & g) { return g.where == group::IN_RESERVE && g.n_slots > 0; });
        if (it == groups.end()) {
            return 0;
        }
        int32_t n = 0;
        while (group_bytes(*it, n + 1, alignment) <= size) {
            n++;
        }
        return n;
    }

    // hot mode: the hot layers, in the order of the model
    std::vector<int32_t> hot_layers() const {
        std::vector<int32_t> res;
        for (int32_t il = 0; il < (int32_t) layers.size(); ++il) {
            if (layers[il].ig >= 0 && layers[il].slot_map != nullptr && groups[layers[il].ig].n_slots > 0) {
                res.push_back(il);
            }
        }
        return res;
    }

    // hot mode: a new group like the one in the reserve, with n_slots slots and no layers yet
    size_t add_group(int32_t n_slots, int where) {
        const auto ia = std::find_if(groups.begin(), groups.end(), [](const group & g) { return g.where == group::IN_RESERVE && g.n_slots > 0; }) - groups.begin();
        group & g = groups.emplace_back();
        const group & a = groups[ia];
        g.id         = a.id;
        g.ref        = a.ref;
        g.scale_rows = a.scale_rows;
        g.n_slots    = n_slots;
        g.where      = where == group::LENT ? group::LENT : where == group::KV ? group::KV : group::OWN;
        g.lru.init((int32_t) layers.size(), a.lru.n_expert, n_slots, use_neg_id);
        return groups.size() - 1;
    }

    // hot mode: (re)create the banks of group ig at offset in buf and the views of every hot layer over them
    void place(size_t ig, ggml_backend_buffer_t buf, size_t offset) {
        group & g = groups[ig];
        const std::vector<int32_t> hot = hot_layers();
        if (g.buf != nullptr && (g.where == group::LENT || g.where == group::KV)) {
            ggml_backend_buffer_free(g.buf);
            g.buf = nullptr;
        }
        ggml_init_params params = {
            /*.mem_size   =*/ g.ref.size()*(1 + layers.size())*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        g.ctx.reset(ggml_init(params));
        GGML_ASSERT(g.ctx);
        g.buf = g.where == group::LENT || g.where == group::KV ? ggml_backend_buffer_init_alias(buf) : buf;
        ggml_backend_buffer_set_usage(g.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_tallocr talloc = ggml_tallocr_new(g.buf);
        talloc.offset = offset;
        g.banks.clear();
        g.scale_banks.assign(g.ref.size(), {});
        for (const ggml_tensor * t : g.ref) {
            ggml_tensor * bank = ggml_new_tensor_3d(g.ctx.get(), t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
            ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
            GGML_ASSERT(ggml_tallocr_alloc(&talloc, bank) == GGML_STATUS_SUCCESS);
            g.banks.push_back(bank);
        }
        g.views.assign(layers.size(), {});
        for (int32_t il : hot) {
            const layer & l = layers[il];
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                ggml_tensor * bank   = g.banks[ip];
                // non-view weight leaf sharing bank storage so no GGML_OP_VIEW node separates gate and up in cgraph
                ggml_tensor * cached = ggml_new_tensor_3d(g.ctx.get(), bank->type, bank->ne[0], bank->ne[1], g.n_slots + n_zero);
                GGML_ASSERT(cached->nb[1] == bank->nb[1] && cached->nb[2] == bank->nb[2]);
                ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                cached->data   = bank->data;
                cached->buffer = bank->buffer;
                g.views[il].push_back(cached);
            }
        }
        g.parent      = buf;
        g.parent_base = ggml_backend_buffer_get_base(buf);
        g.parent_size = ggml_backend_buffer_get_size(buf);
        g.offset      = offset;
        g.active      = true;
        g.ok          = false;
    }

    // hot mode: split the hot layers between the active groups in proportion to their slots, so that every layer has
    // about the same capacity (fixed per-layer banks lose almost nothing to one shared pool); every group is emptied
    void repartition() {
        hot_swap_sync(false);
        const std::vector<int32_t> hot = hot_layers();
        std::vector<size_t> gs;
        int64_t total = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            std::fill(g.lru.slot_map.begin(), g.lru.slot_map.end(), nullptr);
            g.layers.clear();
            g.lru.reset_slots();
            g.ok = false;
            if (g.active) {
                gs.push_back(ig);
                total += g.n_slots;
            }
        }
        int64_t cum   = 0;
        size_t  begin = 0;
        for (size_t k = 0; k < gs.size(); ++k) {
            group & g = groups[gs[k]];
            cum += g.n_slots;
            const size_t end = k + 1 == gs.size() ? hot.size() : (size_t) std::llround((double) hot.size()*cum/total);
            g.layers.assign(hot.begin() + begin, hot.begin() + end);
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig = (int32_t) gs[k];
                int32_t * slots = (int32_t *) l.slot_map->data;
                std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
                g.lru.slot_map[il] = slots;
                g.lru.clock[il]    = std::max(g.lru.clock[il], hot_clock[il]);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    bindings.at(l.experts[ip]).cached = g.views[il][ip];
                }
            }
            begin = end;
        }
        const int ig_kv = kv_group();
        kv_repart_slots = ig_kv >= 0 && groups[ig_kv].active ? groups[ig_kv].n_slots : 0;
        std::string msg;
        for (size_t ig : gs) {
            const group & g = groups[ig];
            static const char * names[] = { "reserve", "compute buffer", "own buffer", "K/V tail" };
            const char * name = (g.where == group::LENT && g.lend_id != 0) ? "MTP compute buffer" : names[g.where];
            msg += format("%s%s: %d slots for %zu layers (%d-%d)", msg.empty() ? "" : ", ", name, g.n_slots, g.layers.size(),
                g.layers.empty() ? -1 : g.layers.front(), g.layers.empty() ? -1 : g.layers.back());
        }
        LLAMA_LOG_INFO("llama_moe_cache: hot groups: %s\n", msg.c_str());
    }

    // hot mode: groups with scales are not supported outside the reserve
    bool can_add_group() const {
        const auto it = std::find_if(groups.begin(), groups.end(), [](const group & g) { return g.where == group::IN_RESERVE && g.n_slots > 0; });
        return reserve != nullptr && it != groups.end() && it->n_scalar == 0 &&
            std::none_of(it->scale_rows.begin(), it->scale_rows.end(), [](const auto & r) { return r[0] > 0 || r[1] > 0; });
    }

    // hot mode: the smallest group worth adding (hot mode with neg_id never uploads misses in plan())
    int32_t min_slots() const {
        return (reserve != nullptr && use_neg_id) ? std::min<int32_t>(64, 16*n_expert_used) : 16*n_expert_used;
    }

    // hot mode: put a group of the layers in the memory of buf from offset to its end, see llama_moe_cache::hot_lend
    void lend(ggml_backend_buffer_t buf, size_t offset, uint32_t lend_id, ggml_backend_t lender) {
        if (!can_add_group()) {
            return;
        }
        hot_swap_sync(false);
        const auto it = std::find_if(groups.begin(), groups.end(), [lend_id](const group & g) {
            return g.where == group::LENT && g.lend_id == lend_id;
        });
        const char * label = lend_id != 0 ? "MTP compute buffer" : "compute buffer";
        if (buf == nullptr) {
            // nothing to lend: the group must not read the memory of a freed compute buffer
            if (it != groups.end()) {
                ggml_backend_synchronize(devices[it->id].backend);
                if (it->buf != nullptr) {
                    ggml_backend_buffer_free(it->buf);
                    it->buf = nullptr;
                }
                it->parent         = nullptr;
                it->parent_base    = nullptr;
                it->parent_size    = 0;
                it->lender_backend = nullptr;
                if (it->active) {
                    it->active = false;
                    repartition();
                }
            }
            return;
        }
        const size_t alignment = ggml_backend_buffer_get_alignment(buf);
        offset = GGML_PAD(offset, alignment);
        const size_t size = offset < ggml_backend_buffer_get_size(buf) ? ggml_backend_buffer_get_size(buf) - offset : 0;
        const int32_t n = slots_in(size, alignment);
        if (it != groups.end()) {
            // a new compute buffer: the same group, in its memory
            group & b = *it;
            ggml_backend_synchronize(devices[b.id].backend);
            if (lender != nullptr && lender != devices[b.id].backend) {
                ggml_backend_synchronize(lender);
            }
            if (n < min_slots()) {
                LLAMA_LOG_WARN("%s: the %s has %.1f MiB to lend (%d slots < %d): the lent group is off\n", __func__,
                    label, size/1048576.0, n, min_slots());
                if (b.buf != nullptr) {
                    ggml_backend_buffer_free(b.buf);
                    b.buf = nullptr;
                }
                b.parent         = nullptr;
                b.lender_backend = nullptr;
                b.active         = false;
            } else {
                if (n != b.n_slots) {
                    b.n_slots = n;
                    b.lru.resize(n);
                }
                b.lender_backend = lender;
                place(it - groups.begin(), buf, offset);
            }
            repartition();
            return;
        }
        if (n < min_slots()) {
            LLAMA_LOG_INFO("%s: %.1f MiB of the %s is too little to lend (%d slots < %d)\n", __func__,
                size/1048576.0, label, n, min_slots());
            return;
        }
        const size_t ib = add_group(n, group::LENT);
        groups[ib].lend_id        = lend_id;
        groups[ib].lender_backend = lender;
        place(ib, buf, offset);
        repartition();
        LLAMA_LOG_INFO("%s: %.1f MiB of the %s from %.1f MiB lent to the hot experts: %d slots\n", __func__,
            group_bytes(groups[ib], n, alignment)/1048576.0, label, offset/1048576.0, n);
    }

    // hot mode: a group of the hot experts in a new buffer of at most size bytes, see llama_moe_cache::hot_extend
    bool extend(size_t size) {
        if (!can_add_group()) {
            return false;
        }
        const auto ia = std::find_if(groups.begin(), groups.end(), [](const group & g) { return g.where == group::IN_RESERVE && g.n_slots > 0; });
        ggml_backend_buffer_type_t buft = devices[ia->id].buft;
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        const int32_t n = slots_in(size, alignment);
        if (n < min_slots()) {
            LLAMA_LOG_INFO("%s: %.1f MiB is too little for the hot experts\n", __func__, size/1048576.0);
            return false;
        }
        const size_t bytes = group_bytes(*ia, n, alignment);
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, bytes);
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: failed to allocate %.1f MiB for the hot experts\n", __func__, bytes/1048576.0);
            return false;
        }
        const size_t ic = add_group(n, group::OWN);
        place(ic, buf, 0);
        repartition();
        LLAMA_LOG_INFO("%s: %.1f MiB of %s for %d more hot slots\n", __func__, bytes/1048576.0, ggml_backend_buft_name(buft), n);
        return true;
    }

    // hot mode: the group in the K/V memory of the cells that are not used yet, see llama_moe_cache::hot_kv_lend
    ggml_backend_buffer_t kv_alias = nullptr; // the lent chunks, deepest first, one after the other
    std::vector<uint32_t> kv_depth;           // [chunk] the first cell whose row is in it, non-increasing
    size_t   kv_chunk   = 0;
    uint32_t kv_cells   = 0;  // cells of the K/V cache
    uint32_t kv_bound   = 0;  // the group uses only chunks of depth kv_bound or more, kv_cells while it is off
    uint32_t kv_margin  = 16384; // cells of room for the context to grow before the group shrinks
    size_t   kv_resizes = 0;
    int32_t  kv_repart_slots = 0; // K/V group's n_slots at the last repartition()

    int kv_group() const {
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].where == group::KV) {
                return (int) ig;
            }
        }
        return -1;
    }

    // the slots of the group in the chunks of depth bound or more
    int32_t kv_slots(uint32_t bound) const {
        size_t n = 0;
        while (n < kv_depth.size() && kv_depth[n] >= bound) {
            n++;
        }
        return n == 0 ? 0 : slots_in(n*kv_chunk, ggml_backend_buffer_get_alignment(kv_alias));
    }

    uint32_t kv_bound_for(uint32_t need) const {
        return (uint32_t) std::min<uint64_t>(kv_cells, GGML_PAD((uint64_t) need + kv_margin, 4096));
    }

    // a first call adds the group; a later one (another context lends its K/V too) maps the group again on the new alias
    // and frees the old one; [*z0, *z1) are the cells whose rows left the group
    bool kv_lend(ggml_backend_buffer_t alias, std::vector<uint32_t> depth, size_t chunk, uint32_t cells, uint32_t need,
            uint32_t * z0, uint32_t * z1) {
        hot_swap_sync(false);
        *z0 = *z1 = 0;
        const int ig_old = kv_group();
        if (alias == nullptr || depth.empty() || (ig_old < 0 && !can_add_group()) || (ig_old >= 0 && cells != kv_cells)) {
            if (alias != nullptr && alias != kv_alias) {
                ggml_backend_buffer_free(alias);
            }
            return false;
        }
        ggml_backend_buffer_t old_alias = kv_alias;
        const uint32_t old_bound = ig_old >= 0 ? kv_bound : cells;
        kv_alias = alias;
        kv_depth = std::move(depth);
        kv_chunk = chunk;
        kv_cells = cells;
        if (const char * env = getenv("LLAMA_HOT_KV_MARGIN")) {
            kv_margin = (uint32_t) std::max(256, atoi(env));
        }
        const uint32_t bound = kv_bound_for(need);
        const int32_t  n     = kv_slots(bound);
        LLAMA_LOG_INFO("%s: %zu chunks of %.1f MiB of the K/V memory can be lent (cells %u-%u), %d slots from cell %u\n", __func__,
            kv_depth.size(), kv_chunk/1048576.0, kv_depth.back(), cells, n, bound);
        size_t ig;
        if (ig_old >= 0) {
            ig = (size_t) ig_old;
            group & g = groups[ig];
            g.n_slots = std::max<int32_t>(n, 1);
            g.lru.resize(g.n_slots);
            g.ok = false;
        } else {
            ig = add_group(std::max<int32_t>(n, 1), group::KV);
        }
        group & g = groups[ig];
        if (n < min_slots()) {
            if (old_bound < kv_cells) {
                *z0 = old_bound;
                *z1 = kv_cells;
            }
            kv_bound = kv_cells;
            // the views of the old alias go with it
            if (g.buf != nullptr) {
                ggml_backend_buffer_free(g.buf);
                g.buf = nullptr;
            }
            g.banks.clear();
            g.views.assign(layers.size(), {});
            const bool was_active = g.active;
            g.active = false;
            if (was_active) {
                repartition();
            }
        } else {
            if (bound > old_bound) {
                *z0 = old_bound;
                *z1 = bound;
            }
            kv_bound = bound;
            place(ig, kv_alias, 0);
            repartition();
        }
        if (old_alias != nullptr && old_alias != kv_alias) {
            ggml_backend_buffer_free(old_alias);
        }
        return true;
    }

    bool kv_check(uint32_t need) const {
        const int ig = kv_group();
        if (ig < 0) {
            return false;
        }
        if (need > kv_bound) {
            return true;
        }
        if (need + 3*kv_margin > kv_bound) {
            return false;
        }
        // the context got shorter: grow if the group gains enough
        const int32_t n = kv_slots(kv_bound_for(need));
        return n >= min_slots() && n >= (groups[ig].active ? groups[ig].n_slots : 0) + min_slots();
    }

    // the device does not run graphs that read the group; [*z0, *z1) are the cells whose rows left the group
    void kv_resize(uint32_t need, uint32_t * z0, uint32_t * z1) {
        hot_swap_sync(false);
        const int ig = kv_group();
        *z0 = *z1 = 0;
        if (ig < 0) {
            return;
        }
        group & g = groups[ig];
        const uint32_t old   = kv_bound;
        const uint32_t bound = kv_bound_for(need);
        const int32_t  n     = kv_slots(bound);
        kv_resizes++;
        if (n < min_slots()) {
            // too little: the group is off and lends nothing, all its rows go back to the cache
            if (old < kv_cells) {
                *z0 = old;
                *z1 = kv_cells;
            }
            kv_bound = kv_cells;
            if (g.active) {
                g.lru.reset_slots();
                g.ok     = false;
                g.active = false;
                repartition();
            }
            LLAMA_LOG_DEBUG("%s: the K/V tail group is off (cells used up to %u)\n", __func__, need);
            return;
        }
        if (bound > old) {
            *z0 = old;
            *z1 = bound;
        }
        kv_bound = bound;
        const bool was_active = g.active;
        g.n_slots = n;
        g.lru.resize(n);
        place(ig, kv_alias, 0);
        static const int32_t repart_delta = [] {
            const char * env = getenv("LLAMA_HOT_KV_REPART");
            return env && *env ? atoi(env) : 256;
        }();
        if (!was_active || (repart_delta > 0 && std::abs(n - kv_repart_slots) >= repart_delta)) {
            repartition();
        } else {
            // the same layers, emptied: only this group is filled again
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                int32_t * slots = (int32_t *) l.slot_map->data;
                std::fill(slots, slots + l.slot_map->ne[1], g.lru.empty);
                g.lru.slot_map[il] = slots;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    bindings.at(l.experts[ip]).cached = g.views[il][ip];
                }
            }
        }
        LLAMA_LOG_DEBUG("%s: the K/V tail group has %d slots from cell %u (cells used up to %u)\n", __func__, n, bound, need);
    }

    // hot mode: before a graph planned in buf runs, see llama_moe_cache::hot_guard
    bool guard(ggml_backend_buffer_t buf, size_t peak, uint32_t lend_id) {
        bool ok = true;
        for (group & g : groups) {
            if (g.where != group::LENT || !g.active || g.lend_id != lend_id) {
                continue;
            }
            const bool moved = buf != g.parent || buf == nullptr || ggml_backend_buffer_get_base(buf) != g.parent_base ||
                ggml_backend_buffer_get_size(buf) != g.parent_size;
            if (moved) {
                hot_swap_sync(false);
                if (g.lender_backend != nullptr && g.lender_backend != devices[g.id].backend) {
                    ggml_backend_synchronize(devices[g.id].backend);
                }
                // the buffer was reallocated: its layers lose the cache until the next reserve (moving them to other
                // groups would empty those too)
                g.lru.reset_slots();
                g.ok     = false;
                g.active = false; // get_slot_map gives its layers no lookups, the next repartition moves them
                LLAMA_LOG_WARN("%s: the %scompute buffer was reallocated: %zu layers are not cached until the next reserve\n",
                    __func__, lend_id != 0 ? "MTP " : "", g.layers.size());
                ok = ok && !g.looked_up;
                continue;
            }
            // per graph that runs: a reused graph is not built again, so build_begin cannot be relied on to clear it
            g.overlapped = peak > g.offset;
            if (g.overlapped) {
                static const bool dbg_guard = getenv("LLAMA_HOT_DEBUG_GUARD") != nullptr;
                if (dbg_guard) {
                    LLAMA_LOG_INFO("hot_guard: drop lend_id=%u peak=%.1f MiB > offset=%.1f MiB (was ok=%d looked_up=%d)\n",
                        lend_id, peak/1048576.0, g.offset/1048576.0, (int) g.ok, (int) g.looked_up);
                }
                hot_swap_sync(false);
                if (g.ok) {
                    if (g.lender_backend != nullptr && g.lender_backend != devices[g.id].backend) {
                        ggml_backend_synchronize(devices[g.id].backend);
                    }
                    g.lru.reset_slots();
                    g.ok = false;
                    hot_lend_drops++;
                }
                // only the owning context (lend_id == 0) builds graphs that look up the hot cache;
                // another context's guard (e.g. MTP, lend_id == 1) must not poison the owner's skip_next flag
                if (lend_id == 0 && g.looked_up) {
                    // the graph would read the slots while its own tensors overwrite them
                    LLAMA_LOG_DEBUG("%s: a graph with lookups reaches into the lent memory, built again without them\n", __func__);
                    g.skip_next = true;
                    hot_lend_skips++;
                    ok = false;
                }
            }
        }
        return ok;
    }

    void build_begin() {
        for (group & g : groups) {
            g.skip       = g.skip_next;
            g.skip_next  = false;
            g.looked_up  = false;
            g.overlapped = false;
        }
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        if (reserve != nullptr) {
            LLAMA_LOG_INFO("llama_moe_cache: hot mode: %zu refills (%.1f GiB, %.0f ms), %zu experts swapped in, lent memory overwritten %zu times, "
                "%zu graphs built again without lookups into it, K/V tail group resized %zu times\n",
                hot_refills, hot_refill_bytes/1073741824.0, hot_refill_us/1000.0, hot_swapped, hot_lend_drops, hot_lend_skips, kv_resizes);
        }
        log("ubatch  > 8", stats_large);
        log("prefill >16", stats_prefill);
        if (sel_layers_run > 0) {
            const size_t total_pairs = sel_pairs_hot + sel_pairs_scr + sel_pairs_cpu;
            LLAMA_LOG_INFO("llama_moe_cache: selective prefill: %zu layer passes, avg %.1f scratch experts/layer (%.2f GiB uploaded, wait %.1f ms), "
                "pairs: hot %.1f%% / scratch %.1f%% / cpu %.1f%%\n",
                sel_layers_run, (double) sel_experts_scr / sel_layers_run,
                sel_upload_bytes / 1073741824.0, sel_wait_us / 1000.0,
                total_pairs > 0 ? 100.0 * sel_pairs_hot / total_pairs : 0.0,
                total_pairs > 0 ? 100.0 * sel_pairs_scr / total_pairs : 0.0,
                total_pairs > 0 ? 100.0 * sel_pairs_cpu / total_pairs : 0.0);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share,
        ggml_backend_buffer_t reserve) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, reserve)) {
}

llama_moe_cache::~llama_moe_cache() = default;

bool llama_moe_cache::hot() const {
    return pimpl->reserve != nullptr;
}

bool llama_moe_cache::hot_reserve_valid() const {
    if (pimpl->reserve == nullptr) {
        return false;
    }
    return std::any_of(pimpl->groups.begin(), pimpl->groups.end(), [](const auto & g) {
        return g.n_slots > 0 && g.where == std::decay_t<decltype(g)>::IN_RESERVE && g.ok;
    });
}

void llama_moe_cache::hot_invalidate() {
    // the groups in the reserve, the lent groups are guarded by hot_guard
    pimpl->hot_swap_sync(false);
    auto filled = [](const auto & g) { return g.n_slots > 0 && g.where == std::decay_t<decltype(g)>::IN_RESERVE && g.ok; };
    if (pimpl->reserve == nullptr || std::none_of(pimpl->groups.begin(), pimpl->groups.end(), filled)) {
        return;
    }
    // the device may still read the slots
    for (const auto & d : pimpl->devices) {
        ggml_backend_synchronize(d.backend);
    }
    for (auto & g : pimpl->groups) {
        if (filled(g)) {
            g.lru.reset_slots();
            g.ok = false;
        }
    }
}

void llama_moe_cache::hot_lend(ggml_backend_buffer_t buf, size_t offset, uint32_t lend_id, ggml_backend_t lender) {
    pimpl->lend(buf, offset, lend_id, lender);
}

void llama_moe_cache::hot_build_begin() {
    pimpl->build_begin();
}

bool llama_moe_cache::hot_guard(ggml_backend_buffer_t buf, size_t peak, uint32_t lend_id) {
    return pimpl->guard(buf, peak, lend_id);
}

bool llama_moe_cache::hot_extend(size_t size) {
    return pimpl->extend(size);
}

bool llama_moe_cache::hot_can_extend() const {
    return pimpl->can_add_group();
}

bool llama_moe_cache::hot_kv_lend(ggml_backend_buffer_t alias, std::vector<uint32_t> depth, size_t chunk, uint32_t n_cells, uint32_t need,
        uint32_t * z0, uint32_t * z1) {
    return pimpl->kv_lend(alias, std::move(depth), chunk, n_cells, need, z0, z1);
}

bool llama_moe_cache::hot_kv_check(uint32_t need) const {
    return pimpl->kv_check(need);
}

void llama_moe_cache::hot_kv_resize(uint32_t need, uint32_t * z0, uint32_t * z1) {
    pimpl->kv_resize(need, z0, z1);
}

void llama_moe_cache::get_engine_stats(llama_engine_stats & st) const {
    const auto & p = *pimpl;
    st.hot_lookups   = p.hot_lookups_all;
    st.hot_hits      = p.stats_small.hits   + p.stats_large.hits;
    st.hot_misses    = p.stats_small.misses + p.stats_large.misses;
    st.hot_refills   = p.hot_refills;
    st.hot_swapped   = p.hot_swapped;
    st.hot_refill_ms = p.hot_refill_us/1000.0;
    st.hot_swap_ms   = p.hot_swap_us/1000.0;
}

size_t llama_moe_cache::hot_state_get(uint8_t * dst, size_t size) const {
    return pimpl->hot_state_get(dst, size);
}

bool llama_moe_cache::hot_state_set(const uint8_t * src, size_t size) {
    return pimpl->hot_state_set(src, size);
}

bool llama_moe_cache::hot_counts_save_file() const {
    return pimpl->hot_counts_save_file();
}

void llama_moe_cache::hot_hold(bool hold) {
    if (hold && pimpl->reserve != nullptr) {
        pimpl->hot_swap_sync(false);
        for (const auto & d : pimpl->devices) {
            ggml_backend_synchronize(d.backend);
        }
    }
    pimpl->hot_held = hold;
}

bool llama_moe_cache::hot_set_scratch(ggml_backend_buffer_t buf, ggml_backend_t owner_backend) {
    return pimpl->set_scratch(buf, owner_backend);
}

void llama_moe_cache::hot_release_scratch() {
    pimpl->release_scratch();
}

bool llama_moe_cache::hot_selective_batch(uint32_t n_tokens) const {
    return pimpl->selective_batch(n_tokens);
}

bool llama_moe_cache::hot_set_scratch_owned(size_t size) {
    return pimpl->set_scratch_owned(size);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

ggml_tensor * llama_moe_cache::get_scratch_experts(const ggml_tensor * w) const {
    return pimpl->get_scratch_experts(w);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    if (cpu_part && pimpl->can_selective_prefill(il, selected_experts->ne[1])) {
        const bool has_hot = pimpl->can_selective_hot(il);
        bool ops_ok = true;
        for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
            if (w == nullptr) {
                continue;
            }
            ggml_tensor * scr_experts = pimpl->get_scratch_experts(w);
            ggml_tensor * hot_experts = has_hot ? pimpl->get_experts(w) : nullptr;
            if (scr_experts == nullptr || (has_hot && hot_experts == nullptr)) {
                ops_ok = false;
                break;
            }
            ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
            ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
            ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, scr_experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
            if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, scr_experts, b, selected_experts, w_s, x_s)) ||
                    (has_hot && !ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, hot_experts, b, selected_experts, w_s, x_s)))) {
                ops_ok = false;
                break;
            }
        }
        if (ops_ok) {
            ggml_tensor * ids = selected_experts;
            if (!ggml_is_contiguous(ids)) {
                ids = ggml_cont(ctx0, ids);
            }
            ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

            ggml_tensor * trigger_map = has_hot ? pimpl->layers[il].sel_hot_map : pimpl->layers[il].sel_nohot_map;
            ggml_tensor * slots = ggml_get_rows(ctx0, trigger_map, ids);
            ggml_tensor * scratch_slots = ggml_get_rows(ctx0, pimpl->layers[il].scratch_map, ids);
            if (ggml_backend_supports_op(pimpl->backend(il), slots) &&
                    ggml_backend_supports_op(pimpl->backend(il), scratch_slots)) {
                ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
                g.cb(slots, has_hot ? "ffn_moe_slots" : "ffn_moe_sel_trigger", il);

                pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
                if (has_hot) {
                    pimpl->groups[pimpl->layers[il].ig].looked_up = true;
                }
                // expand Split B trigger first so copy() #1 plans and kicks off async scratch H2D before CPU Split C
                ggml_build_forward_expand(g.gf, slots);

                ggml_tensor * cpu_ids = ggml_get_rows(ctx0, pimpl->layers[il].cpu_map, ids);
                cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);

                ggml_backend_sched_set_tensor_backend(g.sched, scratch_slots, pimpl->backend(il));
                g.cb(scratch_slots, "ffn_moe_scratch_slots", il);
                scratch_slots = ggml_reshape_2d(ctx0, scratch_slots, selected_experts->ne[0], selected_experts->ne[1]);

                return {
                    il,
                    has_hot ? ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]) : nullptr,
                    scratch_slots,
                    cpu_ids,
                };
            }
        }
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
    pimpl->groups[pimpl->layers[il].ig].looked_up = true;

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), nullptr, cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    if (lookup.scratch_slots != nullptr) {
        // 3-way selective hybrid prefill:
        //   Split B (GPU): hot bank (if active) + moe_side (shared expert), while async scratch H2D runs on swap_backend
        //   Split C (CPU): light misses concurrently with async scratch H2D
        //   Split D (GPU): wait swap_ev, compute heavy misses from scratch bank, merge all branches
        ggml_tensor * e_hot = nullptr;
        if (lookup.slots != nullptr) {
            e_hot = build(cur, selected_experts, lookup.slots, LLAMA_MOE_CACHE_BANK_HOT, user_data);
            ggml_build_forward_expand(g.gf, e_hot);
        }
        for (ggml_tensor * t : g.moe_side) {
            ggml_build_forward_expand(g.gf, t);
        }

        GGML_ASSERT(lookup.cpu_ids != nullptr);
        ggml_tensor * e_cpu = build(cur, selected_experts, lookup.cpu_ids, LLAMA_MOE_CACHE_BANK_HOST, user_data);
        ggml_build_forward_expand(g.gf, e_cpu);

        ggml_build_forward_expand(g.gf, lookup.scratch_slots);
        ggml_tensor * e_scr = build(cur, selected_experts, lookup.scratch_slots, LLAMA_MOE_CACHE_BANK_SCRATCH, user_data);
        ggml_build_forward_expand(g.gf, e_scr);

        ggml_tensor * e_gpu   = e_hot != nullptr ? ggml_add(g.ctx0, e_hot, e_scr) : e_scr;
        ggml_tensor * experts = ggml_add(g.ctx0, e_gpu, e_cpu);
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
        return experts;
    }

    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, LLAMA_MOE_CACHE_BANK_HOT, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        // and the other device work of the layer and the prefetch of the next layer's weights, in the same split
        for (ggml_tensor * t : g.moe_side) {
            ggml_build_forward_expand(g.gf, t);
        }
        static const int32_t prefetch_min_misses = [] {
            const char * env = getenv("LLAMA_PREFETCH_MIN_MISSES");
            return env && *env ? std::max(0, atoi(env)) : 2;
        }();
        static const size_t prefetch_bytes_per_miss = [] {
            const char * env = getenv("LLAMA_PREFETCH_MIB_PER_MISS");
            const double mib = env && *env ? std::max(0.0, atof(env)) : 30.0;
            return (size_t) (mib * 1024.0 * 1024.0);
        }();
        const int32_t valid_limit = pimpl->use_neg_id
            ? INT32_MAX
            : pimpl->groups[pimpl->layers[lookup.il].ig].n_slots;
        ggml_tensor * dep = experts;
        size_t cum = 0;
        if (selected_experts->ne[1] <= 16) {
            for (const auto & [w, n] : g.moe_prefetch) {
                if (prefetch_min_misses > 0) {
                    dep = ggml_prefetch_if(g.ctx0, w, dep, n, lookup.slots, cum, prefetch_bytes_per_miss, prefetch_min_misses, valid_limit);
                } else {
                    dep = ggml_prefetch(g.ctx0, w, dep, n);
                }
                ggml_build_forward_expand(g.gf, dep);
                cum += n;
            }
        }
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, LLAMA_MOE_CACHE_BANK_HOST, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (pimpl->reader && !pimpl->pins.has(w)) {
        pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
        return true;
    }
    static const bool pin_offload = [] {
        const char * env = getenv("LLAMA_HOT_PIN");
        return env == nullptr || atoi(env) != 0;
    }();
    if (pimpl->reserve != nullptr && pin_offload && !pimpl->pins.has(w)) {
        const size_t chunk_max = 8u << 20;
        const uint8_t * src = (const uint8_t *) w->data + offset;
        for (size_t done = 0; done < size; ) {
            const size_t n = std::min(chunk_max, size - done);
            pimpl->hot_uploads.push_back({ dst, offset + done, src + done, n });
            done += n;
        }
        return true;
    }
    return false;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->reader->upload(backend, pimpl->uploads);
        pimpl->uploads.clear();
    }
    if (!pimpl->hot_uploads.empty()) {
        pimpl->upload_pinned(backend, pimpl->hot_uploads, /*count_refill=*/false);
        pimpl->hot_uploads.clear();
    }
}

size_t llama_moe_cache::stage_tensor(ggml_backend_t copy_backend, const ggml_tensor * w, ggml_tensor * dst, const void * host_src) {
    return pimpl->stage_tensor(copy_backend, w, dst, host_src);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}
