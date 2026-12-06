#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// ggml_backend_host_buffer_alias of the backend registry (see ggml_backend_vk_host_buffer_alias)
using llama_moe_cache_host_buffer_alias_t = ggml_backend_buffer_t (*)(ggml_backend_dev_t dev, ggml_backend_buffer_t host_buffer);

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
    int32_t empty    = 0; // slot of the experts that are not cached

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

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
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
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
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

    // remove slot s from its list
    void unlink(int32_t s) {
        const int from = list_of[s];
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
        prev[s]    = -1;
        next[s]    = -1;
        list_of[s] = -1;
    }

    // append slot s at the most recently used end of list c
    void link(int32_t s, int c) {
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c]    = s;
        list_of[s] = c;
    }

    // reserved slots: out of the lists, empty, a graph fetches experts of one layer into them (see commit)
    int32_t n_reserved = 0;

    // reserve a slot for layer il, evicting its expert: -1 if fewer than n_expert slots would remain in the lists,
    // so that plan() always finds victims for the distinct experts of a batch
    int32_t reserve(int32_t il) {
        if (n_slots - n_reserved <= n_expert) {
            return -1;
        }
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        const int32_t s = victim(il);
        if (key_of[s] >= 0) {
            slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            n_filled--;
        }
        key_of[s] = -1;
        unlink(s);
        n_reserved++;
        return s;
    }

    // after a graph selected ids in layer il and fetched the n_pairs (expert, slot) pairs that were not cached:
    // uses the selected experts as plan() does, and caches the fetched experts that went to reserved slots
    // returns the hits
    size_t commit(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, const int32_t * pairs, int32_t n_pairs) {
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
        int32_t * slots = slot_map[il];
        size_t n_hit = 0;
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            }
        }
        for (int32_t k = 0; k < n_pairs; ++k) {
            const int32_t e = pairs[2*k];
            const int32_t s = pairs[2*k + 1];
            if (s < 0 || s >= n_slots) {
                continue; // a scratch slot: the expert is not cached
            }
            GGML_ASSERT(e >= 0 && e < n_expert && key_of[s] == -1 && list_of[s] == -1);
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            link(s, class_of(key));
            n_filled++;
            n_reserved--;
        }
        clock[il] += n_tokens;
        return n_hit;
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
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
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
        if (uniq.size() > (size_t) (n_slots - n_reserved)) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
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
        clock[il] += n_tokens;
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

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // direct reads: one row per direct layer, in the device buffer, and their mirrors in pinned host memory
        llama_moe_cache_host_buffer_alias_t alias_fn = nullptr;
        int32_t n_direct = 0;
        // I32 [2*n_expert + n_free_row, n_direct]: the slot of each expert (-1 if not cached), the expert if not cached (-1 if cached),
        // then the free slots for MOE_FETCH
        ggml_tensor * maps    = nullptr;
        ggml_tensor * ids_out = nullptr; // I32 [ids_row, n_direct]: the MOE_FETCH result or the selected experts of the last graph
        ggml_backend_buffer_ptr host_buf;
        std::vector<int32_t> host_vec;   // if there is no pinned host buffer type
        int32_t * maps_host = nullptr;
        int32_t * ids_host  = nullptr;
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
        int32_t n_scratch = 0; // slots after the cache and zero slots, MOE_FETCH puts the experts it cannot cache there
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        int32_t direct_row = -1;            // row of the layer in the direct maps of its device, -1 if its experts are not read directly
        bool fetch = false;                 // direct reads use MOE_FETCH: the experts are 16-byte aligned
        std::vector<int32_t> reserved;      // reserved slots of the LRU, MOE_FETCH caches the next misses there
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
        ggml_tensor * host_dev = nullptr; // the host experts as a device tensor over the same memory, for direct reads
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t direct = 0; // misses the device read from host memory, then cached
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    // direct reads are used for up to this many tokens, larger batches stop at each layer to upload the misses
    // (the matvec kernels read each expert once, the matmul kernels of larger batches can read it more than once)
    static constexpr int64_t direct_max_tokens = 8;

    // the layers of the last graph that read experts directly: before_compute of the next graph caches the experts they used
    std::vector<llama_moe_cache_direct> pending;
    bool maps_dirty = true; // the LRU changed since the direct maps were uploaded
    int32_t n_reserve = 4;  // reserved slots per layer for MOE_FETCH, LLAMA_MOE_CACHE_RESERVE
    int64_t n_free_row = 0; // free slots given to MOE_FETCH: the reserved ones, the scratch ones, then -1
    static constexpr int64_t ids_row = 4*64 + 1; // the MOE_FETCH result of up to 64 selections (the direct path writes the ids)
    ggml_context_ptr ctx_alias;
    std::vector<ggml_backend_buffer_ptr> alias_bufs;
    std::map<std::pair<ggml_backend_buffer_t, int32_t>, ggml_backend_buffer_t> alias_of; // (host buffer, device) -> alias, nullptr if it failed
    int64_t n_expert_maps = 0;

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
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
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

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + g.n_scratch + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + g.n_scratch + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // direct reads: the host experts must be in pinned memory that the device can map, with no separate scales
        // with 16-byte aligned experts, MOE_FETCH copies the misses into the cache, else the matmuls read them from host memory
        // LLAMA_MOE_CACHE_DIRECT=0 disables them
        const char * env_direct  = getenv("LLAMA_MOE_CACHE_DIRECT");
        const char * env_reserve = getenv("LLAMA_MOE_CACHE_RESERVE");
        n_reserve = env_reserve != nullptr ? std::max(0, atoi(env_reserve)) : 4;
        if (!no_alloc && (env_direct == nullptr || atoi(env_direct) != 0)) {
            bool unpinned = false;
            for (group & g : groups) {
                device & d = devices[g.id];
                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
                d.alias_fn = (llama_moe_cache_host_buffer_alias_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_host_buffer_alias");
                if (d.alias_fn == nullptr || host_buft == nullptr) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    std::vector<llama_moe_cache_scales> scales;
                    const auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                    bool ok    = experts.size() <= 3;
                    bool fetch = n_reserve > 0;
                    for (size_t ip = 0; ip < experts.size(); ++ip) {
                        unpinned = unpinned || ggml_backend_buffer_get_type(experts[ip]->buffer) != host_buft;
                        ok = ok && ggml_backend_buffer_get_type(experts[ip]->buffer) == host_buft && ggml_is_contiguous(experts[ip]) &&
                            scales[ip][LLAMA_MOE_CACHE_SCALE_WEIGHT] == nullptr && scales[ip][LLAMA_MOE_CACHE_SCALE_INPUT] == nullptr;
                        fetch = fetch && experts[ip]->nb[2] % 16 == 0;
                    }
                    if (ok) {
                        layers[il].direct_row = d.n_direct++;
                        layers[il].fetch      = fetch;
                        n_expert_maps = std::max<int64_t>(n_expert_maps, g.ref[0]->ne[2]);
                        if (fetch) {
                            g.n_scratch = (int32_t) std::min<int64_t>(64, 3*n_expert_used);
                        }
                    }
                }
                n_free_row = std::max<int64_t>(n_free_row, n_reserve + g.n_scratch);
            }
            if (unpinned) {
                LLAMA_LOG_INFO("%s: host experts outside pinned memory are uploaded at each layer, --load-mode none puts them in pinned memory "
                    "so that the device reads them directly\n", __func__);
            }
        }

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
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }

        for (size_t id = 0; id < devices.size(); ++id) {
            n_tensors[id] += devices[id].n_direct > 0 ? 2 : 0;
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
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + g.n_scratch + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + g.n_scratch + 1);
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
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero + g.n_scratch, bank->nb[1], bank->nb[2], 0);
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
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero + g.n_scratch, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero + g.n_scratch, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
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

        for (device & d : devices) {
            if (d.n_direct > 0) {
                d.maps    = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I32, 2*n_expert_maps + n_free_row, d.n_direct);
                d.ids_out = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I32, ids_row, d.n_direct);
                ggml_set_name(d.maps,    "moe_cache.direct_maps");
                ggml_set_name(d.ids_out, "moe_cache.direct_ids");
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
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

            init_direct(init_ctx);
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
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // direct reads: the device tensors over the host experts, and the pinned mirrors of the maps
    template <typename F>
    void init_direct(F && init_ctx) {
        size_t n_alias = 0;
        for (const layer & l : layers) {
            n_alias += l.direct_row >= 0 ? l.experts.size() : 0;
        }
        if (n_alias == 0) {
            return;
        }
        ctx_alias = init_ctx(n_alias);

        int32_t n_layers = 0;
        for (layer & l : layers) {
            if (l.direct_row < 0) {
                continue;
            }
            const group & g = groups[l.ig];
            device & d = devices[g.id];
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            std::vector<ggml_tensor *> host_dev;
            for (ggml_tensor * w : l.experts) {
                const auto key = std::make_pair(w->buffer, g.id);
                auto it = alias_of.find(key);
                if (it == alias_of.end()) {
                    ggml_backend_buffer_t alias = d.alias_fn(dev, w->buffer);
                    if (alias != nullptr) {
                        ggml_backend_buffer_set_usage(alias, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        alias_bufs.emplace_back(alias);
                    }
                    it = alias_of.emplace(key, alias).first;
                }
                if (it->second == nullptr) {
                    break;
                }
                ggml_tensor * t = ggml_new_tensor(ctx_alias.get(), w->type, GGML_MAX_DIMS, w->ne);
                GGML_ASSERT(t->nb[1] == w->nb[1] && t->nb[2] == w->nb[2]);
                const size_t offs = (const uint8_t *) w->data - (const uint8_t *) ggml_backend_buffer_get_base(w->buffer);
                if (ggml_backend_tensor_alloc(it->second, t, (uint8_t *) ggml_backend_buffer_get_base(it->second) + offs) != GGML_STATUS_SUCCESS) {
                    break;
                }
                ggml_format_name(t, "moe_direct.%s", w->name);
                host_dev.push_back(t);
            }
            if (host_dev.size() != l.experts.size()) {
                LLAMA_LOG_WARN("%s: the device cannot map the host experts of layer %d, they are uploaded on a miss\n", __func__, (int) (&l - layers.data()));
                l.direct_row = -1; // its row of the maps stays unused
                continue;
            }
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                bindings.at(l.experts[ip]).host_dev = host_dev[ip];
            }
            n_layers++;
        }

        for (device & d : devices) {
            if (d.n_direct == 0) {
                continue;
            }
            const size_t size_maps = ggml_nbytes(d.maps);
            const size_t size      = size_maps + ggml_nbytes(d.ids_out);
            ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(d.backend));
            d.host_buf.reset(host_buft != nullptr ? ggml_backend_buft_alloc_buffer(host_buft, size) : nullptr);
            int32_t * base;
            if (d.host_buf) {
                base = (int32_t *) ggml_backend_buffer_get_base(d.host_buf.get());
            } else {
                d.host_vec.resize(size/sizeof(int32_t));
                base = d.host_vec.data();
            }
            d.maps_host = base;
            d.ids_host  = base + size_maps/sizeof(int32_t);
            for (int64_t r = 0; r < d.maps->ne[1]; ++r) {
                int32_t * m = d.maps_host + r*d.maps->ne[0];
                for (int64_t e = 0; e < n_expert_maps; ++e) {
                    m[e]                 = -1;
                    m[n_expert_maps + e] = (int32_t) e;
                }
                std::fill(m + 2*n_expert_maps, m + d.maps->ne[0], -1);
            }
        }
        maps_dirty = true;

        if (n_layers > 0) {
            int n_fetch = 0;
            for (const layer & l : layers) {
                n_fetch += l.direct_row >= 0 && l.fetch ? 1 : 0;
            }
            LLAMA_LOG_INFO("%s: %d layers read their uncached experts directly from host memory for up to %d tokens, %d of them fetch them into the cache (%d reserved slots per layer)\n",
                __func__, n_layers, (int) direct_max_tokens, n_fetch, n_reserve);
        }
    }

    // whether the experts of layer il are read directly for a ubatch of n_tokens tokens that selects n_used experts each
    bool use_direct(int32_t il, int64_t n_tokens, int64_t n_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || layers[il].direct_row < 0) {
            return false;
        }
        return n_tokens > 0 && n_tokens <= direct_max_tokens && n_used <= n_expert_used;
    }

    // the experts of w on the device over host memory, nullptr if w is not read directly
    ggml_tensor * get_host_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.host_dev : nullptr;
    }

    // upload the experts of fills to their slots, consecutive experts going to consecutive slots are uploaded together
    size_t upload_fills(ggml_backend_t backend, const layer & l, const group & g) {
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                ggml_backend_tensor_set_async(backend, bank, (const uint8_t *) w->data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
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
        return bytes;
    }

    void before_compute(const std::vector<llama_moe_cache_direct> & direct) {
        // the last graph read the uncached experts directly: cache the experts it used, as the copy callback would have at each layer
        // the device is idle meanwhile: no graph reads the slots being filled, the next graph reads the new slots
        if (!pending.empty()) {
            for (device & d : devices) {
                if (d.n_direct > 0) {
                    ggml_backend_synchronize(d.backend);
                    ggml_backend_tensor_get(d.ids_out, d.ids_host, 0, ggml_nbytes(d.ids_out));
                }
            }
            for (const auto & rec : pending) {
                layer & l = layers[rec.il];
                group & g = groups[l.ig];
                const device & d = devices[g.id];
                const int32_t * row = d.ids_host + (size_t) l.direct_row*d.ids_out->ne[0];
                const int32_t * sel = rec.fetch ? row + rec.n_ids : row;
                const int32_t n_used = rec.n_ids/rec.n_tokens;
                if (trace != nullptr) {
                    ids.assign(sel, sel + rec.n_ids);
                    write_trace(rec.il, n_used);
                }
                stats & st = rec.n_ids <= 8*n_expert_used ? stats_small : stats_large;
                if (rec.fetch) {
                    // MOE_FETCH copied the misses: the ones in reserved slots are now cached
                    const int32_t   m     = row[2*rec.n_ids];
                    const int32_t * pairs = row + 2*rec.n_ids + 1;
                    GGML_ASSERT(m >= 0 && m <= rec.n_ids);
                    st.hits += g.lru.commit(rec.il, sel, rec.n_ids, rec.n_tokens, pairs, m);
                    size_t bytes = 0;
                    for (const ggml_tensor * w : l.experts) {
                        bytes += w->nb[2];
                    }
                    for (int32_t k = 0; k < m; ++k) {
                        auto it = std::find(l.reserved.begin(), l.reserved.end(), pairs[2*k + 1]);
                        if (it != l.reserved.end()) {
                            l.reserved.erase(it);
                        }
                    }
                    st.misses += m;
                    st.direct += m;
                    st.bytes  += m*bytes;
                    continue;
                }
                size_t n_hit = 0;
                if (!g.lru.plan(rec.il, sel, rec.n_ids, rec.n_tokens, n_used, 0, [](size_t) { return (size_t) 0; }, fills, cpu, n_hit)) {
                    continue; // more distinct experts than slots: they stay uncached
                }
                const size_t bytes = upload_fills(d.backend, l, g);
                st.hits   += n_hit;
                st.misses += fills.size();
                st.direct += fills.size();
                st.bytes  += bytes;
            }
            pending.clear();
            maps_dirty = true;
        }

        // the slot maps of the direct layers for this graph, with the reserved slots of MOE_FETCH, refilled from the LRU
        if (maps_dirty && !direct.empty()) {
            for (device & d : devices) {
                if (d.n_direct == 0) {
                    continue;
                }
                ggml_backend_synchronize(d.backend); // the last upload of the maps may still read them
                for (layer & l : layers) {
                    if (l.direct_row < 0 || &devices[groups[l.ig].id] != &d) {
                        continue;
                    }
                    group & g = groups[l.ig];
                    const int32_t il = (int32_t) (&l - layers.data());
                    while (l.fetch && (int32_t) l.reserved.size() < n_reserve) {
                        const int32_t s = g.lru.reserve(il);
                        if (s < 0) {
                            break;
                        }
                        l.reserved.push_back(s);
                    }
                    const int32_t * slots = g.lru.slot_map[il];
                    int32_t * m = d.maps_host + (size_t) l.direct_row*d.maps->ne[0];
                    for (int64_t e = 0; e < g.ref[0]->ne[2]; ++e) {
                        const bool cached = slots[e] < g.n_slots;
                        m[e]                 = cached ? slots[e] : -1;
                        m[n_expert_maps + e] = cached ? -1 : (int32_t) e;
                    }
                    // the free slots: the reserved ones, then the scratch ones, then -1
                    int32_t * f = m + 2*n_expert_maps;
                    int64_t k = 0;
                    for (int32_t s : l.reserved) {
                        f[k++] = s;
                    }
                    for (int32_t s = 0; s < g.n_scratch; ++s) {
                        f[k++] = g.n_slots + n_zero + s;
                    }
                    std::fill(f + k, f + n_free_row, -1);
                }
                ggml_backend_tensor_set_async(d.backend, d.maps, d.maps_host, 0, ggml_nbytes(d.maps));
            }
            maps_dirty = false;
        }

        pending = direct;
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
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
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
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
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

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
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

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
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

        // upload the missing experts
        const size_t bytes = upload_fills(backend, l, g);
        maps_dirty = true;

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU, %zu read from host memory), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, st.direct, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

ggml_tensor * llama_moe_cache::get_host_experts(ggml_tensor * w) const {
    ggml_tensor * res = pimpl->get_host_experts(w);
    return res != nullptr ? res : w;
}

void llama_moe_cache::before_compute(const std::vector<llama_moe_cache_direct> & direct) {
    pimpl->before_compute(direct);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    // direct reads: the cached experts from their slots, the others from host memory over the bus, with no stop at the layer
    // they need the same conditions as the CPU part: both parts build the experts with ids of -1 for the other part
    if (cpu_part && pimpl->use_direct(il, selected_experts->ne[1], selected_experts->ne[0])) {
        const llama_moe_cache_lookup res = build_lookup_direct(g, layer, selected_experts);
        if (res.slots != nullptr) {
            return res;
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

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

llama_moe_cache_lookup llama_moe_cache::build_lookup_direct(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;
    const auto & l = pimpl->layers[il];
    const auto & d = pimpl->devices[pimpl->groups[l.ig].id];

    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * cached   = pimpl->get_experts(w);
        ggml_tensor * host_dev = pimpl->get_host_experts(w);
        if (cached == nullptr || host_dev == nullptr) {
            return {};
        }
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, cached->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(d.backend, ggml_mul_mat_id(ctx0, cached, b, selected_experts)) ||
            !ggml_backend_supports_op(d.backend, ggml_mul_mat_id(ctx0, host_dev, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    const int64_t n_ids = ggml_nelements(ids);
    const auto & grp = pimpl->groups[l.ig];

    // MOE_FETCH copies the uncached experts from host memory into reserved (else scratch) slots, then all experts are read from the cache
    if (l.fetch && n_ids <= grp.n_scratch) {
        const size_t esize = ggml_element_size(d.maps);
        const size_t row   = (size_t) l.direct_row*d.maps->nb[1];
        ggml_tensor * map  = ggml_view_1d(ctx0, d.maps, pimpl->n_expert_maps, row);
        ggml_tensor * free_slots = ggml_view_1d(ctx0, d.maps, pimpl->n_free_row, row + 2*pimpl->n_expert_maps*esize);
        ggml_tensor * srcs[3];
        ggml_tensor * dsts[3];
        const int n = (int) l.experts.size();
        for (int i = 0; i < n; ++i) {
            srcs[i] = pimpl->get_host_experts(l.experts[i]);
            dsts[i] = grp.banks[i];
        }
        ggml_tensor * out = ggml_moe_fetch(ctx0, ids, map, free_slots, srcs, dsts, n);
        if (ggml_backend_supports_op(d.backend, out)) {
            g.cb(out, "ffn_moe_fetch", il);
            ggml_tensor * slots = ggml_view_1d(ctx0, out, n_ids, 0);

            // keep the result for before_compute of the next graph, which caches the fetched experts
            ggml_tensor * keep = ggml_cpy(ctx0, out, ggml_view_1d(ctx0, d.ids_out, ggml_nelements(out), (size_t) l.direct_row*d.ids_out->nb[1]));
            ggml_build_forward_expand(g.gf, keep);
            g.res->moe_direct.push_back({ il, (int32_t) n_ids, (int32_t) selected_experts->ne[1], true });

            pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

            return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), nullptr, false };
        }
    }

    // the slots of the selected experts, -1 if not cached, and the experts not cached, -1 for the others: ids of -1 compute zero
    const int64_t n_expert = pimpl->n_expert_maps;
    const size_t  esize    = ggml_element_size(d.maps);
    const size_t  row      = (size_t) l.direct_row*d.maps->nb[1];
    ggml_tensor * slot_map = ggml_view_2d(ctx0, d.maps, 1, n_expert, esize, row);
    ggml_tensor * miss_map = ggml_view_2d(ctx0, d.maps, 1, n_expert, esize, row + n_expert*esize);
    ggml_tensor * slots    = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    ggml_tensor * misses   = ggml_get_rows(ctx0, miss_map, ids);
    if (!ggml_backend_supports_op(d.backend, slots)) {
        return {};
    }
    g.cb(slots,  "ffn_moe_slots",  il);
    g.cb(misses, "ffn_moe_misses", il);

    // keep the selected experts for before_compute of the next graph, which caches them
    ggml_tensor * keep = ggml_cpy(ctx0, ids, ggml_view_1d(ctx0, d.ids_out, ggml_nelements(ids), (size_t) l.direct_row*d.ids_out->nb[1]));
    ggml_build_forward_expand(g.gf, keep);
    g.res->moe_direct.push_back({ il, (int32_t) ggml_nelements(ids), (int32_t) selected_experts->ne[1], false });

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    return { il,
        ggml_reshape_2d(ctx0, slots,  selected_experts->ne[0], selected_experts->ne[1]),
        ggml_reshape_2d(ctx0, misses, selected_experts->ne[0], selected_experts->ne[1]),
        true };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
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
    return res;
}
