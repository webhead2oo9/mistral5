#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mistral5 {

// Token-granularity GPU-native Clock-LRU KV Cache (inspired by MiniMax MFlashKV PureLRU).
//
// Full block-32 Q8_0 K+V backing store lives in mapped-pinned host DDR5 RAM (zero-copy GPU accessible
// over PCIe 4.0 x16), while a compact hot VRAM pool per SDSA layer caches the active DSA Top-K tokens.
// All probe, eviction, and zero-copy miss-fill kernels use fixed launch geometry and device-side
// counters, making them 100% compatible with static CUDA Graphs (zero host sync!).
class PagedKvLru {
public:
    PagedKvLru() = default;
    ~PagedKvLru() { free_all(); }
    PagedKvLru(const PagedKvLru&) = delete;
    PagedKvLru& operator=(const PagedKvLru&) = delete;

    // Static byte estimators (called BEFORE GPU0 expert sizing so VRAM budget is exact!)
    static int compute_lru_cap(int n_slots, int max_ctx, int dsa_topk, int max_batch_t, int override_slots = 0);
    static size_t estimate_vram_bytes(int n_attn, int n_slots, int max_ctx, int head_dim, int dsa_topk,
                                      int max_batch_t, int override_slots = 0);
    static size_t estimate_host_bytes(int n_attn, int n_slots, int max_ctx, int head_dim);

    void init(int n_attn, int n_slots, int max_ctx, int head_dim, int dsa_topk,
              int max_batch_t, int override_slots = 0);
    void free_all() noexcept;

    bool active() const { return active_; }
    int  n_attn() const { return n_attn_; }
    int  n_slots() const { return n_slots_; }
    int  max_ctx() const { return max_ctx_; }
    int  lru_cap() const { return lru_cap_; }
    int  head_dim() const { return head_dim_; }
    size_t vram_bytes() const { return vram_bytes_; }
    size_t host_bytes() const { return host_bytes_; }

    // Clear all layers or a single logical sequence slot (invalidates directory + reverse map)
    void invalidate_all(cudaStream_t s);
    void invalidate_slot(int slot, cudaStream_t s);

    // CUDA-Graph-safe probe + Clock-LRU eviction + zero-copy PCIe miss fill for one SDSA layer:
    // - Single-slot / T=1..4 verify mode (slot 0, positions [*d_pos .. *d_pos + T - 1]):
    void access_and_fill_single(int layer, const int32_t* d_sel_pos, const int32_t* d_pos,
                                int dsa_topk, int T, cudaStream_t s);
    // - Continuous-batching mode (B independent slots d_slots[0..B-1], d_pos_batch[0..B-1]):
    void access_and_fill_batch(int layer, const int32_t* d_sel_pos,
                               const int32_t* d_slots, const int32_t* d_pos_batch,
                               int dsa_topk, int B, cudaStream_t s);

    // Host pointers for prefix-cache snapshots (layout: [n_attn, n_slots, max_ctx, dim])
    int8_t* host_k_q8(int layer, int slot) const {
        return h_k_q8_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * head_dim_;
    }
    __half* host_k_sc(int layer, int slot) const {
        return h_k_sc_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * nb_hd_;
    }
    int8_t* host_v_q8(int layer, int slot) const {
        return h_v_q8_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * head_dim_;
    }
    __half* host_v_sc(int layer, int slot) const {
        return h_v_sc_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * nb_hd_;
    }

    // Device-mapped host backing pointers (for direct store & prefill Q8 attention)
    int8_t* dev_host_k_q8(int layer, int slot) const {
        return d_host_k_q8_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * head_dim_;
    }
    __half* dev_host_k_sc(int layer, int slot) const {
        return d_host_k_sc_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * nb_hd_;
    }
    int8_t* dev_host_v_q8(int layer, int slot) const {
        return d_host_v_q8_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * head_dim_;
    }
    __half* dev_host_v_sc(int layer, int slot) const {
        return d_host_v_sc_ + ((size_t)layer * n_slots_ + slot) * max_ctx_ * nb_hd_;
    }

    // Stride between consecutive slots within one layer in the host backing store
    size_t host_slot_kv_stride() const { return (size_t)max_ctx_ * head_dim_; }
    size_t host_slot_sc_stride() const { return (size_t)max_ctx_ * nb_hd_; }

    // Per-layer VRAM PureLRU payload & directory pointers (for indirected SDSA decode attention)
    const int8_t*  lru_k_q8(int layer) const { return d_lru_k_q8_ + (size_t)layer * lru_cap_ * head_dim_; }
    const __half*  lru_k_sc(int layer) const { return d_lru_k_sc_ + (size_t)layer * lru_cap_ * nb_hd_; }
    const int8_t*  lru_v_q8(int layer) const { return d_lru_v_q8_ + (size_t)layer * lru_cap_ * head_dim_; }
    const __half*  lru_v_sc(int layer) const { return d_lru_v_sc_ + (size_t)layer * lru_cap_ * nb_hd_; }
    int32_t*       key_to_slot(int layer) const { return d_key_to_slot_ + (size_t)layer * num_keys_; }
    int32_t*       slot_to_key(int layer) const { return d_slot_to_key_ + (size_t)layer * lru_cap_; }
    uint32_t*      slot_epoch(int layer)  const { return d_slot_epoch_  + (size_t)layer * lru_cap_; }

    void get_stats(uint64_t& hits, uint64_t& misses) const;
    void reset_stats();

private:
    bool   active_     = false;
    int    n_attn_     = 0;
    int    n_slots_    = 0;
    int    max_ctx_    = 0;
    int    num_keys_   = 0; // n_slots * max_ctx
    int    lru_cap_    = 0;
    int    head_dim_   = 0;
    int    nb_hd_      = 0;
    int    max_misses_ = 0;
    size_t vram_bytes_ = 0;
    size_t host_bytes_ = 0;

    // Mapped-pinned host DDR5 backing store: [n_attn, n_slots, max_ctx, ...]
    int8_t* h_k_q8_ = nullptr;
    __half* h_k_sc_ = nullptr;
    int8_t* h_v_q8_ = nullptr;
    __half* h_v_sc_ = nullptr;

    int8_t* d_host_k_q8_ = nullptr;
    __half* d_host_k_sc_ = nullptr;
    int8_t* d_host_v_q8_ = nullptr;
    __half* d_host_v_sc_ = nullptr;

    // GPU0 VRAM PureLRU hot cache payloads: [n_attn, lru_cap, ...]
    int8_t* d_lru_k_q8_ = nullptr;
    __half* d_lru_k_sc_ = nullptr;
    int8_t* d_lru_v_q8_ = nullptr;
    __half* d_lru_v_sc_ = nullptr;

    // GPU0 VRAM PureLRU metadata
    int32_t*  d_key_to_slot_ = nullptr; // [n_attn, num_keys] (-1 absent, -2 pending miss, >=0 VRAM slot)
    int32_t*  d_slot_to_key_ = nullptr; // [n_attn, lru_cap]  (-1 free, >=0 resident logical key)
    uint32_t* d_slot_epoch_  = nullptr; // [n_attn, lru_cap]
    uint32_t* d_epoch_       = nullptr; // [n_attn]
    uint32_t* d_hand_        = nullptr; // [n_attn]
    int32_t*  d_n_misses_    = nullptr; // [1]
    int32_t*  d_miss_keys_   = nullptr; // [max_misses]
    int32_t*  d_miss_slots_  = nullptr; // [max_misses]
    uint64_t* d_stats_       = nullptr; // [2]: {hits, misses}
};

} // namespace mistral5
