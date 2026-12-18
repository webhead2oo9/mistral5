#include "kv_lru.h"
#include "cuda_util.h"

#include <algorithm>
#include <stdexcept>

namespace mistral5 {

namespace {

__global__ void lru_begin_epoch_kernel(uint32_t* __restrict__ d_epoch_layer,
                                       int32_t*  __restrict__ d_n_misses)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *d_epoch_layer = (*d_epoch_layer) + 1u;
        *d_n_misses = 0;
    }
}

__global__ void lru_probe_single_kernel(int32_t*  __restrict__ key_to_slot,
                                        uint32_t* __restrict__ slot_epoch,
                                        const uint32_t* __restrict__ d_epoch_layer,
                                        int32_t*  __restrict__ d_n_misses,
                                        int32_t*  __restrict__ d_miss_keys,
                                        uint64_t* __restrict__ d_stats,
                                        const int32_t* __restrict__ sel_pos,
                                        const int32_t* __restrict__ d_pos,
                                        int dsa_topk, int max_misses)
{
    const int t      = blockIdx.y;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_keys = (*d_pos) + t + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel  = use_sparse ? dsa_topk : n_keys;
    if (idx >= n_sel) return;

    const int32_t k = use_sparse ? sel_pos[(size_t)t * dsa_topk + idx] : idx;
    const uint32_t ep = *d_epoch_layer;
    const uint32_t active = __activemask();
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(active) - 1;

    bool is_hit  = false;
    bool is_miss = false;
    const int32_t s = key_to_slot[k];
    if (s >= 0) {
        slot_epoch[s] = ep;
        is_hit = true;
    } else {
        // Claim miss once even if multiple tokens in a T=2..4 verify pass select the same key!
        int32_t prev = atomicCAS(&key_to_slot[k], -1, -2);
        if (prev == -1) {
            int32_t m = atomicAdd(d_n_misses, 1);
            if (m < max_misses) d_miss_keys[m] = k;
            is_miss = true;
        } else if (prev >= 0) {
            slot_epoch[prev] = ep;
            is_hit = true;
        }
    }
    const uint32_t hit_mask  = __ballot_sync(active, is_hit);
    const uint32_t miss_mask = __ballot_sync(active, is_miss);
    if (lane == leader) {
        int nh = __popc(hit_mask);
        int nm = __popc(miss_mask);
        if (nh) atomicAdd((unsigned long long*)&d_stats[0], (unsigned long long)nh);
        if (nm) atomicAdd((unsigned long long*)&d_stats[1], (unsigned long long)nm);
    }
}

__global__ void lru_probe_batch_kernel(int32_t*  __restrict__ key_to_slot,
                                       uint32_t* __restrict__ slot_epoch,
                                       const uint32_t* __restrict__ d_epoch_layer,
                                       int32_t*  __restrict__ d_n_misses,
                                       int32_t*  __restrict__ d_miss_keys,
                                       uint64_t* __restrict__ d_stats,
                                       const int32_t* __restrict__ sel_pos,
                                       const int32_t* __restrict__ d_slots,
                                       const int32_t* __restrict__ d_pos_batch,
                                       int max_ctx, int dsa_topk, int max_misses)
{
    const int b      = blockIdx.y;
    const int idx    = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_keys = d_pos_batch[b] + 1;
    const bool use_sparse = (n_keys > dsa_topk);
    const int n_sel  = use_sparse ? dsa_topk : n_keys;
    if (idx >= n_sel) return;

    const int sl = d_slots[b];
    const int tok_pos = use_sparse ? sel_pos[(size_t)b * dsa_topk + idx] : idx;
    const int32_t k = sl * max_ctx + tok_pos;
    const uint32_t ep = *d_epoch_layer;
    const uint32_t active = __activemask();
    const int lane = threadIdx.x & 31;
    const int leader = __ffs(active) - 1;

    bool is_hit  = false;
    bool is_miss = false;
    const int32_t s = key_to_slot[k];
    if (s >= 0) {
        slot_epoch[s] = ep;
        is_hit = true;
    } else {
        int32_t prev = atomicCAS(&key_to_slot[k], -1, -2);
        if (prev == -1) {
            int32_t m = atomicAdd(d_n_misses, 1);
            if (m < max_misses) d_miss_keys[m] = k;
            is_miss = true;
        } else if (prev >= 0) {
            slot_epoch[prev] = ep;
            is_hit = true;
        }
    }
    const uint32_t hit_mask  = __ballot_sync(active, is_hit);
    const uint32_t miss_mask = __ballot_sync(active, is_miss);
    if (lane == leader) {
        int nh = __popc(hit_mask);
        int nm = __popc(miss_mask);
        if (nh) atomicAdd((unsigned long long*)&d_stats[0], (unsigned long long)nh);
        if (nm) atomicAdd((unsigned long long*)&d_stats[1], (unsigned long long)nm);
    }
}

// Single-block parallel 2-pass Clock-LRU eviction & slot assignment:
// Pass 0 evicts empty slots (-1) or cold slots untouched in current AND previous step (age >= 2).
// Pass 1 falls back to any slot untouched in the current batch (slot_epoch != ep).
// Every thread in a 256-wide sweep tests a distinct candidate slot (safe even when lru_cap < 256!).
__global__ void lru_evict_assign_kernel(int32_t*  __restrict__ key_to_slot,
                                        int32_t*  __restrict__ slot_to_key,
                                        uint32_t* __restrict__ slot_epoch,
                                        const uint32_t* __restrict__ d_epoch_layer,
                                        uint32_t* __restrict__ d_hand_layer,
                                        const int32_t* __restrict__ d_n_misses,
                                        const int32_t* __restrict__ d_miss_keys,
                                        int32_t*  __restrict__ d_miss_slots,
                                        int lru_cap, int max_misses)
{
    const int n_misses = min(*d_n_misses, max_misses);
    if (n_misses <= 0) return;

    const int tid = threadIdx.x;
    const uint32_t ep = *d_epoch_layer;
    const uint32_t start_hand = *d_hand_layer;

    __shared__ int s_assigned;
    __shared__ int s_scanned;
    if (tid == 0) {
        s_assigned = 0;
        s_scanned  = 0;
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        if (s_assigned >= n_misses) break;
        for (int off = 0; off < lru_cap; off += blockDim.x) {
            if (s_assigned >= n_misses) break;
            const bool in_range = (off + tid < lru_cap);
            uint32_t cand = 0;
            int32_t old_k = -1;
            bool ok = false;
            if (in_range) {
                cand = (start_hand + (uint32_t)(off + tid)) % (uint32_t)lru_cap;
                old_k = slot_to_key[cand];
                if (old_k < 0) {
                    ok = true;
                } else {
                    const uint32_t se = slot_epoch[cand];
                    if (pass == 0) ok = ((uint32_t)(ep - se) >= 2u);
                    else           ok = (se != ep);
                }
            }
            if (ok) {
                int m = atomicAdd(&s_assigned, 1);
                if (m < n_misses) {
                    const int32_t new_k = d_miss_keys[m];
                    if (old_k >= 0) key_to_slot[old_k] = -1;
                    slot_to_key[cand]  = new_k;
                    slot_epoch[cand]   = ep;
                    key_to_slot[new_k] = (int32_t)cand;
                    d_miss_slots[m]    = (int32_t)cand;
                }
            }
            if (tid == 0) {
                s_scanned = min(lru_cap, off + blockDim.x);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        *d_hand_layer = (start_hand + (uint32_t)s_scanned) % (uint32_t)lru_cap;
    }
}

// Coalesced 128-bit zero-copy PCIe 4.0 miss fill: 1 warp per missed token (544 bytes for head_dim=256).
__global__ void lru_fill_misses_kernel(const int8_t*  __restrict__ host_k_q8,
                                       const __half*  __restrict__ host_k_sc,
                                       const int8_t*  __restrict__ host_v_q8,
                                       const __half*  __restrict__ host_v_sc,
                                       int8_t*        __restrict__ lru_k_q8,
                                       __half*        __restrict__ lru_k_sc,
                                       int8_t*        __restrict__ lru_v_q8,
                                       __half*        __restrict__ lru_v_sc,
                                       const int32_t* __restrict__ d_n_misses,
                                       const int32_t* __restrict__ d_miss_keys,
                                       const int32_t* __restrict__ d_miss_slots,
                                       int head_dim, int max_misses)
{
    const int n_misses = min(*d_n_misses, max_misses);
    if (n_misses <= 0) return;

    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int total_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane        = threadIdx.x & 31;
    const int n_u4        = head_dim >> 4; // 4 (hd=64), 8 (hd=128), 16 (hd=256)
    const int nb_hd       = head_dim >> 5; // 2, 4, or 8

    for (int m = warp_global; m < n_misses; m += total_warps) {
        const int32_t k = d_miss_keys[m];
        const int32_t s = d_miss_slots[m];
        const uint4* src_k = reinterpret_cast<const uint4*>(host_k_q8 + (size_t)k * head_dim);
        const uint4* src_v = reinterpret_cast<const uint4*>(host_v_q8 + (size_t)k * head_dim);
        uint4*       dst_k = reinterpret_cast<uint4*>(lru_k_q8 + (size_t)s * head_dim);
        uint4*       dst_v = reinterpret_cast<uint4*>(lru_v_q8 + (size_t)s * head_dim);
        for (int i = lane; i < n_u4; i += 32) {
            dst_k[i] = src_k[i];
            dst_v[i] = src_v[i];
        }
        if (lane < nb_hd) {
            lru_k_sc[(size_t)s * nb_hd + lane] = host_k_sc[(size_t)k * nb_hd + lane];
            lru_v_sc[(size_t)s * nb_hd + lane] = host_v_sc[(size_t)k * nb_hd + lane];
        }
    }
}

__global__ void lru_invalidate_slot_kernel(int32_t*  __restrict__ slot_to_key,
                                           uint32_t* __restrict__ slot_epoch,
                                           int lru_cap, int key_beg, int key_end)
{
    const int layer = blockIdx.y;
    const int c     = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= lru_cap) return;
    const size_t idx = (size_t)layer * lru_cap + c;
    const int32_t k  = slot_to_key[idx];
    if (k >= key_beg && k < key_end) {
        slot_to_key[idx] = -1;
        slot_epoch[idx]  = 0;
    }
}

} // namespace

int PagedKvLru::compute_lru_cap(int n_slots, int max_ctx, int dsa_topk, int max_batch_t, int override_slots) {
    const int num_keys = n_slots * max_ctx;
    const int min_safe = std::min(num_keys, std::max(1, std::min(n_slots, max_batch_t)) * dsa_topk * 2);
    if (override_slots > 0) {
        return std::min(num_keys, std::max(min_safe, override_slots));
    }
    // Default: 4x full concurrent top-k working set (e.g. 32K/layer for 4x256K = 136 MiB total,
    // 131K/layer for 16x256K = 544 MiB total across all 8 SDSA layers!).
    const int target = std::max(min_safe, n_slots * dsa_topk * 4);
    const int cap    = std::min(131072, target);
    return std::min(num_keys, std::max(min_safe, cap));
}

size_t PagedKvLru::estimate_vram_bytes(int n_attn, int n_slots, int max_ctx, int head_dim, int dsa_topk,
                                       int max_batch_t, int override_slots)
{
    if (n_attn <= 0) return 0;
    const int num_keys   = n_slots * max_ctx;
    const int lru_cap    = compute_lru_cap(n_slots, max_ctx, dsa_topk, max_batch_t, override_slots);
    const int nb_hd      = head_dim / 32;
    const size_t per_tok = 2ULL * head_dim * sizeof(int8_t) + 2ULL * nb_hd * sizeof(__half);
    const size_t payload = (size_t)n_attn * lru_cap * per_tok;
    const size_t dir     = (size_t)n_attn * num_keys * sizeof(int32_t);
    const size_t rev     = (size_t)n_attn * lru_cap * (sizeof(int32_t) + sizeof(uint32_t));
    const size_t scratch = (size_t)max_batch_t * dsa_topk * 2ULL * sizeof(int32_t) + 4096ULL;
    return payload + dir + rev + scratch;
}

size_t PagedKvLru::estimate_host_bytes(int n_attn, int n_slots, int max_ctx, int head_dim) {
    if (n_attn <= 0) return 0;
    const int nb_hd = head_dim / 32;
    const size_t per_tok = 2ULL * head_dim * sizeof(int8_t) + 2ULL * nb_hd * sizeof(__half);
    return (size_t)n_attn * n_slots * max_ctx * per_tok;
}

void PagedKvLru::init(int n_attn, int n_slots, int max_ctx, int head_dim, int dsa_topk,
                      int max_batch_t, int override_slots)
{
    free_all();
    if (n_attn <= 0) return;

    n_attn_     = n_attn;
    n_slots_    = n_slots;
    max_ctx_    = max_ctx;
    num_keys_   = n_slots * max_ctx;
    lru_cap_    = compute_lru_cap(n_slots, max_ctx, dsa_topk, max_batch_t, override_slots);
    head_dim_   = head_dim;
    nb_hd_      = head_dim / 32;
    max_misses_ = std::max(1, max_batch_t * dsa_topk);
    vram_bytes_ = estimate_vram_bytes(n_attn, n_slots, max_ctx, head_dim, dsa_topk, max_batch_t, override_slots);
    host_bytes_ = estimate_host_bytes(n_attn, n_slots, max_ctx, head_dim);

    try {
        CUDA_CHECK(cudaSetDevice(0));
        const size_t total_host_toks = (size_t)n_attn_ * num_keys_;
        const unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable;
        CUDA_CHECK(cudaHostAlloc(&h_k_q8_, total_host_toks * head_dim_ * sizeof(int8_t), flags));
        CUDA_CHECK(cudaHostAlloc(&h_k_sc_, total_host_toks * nb_hd_    * sizeof(__half), flags));
        CUDA_CHECK(cudaHostAlloc(&h_v_q8_, total_host_toks * head_dim_ * sizeof(int8_t), flags));
        CUDA_CHECK(cudaHostAlloc(&h_v_sc_, total_host_toks * nb_hd_    * sizeof(__half), flags));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_host_k_q8_, h_k_q8_, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_host_k_sc_, h_k_sc_, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_host_v_q8_, h_v_q8_, 0));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_host_v_sc_, h_v_sc_, 0));

        const size_t total_lru_toks = (size_t)n_attn_ * lru_cap_;
        CUDA_CHECK(cudaMalloc(&d_lru_k_q8_, total_lru_toks * head_dim_ * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_lru_k_sc_, total_lru_toks * nb_hd_    * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_lru_v_q8_, total_lru_toks * head_dim_ * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_lru_v_sc_, total_lru_toks * nb_hd_    * sizeof(__half)));

        CUDA_CHECK(cudaMalloc(&d_key_to_slot_, (size_t)n_attn_ * num_keys_ * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_to_key_, (size_t)n_attn_ * lru_cap_  * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_epoch_,  (size_t)n_attn_ * lru_cap_  * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_epoch_,       (size_t)n_attn_ * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_hand_,        (size_t)n_attn_ * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_misses_,    sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_miss_keys_,   (size_t)max_misses_ * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_miss_slots_,  (size_t)max_misses_ * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_stats_,       2 * sizeof(uint64_t)));

        active_ = true;
        invalidate_all(nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
    } catch (...) {
        free_all();
        throw;
    }
}

void PagedKvLru::free_all() noexcept {
    cudaSetDevice(0);
    if (d_lru_k_q8_)    { cudaFree(d_lru_k_q8_);    d_lru_k_q8_    = nullptr; }
    if (d_lru_k_sc_)    { cudaFree(d_lru_k_sc_);    d_lru_k_sc_    = nullptr; }
    if (d_lru_v_q8_)    { cudaFree(d_lru_v_q8_);    d_lru_v_q8_    = nullptr; }
    if (d_lru_v_sc_)    { cudaFree(d_lru_v_sc_);    d_lru_v_sc_    = nullptr; }
    if (d_key_to_slot_) { cudaFree(d_key_to_slot_); d_key_to_slot_ = nullptr; }
    if (d_slot_to_key_) { cudaFree(d_slot_to_key_); d_slot_to_key_ = nullptr; }
    if (d_slot_epoch_)  { cudaFree(d_slot_epoch_);  d_slot_epoch_  = nullptr; }
    if (d_epoch_)       { cudaFree(d_epoch_);       d_epoch_       = nullptr; }
    if (d_hand_)        { cudaFree(d_hand_);        d_hand_        = nullptr; }
    if (d_n_misses_)    { cudaFree(d_n_misses_);    d_n_misses_    = nullptr; }
    if (d_miss_keys_)   { cudaFree(d_miss_keys_);   d_miss_keys_   = nullptr; }
    if (d_miss_slots_)  { cudaFree(d_miss_slots_);  d_miss_slots_  = nullptr; }
    if (d_stats_)       { cudaFree(d_stats_);       d_stats_       = nullptr; }
    if (h_k_q8_)        { cudaFreeHost(h_k_q8_);    h_k_q8_        = nullptr; }
    if (h_k_sc_)        { cudaFreeHost(h_k_sc_);    h_k_sc_        = nullptr; }
    if (h_v_q8_)        { cudaFreeHost(h_v_q8_);    h_v_q8_        = nullptr; }
    if (h_v_sc_)        { cudaFreeHost(h_v_sc_);    h_v_sc_        = nullptr; }
    d_host_k_q8_ = nullptr; d_host_k_sc_ = nullptr; d_host_v_q8_ = nullptr; d_host_v_sc_ = nullptr;
    active_ = false;
    vram_bytes_ = 0;
    host_bytes_ = 0;
}

void PagedKvLru::invalidate_all(cudaStream_t s) {
    if (!active_) return;
    CUDA_CHECK(cudaMemsetAsync(d_key_to_slot_, 0xFF, (size_t)n_attn_ * num_keys_ * sizeof(int32_t), s));
    CUDA_CHECK(cudaMemsetAsync(d_slot_to_key_, 0xFF, (size_t)n_attn_ * lru_cap_  * sizeof(int32_t), s));
    CUDA_CHECK(cudaMemsetAsync(d_slot_epoch_,  0,    (size_t)n_attn_ * lru_cap_  * sizeof(uint32_t), s));
    CUDA_CHECK(cudaMemsetAsync(d_epoch_,       0,    (size_t)n_attn_ * sizeof(uint32_t), s));
    CUDA_CHECK(cudaMemsetAsync(d_hand_,        0,    (size_t)n_attn_ * sizeof(uint32_t), s));
    CUDA_CHECK(cudaMemsetAsync(d_stats_,       0,    2 * sizeof(uint64_t), s));
}

void PagedKvLru::invalidate_slot(int slot, cudaStream_t s) {
    if (!active_ || slot < 0 || slot >= n_slots_) return;
    for (int l = 0; l < n_attn_; ++l) {
        int32_t* dir_sl = d_key_to_slot_ + (size_t)l * num_keys_ + (size_t)slot * max_ctx_;
        CUDA_CHECK(cudaMemsetAsync(dir_sl, 0xFF, (size_t)max_ctx_ * sizeof(int32_t), s));
    }
    dim3 g((lru_cap_ + 255) / 256, n_attn_);
    lru_invalidate_slot_kernel<<<g, 256, 0, s>>>(
        d_slot_to_key_, d_slot_epoch_, lru_cap_, slot * max_ctx_, (slot + 1) * max_ctx_);
}

void PagedKvLru::access_and_fill_single(int layer, const int32_t* d_sel_pos, const int32_t* d_pos,
                                        int dsa_topk, int T, cudaStream_t s)
{
    int32_t*  dir  = d_key_to_slot_ + (size_t)layer * num_keys_;
    int32_t*  rev  = d_slot_to_key_ + (size_t)layer * lru_cap_;
    uint32_t* ep_a = d_slot_epoch_  + (size_t)layer * lru_cap_;

    lru_begin_epoch_kernel<<<1, 1, 0, s>>>(d_epoch_ + layer, d_n_misses_);
    dim3 gp((dsa_topk + 255) / 256, T);
    lru_probe_single_kernel<<<gp, 256, 0, s>>>(
        dir, ep_a, d_epoch_ + layer, d_n_misses_, d_miss_keys_, d_stats_,
        d_sel_pos, d_pos, dsa_topk, max_misses_);
    lru_evict_assign_kernel<<<1, 256, 0, s>>>(
        dir, rev, ep_a, d_epoch_ + layer, d_hand_ + layer,
        d_n_misses_, d_miss_keys_, d_miss_slots_, lru_cap_, max_misses_);

    const int fill_blocks = std::min(256, (T * dsa_topk + 3) / 4);
    lru_fill_misses_kernel<<<std::max(1, fill_blocks), 128, 0, s>>>(
        d_host_k_q8_ + (size_t)layer * num_keys_ * head_dim_,
        d_host_k_sc_ + (size_t)layer * num_keys_ * nb_hd_,
        d_host_v_q8_ + (size_t)layer * num_keys_ * head_dim_,
        d_host_v_sc_ + (size_t)layer * num_keys_ * nb_hd_,
        d_lru_k_q8_  + (size_t)layer * lru_cap_  * head_dim_,
        d_lru_k_sc_  + (size_t)layer * lru_cap_  * nb_hd_,
        d_lru_v_q8_  + (size_t)layer * lru_cap_  * head_dim_,
        d_lru_v_sc_  + (size_t)layer * lru_cap_  * nb_hd_,
        d_n_misses_, d_miss_keys_, d_miss_slots_, head_dim_, max_misses_);
}

void PagedKvLru::access_and_fill_batch(int layer, const int32_t* d_sel_pos,
                                       const int32_t* d_slots, const int32_t* d_pos_batch,
                                       int dsa_topk, int B, cudaStream_t s)
{
    int32_t*  dir  = d_key_to_slot_ + (size_t)layer * num_keys_;
    int32_t*  rev  = d_slot_to_key_ + (size_t)layer * lru_cap_;
    uint32_t* ep_a = d_slot_epoch_  + (size_t)layer * lru_cap_;

    lru_begin_epoch_kernel<<<1, 1, 0, s>>>(d_epoch_ + layer, d_n_misses_);
    dim3 gp((dsa_topk + 255) / 256, B);
    lru_probe_batch_kernel<<<gp, 256, 0, s>>>(
        dir, ep_a, d_epoch_ + layer, d_n_misses_, d_miss_keys_, d_stats_,
        d_sel_pos, d_slots, d_pos_batch, max_ctx_, dsa_topk, max_misses_);
    lru_evict_assign_kernel<<<1, 256, 0, s>>>(
        dir, rev, ep_a, d_epoch_ + layer, d_hand_ + layer,
        d_n_misses_, d_miss_keys_, d_miss_slots_, lru_cap_, max_misses_);

    const int fill_blocks = std::min(256, (B * dsa_topk + 3) / 4);
    lru_fill_misses_kernel<<<std::max(1, fill_blocks), 128, 0, s>>>(
        d_host_k_q8_ + (size_t)layer * num_keys_ * head_dim_,
        d_host_k_sc_ + (size_t)layer * num_keys_ * nb_hd_,
        d_host_v_q8_ + (size_t)layer * num_keys_ * head_dim_,
        d_host_v_sc_ + (size_t)layer * num_keys_ * nb_hd_,
        d_lru_k_q8_  + (size_t)layer * lru_cap_  * head_dim_,
        d_lru_k_sc_  + (size_t)layer * lru_cap_  * nb_hd_,
        d_lru_v_q8_  + (size_t)layer * lru_cap_  * head_dim_,
        d_lru_v_sc_  + (size_t)layer * lru_cap_  * nb_hd_,
        d_n_misses_, d_miss_keys_, d_miss_slots_, head_dim_, max_misses_);
}

void PagedKvLru::get_stats(uint64_t& hits, uint64_t& misses) const {
    if (!active_ || !d_stats_) { hits = 0; misses = 0; return; }
    uint64_t tmp[2] = {0, 0};
    cudaSetDevice(0);
    cudaMemcpy(tmp, d_stats_, 2 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    hits = tmp[0];
    misses = tmp[1];
}

void PagedKvLru::reset_stats() {
    if (!active_ || !d_stats_) return;
    cudaSetDevice(0);
    cudaMemset(d_stats_, 0, 2 * sizeof(uint64_t));
}

} // namespace mistral5
