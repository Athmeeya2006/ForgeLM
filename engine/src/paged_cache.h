// Paged KV-cache (Phase 7, PagedAttention style). K/V live in fixed-size blocks
// drawn from a shared pool; each sequence keeps a block table mapping logical
// positions to physical blocks. This lets many sequences share one pool without
// each pre-reserving the full context, and is the substrate for continuous
// batching. Our own code.
#pragma once
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace flm {

// One physical block stores K and V for `tokens_per_block` positions across ALL
// layers: layout [block, layer, slot, C]. Pool is a flat float array + free list.
class PagedKVPool {
public:
    PagedKVPool(int n_layer, int n_embd, int tokens_per_block, int n_blocks)
        : n_layer_(n_layer), C_(n_embd), tpb_(tokens_per_block), n_blocks_(n_blocks),
          k_((size_t)n_blocks * n_layer * tokens_per_block * n_embd),
          v_((size_t)n_blocks * n_layer * tokens_per_block * n_embd) {
        free_.reserve(n_blocks);
        for (int b = n_blocks - 1; b >= 0; --b) free_.push_back(b);
    }

    int tokens_per_block() const { return tpb_; }
    int free_count() const { return (int)free_.size(); }

    int alloc() {
        if (free_.empty()) throw std::runtime_error("PagedKVPool: out of blocks");
        int b = free_.back(); free_.pop_back(); return b;
    }
    void release(int b) { free_.push_back(b); }

    float* k_at(int block, int layer, int slot) {
        return k_.data() + (((size_t)block * n_layer_ + layer) * tpb_ + slot) * C_;
    }
    float* v_at(int block, int layer, int slot) {
        return v_.data() + (((size_t)block * n_layer_ + layer) * tpb_ + slot) * C_;
    }
    const float* k_at(int block, int layer, int slot) const {
        return k_.data() + (((size_t)block * n_layer_ + layer) * tpb_ + slot) * C_;
    }
    const float* v_at(int block, int layer, int slot) const {
        return v_.data() + (((size_t)block * n_layer_ + layer) * tpb_ + slot) * C_;
    }

private:
    int n_layer_, C_, tpb_, n_blocks_;
    std::vector<float> k_, v_;
    std::vector<int> free_;
};

// A sequence's view into the pool: which physical blocks hold its positions.
struct PagedSequence {
    std::vector<int> block_table;  // logical block i -> physical block id
    int len = 0;                   // positions currently cached

    // physical (block, slot) for a logical position
    int phys_block(int pos, int tpb) const { return block_table[pos / tpb]; }
    int slot(int pos, int tpb) const { return pos % tpb; }

    // ensure a block exists to hold position `pos`; allocate from pool if needed
    void ensure(int pos, PagedKVPool& pool) {
        while ((int)block_table.size() * pool.tokens_per_block() <= pos)
            block_table.push_back(pool.alloc());
    }
    void free_all(PagedKVPool& pool) {
        for (int b : block_table) pool.release(b);
        block_table.clear();
        len = 0;
    }
};

}  // namespace flm
