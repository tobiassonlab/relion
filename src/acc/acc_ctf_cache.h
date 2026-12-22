// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef ACC_CTF_CACHE_H_
#define ACC_CTF_CACHE_H_

#include "src/acc/acc_ctf_cache_key.h"
#include "src/acc/settings.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>

namespace acc_ctf_cache {

using acc_ctf_cache_key::Key;
using acc_ctf_cache_key::Scope;
using acc_ctf_cache_key::max_keys;
using acc_ctf_cache_key::max_payload_bytes;

struct KeyHash
{
    size_t operator()(const Key &k) const noexcept
    {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (size_t i = 0; i < k.size(); i++)
        {
            uint64_t x = k[i];
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct Stats
{
    std::array<uint64_t, size_t(Scope::count)> calls{};
    uint64_t hits = 0, inserted = 0, raced = 0, key_cap = 0, byte_cap = 0;
    uint64_t allocation = 0, different_size = 0, compared = 0, mismatches = 0;
    uint64_t evicted = 0, evicted_bytes = 0, generations = 0;
};

// Bounded, job-local store of immutable CTF coefficient arrays.
//
// Uses 64 cache-line-aligned hash-striped shards (or 1 shard when RELION_VDAM_PIPE_OPT=0),
// cross-shard stale-generation eviction with atomic global-cap reservation, and
// between-iteration low-hit-rate auto-bypass for per-particle-defocus datasets.
class Store
{
    static constexpr size_t kMaxShards = 64;

    struct Entry
    {
        std::shared_ptr<const unsigned char[]> data;
        size_t bytes;
        uint64_t used;
    };

    struct alignas(64) Shard
    {
        std::unordered_map<Key, Entry, KeyHash> entries;
        std::mutex mutex;
        uint64_t oldest = 0;
    };

    const bool verify;
    const size_t shard_mask;
    const bool allow_bypass;
    mutable Stats s_cache;
    std::array<Shard, kMaxShards> shards;
    std::atomic<size_t> total_payload{0};
    std::atomic<size_t> total_keys{0};
    std::atomic<uint64_t> generation{0};
    std::atomic<uint64_t> gen_eligible{0};
    std::atomic<uint64_t> gen_hits{0};
    std::atomic<bool> bypassed{false};

    // Atomic stats counters (avoid any global mutex on the hot path)
    std::array<std::atomic<uint64_t>, size_t(Scope::count)> stat_calls{};
    std::atomic<uint64_t> stat_hits{0}, stat_inserted{0}, stat_raced{0}, stat_key_cap{0}, stat_byte_cap{0};
    std::atomic<uint64_t> stat_allocation{0}, stat_different_size{0}, stat_compared{0}, stat_mismatches{0};
    std::atomic<uint64_t> stat_evicted{0}, stat_evicted_bytes{0};

    // Atomically reserve (1 key, bytes payload) without overshooting global caps.
    bool try_reserve(size_t bytes, bool &hit_key_cap)
    {
        hit_key_cap = false;
        if (bytes > max_payload_bytes)
            return false;
        size_t k = total_keys.load(std::memory_order_relaxed);
        while (true)
        {
            if (k >= max_keys)
            {
                hit_key_cap = true;
                return false;
            }
            if (total_keys.compare_exchange_weak(k, k + 1, std::memory_order_acq_rel, std::memory_order_relaxed))
                break;
        }
        size_t p = total_payload.load(std::memory_order_relaxed);
        while (true)
        {
            if (bytes > max_payload_bytes - p)
            {
                total_keys.fetch_sub(1, std::memory_order_release);
                return false;
            }
            if (total_payload.compare_exchange_weak(p, p + bytes, std::memory_order_acq_rel, std::memory_order_relaxed))
                return true;
        }
    }

    // Evict stale entries (< cur_gen) from a single locked shard until reservation succeeds or none remain.
    bool evict_locked_shard(Shard &sh, size_t bytes, uint64_t cur_gen, bool &hit_key_cap)
    {
        for (; sh.oldest < cur_gen; ++sh.oldest)
        {
            for (auto it = sh.entries.begin(); it != sh.entries.end();)
            {
                if (it->second.used != sh.oldest) { ++it; continue; }
                const size_t eb = it->second.bytes;
                it = sh.entries.erase(it);
                total_payload.fetch_sub(eb, std::memory_order_release);
                total_keys.fetch_sub(1, std::memory_order_release);
                stat_evicted.fetch_add(1, std::memory_order_relaxed);
                stat_evicted_bytes.fetch_add(eb, std::memory_order_relaxed);
                if (try_reserve(bytes, hit_key_cap))
                    return true;
            }
        }
        return false;
    }

    // Caller holds shards[shard_idx].mutex. Reserve room, evicting stale entries from this
    // shard first and then opportunistically from other shards via try_to_lock (deadlock-free).
    bool reserve_or_evict(size_t shard_idx, size_t bytes, uint64_t cur_gen, bool &hit_key_cap)
    {
        if (try_reserve(bytes, hit_key_cap))
            return true;
        if (bytes > max_payload_bytes || cur_gen == 0)
            return false;
        if (evict_locked_shard(shards[shard_idx], bytes, cur_gen, hit_key_cap))
            return true;
        const size_t n_shards = shard_mask + 1;
        for (size_t off = 1; off < n_shards; off++)
        {
            Shard &other = shards[(shard_idx + off) & shard_mask];
            std::unique_lock<std::mutex> olk(other.mutex, std::try_to_lock);
            if (!olk.owns_lock())
                continue;
            if (evict_locked_shard(other, bytes, cur_gen, hit_key_cap))
                return true;
        }
        return try_reserve(bytes, hit_key_cap);
    }

public:
    explicit Store(bool verify = false)
        : verify(verify),
          shard_mask((getVdamPipeOptMode() > 0) ? (kMaxShards - 1) : 0),
          allow_bypass(!verify && getVdamPipeOptMode() > 0)
    {
        for (size_t i = 0; i < stat_calls.size(); i++)
            stat_calls[i].store(0, std::memory_order_relaxed);
    }

    // Inspect only after workers have joined.
    size_t payload_bytes() const { return total_payload.load(std::memory_order_acquire); }
    size_t size() const { return total_keys.load(std::memory_order_acquire); }
    const Stats &stats() const
    {
        for (size_t i = 0; i < stat_calls.size(); i++)
            s_cache.calls[i] = stat_calls[i].load(std::memory_order_relaxed);
        s_cache.hits = stat_hits.load(std::memory_order_relaxed);
        s_cache.inserted = stat_inserted.load(std::memory_order_relaxed);
        s_cache.raced = stat_raced.load(std::memory_order_relaxed);
        s_cache.key_cap = stat_key_cap.load(std::memory_order_relaxed);
        s_cache.byte_cap = stat_byte_cap.load(std::memory_order_relaxed);
        s_cache.allocation = stat_allocation.load(std::memory_order_relaxed);
        s_cache.different_size = stat_different_size.load(std::memory_order_relaxed);
        s_cache.compared = stat_compared.load(std::memory_order_relaxed);
        s_cache.mismatches = stat_mismatches.load(std::memory_order_relaxed);
        s_cache.evicted = stat_evicted.load(std::memory_order_relaxed);
        s_cache.evicted_bytes = stat_evicted_bytes.load(std::memory_order_relaxed);
        s_cache.generations = generation.load(std::memory_order_relaxed);
        return s_cache;
    }

    // Controlling thread, between expectations, after workers have joined.
    void end_expectation()
    {
        const uint64_t prev_gen = generation.fetch_add(1, std::memory_order_acq_rel);
        const uint64_t el = gen_eligible.exchange(0, std::memory_order_relaxed);
        const uint64_t ht = gen_hits.exchange(0, std::memory_order_relaxed);
        // Evaluate auto-bypass only after at least one full warm generation (>= 1)
        // and >= 2*max_keys lookups so shuffled multi-thousand-micrograph datasets never
        // trip false-positive bypass during iter 1 warmup.
        if (allow_bypass && !bypassed.load(std::memory_order_relaxed) &&
            prev_gen >= 1 && el >= static_cast<uint64_t>(max_keys) * 2ULL && ht * 10ULL < el)
        {
            bypassed.store(true, std::memory_order_release);
            // Release all cached entries so RAM is reclaimed immediately when bypassed
            const size_t n_shards = shard_mask + 1;
            for (size_t i = 0; i < n_shards; i++)
            {
                std::lock_guard<std::mutex> lk(shards[i].mutex);
                shards[i].entries.clear();
                shards[i].oldest = prev_gen + 1;
            }
            total_keys.store(0, std::memory_order_release);
            total_payload.store(0, std::memory_order_release);
        }
    }

    void exclude(Scope scope)
    {
        stat_calls[size_t(scope)].fetch_add(1, std::memory_order_relaxed);
    }

    template<class Producer>
    void fill(const Key &key, void *out, size_t bytes, Producer produce)
    {
        if (allow_bypass && bypassed.load(std::memory_order_acquire))
        {
            stat_calls[size_t(Scope::eligible)].fetch_add(1, std::memory_order_relaxed);
            produce();
            return;
        }

        const uint64_t cur_gen = generation.load(std::memory_order_acquire);
        const size_t shard_idx = (shard_mask == 0) ? 0 : (KeyHash{}(key) & shard_mask);
        Shard &sh = shards[shard_idx];

        stat_calls[size_t(Scope::eligible)].fetch_add(1, std::memory_order_relaxed);
        gen_eligible.fetch_add(1, std::memory_order_relaxed);

        std::shared_ptr<const unsigned char[]> hit;
        {
            const std::lock_guard<std::mutex> lock(sh.mutex);
            const auto it = sh.entries.find(key);
            if (it != sh.entries.end() && it->second.bytes == bytes)
            {
                hit = it->second.data;
                it->second.used = cur_gen;
                if (!verify) stat_hits.fetch_add(1, std::memory_order_relaxed);
                gen_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (hit)
        {
            if (verify)
            {
                produce();
                const bool mismatch = std::memcmp(out, hit.get(), bytes) != 0;
                stat_hits.fetch_add(1, std::memory_order_relaxed);
                stat_compared.fetch_add(1, std::memory_order_relaxed);
                if (mismatch) stat_mismatches.fetch_add(1, std::memory_order_relaxed);
            }
            else
            {
                std::memcpy(out, hit.get(), bytes);
            }
            return;
        }

        produce();
        std::shared_ptr<unsigned char[]> copy;
        try
        {
            copy.reset(new unsigned char[bytes]);
            std::memcpy(copy.get(), out, bytes);
        }
        catch (const std::bad_alloc &)
        {
            stat_allocation.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const std::lock_guard<std::mutex> lock(sh.mutex);
        auto it = sh.entries.find(key);
        if (it != sh.entries.end())
        {
            if (it->second.bytes == bytes) stat_raced.fetch_add(1, std::memory_order_relaxed);
            else stat_different_size.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        bool hit_key_cap = false;
        if (!reserve_or_evict(shard_idx, bytes, cur_gen, hit_key_cap))
        {
            if (hit_key_cap) stat_key_cap.fetch_add(1, std::memory_order_relaxed);
            else stat_byte_cap.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        try
        {
            sh.entries.emplace(key, Entry{std::move(copy), bytes, cur_gen});
            stat_inserted.fetch_add(1, std::memory_order_relaxed);
        }
        catch (const std::bad_alloc &)
        {
            total_payload.fetch_sub(bytes, std::memory_order_release);
            total_keys.fetch_sub(1, std::memory_order_release);
            stat_allocation.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

} // namespace acc_ctf_cache
#endif
