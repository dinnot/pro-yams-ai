#pragma once
// ---------------------------------------------------------------------------
// CachingDpBackend — exact memoisation around any DPDistilledBackend.
//
// Every DP query is a pure function of its arguments, so caching the returned
// value keyed on the full argument tuple changes nothing about decisions; it
// only avoids re-running the distilled MLP / quantised lookups for repeats
// (the same column state is queried for many afterstates and turns).
//
// Memory is bounded: once `max_entries` values are stored the cache is cleared
// and refilled (simple and allocation-stable; queries are highly local, so a
// full LRU buys little). Thread-safe via one mutex (gRPC handlers may share a
// backend). `enabled = false` turns it into a pure profiler: counts calls,
// distinct keys and inner time without caching.
// ---------------------------------------------------------------------------
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include "solver/dp_tables.h"

class CachingDpBackend : public DPDistilledBackend {
public:
    struct Stats {
        std::array<uint64_t, 6> calls{}, misses{};
        double inner_seconds = 0.0;
        uint64_t clears = 0;
        size_t entries = 0;
    };

    CachingDpBackend(std::unique_ptr<DPDistilledBackend> inner, bool enabled = true,
                     size_t max_entries = 1u << 18)
        : inner_(std::move(inner)), enabled_(enabled), max_entries_(max_entries) {}

    float upper_prob(Variant v, const int8_t Sc[6], int T, int R) const override {
        return query(0, v, Sc, 6, T, R, [&] { return inner_->upper_prob(v, Sc, T, R); });
    }
    float upper_ev(Variant v, const int8_t Sc[6], int T, int current_sum) const override {
        return query(1, v, Sc, 6, T, current_sum, [&] { return inner_->upper_ev(v, Sc, T, current_sum); });
    }
    float middle_prob(Variant v, const int8_t Sc[3], int T) const override {
        return query(2, v, Sc, 3, T, 0, [&] { return inner_->middle_prob(v, Sc, T); });
    }
    float middle_ev(Variant v, const int8_t Sc[3], int T) const override {
        return query(3, v, Sc, 3, T, 0, [&] { return inner_->middle_ev(v, Sc, T); });
    }
    float lower_prob(Variant v, const int8_t Sc[5], int T) const override {
        return query(4, v, Sc, 5, T, 0, [&] { return inner_->lower_prob(v, Sc, T); });
    }
    float lower_ev(Variant v, const int8_t Sc[5], int T) const override {
        return query(5, v, Sc, 5, T, 0, [&] { return inner_->lower_ev(v, Sc, T); });
    }

    Stats stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        Stats s = stats_;
        s.entries = cache_.size() + (enabled_ ? 0 : seen_.size());
        return s;
    }
    void reset_stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        stats_ = Stats{};
        seen_.clear();
    }
    DPDistilledBackend* inner() const { return inner_.get(); }

private:
    // Key: method(3 bits) | variant(3) | T(7) | extra(8, R or current_sum) | Sc bytes (<=6).
    struct Key {
        uint64_t hi = 0, lo = 0;
        bool operator==(const Key& o) const { return hi == o.hi && lo == o.lo; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            return std::hash<uint64_t>()(k.hi * 0x9e3779b97f4a7c15ULL ^ k.lo);
        }
    };

    template <typename F>
    float query(int method, Variant v, const int8_t* sc, int n, int T, int extra, F&& compute) const {
        Key k;
        k.hi = (static_cast<uint64_t>(method) << 56) | (static_cast<uint64_t>(static_cast<int>(v)) << 48) |
               (static_cast<uint64_t>(T & 0xffff) << 32) | static_cast<uint32_t>(extra);
        uint64_t lo = 0;
        std::memcpy(&lo, sc, static_cast<size_t>(n));
        k.lo = lo;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++stats_.calls[method];
            if (enabled_) {
                auto it = cache_.find(k);
                if (it != cache_.end()) return it->second;
            } else if (seen_.insert(k).second) {
                ++stats_.misses[method];
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const float value = compute();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.inner_seconds += dt;
        if (enabled_) {
            ++stats_.misses[method];
            if (cache_.size() >= max_entries_) { cache_.clear(); ++stats_.clears; }
            cache_.emplace(k, value);
        }
        return value;
    }

    std::unique_ptr<DPDistilledBackend> inner_;
    bool enabled_;
    size_t max_entries_;
    mutable std::mutex mutex_;
    mutable std::unordered_map<Key, float, KeyHash> cache_;
    mutable std::unordered_set<Key, KeyHash> seen_;
    mutable Stats stats_;
};
