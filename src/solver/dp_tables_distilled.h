#pragma once

#include <memory>
#include <string>

#include <torch/torch.h>

#include "solver/dp_tables.h"

// ---------------------------------------------------------------------------
// DistilledDpBackend — concrete DPDistilledBackend that evaluates pro-yams's
// distilled on-device DP artifacts (t1.dpml/t4.dpml MLPs for the upper
// section, mid.q8/low.q8 quantized tables, patches.bin exact overlay) on
// demand, on a caller-chosen torch::Device, using the exact model
// architecture / feature encoding / patch semantics implemented by
// pro-yams/tools/dp-distill/distill.py.
//
// Lives outside the libtorch-free `solver` library (see dp_tables.h) —
// link src/solver/dp_tables_distilled.cc only if you need this backend
// (e.g. a latency benchmark comparing it against the real dense tables).
//
// No caching between calls: every query re-runs a full MLP forward pass for
// its (T, variant, sc) row and reads one point off the resulting curve. This
// is the "worst case, no cleverness" cost -- a real deployment could memoize
// the curve per (T, variant, sc) within one decision for a straightforward
// speedup, but this class deliberately doesn't, to measure the on-demand
// cost honestly.
// ---------------------------------------------------------------------------
class DistilledDpBackend : public DPDistilledBackend {
public:
    // artifacts_dir must contain t1.dpml, t4.dpml, mid.q8, low.q8,
    // patches.bin (pro-yams's models/dp-features/ layout). Throws
    // std::runtime_error on any load/shape-mismatch failure.
    DistilledDpBackend(const std::string& artifacts_dir, torch::Device device);
    ~DistilledDpBackend() override;

    float upper_prob (Variant v, const int8_t Sc[6], int T, int R) const override;
    float upper_ev   (Variant v, const int8_t Sc[6], int T, int current_sum) const override;
    float middle_prob(Variant v, const int8_t Sc[3], int T) const override;
    float middle_ev  (Variant v, const int8_t Sc[3], int T) const override;
    float lower_prob (Variant v, const int8_t Sc[5], int T) const override;
    float lower_ev   (Variant v, const int8_t Sc[5], int T) const override;

    // Section variances from the optional variance artifacts (t5.dpml,
    // t5_patches.bin, var.q8 -- pro-yams tools/dp-distill/distill_var.py),
    // loaded when present in the artifacts directory.
    bool  supports_variance() const override;
    float upper_var (Variant v, const int8_t Sc[6], int T, int current_sum) const override;
    float middle_var(Variant v, const int8_t Sc[3], int T) const override;
    float lower_var (Variant v, const int8_t Sc[5], int T) const override;

    // Total bytes of the loaded artifacts (weights + patches + quantized
    // tables), for memory-footprint reporting. Does NOT include transient
    // per-query tensor allocations.
    size_t resident_bytes() const;

    // Exact memoisation of the upper-section MLP curves: one forward pass per
    // distinct (T, variant, column state) instead of one per query. Returns
    // bit-identical values (patches are still applied per point). `capacity`
    // curves per table (t1, t4); the cache is cleared when full. 0 disables
    // (the default, so latency benchmarks keep measuring the uncached cost).
    // ~0.4 KB (t1) and ~0.85 KB (t4) per cached curve.
    void set_curve_cache_capacity(size_t capacity);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
