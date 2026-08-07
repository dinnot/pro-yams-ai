#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "engine/board_state.h"

namespace endgame {

inline constexpr uint32_t kCorpusSchemaVersion = 1;
inline constexpr uint32_t kScoringFormatVersion = 1;
inline constexpr uint32_t kCorpusGameVariant1v1 = 1;

enum class TargetKind : uint8_t {
    kExact = 1,
    kPreserveBaseline = 2,
    // One-turn Bellman backup: 1 - PreRollExpectimax(V, next turn) for a named
    // teacher checkpoint. Structurally an exact-shell record -- same horizon
    // rules, same balancing, trained the same way -- but its value is only as
    // good as the teacher, where an exact label is true for the ruleset
    // forever. Kept distinct so the two can never be merged unnoticed
    // (doc 19, "Label provenance"): a corpus mixing teachers, or mixing a
    // teacher with truth, would fail silently and invisibly.
    kBackedUp = 3,
};

/// Records that live in the exact shells and are trained as such, whether their
/// value came from the solver or from a backup.
inline bool is_shell_target(TargetKind kind) {
    return kind == TargetKind::kExact || kind == TargetKind::kBackedUp;
}

enum class OriginKind : uint8_t {
    kOnPolicyRoot = 1,
    kImmediateCounterfactual = 2,
    kPreservation = 3,
};

enum class CorpusSplit : uint8_t {
    kTrain = 1,
    kValidation = 2,
};

struct CorpusRecord {
    BoardState board{};
    int8_t perspective_player = 0;
    uint16_t horizon = 0;
    double target = 0.5;
    TargetKind target_kind = TargetKind::kExact;
    uint64_t origin_game_id = 0;
    uint64_t root_id = 0;
    OriginKind origin_kind = OriginKind::kOnPolicyRoot;
    bool has_request = false;
    int8_t request_column = -1;
    int8_t request_row = -1;
    int8_t request_score = 0;
    CorpusSplit split = CorpusSplit::kTrain;
};

struct CorpusShardMetadata {
    uint32_t schema_version = kCorpusSchemaVersion;
    uint32_t game_variant = kCorpusGameVariant1v1;
    uint32_t scoring_format_version = kScoringFormatVersion;
    bool lucky_yams = true;
    uint16_t max_exact_horizon = 0;
};

struct CorpusShard {
    CorpusShardMetadata metadata;
    std::vector<CorpusRecord> records;
};

struct CorpusReadRequirements {
    std::optional<uint32_t> game_variant;
    std::optional<uint32_t> scoring_format_version;
    std::optional<bool> lucky_yams;
    std::optional<uint16_t> max_exact_horizon;
};

/// Validate record-level invariants and throw std::runtime_error on failure.
void validate_corpus_record(const CorpusRecord& record,
                            const CorpusShardMetadata& metadata);

/// Write a shard through a temporary file and atomically rename it into place.
/// Every field is encoded explicitly in little-endian order.
void write_corpus_shard(const std::string& path,
                        const CorpusShardMetadata& metadata,
                        const std::vector<CorpusRecord>& records);

/// Read and validate a complete shard. Optional requirements pin manifest-level
/// rules and versions at the call site.
CorpusShard read_corpus_shard(
    const std::string& path,
    const CorpusReadRequirements& requirements = {});

struct ShellBalance {
    uint16_t horizon = 0;
    size_t undecided = 0;
    size_t decided_before = 0;
    size_t decided_kept = 0;
};

/// Trim already-decided exact records so each shell reaches
/// `target_undecided_fraction`. A decided position's value is forced by
/// arithmetic on the board, and the baseline already predicts those to ~0.003
/// absolute error, so an unfiltered corpus spends most of its mass on examples
/// with no learnable signal. Some are kept deliberately: they are the only
/// anchor preventing drift on the part the network currently gets right.
///
/// Records are dropped in a deterministic stride over the caller's existing
/// order, so two runs of the same generator produce identical corpora. Shells
/// whose decided count is already at or below the target are left untouched, so
/// the achieved fraction can exceed the target but never falls below it.
/// Preservation records are never touched. A fraction of 0 disables trimming.
std::vector<ShellBalance> corpus_balance_decidedness(
    std::vector<CorpusRecord>& records, double target_undecided_fraction);

/// Whether this record's winner is already forced. Terminal boards are always
/// resolved, but a terminal draw is not "decided" for either player.
bool corpus_record_is_decided(const CorpusRecord& record);

/// Drop records that repeat a canonical afterstate already present.
///
/// One duplicate is systematic rather than incidental: the on-policy afterstate
/// at D_h is, by construction, one of the immediate requests of the D_(h+1)
/// root, so it is emitted twice — once tagged on_policy_root under its own
/// root_id, once tagged immediate_counterfactual under its parent's. The
/// counterfactual copy is the one kept, because dropping it would punch a hole
/// in a root's child set and a later child-closed Bellman backup needs those
/// sets intact. Run this before balancing, so shell ratios are computed over
/// distinct positions. Returns the number of records removed.
size_t corpus_deduplicate(std::vector<CorpusRecord>& records,
                          const CorpusShardMetadata& metadata);

/// Stable non-cryptographic keys used for split de-duplication and smoke-run
/// reproducibility. The canonical key intentionally excludes target/provenance.
uint64_t canonical_afterstate_hash(const CorpusRecord& record,
                                   const CorpusShardMetadata& metadata);
uint64_t corpus_record_hash(const CorpusRecord& record,
                            const CorpusShardMetadata& metadata);
uint64_t corpus_records_hash(const std::vector<CorpusRecord>& records,
                             const CorpusShardMetadata& metadata);

const char* to_string(TargetKind kind);
const char* to_string(OriginKind kind);
const char* to_string(CorpusSplit split);

}  // namespace endgame
