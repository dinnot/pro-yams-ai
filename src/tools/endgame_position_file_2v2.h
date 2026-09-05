#pragma once
// ---------------------------------------------------------------------------
// The position file shared by endgame_gen_2v2 and endgame_sweep_2v2.
//
// Deliberately NOT the corpus schema. CorpusRecord embeds BoardState (which is
// BoardStateT<Yams1v1>) and corpus.cc serialises that layout field by field;
// generalising it is real work and a silent mistake there corrupts labels
// invisibly. Both tools here are compiled from the same traits, so writing the
// board as a POD blob is correct by construction.
//
// VERSIONED, AND THE VERSION IS LOAD-BEARING. v1 files recorded only the
// afterstate the baseline SELECTED — one per turn, no siblings. Training on
// that constrains the ranking at a single point per decision while the network
// actually picks moves by ranking the whole action set, which produced a
// network with far better endgame MAE that played 115 ELO worse. A v1 file is
// not a smaller v2 file; it is a different and misleading experiment, so the
// magic is bumped and readers must REJECT v1 rather than silently accept it.
//
// Records now carry game_id and root_id so validation can be split by decision
// rather than by record: siblings of one root must never straddle the train
// and holdout sets, or the "honest" MAE scores memorised siblings.
// ---------------------------------------------------------------------------
#include <cstdint>
#include <cstddef>

#include "engine/board_state.h"
#include "engine/game_traits.h"

namespace endgame2v2 {

// v1 "YMS2v2P"  chosen-state only, no siblings                    -> REJECTED
// v2 "YMS2v2P2" sibling groups + ids, but generated with a pooled
//               inference stride bug: rows were viewed at input_size
//               (2126) while written at kTensorSize (2174), so every
//               row after the first in each batch was mis-aligned and
//               the recorded trajectories are NOT what the network
//               would have played. 100% of rows affected except row 0.  -> REJECTED
// v3 "YMS2v2P3" fixed inference stride, but lacks enough provenance to prove
//               which model/rules/tensor produced it, and has no payload
//               digest. It must not be mixed into a reproducible sweep.
// v4 "YMS2v2P4" fail-closed provenance plus a digest of every record byte.
inline constexpr uint64_t kPositionFileMagicV1 = 0x594d5332763250ULL;
inline constexpr uint64_t kPositionFileMagicV2 = 0x594d533276325032ULL;
inline constexpr uint64_t kPositionFileMagicV3 = 0x594d533276325033ULL;
inline constexpr uint64_t kPositionFileMagic   = 0x594d533276325034ULL;  // "YMS2v2P4"
inline constexpr uint32_t kPositionFileSchemaVersion = 4;
inline constexpr uint32_t kRulesVersion = 1;
inline constexpr uint64_t kFnv1aOffset = UINT64_C(14695981039346656037);
inline constexpr uint64_t kFnv1aPrime = UINT64_C(1099511628211);

enum class Origin : uint8_t {
    kChosen   = 0,  // the afterstate the baseline actually played
    kSibling  = 1,  // a rejected alternative from the same decision
    kRootPre  = 2,  // a pre-placement board, kept so the deepest shell has parents
};

struct PositionFileHeader {
    uint64_t magic = kPositionFileMagic;
    uint32_t schema_version = kPositionFileSchemaVersion;
    uint32_t header_size = 0;
    uint32_t sibling_through = 0;  // complete exact sibling groups at horizons <= this
    uint32_t exact_through = 0;    // any exact label at all at horizons <= this
    uint32_t total_cells = 0;      // sanity: must equal Traits::kTotalCells
    uint32_t tensor_version = 0;
    uint32_t tensor_width = 0;
    uint32_t rules_version = kRulesVersion;
    uint32_t solver_failures = 0;  // roots whose exact solve did not complete
    uint32_t cohort = 0;
    uint32_t solver_threads = 0;
    uint32_t inference_verified_games = 0;
    uint32_t exact_trajectory_verified_games = 0;
    uint32_t policy_attribution_verified_games = 0;
    uint8_t lucky_yams = 0;
    uint8_t decidedness_pruning = 0;
    uint8_t pad0[6] = {0, 0, 0, 0, 0, 0};
    uint64_t seed = 0;
    uint64_t inference_verified_turns = 0;
    uint64_t attributed_policy_divergences = 0;
    double inference_abs_tolerance = 0.0;
    double policy_regret_tolerance = 0.0;
    double max_inference_abs_delta = 0.0;
    double max_policy_regret = 0.0;
    uint64_t record_count = 0;     // patched after the final write
    uint64_t root_count = 0;       // distinct decisions with a complete group
    uint64_t requested_games = 0;  // what the run was asked for
    uint64_t completed_games = 0;  // what it actually finished; must match
    uint64_t payload_digest = 0;   // FNV-1a over record bytes, in file order
    // FNV-1a over this final header with corpus_digest zeroed. Because that
    // header includes payload_digest, this commits to provenance and payload.
    uint64_t corpus_digest = 0;
    char checkpoint_hash[17] = {};       // FNV-1a hex of STEM.model
    char baseline_config_hash[17] = {};  // FNV-1a hex of config YAML
};

struct PositionRecord {
    BoardStateT<Yams2v2> board{};
    double target = 0.5;          // exact V* when `exact`, otherwise unset
    uint64_t game_id = 0;         // for splitting validation by game
    uint64_t root_id = 0;         // decision this came from; siblings share it
    uint16_t horizon = 0;         // cells remaining
    int8_t perspective_player = 0;
    uint8_t exact = 0;            // 1 = target is ground truth
    uint8_t origin = 0;           // Origin
    uint8_t pad[3] = {0, 0, 0};
};

inline uint64_t digest_bytes(uint64_t digest, const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        digest ^= bytes[i];
        digest *= kFnv1aPrime;
    }
    return digest;
}

inline uint64_t compute_corpus_digest(PositionFileHeader header) {
    header.corpus_digest = 0;
    return digest_bytes(kFnv1aOffset, &header, sizeof(header));
}

}  // namespace endgame2v2
