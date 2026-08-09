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
// v3 "YMS2v2P3" same layout as v2, generated through the shared
//               pooled_forward helper and covered by pooled_stride_test.
inline constexpr uint64_t kPositionFileMagicV1 = 0x594d5332763250ULL;
inline constexpr uint64_t kPositionFileMagicV2 = 0x594d533276325032ULL;
inline constexpr uint64_t kPositionFileMagic   = 0x594d533276325033ULL;  // "YMS2v2P3"

enum class Origin : uint8_t {
    kChosen   = 0,  // the afterstate the baseline actually played
    kSibling  = 1,  // a rejected alternative from the same decision
    kRootPre  = 2,  // a pre-placement board, kept so the deepest shell has parents
};

struct PositionFileHeader {
    uint64_t magic = kPositionFileMagic;
    uint32_t sibling_through = 0;  // complete exact sibling groups at horizons <= this
    uint32_t exact_through = 0;    // any exact label at all at horizons <= this
    uint32_t total_cells = 0;      // sanity: must equal Traits::kTotalCells
    uint32_t solver_failures = 0;  // roots whose exact solve did not complete
    uint64_t record_count = 0;     // patched after the final write
    uint64_t root_count = 0;       // distinct decisions with a complete group
    uint64_t requested_games = 0;  // what the run was asked for
    uint64_t completed_games = 0;  // what it actually finished; must match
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

}  // namespace endgame2v2
