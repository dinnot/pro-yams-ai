#pragma once
// ---------------------------------------------------------------------------
// The position file shared by endgame_gen_2v2 and endgame_sweep_2v2.
//
// Deliberately NOT the corpus schema. CorpusRecord embeds BoardState (which is
// BoardStateT<Yams1v1>) and corpus.cc serialises that layout field by field;
// generalising it is real work and a silent mistake there corrupts labels
// invisibly. Both tools here are compiled from the same traits, so writing the
// board as a POD blob is correct by construction and cannot disagree.
//
// The trade-off is honest: this format is not portable across a traits change,
// carries no manifest, and has no hashes. It exists for the 2v2 experiment and
// should not grow features. If the 2v2 line becomes permanent, port the corpus
// properly rather than extending this.
// ---------------------------------------------------------------------------
#include <cstdint>

#include "engine/board_state.h"
#include "engine/game_traits.h"

namespace endgame2v2 {

inline constexpr uint64_t kPositionFileMagic = 0x594d5332763250ULL;  // "YMS2v2P"

struct PositionFileHeader {
    uint64_t magic = kPositionFileMagic;
    uint32_t exact_through = 0;   // horizons <= this carry exact V*
    uint32_t total_cells = 0;     // sanity: must equal Traits::kTotalCells
    uint64_t record_count = 0;    // patched after the final write
};

struct PositionRecord {
    BoardStateT<Yams2v2> board{};
    double target = 0.5;          // exact V* when `exact`, otherwise unset
    uint16_t horizon = 0;         // cells remaining
    int8_t perspective_player = 0;
    uint8_t exact = 0;            // 1 = target is ground truth
};

}  // namespace endgame2v2
