#include "endgame/decided_bound.h"

#include <algorithm>
#include <cassert>
#include <cstring>

#include "engine/constants.h"
#include "engine/duel.h"
#include "engine/game_context.h"

namespace {

// Highest score a still-empty cell can ever hold. Mirrors the maxima in
// calculate_yams_bonus_score. The Golden Rule only raises the minimum a
// placement must beat, never the ceiling, so it cannot lower these.
//
// SS/LS take the two cheap refinements available from the player's own sheet:
// a scratched partner forces this half to scratch too, and a banked LS caps SS
// strictly below it. The cross-player Golden Rule floor is deliberately not
// applied — it can make an open cell unscoreable, but skipping it only
// over-credits, which keeps this an upper bound.

// Highest score anyone has already banked in (column, row). This is exactly
// ctx.golden_max, recomputed from the board so the bound needs no context.
// It only ever grows, so it is a valid floor for every future placement too.
template <typename Traits>
int banked_maximum(const BoardStateT<Traits>& board, int column, int row) {
    int best = 0;  // kCellEmpty is negative and never wins against the seed.
    for (int p = 0; p < Traits::kNumPlayers; ++p) {
        best = std::max(best, static_cast<int>(board.cells[p][column][row]));
    }
    return best;
}

// Largest score the row can produce, before legality.
template <typename Traits>
int row_ceiling(const BoardStateT<Traits>& board, int player, int column,
                int row) {
    if (row >= kRow1s && row <= kRow6s) return 5 * (row + 1);
    switch (row) {
    case kRowFH:  return 50;
    case kRowK:   return 54;
    case kRowSTR: return 50;
    case kRowU8:  return 75;
    case kRowY:   return 100;
    case kRowSS: {
        // SS must stay strictly below this player's own banked LS.
        const int8_t ls = board.cells[player][column][kRowLS];
        return ls > 0 ? std::min(29, ls - 1) : 29;
    }
    case kRowLS:  return 30;
    default:
        assert(false && "unhandled row in row_ceiling");
        return 0;
    }
}

// Smallest score the row can legally record without scratching: the Golden
// Rule floor, the row's own minimum, and for LS the "beat every recorded SS"
// rule. Mirrors validate_score.
template <typename Traits>
int row_floor(const BoardStateT<Traits>& board, int column, int row) {
    const int golden = banked_maximum<Traits>(board, column, row);
    if (row == kRowSS) return std::max(20, golden);
    if (row == kRowLS) {
        const int max_ss = banked_maximum<Traits>(board, column, kRowSS);
        return std::max({20, golden, max_ss > 0 ? max_ss + 1 : 0});
    }
    return golden;
}

template <typename Traits>
int max_cell_value(const BoardStateT<Traits>& board, int player, int column,
                   int row) {
    // A scratched half of an SS/LS pair forces the other half to scratch.
    if (row == kRowSS && board.cells[player][column][kRowLS] == 0) return 0;
    if (row == kRowLS && board.cells[player][column][kRowSS] == 0) return 0;

    // The Golden Rule floor is global, the SS interlock ceiling is per-player,
    // so the two can cross and leave a still-open cell with no legal score.
    // For every row but SS the ceiling provably clears the floor (the floor is
    // itself an already-achieved score in the same row, and LS tops out above
    // the 29 an SS can ever reach), so only SS can actually be gated out here.
    const int ceiling = row_ceiling<Traits>(board, player, column, row);
    return ceiling >= row_floor<Traits>(board, column, row) ? ceiling : 0;
}

// True when this banked SS/LS half is doomed: its partner is still open but has
// no legal score left, so the partner must scratch, and that scratch wipes this
// half (apply_placement step 5). Only the SS side can be squeezed out this way
// — the LS ceiling of 30 always clears its floor — but the test is written
// symmetrically so a future rules change cannot silently invalidate it.
template <typename Traits>
bool doomed_by_partner(const BoardStateT<Traits>& board, int player, int column,
                       int row) {
    if (row != kRowSS && row != kRowLS) return false;
    const int partner = row == kRowSS ? kRowLS : kRowSS;
    if (board.cells[player][column][partner] != kCellEmpty) return false;
    return max_cell_value<Traits>(board, player, column, partner) == 0;
}

// Best value a cell can still show for its owner: the ceiling if it is open,
// otherwise whatever is banked — unless a forced partner scratch will destroy
// it, which is not optional and so belongs in the optimistic board too.
template <typename Traits>
int max_surviving_value(const BoardStateT<Traits>& board, int player,
                        int column, int row) {
    const int8_t banked = board.cells[player][column][row];
    if (banked == kCellEmpty) {
        return max_cell_value<Traits>(board, player, column, row);
    }
    if (banked > 0 && doomed_by_partner<Traits>(board, player, column, row)) {
        return 0;
    }
    return banked;
}

// Lowest score a cell can still hold. Empty cells can always be scratched, and
// a banked SS/LS survives only while its partner is filled: scratching either
// half wipes the other (see apply_placement step 5).
template <typename Traits>
int min_cell_value(const BoardStateT<Traits>& board, int player, int column,
                   int row) {
    const int8_t value = board.cells[player][column][row];
    if (value == kCellEmpty || value == 0) return 0;
    if (row == kRowSS) {
        return board.cells[player][column][kRowLS] == kCellEmpty ? 0 : value;
    }
    if (row == kRowLS) {
        return board.cells[player][column][kRowSS] == kCellEmpty ? 0 : value;
    }
    return value;
}

}  // namespace

template <typename Traits>
int endgame_extremal_column_points(const BoardStateT<Traits>& board,
                                   int optimist, int column) {
    assert(optimist >= 0 && optimist < Traits::kNumPlayers);

    // compute_duel_column reads only this column's cells plus two context
    // fields, so fill in just those rather than paying for a whole-board
    // rebuild_context_from_board (which also regenerates the legal caches).
    BoardStateT<Traits> extremal = board;
    GameContextT<Traits> ctx;
    for (int p = 0; p < Traits::kNumPlayers; ++p) {
        // The optimist is a TEAM, not a seat: everyone on it scores its best
        // case, everyone opposing it scores its worst. compute_duel_column sums
        // the cross-team pairings, and each pairing's contribution is monotone
        // in the optimist's own scores and antitone in the opponents', so the
        // per-team extreme bounds the sum. For 1v1 are_teammates(p, optimist)
        // is exactly (p == optimist), so this is the original computation.
        const bool maximise = Traits::are_teammates(p, optimist);
        int16_t upper_sum = 0;
        bool lower_has_scratch = false;
        for (int r = 0; r < kNumRows; ++r) {
            const int value =
                maximise ? max_surviving_value<Traits>(board, p, column, r)
                         : min_cell_value<Traits>(board, p, column, r);
            extremal.cells[p][column][r] = static_cast<int8_t>(value);
            if (r >= kRow1s && r <= kRow6s) {
                upper_sum = static_cast<int16_t>(upper_sum + value);
            } else if (value == 0) {
                lower_has_scratch = true;
            }
        }
        ctx.upper_sum[p][column] = upper_sum;
        ctx.lower_has_scratch[p][column] = lower_has_scratch;
    }
    return compute_duel_column<Traits>(extremal, ctx, column);
}

template <typename Traits>
int endgame_extremal_duel_margin(const BoardStateT<Traits>& board,
                                 int optimist) {
    int margin = 0;
    for (int c = 0; c < kNumColumns; ++c) {
        margin += endgame_extremal_column_points<Traits>(board, optimist, c);
    }
    return margin;
}

template <typename Traits>
void endgame_extremal_init(const BoardStateT<Traits>& board,
                           EndgameExtremalColumnsT<Traits>& out) {
    for (int optimist = 0; optimist < Traits::kNumPlayers; ++optimist) {
        out.total[optimist] = 0;
        for (int c = 0; c < kNumColumns; ++c) {
            const int points =
                endgame_extremal_column_points<Traits>(board, optimist, c);
            out.points[optimist][c] = points;
            out.total[optimist] += points;
        }
    }
}

template <typename Traits>
EndgameDecision endgame_decided_with_cache(
    const BoardStateT<Traits>& board,
    const EndgameExtremalColumnsT<Traits>& base, int changed_column) {
    // Two TEAMS, any number of seats. Seats 0 and 1 are representatives of
    // the two teams in both supported variants.
    static_assert(Traits::kNumPlayers % 2 == 0,
                  "the decidedness bound assumes two teams by seat parity");
    assert(changed_column >= 0 && changed_column < kNumColumns);

    const auto margin = [&](int optimist) {
        return base.total[optimist] - base.points[optimist][changed_column] +
               endgame_extremal_column_points<Traits>(board, optimist,
                                                      changed_column);
    };
    if (margin(0) < 0) return EndgameDecision::kPlayer1Wins;
    if (margin(1) > 0) return EndgameDecision::kPlayer0Wins;
    return EndgameDecision::kUndecided;
}

template <typename Traits>
EndgameDecision endgame_decided_bound(const BoardStateT<Traits>& board) {
    static_assert(Traits::kNumPlayers % 2 == 0,
                  "the decidedness bound assumes two teams by seat parity");

    // Team 0's best case. If even that loses, team 1 wins everywhere.
    if (endgame_extremal_duel_margin<Traits>(board, 0) < 0) {
        return EndgameDecision::kPlayer1Wins;
    }
    // Team 1's best case, read as team 0's worst case.
    if (endgame_extremal_duel_margin<Traits>(board, 1) > 0) {
        return EndgameDecision::kPlayer0Wins;
    }
    return EndgameDecision::kUndecided;
}

template int endgame_extremal_duel_margin<Yams2v2>(const BoardStateT<Yams2v2>&,
                                                   int);
template int endgame_extremal_column_points<Yams2v2>(
    const BoardStateT<Yams2v2>&, int, int);
template void endgame_extremal_init<Yams2v2>(const BoardStateT<Yams2v2>&,
                                             EndgameExtremalColumnsT<Yams2v2>&);
template EndgameDecision endgame_decided_with_cache<Yams2v2>(
    const BoardStateT<Yams2v2>&, const EndgameExtremalColumnsT<Yams2v2>&, int);
template EndgameDecision endgame_decided_bound<Yams2v2>(
    const BoardStateT<Yams2v2>&);

template int endgame_extremal_duel_margin<Yams1v1>(const BoardStateT<Yams1v1>&,
                                                   int);
template int endgame_extremal_column_points<Yams1v1>(
    const BoardStateT<Yams1v1>&, int, int);
template void endgame_extremal_init<Yams1v1>(const BoardStateT<Yams1v1>&,
                                             EndgameExtremalColumnsT<Yams1v1>&);
template EndgameDecision endgame_decided_with_cache<Yams1v1>(
    const BoardStateT<Yams1v1>&, const EndgameExtremalColumnsT<Yams1v1>&, int);
template EndgameDecision endgame_decided_bound<Yams1v1>(
    const BoardStateT<Yams1v1>&);
