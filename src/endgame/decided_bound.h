#pragma once

#include <cstdint>

#include "engine/board_state.h"
#include "engine/game_traits.h"

// ---------------------------------------------------------------------------
// Decidedness bound
//
// A cheap, sound test for "no continuation can change the winner". It builds
// two hypothetical final boards from the current partial board:
//
//   best[p]  — every empty cell of p filled with its maximum legal score,
//              every empty cell of the opponent scratched, and every banked
//              SS/LS value of the opponent that a later scratch could still
//              destroy set to 0.
//
// compute_duel(best[0]) is therefore an upper bound on player 0's final duel
// margin and compute_duel(best[1]) a lower bound.
//
// Why per-cell extremes suffice: the duel margin is monotone — nondecreasing in
// a player's own cell values and clean-column eligibility, nonincreasing in the
// opponent's. Given that, a board built from per-cell extremes dominates every
// reachable final cell-by-cell and therefore dominates it in margin, whether or
// not that board is itself legally reachable.
//
// Monotonicity is not obvious from compute_duel: the crush multiplier is a step
// function of the two players' *ratio*, and the clean-column bonus drops from
// 200 to 100 once a crush is active, so "more points" is not automatically
// "better". It holds because is_clean requires upper_sum >= 60, and cell_sum
// is bounded below by upper_sum, forcing raw >= 60 + 30 = 90 whenever a player
// is clean. That rules out exactly the low-score states where the two effects
// would otherwise invert. Note this is a structural identity of any board with
// non-negative cells, not a reachability argument — which is what lets it cover
// the fabricated boards too.
//
// The per-cell ceilings apply the full legality test: the global Golden Rule
// floor, the row minimum, and the SS/LS interlock. Those can cross — a banked
// LS caps SS from above while another player's banked SS raises the floor from
// below — leaving a still-open cell with no legal score at all. Recognising
// that costs a two-element max and materially improves the prune rate; see
// DecidedBoundTest.CrossPlayerGoldenRuleClosesTheSmallSumWindow.
//
// The verdict is conservative: a margin of exactly zero is a draw, so only a
// strict inequality decides a node. Undecided is always safe to return.
// ---------------------------------------------------------------------------

enum class EndgameDecision : uint8_t {
    kUndecided = 0,
    kPlayer0Wins = 1,
    kPlayer1Wins = 2,
};

/// Maximum duel margin (from player 0's perspective) still reachable from
/// `board` when `optimist` plays perfectly and the opponent collapses.
/// Exposed for testing; `endgame_decided_bound` is the usable entry point.
template <typename Traits>
int endgame_extremal_duel_margin(const BoardStateT<Traits>& board, int optimist);

/// The same quantity restricted to one column. Columns contribute independently
/// to the duel, so the full margin is the sum over columns.
template <typename Traits>
int endgame_extremal_column_points(const BoardStateT<Traits>& board,
                                   int optimist, int column);

// ---------------------------------------------------------------------------
// Batch fast path.
//
// A turn's afterstates all differ from one shared board by a single placement,
// which touches exactly one column (SS/LS destruction included — it is confined
// to the placed column). So the per-column margins can be computed once for the
// base board and then repaired one column at a time, which is what
// generate_tensor_batch already does for its own per-column feature blocks.
// ---------------------------------------------------------------------------
template <typename Traits>
struct EndgameExtremalColumnsT {
    int points[Traits::kNumPlayers][kNumColumns];
    int total[Traits::kNumPlayers];
};

template <typename Traits>
void endgame_extremal_init(const BoardStateT<Traits>& board,
                           EndgameExtremalColumnsT<Traits>& out);

/// Verdict for a board that differs from the one passed to endgame_extremal_init
/// only within `changed_column`. Identical to endgame_decided_bound(board).
template <typename Traits>
EndgameDecision endgame_decided_with_cache(
    const BoardStateT<Traits>& board,
    const EndgameExtremalColumnsT<Traits>& base, int changed_column);

using EndgameExtremalColumns = EndgameExtremalColumnsT<Yams1v1>;

/// kPlayer0Wins / kPlayer1Wins only when *every* continuation gives that
/// player a strict win. Otherwise kUndecided.
template <typename Traits>
EndgameDecision endgame_decided_bound(const BoardStateT<Traits>& board);
