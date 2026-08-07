#pragma once

#include <array>

#include "engine/board_state.h"
#include "engine/constants.h"
#include "engine/game_context.h"

// ---------------------------------------------------------------------------
// Upper section bonus (per column, per player).
// Applied to the sum of rows 0-5 in a completed column.
// ---------------------------------------------------------------------------
int upper_section_bonus(int sum);

// ---------------------------------------------------------------------------
// Crush multiplier calculation.
// Returns 1-5 based on ratio of my_raw to opp_raw.
// The crush is directional: caller checks both directions and takes the max.
// ---------------------------------------------------------------------------
int crush_multiplier(int my_raw, int opp_raw);

// ---------------------------------------------------------------------------
// compute_duel — calculate the final game result.
//
// Must only be called on a completed board (is_terminal() == true).
// Returns total duel points from Team 0's perspective:
//   > 0  → Team 0 wins
//   < 0  → Team 1 wins
//   == 0 → draw
//
// 1v1: Team 0 = {P0}, Team 1 = {P1}. Single pairing (0, 1) per column.
// 2v2: Team 0 = {P0, P2}, Team 1 = {P1, P3}. Four cross-team pairings per
//       column. Crush multiplier and clean-column bonus value are computed
//       independently per pairing.
// ---------------------------------------------------------------------------
template <typename Traits>
int compute_duel(const BoardStateT<Traits>& board,
                 const GameContextT<Traits>& ctx);

// ---------------------------------------------------------------------------
// compute_duel_columns — same calculation as compute_duel(), but returns the
// Team-0-perspective duel points for each column separately (the [c] entry is
// the contribution of column c). compute_duel() == sum of the returned array.
//
// Used to record the per-column outcome breakdown of finished games.
// ---------------------------------------------------------------------------
template <typename Traits>
std::array<int, kNumColumns> compute_duel_columns(
    const BoardStateT<Traits>& board,
    const GameContextT<Traits>& ctx);

// ---------------------------------------------------------------------------
// compute_duel_column — the contribution of a single column, identical to
// compute_duel_columns()[column]. Columns are independent, so callers that
// change one column at a time can rescore just that column instead of the
// whole board. Reads only board.cells[*][column][*], board.coefficients[column],
// ctx.upper_sum[*][column] and ctx.lower_has_scratch[*][column].
// ---------------------------------------------------------------------------
template <typename Traits>
int compute_duel_column(const BoardStateT<Traits>& board,
                        const GameContextT<Traits>& ctx, int column);
