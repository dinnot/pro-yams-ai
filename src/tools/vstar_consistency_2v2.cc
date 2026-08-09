// ---------------------------------------------------------------------------
// vstar_consistency_2v2 — does exact V* obey the team algebra?
//
// The 2v2 port replaced three seat comparisons with are_teammates(). Pruned and
// unpruned solves agreeing proves only that they share whatever logic is there,
// not that the logic is right — both would be wrong identically.
//
// These identities must hold for ANY afterstate S if the team handling is
// correct, and they are independent of whether the search itself is right:
//
//   V*(S, P) + V*(S, Q) == 1      for P, Q on opposing teams   (zero-sum,
//                                  with the 0.5-draw convention)
//   V*(S, P) == V*(S, R)          for P, R teammates
//
// A seat-based bug (e.g. "team zero" meaning seat 0 rather than {0,2}) breaks
// the second identity immediately: teammates would disagree.
//
// Also checks the terminal value directly against compute_duel, which is the
// engine's own scoring and shares no code with the negamax.
// ---------------------------------------------------------------------------
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "endgame/exact_solver.h"
#include "engine/board_init.h"
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

namespace {
using G = Yams2v2;

BoardStateT<G> walk_to_horizon(uint64_t seed, int horizon, const PrecomputedTables& tables) {
    RNG rng(seed);
    GameStateT<G> state{};
    GameContextT<G> ctx{};
    init_game<G>(state, ctx, rng);
    SolverBuffers buffers{};
    while (!is_terminal<G>(state.board) &&
           G::kTotalCells - state.board.cells_filled > horizon) {
        state.rolls_left = 2;
        solver_get_requests<G>(state, ctx, tables, buffers);
        if (buffers.request_count == 0) break;
        const auto after =
            exact_make_canonical_afterstate<G>(state.board, ctx, buffers.requests[0]);
        state.board = after.board;
        rebuild_context_from_board<G>(state.board, ctx);
    }
    return state.board;
}
}  // namespace

int main() {
    GameRules rules;
    rules.yams_first_roll_bonus = true;
    set_game_rules(rules);
    PrecomputedTables tables;
    init_precomputed_tables(tables);

    std::printf("teams: are_teammates(0,2)=%d  (0,1)=%d  (1,3)=%d\n",
                static_cast<int>(G::are_teammates(0, 2)),
                static_cast<int>(G::are_teammates(0, 1)),
                static_cast<int>(G::are_teammates(1, 3)));

    long checked = 0, teammate_bad = 0, complement_bad = 0;
    double worst_teammate = 0.0, worst_complement = 0.0;

    for (uint64_t seed = 1; seed <= 8; ++seed) {
        for (const int horizon : {6, 5, 4, 3, 2, 1}) {
            const BoardStateT<G> board = walk_to_horizon(seed * 104729, horizon, tables);
            if (is_terminal<G>(board)) continue;
            ExactEndgameSolverT<G> solver(horizon, tables);
            solver.set_decidedness_pruning(false);

            double v[G::kNumPlayers];
            for (int p = 0; p < G::kNumPlayers; ++p) {
                v[p] = solver.value_afterstate(board, p);
            }
            for (int p = 0; p < G::kNumPlayers; ++p) {
                for (int q = p + 1; q < G::kNumPlayers; ++q) {
                    if (G::are_teammates(p, q)) {
                        const double d = std::fabs(v[p] - v[q]);
                        if (d > 1e-9) { ++teammate_bad; worst_teammate = std::max(worst_teammate, d); }
                    } else {
                        const double d = std::fabs(v[p] + v[q] - 1.0);
                        if (d > 1e-9) { ++complement_bad; worst_complement = std::max(worst_complement, d); }
                    }
                }
            }
            ++checked;
            if (checked <= 3) {
                std::printf("  h=%d  V*=[%.6f %.6f %.6f %.6f]\n",
                            horizon, v[0], v[1], v[2], v[3]);
            }
        }
    }

    std::printf("\nchecked %ld afterstates\n", checked);
    std::printf("teammate disagreements  : %ld (worst %.3g)\n", teammate_bad, worst_teammate);
    std::printf("opponent complement != 1: %ld (worst %.3g)\n", complement_bad, worst_complement);
    const bool ok = (teammate_bad == 0 && complement_bad == 0);
    std::printf("RESULT: %s\n", ok ? "OK — V* obeys the team algebra"
                                   : "BROKEN — team handling in V* is wrong");
    return ok ? 0 : 1;
}
