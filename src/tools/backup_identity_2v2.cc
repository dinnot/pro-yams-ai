// ---------------------------------------------------------------------------
// backup_identity_2v2 — is the sweep's backup target correct for four seats?
//
// The sweep labels a swept shell with
//     target(S) = team_convert(solver_compute_pre_roll_ev(
//         S, children evaluated by the net), mover, stored_perspective)
// which is meant to be exactly one ply of the same recursion the exact solver
// performs. So there is an identity that must hold:
//
//     feed the backup EXACT child values  =>  it must reproduce exact V*(S)
//
// If it does not, every one of the 304 swept shells in 2v2 was trained toward a
// wrong target, which would explain a network that fits V* at the anchor while
// playing 115 ELO worse.
//
// This isolates the backup formula from the network entirely: any disagreement
// is the formula (or the perspective convention around it), not value error.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "endgame/exact_solver.h"
#include "endgame/value_perspective.h"
#include "engine/board_init.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

namespace {
using G = Yams2v2;

// Vary the seat that moves and the shape of play, so fixtures are not the
// degenerate all-seats-play-identically boards a fixed policy produces.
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
        const int pick = static_cast<int>(rng.uniform_int(0, buffers.request_count - 1));
        const auto after =
            exact_make_canonical_afterstate<G>(state.board, ctx, buffers.requests[pick]);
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

    long checked = 0, bad = 0;
    double worst = 0.0;

    for (uint64_t seed = 1; seed <= 10; ++seed) {
        for (const int horizon : {6, 5, 4, 3, 2}) {
            const BoardStateT<G> parent = walk_to_horizon(seed * 15485863, horizon, tables);
            if (is_terminal<G>(parent)) continue;

            GameContextT<G> ctx;
            rebuild_context_from_board<G>(parent, ctx);

            // The afterstate's perspective is the seat that just placed, i.e.
            // the one BEFORE the current mover. This is the convention the
            // generator stores and the sweep re-encodes.
            const int mover = parent.current_player;
            const int placer = (mover - 1 + G::kNumPlayers) % G::kNumPlayers;

            ExactEndgameSolverT<G> solver(horizon, tables);
            solver.set_decidedness_pruning(false);
            const double exact_parent = solver.value_afterstate(parent, placer);

            // Children: the mover's options, each evaluated EXACTLY from the
            // mover's own perspective — the same quantity the network is asked
            // for during a sweep backup.
            GameStateT<G> live{};
            live.board = parent;
            live.rolls_left = 2;
            auto buffers = std::make_unique<SolverBuffers>();
            solver_get_requests<G>(live, ctx, tables, *buffers);
            if (buffers->request_count == 0) continue;

            for (int c = 0; c < buffers->request_count; ++c) {
                const auto child =
                    exact_make_canonical_afterstate<G>(parent, ctx, buffers->requests[c]);
                ExactEndgameSolverT<G> child_solver(std::max(1, horizon - 1), tables);
                child_solver.set_decidedness_pruning(false);
                buffers->evs[c] =
                    child_solver.value_afterstate(child.board, child.perspective_player);
            }

            const double mover_value =
                solver_compute_pre_roll_ev<G>(parent, ctx, tables, *buffers);
            const double backed = endgame_value_for_player<G>(
                mover_value, parent.current_player, placer);

            const double d = std::fabs(backed - exact_parent);
            if (d > 1e-6) { ++bad; worst = std::max(worst, d); }
            if (checked < 6) {
                std::printf("  h=%d placer=%d mover=%d  exact=%.6f  backup=%.6f  diff=%.2g\n",
                            horizon, placer, mover, exact_parent, backed, d);
            }
            ++checked;
        }
    }

    std::printf("\nchecked %ld parents\n", checked);
    std::printf("backup != exact V* : %ld (worst %.3g)\n", bad, worst);
    const bool ok = (bad == 0);
    std::printf("RESULT: %s\n",
                ok ? "OK — backup with exact children reproduces exact V*"
                   : "BROKEN — the backup target does not equal one ply of the exact recursion");
    return ok ? 0 : 1;
}
