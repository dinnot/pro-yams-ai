// ---------------------------------------------------------------------------
// tensor_equiv_2v2 — does the stored-afterstate tensor match the one the engine
// produces at play time, for FOUR seats?
//
// exact_solver_test.cc asserts exactly this for Yams1v1 and nothing asserts it
// for Yams2v2. The whole 2v2 pipeline depends on it: endgame_gen_2v2 stores
// afterstate BOARDS and the sweep re-encodes them with
// generate_tensor(board, ctx, perspective), while at play time the engine
// builds the same afterstate's tensor with
// generate_tensor_batch(pre_board, ctx, current_player, request).
//
// If those disagree, the network is trained on inputs it never sees when
// playing — it would fit V* beautifully on the training encoding and behave
// randomly at the table. That is precisely the observed failure: endgame
// accuracy improved 34-64% while strength collapsed by 115 ELO.
//
// Compares only the first kTensorSizeV1 features, matching the 1v1 test and
// the width the 2v2 network actually consumes (2126).
// ---------------------------------------------------------------------------
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include "endgame/exact_solver.h"
#include "engine/board_init.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

namespace {
using G = Yams2v2;

// Walk a real game to the requested horizon by taking the first legal request
// each turn — deterministic, and reaches genuinely reachable mid-game states
// rather than synthetic boards.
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

    std::vector<BoardStateT<G>> fixtures;
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        for (const int horizon : {220, 150, 70, 30, 9, 5}) {
            fixtures.push_back(walk_to_horizon(seed * 7919, horizon, tables));
        }
    }

    long compared = 0, mismatched_requests = 0, mismatched_features = 0;
    double worst = 0.0;
    int worst_feature = -1, worst_horizon = -1;

    for (const BoardStateT<G>& live : fixtures) {
        if (is_terminal<G>(live)) continue;
        GameContextT<G> live_ctx;
        rebuild_context_from_board<G>(live, live_ctx);
        GameStateT<G> state{};
        state.board = live;
        state.rolls_left = 2;
        auto buffers = std::make_unique<SolverBuffers>();
        solver_get_requests<G>(state, live_ctx, tables, *buffers);
        if (buffers->request_count == 0) continue;

        std::vector<float> batch(static_cast<size_t>(buffers->request_count) * G::kTensorSize);
        generate_tensor_batch<G>(live, live_ctx, live.current_player,
                                 buffers->requests, buffers->request_count, tables,
                                 batch.data());

        for (int r = 0; r < buffers->request_count; ++r) {
            const auto stored =
                exact_make_canonical_afterstate<G>(live, live_ctx, buffers->requests[r]);
            GameContextT<G> stored_ctx;
            rebuild_context_from_board<G>(stored.board, stored_ctx);
            std::vector<float> stored_tensor(G::kTensorSize, 0.0f);
            generate_tensor<G>(stored.board, stored_ctx, stored.perspective_player,
                               tables, stored_tensor.data());
            const float* expected = batch.data() + static_cast<size_t>(r) * G::kTensorSize;

            bool bad = false;
            for (int i = 0; i < G::kTensorSizeV1; ++i) {
                const double d = std::fabs(static_cast<double>(expected[i]) -
                                           static_cast<double>(stored_tensor[i]));
                if (d > 1e-5) {
                    bad = true;
                    ++mismatched_features;
                    if (d > worst) {
                        worst = d;
                        worst_feature = i;
                        worst_horizon = G::kTotalCells - live.cells_filled;
                    }
                }
            }
            if (bad) ++mismatched_requests;
            ++compared;
        }
    }

    std::printf("compared %ld afterstate tensors across %zu fixtures\n",
                compared, fixtures.size());
    std::printf("requests with any mismatch : %ld\n", mismatched_requests);
    std::printf("mismatched feature slots   : %ld\n", mismatched_features);
    if (mismatched_features > 0) {
        std::printf("worst |diff| = %.6g at feature %d (horizon %d)\n",
                    worst, worst_feature, worst_horizon);
        std::printf("RESULT: MISMATCH — stored-afterstate encoding differs from play-time encoding\n");
        return 1;
    }
    std::printf("RESULT: OK — encodings agree to 1e-5 across all compared features\n");
    return 0;
}
