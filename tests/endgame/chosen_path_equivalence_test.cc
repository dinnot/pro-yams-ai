// ---------------------------------------------------------------------------
// The canonical exact path must equal what ordinary gameplay actually does.
//
// exact_make_canonical_afterstate applies the ENUMERATED request score, while
// gameplay recomputes the score from concrete dice inside perform_placement.
// These are believed to agree, and the whole corpus depends on it -- the
// generator stores boards produced one way and the engine produces them the
// other -- but nothing asserted it end to end.
//
// Asserts, for every request of every sampled turn:
//   * SolverResult-style enumerated score == the score perform_placement writes
//   * the post-placement board == exact_make_canonical_afterstate's board
//
// Covered deliberately: all four seats, Lucky Yams on and off, scratches,
// SS/LS interaction, Turbo-only turns and terminal placements. Positions are
// reached by real play so these arise naturally rather than being synthesised.
// ---------------------------------------------------------------------------
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "endgame/exact_solver.h"
#include "engine/board_init.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/placement.h"
#include "engine/scoring.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

namespace {

struct Coverage {
    int seats[4] = {0, 0, 0, 0};
    int scratches = 0;
    int ss_ls = 0;
    int terminal = 0;
    int requests = 0;
};

template <typename Traits>
void walk_and_check(bool lucky_yams, uint64_t seed, int turns, Coverage& cov) {
    GameRules rules;
    rules.yams_first_roll_bonus = lucky_yams;
    set_game_rules(rules);

    PrecomputedTables tables;
    init_precomputed_tables(tables);

    RNG rng(seed);
    GameStateT<Traits> state{};
    GameContextT<Traits> ctx{};
    init_game<Traits>(state, ctx, rng);

    for (int t = 0; t < turns && !is_terminal<Traits>(state.board); ++t) {
        // Mirror versioned_turn_finish exactly: requests are enumerated ONCE
        // per turn and solver_resolve is re-run as the dice change. Rebuilding
        // requests after each reroll (my first attempt) compares against an
        // action set the solver never used.
        SolverBuffers buffers{};
        solver_get_requests<Traits>(state, ctx, tables, buffers);
        if (buffers.request_count == 0) break;
        for (int i = 0; i < buffers.request_count; ++i) buffers.evs[i] = 0.5;

        SolverConfig greedy{};
        greedy.exploration_enabled = false;

        int chosen = -1;
        int expect_score = -1;
        Placement chosen_placement{};
        while (true) {
            SolverResult result =
                solver_resolve<Traits>(state, ctx, tables, buffers, greedy, rng);
            if (result.should_place) {
                chosen = result.chosen_request_idx;
                expect_score = result.score;
                chosen_placement = result.placement;
                break;
            }
            if (!can_reroll<Traits>(state, ctx)) {
                const int dice_id = get_dice_state_id(state.dice, tables);
                int16_t idx = buffers.stop_request_idx[dice_id];
                if (idx < 0) idx = 0;
                chosen = idx;
                expect_score = buffers.requests[idx].score;
                chosen_placement = buffers.requests[idx].placement;
                break;
            }
            perform_reroll<Traits>(state, result.hold_mask, rng);
        }
        if (chosen < 0) break;
        ASSERT_LT(chosen, buffers.request_count);

        const int placer = state.board.current_player;
        cov.seats[placer % 4]++;

        const auto canonical =
            exact_make_canonical_afterstate<Traits>(state.board, ctx, buffers.requests[chosen]);

        const int played_score = perform_placement<Traits>(
            state, ctx, chosen_placement.column, chosen_placement.row, rng);

        ASSERT_EQ(played_score, expect_score)
            << "perform_placement recomputed a different score than the solver "
               "committed to, seat " << placer << ", column "
            << int(chosen_placement.column) << ", row " << int(chosen_placement.row);
        ASSERT_EQ(canonical.perspective_player, static_cast<int8_t>(placer));
        ASSERT_EQ(canonical.board.cells_filled, state.board.cells_filled);
        ASSERT_EQ(std::memcmp(canonical.board.cells, state.board.cells,
                              sizeof(state.board.cells)), 0)
            << "canonical afterstate cells differ from the played board, seat " << placer;
        if (!is_terminal<Traits>(state.board)) {
            ASSERT_EQ(canonical.board.current_player, state.board.current_player);
        } else {
            cov.terminal++;
        }
        if (expect_score == 0) cov.scratches++;
        if (chosen_placement.row == kRowSS || chosen_placement.row == kRowLS) cov.ss_ls++;
        cov.requests++;
    }
}

}  // namespace

TEST(ChosenPathEquivalence, Yams2v2LuckyYamsOn) {
    Coverage cov;
    for (uint64_t s = 1; s <= 6; ++s) walk_and_check<Yams2v2>(true, s * 7919, 40, cov);
    EXPECT_GT(cov.requests, 100);
    for (int i = 0; i < 4; ++i) EXPECT_GT(cov.seats[i], 0) << "seat " << i << " never placed";
}

TEST(ChosenPathEquivalence, Yams2v2LuckyYamsOff) {
    Coverage cov;
    for (uint64_t s = 1; s <= 6; ++s) walk_and_check<Yams2v2>(false, s * 104729, 40, cov);
    EXPECT_GT(cov.requests, 100);
    for (int i = 0; i < 4; ++i) EXPECT_GT(cov.seats[i], 0) << "seat " << i << " never placed";
}

TEST(ChosenPathEquivalence, Yams2v2DeepIncludingTerminal) {
    // Long walks so terminal placements and scratches actually occur.
    Coverage cov;
    for (uint64_t s = 1; s <= 3; ++s) walk_and_check<Yams2v2>(true, s * 15485863, 400, cov);
    EXPECT_GT(cov.terminal, 0) << "no terminal placement reached";
    EXPECT_GT(cov.scratches, 0) << "no scratch placements exercised";
    // Full games fill every row, so SS/LS necessarily occur here even though a
    // 40-turn walk may not reach them.
    EXPECT_GT(cov.ss_ls, 0) << "no SS/LS placements exercised";
}

TEST(ChosenPathEquivalence, Yams1v1Unchanged) {
    Coverage cov;
    for (uint64_t s = 1; s <= 4; ++s) walk_and_check<Yams1v1>(true, s * 2654435761u, 60, cov);
    EXPECT_GT(cov.requests, 60);
}
