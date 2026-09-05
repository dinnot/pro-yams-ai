#include <algorithm>
#include <vector>

#include <gtest/gtest.h>

#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_policy_attribution.h"

namespace {

using G = Yams2v2;

TEST(PolicyAttributionTest, MeasuresRegretAtFirstNearTieFlip) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    PrecomputedTables tables;
    init_precomputed_tables(tables);
    RNG init_rng(1234);
    GameStateT<G> state{};
    GameContextT<G> context{};
    init_game<G>(state, context, init_rng);
    state.rolls_left = 0;  // isolate a placement argmax

    SolverBuffers a{};
    solver_get_requests<G>(state, context, tables, a);
    SolverBuffers b = a;
    for (int i = 0; i < a.request_count; ++i) {
        a.evs[i] = 0.5;
        b.evs[i] = 0.5;
    }

    const int dice_id = get_dice_state_id(state.dice, tables);
    std::vector<int> candidates;
    for (int c = 0; c < a.num_legal_cells; ++c) {
        if (a.cell_cols[c] == kColTurbo) continue;
        const int raw = tables.score_tables.dice_score[dice_id][a.cell_rows[c]];
        const int request = raw > 0 && a.req_map[c][raw] != -1
            ? a.req_map[c][raw] : a.scratch_map[c];
        if (request >= 0 &&
            std::find(candidates.begin(), candidates.end(), request) == candidates.end()) {
            candidates.push_back(request);
        }
    }
    ASSERT_GE(candidates.size(), 2u);
    constexpr double epsilon = 1e-6;
    a.evs[candidates[0]] += epsilon;
    b.evs[candidates[1]] += epsilon;

    SolverConfig greedy{};
    greedy.exploration_enabled = false;
    const auto result = endgame_tool::attribute_greedy_policy_difference<G>(
        state, context, a, RNG(7), state, context, b, RNG(7), tables, greedy);
    EXPECT_TRUE(result.decision_diverged);
    EXPECT_NEAR(result.max_regret, epsilon, 1e-12);
}

TEST(PolicyAttributionTest, IdenticalPoliciesDoNotReportDivergence) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    PrecomputedTables tables;
    init_precomputed_tables(tables);
    RNG init_rng(5678);
    GameStateT<G> state{};
    GameContextT<G> context{};
    init_game<G>(state, context, init_rng);

    SolverBuffers buffers{};
    solver_get_requests<G>(state, context, tables, buffers);
    for (int i = 0; i < buffers.request_count; ++i) buffers.evs[i] = 0.5;
    SolverConfig greedy{};
    const auto result = endgame_tool::attribute_greedy_policy_difference<G>(
        state, context, buffers, RNG(9), state, context, buffers, RNG(9),
        tables, greedy);
    EXPECT_FALSE(result.decision_diverged);
    EXPECT_EQ(result.max_regret, 0.0);
}

}  // namespace
