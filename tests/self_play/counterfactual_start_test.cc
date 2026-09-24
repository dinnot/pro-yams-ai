#include <gtest/gtest.h>
#include <memory>
#include "self_play/counterfactual_start.h"

static std::unique_ptr<GameInstance> prepared_game(const PrecomputedTables& tables, int seed) {
    auto game = std::make_unique<GameInstance>(); game->rng = RNG(seed);
    init_game(game->state, game->ctx, game->rng);
    for (int i = 0; i < 32+seed%32; ++i) {
        const auto placement = get_legal_placements(game->state, game->ctx).placements[0];
        perform_placement(game->state,game->ctx,placement.column,placement.row,game->rng);
    }
    game->state.rolls_left=0; game->counterfactual_threshold=32;
    game->trajectory_length=game->state.board.cells_filled;
    solver_get_requests(game->state,game->ctx,tables,game->solver_buffers);
    for (int i=0;i<game->solver_buffers.request_count;++i)
        game->solver_buffers.evs[i]=.5+i*.000001;
    return game;
}

TEST(CounterfactualStart, AlternativeMatchesActualLegalPlacementAndAppliesOnce) {
    auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);
    SolverConfig config;config.record_chance_control=true;config.counterfactual_start_probability=1;
    int checked=0;
    for (int seed=0;seed<64;++seed) {
        auto game=prepared_game(*tables,seed);
        auto result=solver_resolve_greedy(game->state,game->ctx,*tables,game->solver_buffers);
        const auto before=result;const int filled=game->state.board.cells_filled;
        if (!counterfactual_start::maybe_intervene(*game,config,result)) continue;
        ++checked;
        EXPECT_NE(result.chosen_request_idx,before.chosen_request_idx);
        EXPECT_TRUE(result.is_exploratory);EXPECT_TRUE(game->counterfactual_applied);
        EXPECT_EQ(game->first_training_step,filled);
        EXPECT_NE(result.placement.column,kColTurbo);
        bool legal=false;
        const auto& placements=get_legal_placements(game->state,game->ctx);
        for(int i=0;i<placements.count;++i)
            legal |= placements.placements[i].column==result.placement.column &&
                     placements.placements[i].row==result.placement.row;
        EXPECT_TRUE(legal);
        EXPECT_FALSE(counterfactual_start::maybe_intervene(*game,config,result));
        const int actual=perform_placement(game->state,game->ctx,result.placement.column,result.placement.row,game->rng);
        EXPECT_EQ(actual,result.score);EXPECT_EQ(game->state.board.cells_filled,filled+1);
    }
    EXPECT_GE(checked,32);
}

TEST(CounterfactualStart, NeverChangesHistoricalOpponentOrEarlierRolls) {
    auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);
    auto game=prepared_game(*tables,17);
    auto result=solver_resolve_greedy(game->state,game->ctx,*tables,game->solver_buffers);
    SolverConfig config;config.record_chance_control=true;config.counterfactual_start_probability=1;
    game->use_past_opponent=true;game->past_opponent_player=game->state.board.current_player;
    EXPECT_FALSE(counterfactual_start::maybe_intervene(*game,config,result));
    game->use_past_opponent=false;
    for (int rolls : {1,2}) {
        game->state.rolls_left=rolls;
        EXPECT_FALSE(counterfactual_start::maybe_intervene(*game,config,result));
    }
    game->state.rolls_left=0;game->counterfactual_threshold=125;
    EXPECT_FALSE(counterfactual_start::maybe_intervene(*game,config,result));
    EXPECT_FALSE(game->counterfactual_applied);
}

TEST(CounterfactualStart, DisabledInitializationDoesNotConsumeRandomNumbersAndResetsMarkers) {
    auto game=std::make_unique<GameInstance>();game->rng=RNG(123);auto reference=game->rng;
    game->counterfactual_threshold=44;game->counterfactual_applied=true;game->first_training_step=44;
    SolverConfig config;counterfactual_start::initialize(*game,config);
    EXPECT_EQ(game->counterfactual_threshold,-1);EXPECT_FALSE(game->counterfactual_applied);
    EXPECT_EQ(game->first_training_step,0);
    for(int i=0;i<16;++i)EXPECT_DOUBLE_EQ(game->rng.uniform_double(),reference.uniform_double());
}
