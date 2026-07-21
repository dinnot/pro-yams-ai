#include "ai_server/decision_adapter.h"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "engine/game_flow.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "model/model_config.h"
#include "model/pro_yams_net.h"
#include "solver/precomputed_tables.h"

namespace {

PrecomputedTables g_tables;

class DecisionAdapterTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { init_precomputed_tables(g_tables); }
};

// Builds a tiny dummy-mode InferenceEngine with the given input_size (so the
// test can exercise both the "matches Traits::kTensorSize" path and the
// "older/narrower checkpoint" prefix-slice path without needing a real
// checkpoint).
template <typename Traits>
std::unique_ptr<InferenceEngine> make_dummy_engine(int input_size) {
    ModelConfig cfg;
    cfg.game_variant = Traits::kNumPlayers == 4 ? 2 : 1;
    cfg.input_size = input_size;
    cfg.hidden_layers = 1;
    cfg.hidden_width = 8;
    auto model = std::make_shared<ProYamsNet>(cfg);
    auto engine = std::make_unique<InferenceEngine>(model, torch::Device(torch::kCPU));
    engine->set_dummy_mode(true);
    return engine;
}

template <typename Traits>
void expect_well_formed_first_decision(int model_input_size) {
    RNG rng(7);
    GameStateT<Traits> state;
    GameContextT<Traits> ctx;
    init_game<Traits>(state, ctx, rng);

    auto engine = make_dummy_engine<Traits>(model_input_size);
    SolverBuffers buffers{};
    std::vector<float> tensor_buffer(
        static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);

    SolverResult result{};
    std::string error;
    ASSERT_TRUE(decide_action<Traits>(state, ctx, g_tables, *engine, buffers,
                                      tensor_buffer, result, &error))
        << error;

    // First-roll decisions should always offer a legal reroll-or-place choice.
    if (result.should_place) {
        EXPECT_GE(result.placement.column, 0);
        EXPECT_LT(result.placement.column, kNumColumns);
        EXPECT_GE(result.placement.row, 0);
        EXPECT_LT(result.placement.row, kNumRows);
    } else {
        EXPECT_TRUE(can_reroll<Traits>(state, ctx));
    }

    proyams::ai::ActionResponse response;
    encode_action_response(result, &response);
    EXPECT_EQ(response.has_place(), result.should_place);
    EXPECT_EQ(response.has_reroll(), !result.should_place);
    if (result.should_place) {
        EXPECT_EQ(response.place().column(), result.placement.column);
        EXPECT_EQ(response.place().row(), result.placement.row);
    } else {
        EXPECT_EQ(response.reroll().hold_mask(), result.hold_mask);
    }
}

}  // namespace

TEST_F(DecisionAdapterTest, FirstDecision1v1_MatchingInputSize) {
    expect_well_formed_first_decision<Yams1v1>(Yams1v1::kTensorSize);
}

TEST_F(DecisionAdapterTest, FirstDecision1v1_NarrowerCheckpoint) {
    // Exercises the prefix-slice path (older checkpoint predating Group G).
    expect_well_formed_first_decision<Yams1v1>(Yams1v1::kTensorSizeV1);
}

TEST_F(DecisionAdapterTest, FirstDecision2v2_MatchingInputSize) {
    expect_well_formed_first_decision<Yams2v2>(Yams2v2::kTensorSize);
}

TEST_F(DecisionAdapterTest, FirstDecision2v2_NarrowerCheckpoint) {
    expect_well_formed_first_decision<Yams2v2>(Yams2v2::kTensorSizeV1);
}

TEST_F(DecisionAdapterTest, EndGameForcedScratchStillWellFormed) {
    // Play a full 1v1 game via greedy decisions to reach a forced-scratch /
    // late-game state, then confirm decide_action still returns a well-formed
    // result on the (now much more constrained) final turns.
    RNG rng(99);
    GameStateT<Yams1v1> state;
    GameContextT<Yams1v1> ctx;
    init_game<Yams1v1>(state, ctx, rng);
    auto engine = make_dummy_engine<Yams1v1>(Yams1v1::kTensorSize);
    SolverBuffers buffers{};
    std::vector<float> tensor_buffer(
        static_cast<size_t>(kMaxAfterstateRequests) * Yams1v1::kTensorSize);

    int guard = 0;
    while (!is_terminal<Yams1v1>(state.board) && guard++ < 500) {
        SolverResult result{};
        std::string error;
        ASSERT_TRUE(decide_action<Yams1v1>(state, ctx, g_tables, *engine, buffers,
                                           tensor_buffer, result, &error))
            << error;
        if (result.should_place) {
            perform_placement<Yams1v1>(state, ctx, result.placement.column,
                                      result.placement.row, rng);
        } else {
            ASSERT_TRUE(can_reroll<Yams1v1>(state, ctx));
            perform_reroll<Yams1v1>(state, result.hold_mask, rng);
        }
    }
    EXPECT_TRUE(is_terminal<Yams1v1>(state.board));
}
