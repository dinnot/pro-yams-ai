#include "ai_server/request_builder.h"

#include <gtest/gtest.h>

#include <cstring>
#include <string>

#include "ai.pb.h"
#include "engine/game_flow.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "heuristic/heuristic_bot.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

namespace {

PrecomputedTables g_tables;

class RequestBuilderTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { init_precomputed_tables(g_tables); }
};

// Serialize a real BoardStateT<Traits> into a synthetic ActionRequest,
// matching pro-yams's wire convention exactly (dice pre-sorted).
template <typename Traits>
proyams::ai::ActionRequest to_request(const BoardStateT<Traits>& board,
                                      const int8_t dice[kNumDice], int rolls_left) {
    proyams::ai::ActionRequest req;
    req.set_variant(std::is_same_v<Traits, Yams2v2> ? proyams::ai::TWO_V_TWO
                                                     : proyams::ai::ONE_V_ONE);
    for (int p = 0; p < Traits::kNumPlayers; ++p)
        for (int c = 0; c < kNumColumns; ++c)
            for (int r = 0; r < kNumRows; ++r)
                req.add_cells(board.cells[p][c][r]);
    for (int c = 0; c < kNumColumns; ++c) req.add_coefficients(board.coefficients[c]);
    req.set_current_player(board.current_player);
    for (int i = 0; i < kNumDice; ++i) req.add_dice(dice[i]);
    req.set_rolls_left(rolls_left);
    return req;
}

// Play a real game via heuristic_play_turn (genuine incremental context),
// then confirm build_state_from_request reproduces the same GameContextT
// byte-for-byte from just the resulting board -- mirroring
// tests/engine/context_rebuild_test.cc's fidelity-check style, but through
// the wire-format round trip instead of calling rebuild_context_from_board
// directly.
template <typename Traits>
void expect_round_trip_matches(int turns, uint64_t seed) {
    RNG rng(seed);
    GameStateT<Traits> state;
    GameContextT<Traits> ctx;
    init_game<Traits>(state, ctx, rng);
    SolverBuffers buffers{};

    for (int t = 0; t < turns && !is_terminal<Traits>(state.board); ++t) {
        heuristic_play_turn<Traits>(state, ctx, g_tables, buffers, rng);
    }

    // Fixed dice/rolls_left for the wire round-trip (unrelated to the played
    // game, since build_state_from_request assigns these directly).
    int8_t dice[kNumDice] = {2, 2, 3, 5, 6};
    proyams::ai::ActionRequest req = to_request<Traits>(state.board, dice, 1);

    GameStateT<Traits> rebuilt_state;
    GameContextT<Traits> rebuilt_ctx;
    std::string error;
    ASSERT_TRUE(build_state_from_request<Traits>(req, rebuilt_state, rebuilt_ctx, &error)) << error;

    // Board fields.
    EXPECT_EQ(0, std::memcmp(&rebuilt_state.board.cells, &state.board.cells,
                             sizeof(state.board.cells)));
    EXPECT_EQ(0, std::memcmp(&rebuilt_state.board.coefficients, &state.board.coefficients,
                             sizeof(state.board.coefficients)));
    EXPECT_EQ(rebuilt_state.board.current_player, state.board.current_player);
    EXPECT_EQ(rebuilt_state.board.cells_filled, state.board.cells_filled);

    // dice/rolls_left passthrough.
    EXPECT_EQ(0, std::memcmp(rebuilt_state.dice, dice, sizeof(dice)));
    EXPECT_EQ(rebuilt_state.rolls_left, 1);

    // Context fields -- full comparison, same fields context_rebuild_test.cc checks.
    for (int c = 0; c < kNumColumns; ++c)
        for (int r = 0; r < kNumRows; ++r)
            EXPECT_EQ(rebuilt_ctx.golden_max[c][r], ctx.golden_max[c][r])
                << "golden_max mismatch at c=" << c << " r=" << r;

    for (int p = 0; p < Traits::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            EXPECT_EQ(rebuilt_ctx.upper_sum[p][c], ctx.upper_sum[p][c]);
            EXPECT_EQ(rebuilt_ctx.ss_scratched[p][c], ctx.ss_scratched[p][c]);
            EXPECT_EQ(rebuilt_ctx.ls_scratched[p][c], ctx.ls_scratched[p][c]);
            EXPECT_EQ(rebuilt_ctx.lower_has_scratch[p][c], ctx.lower_has_scratch[p][c]);
        }
        EXPECT_EQ(rebuilt_ctx.non_turbo_cells_remaining[p], ctx.non_turbo_cells_remaining[p]);
        EXPECT_EQ(rebuilt_ctx.legal_all[p].count, ctx.legal_all[p].count);
        EXPECT_EQ(rebuilt_ctx.legal_no_turbo[p].count, ctx.legal_no_turbo[p].count);
    }
}

}  // namespace

TEST_F(RequestBuilderTest, RoundTrip1v1_MidGame) {
    expect_round_trip_matches<Yams1v1>(60, 42);
}

TEST_F(RequestBuilderTest, RoundTrip1v1_EndGame) {
    expect_round_trip_matches<Yams1v1>(200, 43);
}

TEST_F(RequestBuilderTest, RoundTrip2v2_MidGame) {
    expect_round_trip_matches<Yams2v2>(120, 44);
}

TEST_F(RequestBuilderTest, RoundTrip2v2_EndGame) {
    expect_round_trip_matches<Yams2v2>(400, 45);
}

// ---------------------------------------------------------------------------
// Negative validation cases (1v1; the validation logic itself isn't
// variant-specific beyond the sizes it checks against Traits).
// ---------------------------------------------------------------------------

TEST_F(RequestBuilderTest, RejectsWrongCellsSize) {
    proyams::ai::ActionRequest req;
    req.set_variant(proyams::ai::ONE_V_ONE);
    for (int i = 0; i < 10; ++i) req.add_cells(-1);  // way too short
    for (int c = 0; c < kNumColumns; ++c) req.add_coefficients(kCoefficients[c]);
    req.set_current_player(0);
    for (int8_t d : {1, 2, 3, 4, 5}) req.add_dice(d);
    req.set_rolls_left(2);

    GameStateT<Yams1v1> state;
    GameContextT<Yams1v1> ctx;
    std::string error;
    EXPECT_FALSE(build_state_from_request<Yams1v1>(req, state, ctx, &error));
    EXPECT_FALSE(error.empty());
}

TEST_F(RequestBuilderTest, RejectsUnsortedDice) {
    proyams::ai::ActionRequest req;
    req.set_variant(proyams::ai::ONE_V_ONE);
    for (int i = 0; i < Yams1v1::kNumPlayers * kNumColumns * kNumRows; ++i) req.add_cells(-1);
    for (int c = 0; c < kNumColumns; ++c) req.add_coefficients(kCoefficients[c]);
    req.set_current_player(0);
    for (int8_t d : {5, 2, 3, 4, 1}) req.add_dice(d);  // not sorted
    req.set_rolls_left(2);

    GameStateT<Yams1v1> state;
    GameContextT<Yams1v1> ctx;
    std::string error;
    EXPECT_FALSE(build_state_from_request<Yams1v1>(req, state, ctx, &error));
    EXPECT_FALSE(error.empty());
}

TEST_F(RequestBuilderTest, RejectsOutOfRangeCurrentPlayer) {
    proyams::ai::ActionRequest req;
    req.set_variant(proyams::ai::ONE_V_ONE);
    for (int i = 0; i < Yams1v1::kNumPlayers * kNumColumns * kNumRows; ++i) req.add_cells(-1);
    for (int c = 0; c < kNumColumns; ++c) req.add_coefficients(kCoefficients[c]);
    req.set_current_player(5);  // only 0/1 valid for 1v1
    for (int8_t d : {1, 2, 3, 4, 5}) req.add_dice(d);
    req.set_rolls_left(2);

    GameStateT<Yams1v1> state;
    GameContextT<Yams1v1> ctx;
    std::string error;
    EXPECT_FALSE(build_state_from_request<Yams1v1>(req, state, ctx, &error));
    EXPECT_FALSE(error.empty());
}

TEST_F(RequestBuilderTest, RejectsNonCanonicalCoefficient) {
    proyams::ai::ActionRequest req;
    req.set_variant(proyams::ai::ONE_V_ONE);
    for (int i = 0; i < Yams1v1::kNumPlayers * kNumColumns * kNumRows; ++i) req.add_cells(-1);
    req.add_coefficients(7);  // not one of {8,10,12,14,16,18}
    for (int c = 1; c < kNumColumns; ++c) req.add_coefficients(kCoefficients[c]);
    req.set_current_player(0);
    for (int8_t d : {1, 2, 3, 4, 5}) req.add_dice(d);
    req.set_rolls_left(2);

    GameStateT<Yams1v1> state;
    GameContextT<Yams1v1> ctx;
    std::string error;
    EXPECT_FALSE(build_state_from_request<Yams1v1>(req, state, ctx, &error));
    EXPECT_FALSE(error.empty());
}
