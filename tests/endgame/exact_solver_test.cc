#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include "endgame/exact_solver.h"
#include "engine/board_init.h"
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "engine/game_rules.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"

namespace {

struct OpenCell {
    int player;
    int column;
    int row;
};

BoardState make_tail_board(std::initializer_list<OpenCell> open_cells,
                           int current_player) {
    BoardState board{};
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) {
                board.cells[p][c][r] = 0;
            }
        }
    }
    for (int c = 0; c < kNumColumns; ++c) {
        board.coefficients[c] = kCoefficients[c];
    }
    board.current_player = static_cast<int8_t>(current_player);
    board.cells_filled = Yams1v1::kTotalCells;
    for (const OpenCell& cell : open_cells) {
        board.cells[cell.player][cell.column][cell.row] = kCellEmpty;
        --board.cells_filled;
    }
    return board;
}

double reference_terminal_value(const BoardState& board, int perspective) {
    GameContext ctx;
    rebuild_context_from_board(board, ctx);
    const int duel = compute_duel(board, ctx);
    if (duel == 0) return 0.5;
    return ((duel > 0) == (perspective == 0)) ? 1.0 : 0.0;
}

double reference_live_pre_roll(const BoardState& board,
                               const PrecomputedTables& tables);

double reference_afterstate_value(const ExactAfterstate& afterstate,
                                  const PrecomputedTables& tables) {
    if (is_terminal(afterstate.board)) {
        return reference_terminal_value(afterstate.board,
                                        afterstate.perspective_player);
    }
    const double next_value = reference_live_pre_roll(afterstate.board, tables);
    return afterstate.perspective_player == afterstate.board.current_player
               ? next_value
               : 1.0 - next_value;
}

double transition_ev(const std::array<double, kNumDiceStates>& values,
                     int held_config,
                     const PrecomputedTables& tables) {
    const int count = tables.transition_count[held_config];
    const Transition* transitions =
        tables.all_transitions.data() + tables.transition_offset[held_config];
    double value = 0.0;
    for (int i = 0; i < count; ++i) {
        value += transitions[i].probability *
                 values[transitions[i].target_state_id];
    }
    return value;
}

// Deliberately independent turn evaluator: construct the stop values and all
// three reroll layers directly instead of calling solver_resolve or the public
// pre-roll helper. This is slow and test-only, but keeps the exact recursion's
// primary oracle structurally separate from its production turn operator.
double reference_live_pre_roll(const BoardState& board,
                               const PrecomputedTables& tables) {
    GameContext ctx;
    rebuild_context_from_board(board, ctx);

    GameState state{};
    state.board = board;
    state.rolls_left = 2;
    SolverBuffers requests{};
    solver_get_requests(state, ctx, tables, requests);

    std::vector<double> request_values(
        static_cast<size_t>(requests.request_count));
    for (int i = 0; i < requests.request_count; ++i) {
        request_values[static_cast<size_t>(i)] = reference_afterstate_value(
            exact_make_canonical_afterstate(board, requests.requests[i]), tables);
    }

    std::array<double, kNumDiceStates> v0{};
    std::array<double, kNumDiceStates> v1{};
    std::array<double, kNumDiceStates> v2{};
    std::array<double, kNumDiceStates> stop{};

    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        double best_any = -std::numeric_limits<double>::infinity();
        double best_no_turbo = -std::numeric_limits<double>::infinity();
        for (int cell = 0; cell < requests.num_legal_cells; ++cell) {
            const int col = requests.cell_cols[cell];
            const int row = requests.cell_rows[cell];
            const int raw = tables.score_tables.dice_score[sid][row];
            const int request_idx =
                raw > 0 && requests.req_map[cell][raw] >= 0
                    ? requests.req_map[cell][raw]
                    : requests.scratch_map[cell];
            if (request_idx < 0) {
                ADD_FAILURE() << "reference evaluator could not map a stop request";
                return std::numeric_limits<double>::quiet_NaN();
            }
            const double value = request_values[static_cast<size_t>(request_idx)];
            best_any = std::max(best_any, value);
            if (col != kColTurbo) best_no_turbo = std::max(best_no_turbo, value);
        }
        stop[sid] = best_any;
        v0[sid] = best_no_turbo;
    }

    const int player = board.current_player;
    const bool forced_to_stop_on_second_roll =
        ctx.non_turbo_cells_remaining[player] == 0;
    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        double best = stop[sid];
        if (!forced_to_stop_on_second_roll) {
            for (int mask = 0; mask < kNumHoldMasks; ++mask) {
                best = std::max(best,
                                transition_ev(v0, tables.moves[sid][mask], tables));
            }
        }
        v1[sid] = best;
    }

    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        double best = stop[sid];
        for (int mask = 0; mask < kNumHoldMasks; ++mask) {
            best = std::max(best,
                            transition_ev(v1, tables.moves[sid][mask], tables));
        }
        v2[sid] = best;
    }

    double lucky_value = -std::numeric_limits<double>::infinity();
    if (game_rules().yams_first_roll_bonus) {
        for (int cell = 0; cell < requests.num_legal_cells; ++cell) {
            const int col = requests.cell_cols[cell];
            const int row = requests.cell_rows[cell];
            const int bonus = calculate_yams_bonus_score(
                row, player, col, board, ctx);
            const int request_idx =
                bonus > 0 && requests.req_map[cell][bonus] >= 0
                    ? requests.req_map[cell][bonus]
                    : requests.scratch_map[cell];
            if (request_idx < 0) {
                ADD_FAILURE() << "reference evaluator could not map a Lucky Yams request";
                return std::numeric_limits<double>::quiet_NaN();
            }
            lucky_value = std::max(
                lucky_value, request_values[static_cast<size_t>(request_idx)]);
        }
    }

    const int no_dice_held = tables.moves[0][0];
    const int count = tables.transition_count[no_dice_held];
    const Transition* first_rolls =
        tables.all_transitions.data() + tables.transition_offset[no_dice_held];
    double result = 0.0;
    for (int i = 0; i < count; ++i) {
        const int sid = first_rolls[i].target_state_id;
        const bool yams = tables.id_to_state[sid].front() ==
                          tables.id_to_state[sid].back();
        result += first_rolls[i].probability *
                  ((game_rules().yams_first_roll_bonus && yams)
                       ? lucky_value
                       : v2[sid]);
    }
    return result;
}

BoardState swap_players(BoardState board) {
    for (int c = 0; c < kNumColumns; ++c) {
        for (int r = 0; r < kNumRows; ++r) {
            std::swap(board.cells[0][c][r], board.cells[1][c][r]);
        }
    }
    board.current_player = static_cast<int8_t>(1 - board.current_player);
    return board;
}

class ExactSolverTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        init_precomputed_tables(tables);
    }

    void SetUp() override {
        old_rules = game_rules();
        set_game_rules(GameRules{/*yams_first_roll_bonus=*/true});
    }

    void TearDown() override {
        set_game_rules(old_rules);
    }

    static PrecomputedTables tables;
    GameRules old_rules{};
};

PrecomputedTables ExactSolverTest::tables;

TEST_F(ExactSolverTest, TerminalD0WinLossAndDrawFromBothPerspectives) {
    ExactEndgameSolver solver(/*max_live_depth=*/0, tables);

    BoardState draw = make_tail_board({}, /*current_player=*/1);
    EXPECT_DOUBLE_EQ(solver.value_afterstate(draw, 0), 0.5);
    EXPECT_DOUBLE_EQ(solver.value_afterstate(draw, 1), 0.5);

    BoardState player_zero_win = draw;
    player_zero_win.cells[0][kColFree][kRow1s] = 5;
    EXPECT_DOUBLE_EQ(solver.value_afterstate(player_zero_win, 0), 1.0);
    EXPECT_DOUBLE_EQ(solver.value_afterstate(player_zero_win, 1), 0.0);

    BoardState player_one_win = draw;
    player_one_win.cells[1][kColFree][kRow1s] = 5;
    EXPECT_DOUBLE_EQ(solver.value_afterstate(player_one_win, 0), 0.0);
    EXPECT_DOUBLE_EQ(solver.value_afterstate(player_one_win, 1), 1.0);

    const ExactSolveStats& stats = solver.stats();
    EXPECT_EQ(stats.live_nodes, 0u);
    EXPECT_EQ(stats.request_afterstates, 0u);
    EXPECT_EQ(stats.terminal_nodes, 1u);
}

TEST_F(ExactSolverTest, LiveDepthOneMatchesIndependentFinalTurnEnumerator) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    std::vector<BoardState> fixtures;

    BoardState upper = make_tail_board(
        {{0, kColFree, kRow5s}}, /*current_player=*/0);
    upper.cells[1][kColFree][kRow5s] = 20;
    fixtures.push_back(upper);

    BoardState lower = make_tail_board(
        {{1, kColDown, kRowFH}}, /*current_player=*/1);
    lower.cells[0][kColDown][kRowFH] = 50;
    fixtures.push_back(lower);

    BoardState turbo = make_tail_board(
        {{0, kColTurbo, kRow6s}}, /*current_player=*/0);
    turbo.cells[1][kColTurbo][kRow6s] = 18;
    fixtures.push_back(turbo);

    ExactEndgameSolver solver(/*max_live_depth=*/1, tables);
    for (const BoardState& board : fixtures) {
        const double expected = reference_live_pre_roll(board, tables);
        const ExactLiveEvaluation actual = solver.evaluate_live_pre_roll(board);
        EXPECT_NEAR(actual.pre_roll_value, expected, 1e-12);
        ASSERT_FALSE(actual.immediate_requests.empty());
        EXPECT_EQ(solver.stats().live_nodes, 1u);
        EXPECT_EQ(solver.stats().request_afterstates,
                  actual.immediate_requests.size());
        EXPECT_EQ(solver.stats().terminal_nodes,
                  actual.immediate_requests.size());
        for (const ExactRequestValue& request : actual.immediate_requests) {
            EXPECT_TRUE(is_terminal(request.board));
            EXPECT_EQ(request.perspective_player, board.current_player);
            EXPECT_DOUBLE_EQ(
                request.value,
                reference_terminal_value(request.board, request.perspective_player));
        }
    }
}

TEST_F(ExactSolverTest, LiveDepthTwoFixturesMatchSlowReferenceRecursion) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    std::vector<BoardState> fixtures;

    BoardState first = make_tail_board(
        {{0, kColFree, kRow2s}, {1, kColTurbo, kRow3s}},
        /*current_player=*/0);
    first.cells[1][kColFree][kRow2s] = 6;
    first.cells[0][kColTurbo][kRow3s] = 9;
    fixtures.push_back(first);

    BoardState second = make_tail_board(
        {{1, kColUp, kRow1s}, {0, kColDown, kRow6s}},
        /*current_player=*/1);
    second.cells[0][kColUp][kRow1s] = 3;
    second.cells[1][kColDown][kRow6s] = 18;
    fixtures.push_back(second);

    ExactEndgameSolver solver(/*max_live_depth=*/2, tables);
    for (const BoardState& board : fixtures) {
        EXPECT_NEAR(solver.evaluate_live_pre_roll(board).pre_roll_value,
                    reference_live_pre_roll(board, tables), 1e-12);
    }
}

TEST_F(ExactSolverTest, PerspectiveComplementAndStructuralPlayerSwap) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    BoardState live = make_tail_board(
        {{0, kColFree, kRow4s}, {1, kColFree, kRow5s}},
        /*current_player=*/0);
    live.cells[1][kColFree][kRow4s] = 12;
    live.cells[0][kColFree][kRow5s] = 15;

    const AfterstateRequest request{{kColFree, kRow4s}, 20};
    const ExactAfterstate afterstate =
        exact_make_canonical_afterstate(live, request);
    ASSERT_FALSE(is_terminal(afterstate.board));

    ExactEndgameSolver solver(/*max_live_depth=*/1, tables);
    const double player_zero = solver.value_afterstate(afterstate.board, 0);
    const double player_one = solver.value_afterstate(afterstate.board, 1);
    EXPECT_NEAR(player_one, 1.0 - player_zero, 1e-12);

    const BoardState swapped = swap_players(afterstate.board);
    EXPECT_NEAR(solver.value_afterstate(swapped, 0), 1.0 - player_zero, 1e-12);

    BoardState draw = make_tail_board({}, /*current_player=*/0);
    EXPECT_DOUBLE_EQ(solver.value_afterstate(draw, 0), 0.5);
    EXPECT_DOUBLE_EQ(solver.value_afterstate(swap_players(draw), 0), 0.5);
}

TEST_F(ExactSolverTest, LuckyYamsAffectsTerminalAndMatchesNonterminalReference) {
    BoardState terminal_tail = make_tail_board(
        {{0, kColFree, kRow5s}}, /*current_player=*/0);
    terminal_tail.cells[1][kColFree][kRow5s] = 20;
    ExactEndgameSolver depth_one(/*max_live_depth=*/1, tables);

    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    const double without_bonus =
        depth_one.evaluate_live_pre_roll(terminal_tail).pre_roll_value;
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/true});
    const double with_bonus =
        depth_one.evaluate_live_pre_roll(terminal_tail).pre_roll_value;
    EXPECT_GT(with_bonus, without_bonus);
    EXPECT_NEAR(with_bonus, reference_live_pre_roll(terminal_tail, tables), 1e-12);

    BoardState nonterminal_tail = make_tail_board(
        {{0, kColFree, kRow5s}, {1, kColFree, kRow1s}},
        /*current_player=*/0);
    nonterminal_tail.cells[1][kColFree][kRow5s] = 20;
    nonterminal_tail.cells[0][kColFree][kRow1s] = 3;
    ExactEndgameSolver depth_two(/*max_live_depth=*/2, tables);
    EXPECT_NEAR(depth_two.evaluate_live_pre_roll(nonterminal_tail).pre_roll_value,
                reference_live_pre_roll(nonterminal_tail, tables), 1e-12);
}

TEST_F(ExactSolverTest, CanonicalAfterstateAppliesSsLsMutualDestruction) {
    BoardState board = make_tail_board(
        {{0, kColFree, kRowSS}}, /*current_player=*/0);
    board.cells[0][kColFree][kRowLS] = 30;

    GameContext before_ctx;
    rebuild_context_from_board(board, before_ctx);
    const int raw_before =
        compute_column_raw_score(board, before_ctx, 0, kColFree);

    const ExactAfterstate afterstate = exact_make_canonical_afterstate(
        board, AfterstateRequest{{kColFree, kRowSS}, 0});
    EXPECT_TRUE(is_terminal(afterstate.board));
    EXPECT_EQ(afterstate.board.current_player, 0);
    EXPECT_EQ(afterstate.perspective_player, 0);
    EXPECT_EQ(afterstate.board.cells[0][kColFree][kRowLS], 0);

    GameContext after_ctx;
    rebuild_context_from_board(afterstate.board, after_ctx);
    EXPECT_LT(compute_column_raw_score(afterstate.board, after_ctx, 0, kColFree),
              raw_before);

    ExactEndgameSolver solver(/*max_live_depth=*/1, tables);
    const ExactLiveEvaluation evaluation = solver.evaluate_live_pre_roll(board);
    const auto scratch = std::find_if(
        evaluation.immediate_requests.begin(),
        evaluation.immediate_requests.end(),
        [](const ExactRequestValue& item) { return item.request.score == 0; });
    ASSERT_NE(scratch, evaluation.immediate_requests.end());
    EXPECT_EQ(scratch->board.cells[0][kColFree][kRowLS], 0);
    EXPECT_DOUBLE_EQ(scratch->value,
                     reference_terminal_value(scratch->board, 0));
}

TEST_F(ExactSolverTest, GoldenRuleFiltersRequests) {
    BoardState board = make_tail_board(
        {{0, kColFree, kRow5s}}, /*current_player=*/0);
    board.cells[1][kColFree][kRow5s] = 25;

    ExactEndgameSolver solver(/*max_live_depth=*/1, tables);
    const ExactLiveEvaluation evaluation = solver.evaluate_live_pre_roll(board);
    ASSERT_FALSE(evaluation.immediate_requests.empty());
    for (const ExactRequestValue& request : evaluation.immediate_requests) {
        EXPECT_TRUE(request.request.score == 0 || request.request.score >= 25);
    }
    EXPECT_NE(std::find_if(evaluation.immediate_requests.begin(),
                           evaluation.immediate_requests.end(),
                           [](const ExactRequestValue& request) {
                               return request.request.score == 25;
                           }),
              evaluation.immediate_requests.end());
}

TEST_F(ExactSolverTest, TurboOnlyTailHonorsForcedSecondRollPlacement) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    BoardState board = make_tail_board(
        {{0, kColTurbo, kRow5s}}, /*current_player=*/0);
    board.cells[1][kColTurbo][kRow5s] = 15;

    GameContext ctx;
    rebuild_context_from_board(board, ctx);
    ASSERT_EQ(ctx.non_turbo_cells_remaining[0], 0);
    ASSERT_EQ(ctx.legal_no_turbo[0].count, 0);
    ASSERT_EQ(ctx.legal_all[0].count, 1);

    ExactEndgameSolver solver(/*max_live_depth=*/1, tables);
    EXPECT_NEAR(solver.evaluate_live_pre_roll(board).pre_roll_value,
                reference_live_pre_roll(board, tables), 1e-12);
}

TEST_F(ExactSolverTest, RepeatedSolveIsValueAndNodeCountDeterministic) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    BoardState board = make_tail_board(
        {{0, kColFree, kRow2s}, {1, kColFree, kRow3s}},
        /*current_player=*/0);
    ExactEndgameSolver solver(/*max_live_depth=*/2, tables);

    const double first = solver.evaluate_live_pre_roll(board).pre_roll_value;
    const ExactSolveStats first_stats = solver.stats();
    const double second = solver.evaluate_live_pre_roll(board).pre_roll_value;
    const ExactSolveStats second_stats = solver.stats();

    EXPECT_DOUBLE_EQ(first, second);
    EXPECT_EQ(first_stats.live_nodes, second_stats.live_nodes);
    EXPECT_EQ(first_stats.request_afterstates,
              second_stats.request_afterstates);
    EXPECT_EQ(first_stats.terminal_nodes, second_stats.terminal_nodes);
    EXPECT_GT(first_stats.live_nodes, 1u);
}

TEST_F(ExactSolverTest, HorizonIdentityUsesExplicitPlacingPerspective) {
    set_game_rules(GameRules{/*yams_first_roll_bonus=*/false});
    BoardState live = make_tail_board(
        {{0, kColFree, kRow2s}, {1, kColFree, kRow3s}},
        /*current_player=*/0);
    const ExactAfterstate stored = exact_make_canonical_afterstate(
        live, AfterstateRequest{{kColFree, kRow2s}, 10});
    ASSERT_FALSE(is_terminal(stored.board));
    ASSERT_EQ(stored.perspective_player, 0);
    ASSERT_EQ(stored.board.current_player, 1);

    ExactEndgameSolver solver(/*max_live_depth=*/1, tables);
    const double stored_value =
        solver.value_afterstate(stored.board, stored.perspective_player);
    const double next_live_value =
        solver.evaluate_live_pre_roll(stored.board).pre_roll_value;
    EXPECT_NEAR(stored_value, 1.0 - next_live_value, 1e-12);
}

// Walk a real game forward to a chosen fill level so the fixture has live upper
// sections and open columns — the states whose DP reach-probability features are
// non-trivial. A fully-scratched tail board would compare those vacuously.
BoardState walk_to_horizon(uint64_t seed, int target_horizon,
                           const PrecomputedTables& tables) {
    RNG rng(seed);
    BoardState board{};
    GameContext ctx{};
    init_board<Yams1v1>(board, rng);
    init_context<Yams1v1>(ctx, board);
    auto buffers = std::make_unique<SolverBuffers>();
    while (Yams1v1::kTotalCells - static_cast<int>(board.cells_filled) >
           target_horizon) {
        GameState state{};
        state.board = board;
        state.rolls_left = 2;
        rebuild_context_from_board(board, ctx);
        solver_get_requests(state, ctx, tables, *buffers);
        const int pick = rng.uniform_int(0, buffers->request_count - 1);
        board = exact_make_canonical_afterstate(board, ctx,
                                                buffers->requests[pick])
                    .board;
    }
    return board;
}

TEST_F(ExactSolverTest, CanonicalStoredTensorMatchesRequestTensorV1Prefix) {
    std::vector<BoardState> fixtures;
    fixtures.push_back(make_tail_board(
        {{0, kColFree, kRow2s}, {1, kColFree, kRow3s}}, /*current_player=*/0));
    // Mid-game states, where the DP-derived features actually carry signal.
    for (uint64_t seed = 1; seed <= 6; ++seed) {
        for (const int horizon : {110, 70, 30, 8}) {
            fixtures.push_back(walk_to_horizon(seed * 7919, horizon, tables));
        }
    }

    int compared_requests = 0;
    for (const BoardState& live : fixtures) {
        GameContext live_ctx;
        rebuild_context_from_board(live, live_ctx);
        GameState state{};
        state.board = live;
        state.rolls_left = 2;
        auto buffers = std::make_unique<SolverBuffers>();
        solver_get_requests(state, live_ctx, tables, *buffers);
        ASSERT_GT(buffers->request_count, 0);

        std::vector<float> request_tensors(
            static_cast<size_t>(buffers->request_count) * Yams1v1::kTensorSize);
        generate_tensor_batch(live, live_ctx, live.current_player,
                              buffers->requests, buffers->request_count, tables,
                              request_tensors.data());

        for (int r = 0; r < buffers->request_count; ++r) {
            const ExactAfterstate stored = exact_make_canonical_afterstate(
                live, live_ctx, buffers->requests[r]);
            GameContext stored_ctx;
            rebuild_context_from_board(stored.board, stored_ctx);
            std::array<float, Yams1v1::kTensorSize> stored_tensor{};
            generate_tensor(stored.board, stored_ctx, stored.perspective_player,
                            tables, stored_tensor.data());
            const float* expected =
                request_tensors.data() +
                static_cast<size_t>(r) * Yams1v1::kTensorSize;
            for (int i = 0; i < Yams1v1::kTensorSizeV1; ++i) {
                ASSERT_FLOAT_EQ(expected[i], stored_tensor[static_cast<size_t>(i)])
                    << "V1 tensor feature " << i << ", request " << r
                    << ", cells_filled " << live.cells_filled;
            }
            ++compared_requests;
        }
    }
    EXPECT_GT(compared_requests, 100);
}

}  // namespace
