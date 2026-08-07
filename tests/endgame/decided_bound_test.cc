#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include "endgame/decided_bound.h"
#include "endgame/exact_solver.h"
#include "engine/board_init.h"
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "engine/game_rules.h"
#include "engine/rng.h"
#include "engine/scoring.h"

namespace {

class DecidedBoundTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { init_precomputed_tables(tables); }

    void SetUp() override {
        old_rules = game_rules();
        set_game_rules(GameRules{/*yams_first_roll_bonus=*/true});
    }
    void TearDown() override { set_game_rules(old_rules); }

    // Drive a board forward by choosing a uniformly random legal afterstate.
    // This walks the same request space the exact solver searches, so the
    // sampled tails are reachable positions rather than hand-built ones.
    static BoardState random_tail_board(uint64_t seed, int target_horizon) {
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
            rebuild_context_from_board<Yams1v1>(board, ctx);
            solver_get_requests<Yams1v1>(state, ctx, tables, *buffers);
            EXPECT_GT(buffers->request_count, 0);
            const int pick = rng.uniform_int(0, buffers->request_count - 1);
            board = exact_make_canonical_afterstate<Yams1v1>(
                        board, ctx, buffers->requests[pick])
                        .board;
        }
        return board;
    }

    // All cells scratched except the listed ones, which stay open.
    static BoardState scratched_board_with_open_cells(
        std::initializer_list<std::array<int, 3>> open) {
        BoardState board{};
        for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
            for (int c = 0; c < kNumColumns; ++c) {
                for (int r = 0; r < kNumRows; ++r) board.cells[p][c][r] = 0;
            }
        }
        for (int c = 0; c < kNumColumns; ++c) board.coefficients[c] = kCoefficients[c];
        board.cells_filled = Yams1v1::kTotalCells;
        board.current_player = 0;
        for (const auto& cell : open) {
            board.cells[cell[0]][cell[1]][cell[2]] = kCellEmpty;
            --board.cells_filled;
        }
        return board;
    }

    static int duel_of(const BoardState& board) {
        GameContext ctx;
        rebuild_context_from_board<Yams1v1>(board, ctx);
        return compute_duel<Yams1v1>(board, ctx);
    }

    // Every final board reachable from `board`, via the same legal request
    // enumeration the solver uses.
    static void collect_reachable_duels(const BoardState& board,
                                        std::vector<int>& out) {
        if (is_terminal<Yams1v1>(board)) {
            out.push_back(duel_of(board));
            return;
        }
        GameState state{};
        state.board = board;
        state.rolls_left = 2;
        GameContext ctx;
        rebuild_context_from_board<Yams1v1>(board, ctx);
        auto buffers = std::make_unique<SolverBuffers>();
        solver_get_requests<Yams1v1>(state, ctx, tables, *buffers);
        for (int i = 0; i < buffers->request_count; ++i) {
            collect_reachable_duels(
                exact_make_canonical_afterstate<Yams1v1>(
                    board, ctx, buffers->requests[i])
                    .board,
                out);
        }
    }

    static PrecomputedTables tables;
    GameRules old_rules{};
};

PrecomputedTables DecidedBoundTest::tables;

// The soundness property the pruning rests on: no continuation can produce a
// duel margin outside [worst case for player 0, best case for player 0].
TEST_F(DecidedBoundTest, BoundsContainEveryReachableFinalMargin) {
    for (uint64_t seed = 1; seed <= 400; ++seed) {
        for (int horizon = 1; horizon <= 3; ++horizon) {
            const BoardState board = random_tail_board(seed * 977, horizon);
            const int upper = endgame_extremal_duel_margin<Yams1v1>(board, 0);
            const int lower = endgame_extremal_duel_margin<Yams1v1>(board, 1);
            ASSERT_LE(lower, upper) << "seed " << seed << " h " << horizon;

            std::vector<int> reachable;
            collect_reachable_duels(board, reachable);
            ASSERT_FALSE(reachable.empty());
            const int observed_min =
                *std::min_element(reachable.begin(), reachable.end());
            const int observed_max =
                *std::max_element(reachable.begin(), reachable.end());
            EXPECT_GE(observed_min, lower)
                << "lower bound violated at seed " << seed << " h " << horizon;
            EXPECT_LE(observed_max, upper)
                << "upper bound violated at seed " << seed << " h " << horizon;
        }
    }
}

// The Golden Rule floor on SS is the *global* maximum across players, while
// the interlock ceiling is the player's own LS. Those two can become jointly
// unsatisfiable, forcing a cell that still looks open to scratch. The ceiling
// must notice, otherwise the bound keeps crediting a dead cell and refuses
// prunes it should have taken.
TEST_F(DecidedBoundTest, CrossPlayerGoldenRuleClosesTheSmallSumWindow) {
    // Player 0 banked LS=25 with SS still open; player 1 has since banked
    // SS=26. Player 0's SS must now be >= 26 (Golden Rule) and < 25
    // (interlock), so it can only ever score 0.
    BoardState board = scratched_board_with_open_cells(
        {{0, kColFree, kRowSS}, {1, kColFree, kRowY}});
    board.cells[0][kColFree][kRowLS] = 25;
    board.cells[1][kColFree][kRowSS] = 26;

    GameContext ctx;
    rebuild_context_from_board<Yams1v1>(board, ctx);
    ASSERT_EQ(ctx.golden_max[kColFree][kRowSS], 26);
    EXPECT_EQ(validate_score<Yams1v1>(kRowSS, 24, 0, kColFree, board, ctx), 0)
        << "fixture no longer exercises the unsatisfiable SS window";
    EXPECT_EQ(validate_score<Yams1v1>(kRowSS, 29, 0, kColFree, board, ctx), 0);

    std::vector<int> reachable;
    collect_reachable_duels(board, reachable);
    ASSERT_FALSE(reachable.empty());
    const int observed_min = *std::min_element(reachable.begin(), reachable.end());
    const int observed_max = *std::max_element(reachable.begin(), reachable.end());

    // The only other open cell is player 1's Yams, which can freely take its
    // row maximum or scratch, so with the dead SS recognised both extremes are
    // themselves reachable and the envelope collapses onto the true range.
    // Crediting SS with 24 instead would leave the upper bound strictly loose.
    EXPECT_EQ(endgame_extremal_duel_margin<Yams1v1>(board, 0), observed_max);
    EXPECT_EQ(endgame_extremal_duel_margin<Yams1v1>(board, 1), observed_min);
}

// A decided verdict must agree with every reachable final, including the
// strictness rule that a zero margin is a draw and therefore never decided.
TEST_F(DecidedBoundTest, DecidedVerdictAgreesWithExhaustiveEnumeration) {
    int decided_seen = 0;
    for (uint64_t seed = 1; seed <= 400; ++seed) {
        for (int horizon = 1; horizon <= 3; ++horizon) {
            const BoardState board = random_tail_board(seed * 613 + 7, horizon);
            const EndgameDecision decision = endgame_decided_bound<Yams1v1>(board);
            if (decision == EndgameDecision::kUndecided) continue;
            ++decided_seen;
            std::vector<int> reachable;
            collect_reachable_duels(board, reachable);
            for (const int margin : reachable) {
                if (decision == EndgameDecision::kPlayer0Wins) {
                    EXPECT_GT(margin, 0) << "seed " << seed << " h " << horizon;
                } else {
                    EXPECT_LT(margin, 0) << "seed " << seed << " h " << horizon;
                }
            }
        }
    }
    EXPECT_GT(decided_seen, 0) << "fixtures never exercised a decided verdict";
}

// Pruning is an optimisation, not an approximation: same values, fewer nodes.
//
// Not bit-for-bit, though. The dice transition probabilities sum to
// 1 - 2.554e-15 rather than exactly 1, so the brute-force recursion evaluates a
// certain win as 1 - O(1e-15) and every "1 - next_player_value" flip carries
// that residue down. Pruning short-circuits to an exact 0.0/1.0, so where the
// two differ the pruned value is the more accurate one. Bound the drift far
// below anything a BCE target could notice.
TEST_F(DecidedBoundTest, PrunedSearchReproducesBruteForceValues) {
    constexpr double kMaxDrift = 1e-12;
    uint64_t total_prunes = 0;
    uint64_t pruned_live_nodes = 0;
    uint64_t brute_live_nodes = 0;
    double worst_drift = 0.0;

    for (uint64_t seed = 1; seed <= 10; ++seed) {
        for (int horizon = 1; horizon <= 4; ++horizon) {
            const BoardState board = random_tail_board(seed * 1361 + 3, horizon);

            ExactEndgameSolver brute(horizon, tables);
            brute.set_decidedness_pruning(false);
            const ExactLiveEvaluation expected = brute.evaluate_live_pre_roll(board);
            brute_live_nodes += brute.stats().live_nodes;

            ExactEndgameSolver pruned(horizon, tables);
            pruned.set_decidedness_pruning(true);
            const ExactLiveEvaluation actual = pruned.evaluate_live_pre_roll(board);
            total_prunes += pruned.stats().decided_prunes;
            pruned_live_nodes += pruned.stats().live_nodes;

            worst_drift = std::max(
                worst_drift,
                std::abs(actual.pre_roll_value - expected.pre_roll_value));
            EXPECT_NEAR(actual.pre_roll_value, expected.pre_roll_value, kMaxDrift)
                << "seed " << seed << " horizon " << horizon;
            ASSERT_EQ(actual.immediate_requests.size(),
                      expected.immediate_requests.size());
            for (size_t i = 0; i < expected.immediate_requests.size(); ++i) {
                const double got = actual.immediate_requests[i].value;
                const double want = expected.immediate_requests[i].value;
                worst_drift = std::max(worst_drift, std::abs(got - want));
                EXPECT_NEAR(got, want, kMaxDrift)
                    << "request " << i << " seed " << seed << " h " << horizon;
            }
        }
    }
    EXPECT_GT(total_prunes, 0u) << "pruning never fired on the fixtures";
    EXPECT_LT(pruned_live_nodes, brute_live_nodes);
    std::cout << "worst pruned-vs-brute drift: " << worst_drift
              << " (pruned side is the exact 0/1)\n";
}

// The column cache is a pure optimisation for callers that walk a turn's
// afterstates: it must agree with a from-scratch evaluation on every request,
// including the ones where the placement triggers SS/LS destruction.
TEST_F(DecidedBoundTest, ColumnCacheMatchesWholeBoardEvaluation) {
    int checked = 0;
    for (uint64_t seed = 1; seed <= 8; ++seed) {
        for (const int horizon : {120, 60, 20, 4}) {
            const BoardState board = random_tail_board(seed * 4409 + 1, horizon);
            EndgameExtremalColumns base;
            endgame_extremal_init<Yams1v1>(board, base);
            for (int optimist = 0; optimist < Yams1v1::kNumPlayers; ++optimist) {
                EXPECT_EQ(base.total[optimist],
                          endgame_extremal_duel_margin<Yams1v1>(board, optimist));
            }

            GameState state{};
            state.board = board;
            state.rolls_left = 2;
            GameContext ctx;
            rebuild_context_from_board<Yams1v1>(board, ctx);
            auto buffers = std::make_unique<SolverBuffers>();
            solver_get_requests<Yams1v1>(state, ctx, tables, *buffers);
            for (int i = 0; i < buffers->request_count; ++i) {
                const AfterstateRequest& request = buffers->requests[i];
                const BoardState after =
                    exact_make_canonical_afterstate<Yams1v1>(board, ctx, request)
                        .board;
                ASSERT_EQ(endgame_decided_with_cache<Yams1v1>(
                              after, base, request.placement.column),
                          endgame_decided_bound<Yams1v1>(after))
                    << "seed " << seed << " h " << horizon << " request " << i;
                ++checked;
            }
        }
    }
    EXPECT_GT(checked, 500);
}

TEST_F(DecidedBoundTest, HopelessAndBalancedPositionsAreClassified) {
    // Player 1 has banked a large Yams in the richest column; player 0's whole
    // sheet is scratched apart from one open cell that cannot close the gap.
    BoardState board{};
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) board.cells[p][c][r] = 0;
        }
    }
    for (int c = 0; c < kNumColumns; ++c) board.coefficients[c] = kCoefficients[c];
    board.cells_filled = Yams1v1::kTotalCells;
    board.current_player = 0;
    board.cells[0][kColFree][kRow1s] = kCellEmpty;
    --board.cells_filled;
    board.cells[1][kColFree][kRowY] = 100;
    EXPECT_EQ(endgame_decided_bound<Yams1v1>(board), EndgameDecision::kPlayer1Wins);

    // Mirror the same advantage onto player 0 and the verdict must flip.
    BoardState mirrored = board;
    std::swap(mirrored.cells[0][kColFree][kRowY], mirrored.cells[1][kColFree][kRowY]);
    mirrored.cells[1][kColFree][kRow1s] = kCellEmpty;
    mirrored.cells[0][kColFree][kRow1s] = 0;
    EXPECT_EQ(endgame_decided_bound<Yams1v1>(mirrored), EndgameDecision::kPlayer0Wins);

    // An all-zero board is an exact draw, so no strict verdict is available.
    BoardState drawn = board;
    drawn.cells[1][kColFree][kRowY] = 0;
    drawn.cells[0][kColFree][kRow1s] = kCellEmpty;
    EXPECT_EQ(endgame_decided_bound<Yams1v1>(drawn), EndgameDecision::kUndecided);
}

}  // namespace
