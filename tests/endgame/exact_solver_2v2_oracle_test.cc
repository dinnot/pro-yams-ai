// Independent shallow oracle for the four-seat exact solver.
//
// This deliberately does not call solver_get_requests,
// solver_compute_pre_roll_ev, exact_make_canonical_afterstate, or any of the
// exact solver's recursion. It enumerates the 252 sorted dice states and every
// hold transition itself, scores actual legal placements through the engine,
// applies their side effects, and performs a fresh expectimax at D_1/D_2.
// That makes it capable of catching a shared request-map or turn-DP fault that
// the older production-identity probes cannot see.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/placement.h"
#include "engine/scoring.h"
#include "solver/precomputed_tables.h"

namespace {

using G = Yams2v2;
using Board = BoardStateT<G>;
using Context = GameContextT<G>;

constexpr double kOracleTolerance = 1e-11;

int dice_key(const std::array<int8_t, kNumDice>& dice) {
    int key = 0;
    for (const int8_t die : dice) key = key * 7 + die;
    return key;
}

// Reroll probabilities constructed from face enumeration, independently of
// PrecomputedTables::moves/all_transitions.
class IndependentDiceModel {
public:
    IndependentDiceModel() {
        std::array<int8_t, kNumDice> dice{};
        enumerate_sorted(/*at=*/0, /*minimum=*/1, dice);
        if (states_.size() != static_cast<size_t>(kNumDiceStates)) {
            throw std::runtime_error("independent dice enumeration did not produce 252 states");
        }
        for (int sid = 0; sid < kNumDiceStates; ++sid) {
            state_id_.emplace(dice_key(states_[static_cast<size_t>(sid)]), sid);
        }
        for (int sid = 0; sid < kNumDiceStates; ++sid) {
            for (int mask = 0; mask < kNumHoldMasks; ++mask) {
                build_transition(sid, mask);
            }
        }
        initial_ = transitions_[0][0];  // mask 0 holds nothing; source is irrelevant.
    }

    const std::array<int8_t, kNumDice>& state(int sid) const {
        return states_[static_cast<size_t>(sid)];
    }

    const std::vector<std::pair<int, double>>& transition(int sid, int mask) const {
        return transitions_[static_cast<size_t>(sid)][static_cast<size_t>(mask)];
    }

    const std::vector<std::pair<int, double>>& initial() const { return initial_; }

private:
    void enumerate_sorted(int at, int minimum,
                          std::array<int8_t, kNumDice>& dice) {
        if (at == kNumDice) {
            states_.push_back(dice);
            return;
        }
        for (int face = minimum; face <= 6; ++face) {
            dice[static_cast<size_t>(at)] = static_cast<int8_t>(face);
            enumerate_sorted(at + 1, face, dice);
        }
    }

    void build_transition(int sid, int mask) {
        std::array<int, kNumDiceStates> counts{};
        std::array<int8_t, kNumDice> combined{};
        int held = 0;
        for (int i = 0; i < kNumDice; ++i) {
            if ((mask & (1 << i)) != 0) {
                combined[static_cast<size_t>(held++)] =
                    states_[static_cast<size_t>(sid)][static_cast<size_t>(i)];
            }
        }
        const int rerolled = kNumDice - held;
        int outcomes = 0;
        std::function<void(int)> enumerate = [&](int at) {
            if (at == rerolled) {
                std::array<int8_t, kNumDice> sorted = combined;
                std::sort(sorted.begin(), sorted.end());
                const auto found = state_id_.find(dice_key(sorted));
                if (found == state_id_.end()) {
                    throw std::runtime_error("reroll produced an unknown sorted dice state");
                }
                ++counts[static_cast<size_t>(found->second)];
                ++outcomes;
                return;
            }
            for (int face = 1; face <= 6; ++face) {
                combined[static_cast<size_t>(held + at)] =
                    static_cast<int8_t>(face);
                enumerate(at + 1);
            }
        };
        enumerate(0);

        auto& out = transitions_[static_cast<size_t>(sid)][static_cast<size_t>(mask)];
        for (int target = 0; target < kNumDiceStates; ++target) {
            if (counts[static_cast<size_t>(target)] == 0) continue;
            out.emplace_back(target,
                             static_cast<double>(counts[static_cast<size_t>(target)]) /
                                 static_cast<double>(outcomes));
        }
    }

    std::vector<std::array<int8_t, kNumDice>> states_;
    std::unordered_map<int, int> state_id_;
    std::array<std::array<std::vector<std::pair<int, double>>, kNumHoldMasks>,
               kNumDiceStates>
        transitions_{};
    std::vector<std::pair<int, double>> initial_;
};

struct OracleCoverage {
    int terminal_wins = 0;
    int terminal_losses = 0;
    int terminal_draws = 0;
    int turbo_placements = 0;
    int ss_ls_placements = 0;
    int mutual_destructions = 0;
};

class ShallowOracle {
public:
    ShallowOracle(const IndependentDiceModel& dice, OracleCoverage& coverage)
        : dice_(dice), coverage_(coverage) {}

    // Win probability from board.current_player's team perspective before the
    // initial roll.
    double live_pre_roll(const Board& board) {
        EXPECT_FALSE(is_terminal<G>(board));
        Context ctx;
        rebuild_context_from_board<G>(board, ctx);
        const int player = board.current_player;
        const LegalPlacementCache& legal_all = ctx.legal_all[player];
        EXPECT_GT(legal_all.count, 0);

        // A placement's value is dice-independent once its validated score is
        // known. Cache those few distinct afterstates so D_2 remains a small,
        // deterministic unit test rather than recomputing D_1 for all 252 dice.
        std::map<int, double> placement_cache;
        auto place_value = [&](int column, int row, int score) -> double {
            const int key = ((column * kNumRows + row) * 101) + score;
            const auto found = placement_cache.find(key);
            if (found != placement_cache.end()) return found->second;

            Board after = board;
            Context after_ctx = ctx;
            const int8_t companion_before =
                row == kRowSS ? after.cells[player][column][kRowLS]
                              : row == kRowLS ? after.cells[player][column][kRowSS]
                                              : kCellEmpty;
            apply_placement<G>(player, column, row, score, after, after_ctx);
            if (column == kColTurbo) ++coverage_.turbo_placements;
            if (row == kRowSS || row == kRowLS) {
                ++coverage_.ss_ls_placements;
                const int8_t companion_after =
                    row == kRowSS ? after.cells[player][column][kRowLS]
                                  : after.cells[player][column][kRowSS];
                if (companion_before > 0 && companion_after == 0) {
                    ++coverage_.mutual_destructions;
                }
            }

            double value = 0.5;
            if (is_terminal<G>(after)) {
                const int duel = compute_duel<G>(after, after_ctx);
                if (duel == 0) {
                    ++coverage_.terminal_draws;
                    value = 0.5;
                } else {
                    const bool team_zero_won = duel > 0;
                    const bool placer_is_team_zero = G::are_teammates(player, 0);
                    value = team_zero_won == placer_is_team_zero ? 1.0 : 0.0;
                    if (value == 1.0) ++coverage_.terminal_wins;
                    else ++coverage_.terminal_losses;
                }
            } else {
                after.current_player = static_cast<int8_t>((player + 1) % G::kNumPlayers);
                const double next_value = live_pre_roll(after);
                value = G::are_teammates(player, after.current_player)
                            ? next_value
                            : 1.0 - next_value;
            }
            placement_cache.emplace(key, value);
            return value;
        };

        std::array<double, kNumDiceStates> stop_any{};
        std::array<double, kNumDiceStates> final_roll{};
        std::array<double, kNumDiceStates> one_reroll{};
        std::array<double, kNumDiceStates> two_rerolls{};

        const LegalPlacementCache& final_legal =
            ctx.legal_no_turbo[player].count > 0 ? ctx.legal_no_turbo[player]
                                                 : ctx.legal_all[player];
        for (int sid = 0; sid < kNumDiceStates; ++sid) {
            const auto& dice = dice_.state(sid);
            stop_any[static_cast<size_t>(sid)] = best_placement(
                board, ctx, dice, legal_all, /*lucky=*/false, place_value);
            final_roll[static_cast<size_t>(sid)] = best_placement(
                board, ctx, dice, final_legal, /*lucky=*/false, place_value);
        }

        const bool reroll_from_second_roll =
            ctx.non_turbo_cells_remaining[player] > 0;
        for (int sid = 0; sid < kNumDiceStates; ++sid) {
            double best = stop_any[static_cast<size_t>(sid)];
            if (reroll_from_second_roll) {
                for (int mask = 0; mask < kNumHoldMasks; ++mask) {
                    best = std::max(best, transition_ev(final_roll, sid, mask));
                }
            }
            one_reroll[static_cast<size_t>(sid)] = best;
        }
        for (int sid = 0; sid < kNumDiceStates; ++sid) {
            double best = stop_any[static_cast<size_t>(sid)];
            for (int mask = 0; mask < kNumHoldMasks; ++mask) {
                best = std::max(best, transition_ev(one_reroll, sid, mask));
            }
            two_rerolls[static_cast<size_t>(sid)] = best;
        }

        double result = 0.0;
        for (const auto& [sid, probability] : dice_.initial()) {
            const auto& dice = dice_.state(sid);
            const bool lucky = game_rules().yams_first_roll_bonus &&
                               dice.front() == dice.back();
            const double value = lucky
                                     ? best_placement(board, ctx, dice, legal_all,
                                                      /*lucky=*/true, place_value)
                                     : two_rerolls[static_cast<size_t>(sid)];
            result += probability * value;
        }
        return result;
    }

private:
    template <typename PlaceValue>
    double best_placement(const Board& board, const Context& ctx,
                          const std::array<int8_t, kNumDice>& dice,
                          const LegalPlacementCache& legal, bool lucky,
                          PlaceValue&& place_value) {
        const int player = board.current_player;
        double best = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < legal.count; ++i) {
            const int column = legal.placements[i].column;
            const int row = legal.placements[i].row;
            const int score = lucky
                                  ? calculate_yams_bonus_score<G>(row, player, column,
                                                                  board, ctx)
                                  : calculate_score<G>(row, dice.data(), player, column,
                                                       board, ctx);
            best = std::max(best, place_value(column, row, score));
        }
        EXPECT_TRUE(std::isfinite(best));
        return best;
    }

    double transition_ev(const std::array<double, kNumDiceStates>& values,
                         int sid, int mask) const {
        double result = 0.0;
        for (const auto& [target, probability] : dice_.transition(sid, mask)) {
            result += probability * values[static_cast<size_t>(target)];
        }
        return result;
    }

    const IndependentDiceModel& dice_;
    OracleCoverage& coverage_;
};

struct OpenCell2v2 {
    int player;
    int column;
    int row;
};

Board make_tail(std::initializer_list<OpenCell2v2> open, int current_player) {
    Board board{};
    for (int p = 0; p < G::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) board.cells[p][c][r] = 0;
        }
    }
    for (int c = 0; c < kNumColumns; ++c) board.coefficients[c] = kCoefficients[c];
    board.current_player = static_cast<int8_t>(current_player);
    board.cells_filled = G::kTotalCells;
    for (const OpenCell2v2& cell : open) {
        board.cells[cell.player][cell.column][cell.row] = kCellEmpty;
        --board.cells_filled;
    }
    return board;
}

class ExactSolver2v2OracleTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { init_precomputed_tables(tables); }

    void compare(const Board& board, bool lucky, OracleCoverage& coverage) {
        set_game_rules(GameRules{/*yams_first_roll_bonus=*/lucky});
        ShallowOracle oracle(dice, coverage);
        const double expected = oracle.live_pre_roll(board);
        const int depth = G::kTotalCells - static_cast<int>(board.cells_filled);
        ExactEndgameSolverT<G> solver(depth, tables);
        solver.set_decidedness_pruning(false);
        const double actual = solver.evaluate_live_pre_roll(board).pre_roll_value;
        EXPECT_NEAR(actual, expected, kOracleTolerance)
            << "depth " << depth << ", seat " << int(board.current_player)
            << ", Lucky Yams " << lucky;
    }

    static PrecomputedTables tables;
    static IndependentDiceModel dice;
};

PrecomputedTables ExactSolver2v2OracleTest::tables;
IndependentDiceModel ExactSolver2v2OracleTest::dice;

TEST_F(ExactSolver2v2OracleTest, DepthOneAllSeatsBothRuleModes) {
    OracleCoverage coverage;
    for (const bool lucky : {false, true}) {
        for (int seat = 0; seat < G::kNumPlayers; ++seat) {
            // Draw-capable fixture: a scratch leaves every sheet tied.
            compare(make_tail({{seat, kColFree, kRow1s}}, seat), lucky, coverage);

            // Golden Rule threshold supplied by another seat.
            Board golden = make_tail({{seat, kColFree, kRow3s}}, seat);
            golden.cells[(seat + 1) % G::kNumPlayers][kColFree][kRow3s] = 12;
            compare(golden, lucky, coverage);

            // Only a Turbo cell remains: the second reroll is forbidden.
            compare(make_tail({{seat, kColTurbo, kRow6s}}, seat), lucky, coverage);

            // Fixed large leads in each direction guarantee terminal win/loss
            // outcomes are exercised from both team perspectives.
            Board team0_ahead = make_tail({{seat, kColFree, kRow2s}}, seat);
            team0_ahead.cells[0][kColDown][kRowY] = 100;
            compare(team0_ahead, lucky, coverage);
            Board team1_ahead = make_tail({{seat, kColFree, kRow2s}}, seat);
            team1_ahead.cells[1][kColDown][kRowY] = 100;
            compare(team1_ahead, lucky, coverage);
        }
    }
    EXPECT_GT(coverage.terminal_wins, 0);
    EXPECT_GT(coverage.terminal_losses, 0);
    EXPECT_GT(coverage.terminal_draws, 0);
    EXPECT_GT(coverage.turbo_placements, 0);
}

TEST_F(ExactSolver2v2OracleTest, DepthTwoSsLsAllSeatsBothRuleModes) {
    OracleCoverage coverage;
    for (const bool lucky : {false, true}) {
        for (int seat = 0; seat < G::kNumPlayers; ++seat) {
            const int next = (seat + 1) % G::kNumPlayers;
            Board board = make_tail(
                {{seat, kColFree, kRowSS}, {next, kColFree, kRowLS}}, seat);
            // Current SS must stay below its own LS=25 and meet the global
            // Golden threshold created by next's SS=24. A scratch destroys the
            // LS. On the following turn, a scratched LS destroys next's SS.
            board.cells[seat][kColFree][kRowLS] = 25;
            board.cells[next][kColFree][kRowSS] = 24;
            compare(board, lucky, coverage);
        }
    }
    EXPECT_GT(coverage.ss_ls_placements, 0);
    EXPECT_GT(coverage.mutual_destructions, 0);
}

}  // namespace
