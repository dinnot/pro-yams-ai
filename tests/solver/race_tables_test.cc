#include "solver/race_tables.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>

#include <gtest/gtest.h>

namespace {

class RaceTablesTest : public ::testing::Test {
protected:
    static PrecomputedTables tables;
    static RaceTables race;
    static bool initialised;
    static double race_build_seconds;

    static void SetUpTestSuite() {
        if (initialised) return;
        init_precomputed_tables(tables);
        const auto start = std::chrono::steady_clock::now();
        build_race_tables(tables, race);
        const auto finish = std::chrono::steady_clock::now();
        race_build_seconds = std::chrono::duration<double>(finish - start).count();
        initialised = true;
    }
};

PrecomputedTables RaceTablesTest::tables;
RaceTables RaceTablesTest::race;
bool RaceTablesTest::initialised = false;
double RaceTablesTest::race_build_seconds = 0.0;

struct IndependentPolicy {
    int16_t one_reroll[kNumDiceStates]{};
    int16_t two_rerolls[kNumDiceStates]{};
};

// Recompute the one-turn score-maximising policies from the transition table.
// The Monte Carlo below then samples actual dice, independently checking the
// race threshold propagation and final score aggregation.
IndependentPolicy make_independent_policy(const PrecomputedTables& tables,
                                          int row, int threshold) {
    double stop[kNumDiceStates];
    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        const int score = tables.score_tables.dice_score[sid][row];
        stop[sid] = (score > 0 && score >= threshold) ? score : 0.0;
    }

    auto choose = [&tables](const double continuation[kNumDiceStates],
                            int16_t policy[kNumDiceStates],
                            double values[kNumDiceStates]) {
        for (int sid = 0; sid < kNumDiceStates; ++sid) {
            double best = -1.0;
            int best_hid = tables.moves[sid][0];
            for (int mask = 0; mask < kNumHoldMasks; ++mask) {
                const int hid = tables.moves[sid][mask];
                const int offset = tables.transition_offset[hid];
                const int count = tables.transition_count[hid];
                double candidate = 0.0;
                for (int i = 0; i < count; ++i) {
                    const Transition& tr = tables.all_transitions[offset + i];
                    candidate += tr.probability * continuation[tr.target_state_id];
                }
                if (candidate > best || (candidate == best && hid < best_hid)) {
                    best = candidate;
                    best_hid = hid;
                }
            }
            policy[sid] = static_cast<int16_t>(best_hid);
            values[sid] = best;
        }
    };

    IndependentPolicy result;
    double after_one[kNumDiceStates];
    choose(stop, result.one_reroll, after_one);
    choose(after_one, result.two_rerolls, stop /* overwritten below */);
    return result;
}

int canonical_six_threshold(int threshold) {
    const int positive_threshold = std::max(threshold, 1);
    return std::min(30, ((positive_threshold + 5) / 6) * 6);
}

int simulate_turn(const PrecomputedTables& tables, int row, int threshold,
                  const IndependentPolicy& policy, bool turbo,
                  std::mt19937& random) {
    std::uniform_int_distribution<int> face(1, 6);
    std::array<int8_t, kNumDice> dice{};
    for (int8_t& die : dice) die = static_cast<int8_t>(face(random));
    std::sort(dice.begin(), dice.end());

    const int optional_rolls = turbo ? 1 : 2;
    for (int remaining = optional_rolls; remaining > 0; --remaining) {
        const int sid = get_dice_state_id(dice.data(), tables);
        const int hid = (remaining == 1)
            ? policy.one_reroll[sid]
            : policy.two_rerolls[sid];
        int mask = 0;
        while (mask < kNumHoldMasks && tables.moves[sid][mask] != hid) ++mask;
        EXPECT_LT(mask, kNumHoldMasks);
        if (mask >= kNumHoldMasks) return 0;

        for (int i = 0; i < kNumDice; ++i)
            if (((mask >> i) & 1) == 0) dice[i] = static_cast<int8_t>(face(random));
        std::sort(dice.begin(), dice.end());
    }

    const int final_sid = get_dice_state_id(dice.data(), tables);
    const int score = tables.score_tables.dice_score[final_sid][row];
    return (score > 0 && score >= threshold) ? score : 0;
}

}  // namespace

TEST_F(RaceTablesTest, ThreeRollValuesMatchPythonReferenceAtZeroThreshold) {
    struct ExpectedRow {
        int row;
        std::array<float, 4> values;
    };
    const ExpectedRow expected[] = {
        {kRow6s,  {12.6f, 9.7f, 8.0f, 6.9f}},
        {kRowFH,  {14.2f, 12.8f, 11.6f, 10.6f}},
        {kRowK,   {13.1f, 12.2f, 11.4f, 10.7f}},
        {kRowU8,  {11.8f, 11.2f, 10.7f, 10.3f}},
        {kRowY,   {4.1f, 4.0f, 4.0f, 3.9f}},
    };
    for (const ExpectedRow& row : expected)
        for (int k = 0; k < 4; ++k)
            EXPECT_NEAR(race.ev[0][row.row][0][k], row.values[k], 0.05f)
                << "row=" << row.row << " k=" << k;
}

TEST_F(RaceTablesTest, ValuesAreMonotoneInRivalsAndThreshold) {
    for (int turbo = 0; turbo < 2; ++turbo) {
        for (int row = 0; row < kNumRows; ++row) {
            for (int threshold = 0; threshold <= 100; ++threshold) {
                for (int k = 1; k < 4; ++k) {
                    EXPECT_LE(race.ev[turbo][row][threshold][k],
                              race.ev[turbo][row][threshold][k - 1] + 1e-5f);
                    EXPECT_LE(race.p[turbo][row][threshold][k],
                              race.p[turbo][row][threshold][k - 1] + 1e-5f);
                }
                if (threshold < 100)
                    for (int k = 0; k < 4; ++k)
                        EXPECT_LE(race.ev[turbo][row][threshold + 1][k],
                                  race.ev[turbo][row][threshold][k] + 1e-5f);
            }
        }
    }
}

TEST_F(RaceTablesTest, NonScratchProbabilityIsBoundedByMaximumProbabilityPolicy) {
    for (int turbo = 0; turbo < 2; ++turbo) {
        for (int row = 0; row < kNumRows; ++row) {
            for (int threshold = 0; threshold <= 100; ++threshold) {
                const int probability_threshold = std::max(threshold, 1);
                const double max_probability = turbo
                    ? tables.prob_tables.prob_2rolls[row][probability_threshold]
                    : tables.prob_tables.prob_3rolls[row][probability_threshold];
                EXPECT_LE(race.p[turbo][row][threshold][0], max_probability + 1e-6)
                    << "row=" << row << " threshold=" << threshold;
            }
        }
    }
}

TEST_F(RaceTablesTest, ThresholdAboveRowMaximumAlwaysScratches) {
    for (int turbo = 0; turbo < 2; ++turbo) {
        for (int row = 0; row < kNumRows; ++row) {
            int maximum = 0;
            for (int sid = 0; sid < kNumDiceStates; ++sid)
                maximum = std::max(maximum,
                    static_cast<int>(tables.score_tables.dice_score[sid][row]));
            if (maximum == 100) continue;
            for (int k = 0; k < 4; ++k) {
                EXPECT_FLOAT_EQ(race.ev[turbo][row][maximum + 1][k], 0.0f);
                EXPECT_FLOAT_EQ(race.p[turbo][row][maximum + 1][k], 0.0f);
            }
        }
    }
}

TEST_F(RaceTablesTest, ThreeRollsNeverHasLowerExpectedValueThanTurboAtZeroRivals) {
    for (int row = 0; row < kNumRows; ++row)
        for (int threshold = 0; threshold <= 100; ++threshold)
            EXPECT_LE(race.ev[1][row][threshold][0],
                      race.ev[0][row][threshold][0] + 1e-5f)
                << "row=" << row << " threshold=" << threshold;
}

TEST_F(RaceTablesTest, MonteCarloChecksThreeRollTwoRivalSixesRace) {
    constexpr int kSamples = 300000;
    constexpr int kThresholds[] = {1, 6, 12, 18, 24, 30};
    IndependentPolicy policies[std::size(kThresholds)];
    for (int i = 0; i < static_cast<int>(std::size(kThresholds)); ++i)
        policies[i] = make_independent_policy(tables, kRow6s, kThresholds[i]);

    auto policy_for = [&](int threshold) -> const IndependentPolicy& {
        const int canonical = canonical_six_threshold(threshold);
        for (int i = 0; i < static_cast<int>(std::size(kThresholds)); ++i)
            if (kThresholds[i] == canonical) return policies[i];
        return policies[std::size(kThresholds) - 1];
    };

    std::mt19937 random(0x5eed1234u);
    double score_sum = 0.0;
    double non_scratch_count = 0.0;
    for (int trial = 0; trial < kSamples; ++trial) {
        int threshold = 0;
        for (int rival = 0; rival < 2; ++rival) {
            const int score = simulate_turn(tables, kRow6s, threshold,
                                            policy_for(threshold), false, random);
            threshold = std::max(threshold, score);
        }
        const int score = simulate_turn(tables, kRow6s, threshold,
                                        policy_for(threshold), false, random);
        score_sum += score;
        non_scratch_count += score > 0 ? 1.0 : 0.0;
    }

    EXPECT_NEAR(score_sum / kSamples, race.ev[0][kRow6s][0][2], 0.12);
    EXPECT_NEAR(non_scratch_count / kSamples, race.p[0][kRow6s][0][2], 0.006);
}

TEST_F(RaceTablesTest, ReportsBuildTimeAndGZeroTables) {
    EXPECT_LT(race_build_seconds, 5.0);
    std::cout << std::fixed << std::setprecision(3)
              << "Race table build seconds: " << race_build_seconds << '\n';
    for (int turbo = 0; turbo < 2; ++turbo) {
        std::cout << (turbo == 0 ? "3-roll" : "2-roll") << " g=0 EV by row:";
        for (int row = 0; row < kNumRows; ++row) {
            std::cout << "\n  row " << std::setw(2) << row << ':';
            for (int k = 0; k < 4; ++k)
                std::cout << ' ' << std::setw(6) << race.ev[turbo][row][0][k];
        }
        std::cout << '\n';
    }
}
