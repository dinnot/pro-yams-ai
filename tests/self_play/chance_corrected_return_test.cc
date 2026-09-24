#include <array>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "self_play/chance_corrected_return.h"

using chance_return_experiment::TurnControl;
using chance_return_experiment::afterstate_targets;

TEST(ChanceCorrectedReturn, ExactEnumerationPreservesMeanWithInaccurateModels) {
    // Independent toy game: first chance picks A with P(A=0)=1/4, then
    // B with P(B=0)=1/5. Terminal scores are supplied by the game, not by
    // the deliberately inaccurate turn value functions.
    constexpr double terminal[2][2] = {{0, 1}, {0.5, 0}};
    constexpr double pa[2] = {0.25, 0.75}, pb[2] = {0.2, 0.8};
    constexpr double opponent_value[2] = {0.9, 0.2};
    constexpr double actor_value[2][2] = {{0.1, 0.9}, {0.3, 0.6}};
    double root_mean = 0;
    double opponent_means[2] = {0, 0};
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const double actor_expectation = pb[0]*actor_value[a][0] + pb[1]*actor_value[a][1];
            const std::array<TurnControl, 3> turns = {{{0.99, 0.01, true},
                {pa[0]*opponent_value[0] + pa[1]*opponent_value[1], opponent_value[a], false},
                {actor_expectation, actor_value[a][b], true}}};
            const auto targets = afterstate_targets(turns, terminal[a][b]);
            root_mean += pa[a]*pb[b]*targets[0];
            opponent_means[a] += pb[b]*targets[1];
            EXPECT_DOUBLE_EQ(targets[2], terminal[a][b]);
        }
    }
    // Directly enumerated game probabilities: .25*.8 + .75*.2*.5 = .275.
    EXPECT_NEAR(root_mean, 0.275, 1e-14);
    EXPECT_NEAR(opponent_means[0], 0.2, 1e-14);
    EXPECT_NEAR(opponent_means[1], 0.9, 1e-14);
}

TEST(ChanceCorrectedReturn, PerfectValueControlsRemoveAllFutureChanceVariance) {
    constexpr double terminal[2][2] = {{0, 1}, {0.5, 0}};
    constexpr double expected_given_a[2] = {0.8, 0.1};
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const std::array<TurnControl, 3> turns = {{{0.2, 0.7, true},
                {1.0-0.275, 1.0-expected_given_a[a], false},
                {expected_given_a[a], terminal[a][b], true}}};
            const auto targets = afterstate_targets(turns, terminal[a][b]);
            EXPECT_NEAR(targets[0], 0.275, 1e-14);
            EXPECT_NEAR(targets[1], 1.0-expected_given_a[a], 1e-14);
        }
    }
}

TEST(ChanceCorrectedReturn, OwnPlacementIsConditionedOnAndTargetsRemainUnclipped) {
    std::array<TurnControl, 2> turns = {{{0.1, 0.9, true}, {0.9, 0.1, false}}};
    const auto targets = afterstate_targets(turns, 0.0);
    EXPECT_NEAR(targets[0], -0.8, 1e-14);
    EXPECT_DOUBLE_EQ(targets[1], 1.0);
    turns[0] = {0.9, 0.1, true};
    EXPECT_EQ(targets, afterstate_targets(turns, 0.0));
    const std::array<TurnControl, 2> high = {{{0.2, 0.2, true}, {0.1, 0.9, false}}};
    EXPECT_NEAR(afterstate_targets(high, 1.0)[0], 1.8, 1e-14);
}

TEST(ChanceCorrectedReturn, TeamRelabelingPreservesEachActorsTarget) {
    std::array<TurnControl, 3> turns = {{{0.4, 0.8, true}, {0.7, 0.2, false}, {0.1, 0.6, true}}};
    const auto before = afterstate_targets(turns, 0.0);
    for (auto& turn : turns) turn.actor_on_team_zero = !turn.actor_on_team_zero;
    const auto after = afterstate_targets(turns, 1.0);
    for (size_t i = 0; i < before.size(); ++i) EXPECT_NEAR(before[i], after[i], 1e-14);
}

TEST(ChanceCorrectedReturn, RejectsInvalidInputsInsteadOfHidingThemInAClamp) {
    const std::array<TurnControl, 1> invalid = {{{0.5, std::numeric_limits<double>::infinity(), true}}};
    EXPECT_THROW(afterstate_targets(invalid, 0.5), std::invalid_argument);
    const std::array<TurnControl, 1> outside = {{{1.1, 0.2, true}}};
    EXPECT_THROW(afterstate_targets(outside, 0.5), std::invalid_argument);
    EXPECT_THROW(afterstate_targets({}, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
    EXPECT_THROW(afterstate_targets({}, 2.0), std::invalid_argument);
    EXPECT_TRUE(afterstate_targets({}, 0.5).empty());
}
