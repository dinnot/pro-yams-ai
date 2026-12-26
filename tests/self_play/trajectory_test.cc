#include <gtest/gtest.h>
#include "self_play/training_data.h"
#include "self_play/game_instance.h"

#include <cstring>

// ---------------------------------------------------------------------------
// Helpers: build a synthetic completed game with known trajectory.
// ---------------------------------------------------------------------------
static GameInstance make_game_with_trajectory(int steps, double result_p0) {
    GameInstance game{};
    game.trajectory_length = steps;
    game.result = result_p0;

    // Alternate players. Assign synthetic values.
    for (int i = 0; i < steps; ++i) {
        game.trajectory[i].player = static_cast<int8_t>(i % 2);
        game.trajectory[i].value  = 0.6;  // constant V(s) = 0.6
        // Tensor: fill with step index for identification (irrelevant to target).
        for (int j = 0; j < kTensorSize; ++j)
            game.trajectory[i].tensor[j] = static_cast<float>(i);
    }
    return game;
}

TEST(TrajectoryTest, CorrectedMCIncludesHistoricalControlsAndKeepsOutOfRangeTargets) {
    auto game = std::make_unique<GameInstance>(make_game_with_trajectory(3, 0.0));
    for (int i = 0; i < 3; ++i) {
        game->trajectory[i].value = 0.5;
        game->trajectory[i].chance_realized_value = 0.5;
        game->trajectory[i].chance_control_valid = true;
    }
    // The historical opponent's unlucky turn still contributes a zero-mean
    // chance control, even though its own afterstate is excluded from learning.
    game->trajectory[1].value = 0.9;
    game->trajectory[1].chance_realized_value = 0.1;
    TrainingSample samples[3];
    const int n = extract_training_samples(*game, TDMode::kMCControl, 0.0,
                                           false, 4000.0, false, samples, 3, 1);
    ASSERT_EQ(n, 2);
    EXPECT_NEAR(samples[0].target, -0.8, 1e-14);
    EXPECT_DOUBLE_EQ(samples[1].target, 0.0);
    EXPECT_FLOAT_EQ(samples[0].state[0], 0.0f);
    EXPECT_FLOAT_EQ(samples[1].state[0], 2.0f);
    game->trajectory[1].chance_control_valid = false;
    EXPECT_THROW(extract_training_samples(*game, TDMode::kMCControl, 0.0,
        false, 4000.0, false, samples, 3), std::invalid_argument);
    game->trajectory[1].chance_control_valid = true;
    game->trajectory[1].is_exploratory = true;
    EXPECT_THROW(extract_training_samples(*game, TDMode::kMCControl, 0.0,
        false, 4000.0, false, samples, 3), std::invalid_argument);
}

// ---------------------------------------------------------------------------
TEST(TrajectoryTest, CounterfactualSuffixDiscardsPrefixAndConditionsOnRoot) {
    auto game=std::make_unique<GameInstance>(make_game_with_trajectory(5,0));
    game->counterfactual_applied=true;game->first_training_step=2;
    game->trajectory[2].is_exploratory=true;
    // Prefix and intervention controls are invalid. They cannot affect any
    // retained target. Future historical-opponent chance still matters.
    for(int i=3;i<5;++i) {
        game->trajectory[i].chance_control_valid=true;
        game->trajectory[i].value=.5;game->trajectory[i].chance_realized_value=.5;
    }
    game->trajectory[3].value=.9;game->trajectory[3].chance_realized_value=.1;
    TrainingSample samples[5];
    const int n=extract_training_samples(*game,TDMode::kMCControl,0,false,4000,false,samples,5,1);
    ASSERT_EQ(n,2);EXPECT_FLOAT_EQ(samples[0].state[0],2);EXPECT_FLOAT_EQ(samples[1].state[0],4);
    EXPECT_NEAR(samples[0].target,-.8,1e-14);EXPECT_DOUBLE_EQ(samples[1].target,0);
    game->trajectory[3].is_exploratory=true;
    EXPECT_THROW(extract_training_samples(*game,TDMode::kMCControl,0,false,4000,false,samples,5),std::invalid_argument);
    EXPECT_THROW(extract_training_samples(*game,TDMode::kMC,0,false,4000,false,samples,5),std::invalid_argument);
}

TEST(TrajectoryTest, CounterfactualSuffixMeanMatchesIndependentBranchedGameForBothSeats) {
    constexpr double probability[2]={.25,.75};
    constexpr double critic[2]={.9,.2};
    for(int seat=0;seat<2;++seat) {
        double mean=0;
        for(int chance=0;chance<2;++chance) {
            auto game=std::make_unique<GameInstance>(make_game_with_trajectory(4,chance==0 ? 1 : 0));
            game->counterfactual_applied=true;game->first_training_step=2;
            game->trajectory[2].player=seat;game->trajectory[2].is_exploratory=true;
            game->trajectory[3].player=1-seat;game->trajectory[3].chance_control_valid=true;
            game->trajectory[3].value=.25*.9+.75*.2;
            game->trajectory[3].chance_realized_value=critic[chance];
            TrainingSample samples[4];
            ASSERT_EQ(extract_training_samples(*game,TDMode::kMCControl,0,false,4000,false,samples,4),2);
            mean+=probability[chance]*samples[0].target;
        }
        EXPECT_NEAR(mean,seat==0 ? .25 : .75,1e-14);
    }
}

// MC targets — must equal game outcome from each player's perspective.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, MC_TargetsMatchOutcome) {
    GameInstance game = make_game_with_trajectory(4, 1.0);  // player 0 wins

    TrainingSample samples[4];
    int n = extract_training_samples(game, TDMode::kMC, 0.0, false, 4000.0, false, samples, 4);

    ASSERT_EQ(n, 4);
    // Step 0, 2: player 0 → target = 1.0
    EXPECT_NEAR(samples[0].target, 1.0, 1e-9);
    EXPECT_NEAR(samples[2].target, 1.0, 1e-9);
    // Step 1, 3: player 1 → target = 1 - 1.0 = 0.0
    EXPECT_NEAR(samples[1].target, 0.0, 1e-9);
    EXPECT_NEAR(samples[3].target, 0.0, 1e-9);
}

// ---------------------------------------------------------------------------
// TD(0) targets — bootstrap from next step's value.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, TD0_Bootstrap) {
    // All V(s) = 0.6. Steps alternate players.
    GameInstance game = make_game_with_trajectory(4, 0.8);

    TrainingSample samples[4];
    int n = extract_training_samples(game, TDMode::kTD0, 0.0, false, 4000.0, false, samples, 4);

    ASSERT_EQ(n, 4);

    // For step 0 (player 0): next step (1) has player 1, V=0.6. target = 1 - 0.6 = 0.4
    EXPECT_NEAR(samples[0].target, 1.0 - 0.6, 1e-9);
    // For step 1: next step (2) has player 0, V=0.6. target = 1 - 0.6 = 0.4
    EXPECT_NEAR(samples[1].target, 1.0 - 0.6, 1e-9);
    // For step 2: next step (3) V=0.6. target = 1 - 0.6 = 0.4
    EXPECT_NEAR(samples[2].target, 1.0 - 0.6, 1e-9);
    // For step 3 (last, player 1): terminal. result=0.8 for p0 → target = 1 - 0.8 = 0.2
    EXPECT_NEAR(samples[3].target, 1.0 - 0.8, 1e-9);
}

// ---------------------------------------------------------------------------
// TD(λ) with λ=0 → matches TD(0).
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, TDLambda_Lambda0_EqualsTD0) {
    GameInstance game = make_game_with_trajectory(4, 0.8);

    TrainingSample td0_samples[4], tdl_samples[4];
    extract_training_samples(game, TDMode::kTD0, 0.0, false, 4000.0, false, td0_samples, 4);
    extract_training_samples(game, TDMode::kTDLambda, 0.0, false, 4000.0, false, tdl_samples, 4);

    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(tdl_samples[i].target, td0_samples[i].target, 1e-9)
            << "λ=0 target mismatch at step " << i;
}

// ---------------------------------------------------------------------------
// TD(λ) with λ=1 → matches MC.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, TDLambda_Lambda1_EqualsMC) {
    GameInstance game = make_game_with_trajectory(4, 0.8);

    TrainingSample mc_samples[4], tdl_samples[4];
    extract_training_samples(game, TDMode::kMC, 1.0, false, 4000.0, false, mc_samples, 4);
    extract_training_samples(game, TDMode::kTDLambda, 1.0, false, 4000.0, false, tdl_samples, 4);

    for (int i = 0; i < 4; ++i)
        EXPECT_NEAR(tdl_samples[i].target, mc_samples[i].target, 1e-9)
            << "λ=1 target mismatch at step " << i;
}

// ---------------------------------------------------------------------------
// TD(λ=0.5) — with V=0.5 (neutral), targets lie between TD(0) and MC.
//
// When V(s)=0.5 uniformly, both same-player and opponent bootstrap values
// equal 0.5, so TDλ is a weighted avg of 0.5 and the terminal, placing it
// strictly between the TD(0) target (0.5) and the MC target.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, TDLambda_Half_BetweenTD0AndMC) {
    // V = 0.5 everywhere: all bootstrapped values are 0.5.
    // game.result = 1.0 → player 0 targets: MC=1.0, TD0=0.5; TDλ in (0.5, 1.0)
    //                    → player 1 targets: MC=0.0, TD0=0.5; TDλ in (0.0, 0.5)
    GameInstance game{};
    game.trajectory_length = 6;
    game.result = 1.0;  // player 0 wins definitively

    for (int i = 0; i < 6; ++i) {
        game.trajectory[i].player = static_cast<int8_t>(i % 2);
        game.trajectory[i].value  = 0.5;  // neutral V(s)
        for (int j = 0; j < kTensorSize; ++j)
            game.trajectory[i].tensor[j] = 0.0f;
    }

    TrainingSample td0[6], mc[6], tdl[6];
    extract_training_samples(game, TDMode::kTD0,      0.0, false, 4000.0, false, td0, 6);
    extract_training_samples(game, TDMode::kMC,       0.0, false, 4000.0, false, mc,  6);
    extract_training_samples(game, TDMode::kTDLambda, 0.5, false, 4000.0, false, tdl, 6);

    for (int i = 0; i < 6; ++i) {
        double lo = std::min(td0[i].target, mc[i].target);
        double hi = std::max(td0[i].target, mc[i].target);
        EXPECT_GE(tdl[i].target, lo - 1e-9)
            << "TDλ below min(TD0,MC) at step " << i;
        EXPECT_LE(tdl[i].target, hi + 1e-9)
            << "TDλ above max(TD0,MC) at step " << i;
    }
}

// ---------------------------------------------------------------------------
// All targets must lie in [0, 1].
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, AllTargets_InUnitRange) {
    GameInstance game = make_game_with_trajectory(10, 0.0);

    TrainingSample samples[10];
    for (auto mode : {TDMode::kTD0, TDMode::kMC}) {
        extract_training_samples(game, mode, 0.0, false, 4000.0, false, samples, 10);
        for (int i = 0; i < 10; ++i) {
            EXPECT_GE(samples[i].target, 0.0) << "mode=" << (int)mode << " step=" << i;
            EXPECT_LE(samples[i].target, 1.0) << "mode=" << (int)mode << " step=" << i;
        }
    }
    extract_training_samples(game, TDMode::kTDLambda, 0.7, false, 4000.0, false, samples, 10);
    for (int i = 0; i < 10; ++i) {
        EXPECT_GE(samples[i].target, 0.0) << "TDλ step=" << i;
        EXPECT_LE(samples[i].target, 1.0) << "TDλ step=" << i;
    }
}

// ---------------------------------------------------------------------------
// Tensor is copied correctly.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, Tensor_CopiedToSample) {
    GameInstance game = make_game_with_trajectory(3, 0.5);

    TrainingSample samples[3];
    extract_training_samples(game, TDMode::kMC, 0.0, false, 4000.0, false, samples, 3);

    for (int i = 0; i < 3; ++i) {
        // Each step's tensor was filled with float(i).
        for (int j = 0; j < kTensorSize; ++j)
            EXPECT_FLOAT_EQ(samples[i].state[j], static_cast<float>(i))
                << "Tensor mismatch at step " << i << " feature " << j;
    }
}

// ---------------------------------------------------------------------------
// max_samples limit is respected.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, MaxSamples_Respected) {
    GameInstance game = make_game_with_trajectory(10, 0.5);

    TrainingSample samples[5];
    int n = extract_training_samples(game, TDMode::kMC, 0.0, false, 4000.0, false, samples, 5);
    EXPECT_EQ(n, 5);
}

#ifdef PRO_YAMS_AUX_DUEL_EXPERIMENT
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "self_play/terminal_duel_targets.h"
TEST(TrajectoryTest, AuxiliaryColumnTargetsUseFinalOutcomesAndActorPerspective) {
    auto game=std::make_unique<GameInstance>(make_game_with_trajectory(3,0));
    for(int p=0;p<2;++p)for(int c=0;c<6;++c)for(int r=0;r<13;++r)
        game->state.board.cells[p][c][r]=0;
    for(int c=0;c<6;++c)game->state.board.coefficients[c]=8+2*c;
    for(int r=0;r<6;++r) {
        game->state.board.cells[0][0][r]=5*(r+1);
        game->state.board.cells[1][1][r]=5*(r+1);
    }
    game->state.board.cells_filled=156;
    rebuild_context_from_board<Yams1v1>(game->state.board,game->ctx);
    const auto columns=compute_duel_columns<Yams1v1>(game->state.board,game->ctx);
    TrainingSample samples[3];
    ASSERT_EQ(extract_training_samples(*game,TDMode::kTDLambda,.95,false,2000,false,samples,3,-1,true),3);
    for(int i=0;i<3;++i)for(int c=0;c<6;++c)
        EXPECT_FLOAT_EQ(samples[i].auxiliary_duel[c],std::tanh((i%2?-1.:1.)*columns[c]/15000));
    ASSERT_EQ(extract_training_samples(*game,TDMode::kTDLambda,.95,false,2000,false,samples,3,1,true),2);
    EXPECT_FLOAT_EQ(samples[1].state[0],2);
    EXPECT_GT(samples[1].auxiliary_duel[0],0);
    EXPECT_LT(samples[1].auxiliary_duel[1],0);
    game->state.board.cells_filled=155;
    EXPECT_THROW(extract_training_samples(*game,TDMode::kTDLambda,.95,false,2000,false,samples,3,-1,true),std::invalid_argument);
    EXPECT_NO_THROW(extract_training_samples(*game,TDMode::kTDLambda,.95,false,2000,false,samples,3));
    EXPECT_TRUE(std::isnan(samples[0].auxiliary_duel[0]));
}
#endif

TEST(TrajectoryTest, MarginMCUsesActualSignedTerminalMarginAndExcludesHistoricalSeat) {
    auto game=std::make_unique<GameInstance>(make_game_with_trajectory(4,1.0));
    game->final_duel_margin=12000;
    TrainingSample samples[4];
    EXPECT_EQ(extract_training_samples(*game,TDMode::kMarginMC,.95,false,4000,false,samples,4),4);
    EXPECT_DOUBLE_EQ(samples[0].target,12000);EXPECT_DOUBLE_EQ(samples[1].target,-12000);
    EXPECT_EQ(extract_training_samples(*game,TDMode::kMarginMC,.95,false,4000,false,samples,4,1),2);
    EXPECT_DOUBLE_EQ(samples[0].target,12000);EXPECT_DOUBLE_EQ(samples[1].target,12000);
    EXPECT_FLOAT_EQ(samples[1].state[0],2);
    game->final_duel_margin=0;
    EXPECT_EQ(extract_training_samples(*game,TDMode::kMarginMC,.95,false,4000,false,samples,4),4);
    for (const auto& sample:samples) EXPECT_DOUBLE_EQ(sample.target,0);
    EXPECT_THROW(extract_training_samples(*game,TDMode::kMarginMC,.95,true,4000,false,samples,4),std::invalid_argument);
}

// ---------------------------------------------------------------------------
// TD(λ) in a past-opponent game: the excluded seat's values come from an old
// network and must not enter the learner's targets. The learner bootstraps
// from its own next step; the terminal closes the tail.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, TDLambda_ExcludedSeatValuesDoNotLeakIntoTargets) {
    GameInstance game = make_game_with_trajectory(6, 1.0);
    for (int i = 0; i < 6; ++i)
        game.trajectory[i].value = (i % 2 == 0) ? 0.4 : 0.99;  // seat 1 = old net

    TrainingSample s[6];
    const int n = extract_training_samples(game, TDMode::kTDLambda, 0.5, false, 4000.0, false,
                                           s, 6, /*exclude_player=*/1);
    ASSERT_EQ(n, 3);
    EXPECT_NEAR(s[2].target, 1.0, 1e-9);                   // step 4: terminal
    EXPECT_NEAR(s[1].target, 0.5 * 0.4 + 0.5 * 1.0, 1e-9);   // step 2
    EXPECT_NEAR(s[0].target, 0.5 * 0.4 + 0.5 * 0.7, 1e-9);   // step 0

    // Changing the excluded seat's values changes nothing.
    for (int i = 1; i < 6; i += 2) game.trajectory[i].value = 0.01;
    TrainingSample t[6];
    extract_training_samples(game, TDMode::kTDLambda, 0.5, false, 4000.0, false, t, 6, 1);
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(t[i].target, s[i].target, 1e-12);
}

// ---------------------------------------------------------------------------
// TD(0) in a past-opponent game: mirrors TDLambda_ExcludedSeatValuesDoNotLeakIntoTargets.
// Excluded seat values must not leak into TD(0) targets, the learner's last
// step gets the terminal outcome, earlier steps bootstrap from the next kept
// learner step, and TD(0) matches TD(λ=0) when no step is exploratory.
// ---------------------------------------------------------------------------
TEST(TrajectoryTest, TD0_ExcludedSeatValuesDoNotLeakIntoTargets) {
    GameInstance game = make_game_with_trajectory(6, 0.8);
    // Distinct learner (seat 0) values; seat 1 = frozen old network.
    game.trajectory[0].value = 0.25;
    game.trajectory[2].value = 0.45;
    game.trajectory[4].value = 0.75;
    for (int i = 1; i < 6; i += 2) game.trajectory[i].value = 0.99;

    TrainingSample s[6];
    const int n = extract_training_samples(game, TDMode::kTD0, 0.0, false, 4000.0, false,
                                           s, 6, /*exclude_player=*/1);
    ASSERT_EQ(n, 3);
    EXPECT_NEAR(s[0].target, 0.45, 1e-9);  // step 0 bootstraps from step 2
    EXPECT_NEAR(s[1].target, 0.75, 1e-9);  // step 2 bootstraps from step 4
    EXPECT_NEAR(s[2].target, 0.8, 1e-9);   // step 4: terminal outcome for seat 0

    // Equivalence with TD(λ=0.0) when no step is exploratory.
    TrainingSample tdl[6];
    const int n_tdl = extract_training_samples(game, TDMode::kTDLambda, 0.0, false, 4000.0, false,
                                               tdl, 6, /*exclude_player=*/1);
    ASSERT_EQ(n_tdl, n);
    for (int i = 0; i < n; ++i) EXPECT_NEAR(s[i].target, tdl[i].target, 1e-12);

    // Changing the excluded seat's values changes nothing.
    for (int i = 1; i < 6; i += 2) game.trajectory[i].value = 0.01;
    TrainingSample t[6];
    const int n2 = extract_training_samples(game, TDMode::kTD0, 0.0, false, 4000.0, false,
                                            t, 6, /*exclude_player=*/1);
    ASSERT_EQ(n2, n);
    for (int i = 0; i < n; ++i) EXPECT_NEAR(t[i].target, s[i].target, 1e-12);

    // Also verify excluding seat 0 (learner is seat 1, trailing excluded step 6).
    GameInstance game2 = make_game_with_trajectory(7, 0.8);
    game2.trajectory[1].value = 0.30;
    game2.trajectory[3].value = 0.55;
    game2.trajectory[5].value = 0.70;
    for (int i = 0; i < 7; i += 2) game2.trajectory[i].value = 0.99;

    TrainingSample s2[7], tdl2[7];
    const int n_p1 = extract_training_samples(game2, TDMode::kTD0, 0.0, false, 4000.0, false,
                                              s2, 7, /*exclude_player=*/0);
    const int n_p1_tdl = extract_training_samples(game2, TDMode::kTDLambda, 0.0, false, 4000.0, false,
                                                  tdl2, 7, /*exclude_player=*/0);
    ASSERT_EQ(n_p1, 3);
    ASSERT_EQ(n_p1_tdl, 3);
    EXPECT_NEAR(s2[0].target, 0.55, 1e-9);        // step 1 -> step 3
    EXPECT_NEAR(s2[1].target, 0.70, 1e-9);        // step 3 -> step 5
    EXPECT_NEAR(s2[2].target, 1.0 - 0.8, 1e-9);   // step 5 -> terminal for seat 1
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(s2[i].target, tdl2[i].target, 1e-12);

    for (int i = 0; i < 7; i += 2) game2.trajectory[i].value = 0.02;
    TrainingSample t2[7];
    ASSERT_EQ(extract_training_samples(game2, TDMode::kTD0, 0.0, false, 4000.0, false,
                                       t2, 7, /*exclude_player=*/0), 3);
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(t2[i].target, s2[i].target, 1e-12);
}

// ---------------------------------------------------------------------------
// tdlambda_control: TD(lambda) with future dice luck removed.
// ---------------------------------------------------------------------------
namespace {
struct ToyStep { int player; double v, r; };
std::vector<double> toy_targets(const std::vector<ToyStep>& steps, double result,
                                TDMode mode, double lambda, int exclude = -1) {
    auto game = std::make_unique<GameInstance>();
    game->trajectory_length = static_cast<int>(steps.size());
    game->result = result;
    for (size_t i = 0; i < steps.size(); ++i) {
        auto& s = game->trajectory[i];
        s.player = static_cast<int8_t>(steps[i].player);
        s.value = steps[i].v;
        s.chance_realized_value = steps[i].r;
        s.chance_control_valid = true;
        s.is_exploratory = false;
        s.pbrs_reward = 0;
    }
    std::vector<TrainingSample> out(steps.size());
    const int n = extract_training_samples<Yams1v1>(*game, mode, lambda, false, 1.0, false,
                                                    out.data(), static_cast<int>(out.size()), exclude);
    std::vector<double> t;
    for (int i = 0; i < n; ++i) t.push_back(out[i].target);
    return t;
}
}  // namespace

TEST(ChanceCorrectedTDLambda, LambdaOneIsTheFullCorrectedReturn) {
    const std::vector<ToyStep> s = {{0, .5, .6}, {1, .4, .7}, {0, .35, .2}, {1, .8, .75}};
    for (double res : {0.0, 0.5, 1.0}) {
        const auto a = toy_targets(s, res, TDMode::kTDLambdaControl, 1.0);
        const auto b = toy_targets(s, res, TDMode::kMCControl, 1.0);
        ASSERT_EQ(a.size(), b.size());
        for (size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i], b[i], 1e-9);
    }
}

TEST(ChanceCorrectedTDLambda, SameMeanAsTDLambdaAndLessNoise) {
    // Three turns, each with a fair coin of luck around an inaccurate value.
    // Enumerate all outcomes; the last realized value need not match the result.
    const double lambda = 0.95;
    for (int exclude : {-1, 1}) {
        std::vector<double> mean_plain(3), mean_corr(3), sq_plain(3), sq_corr(3);
        for (int m = 0; m < 8; ++m) {
            const double d1 = (m & 1) ? .2 : -.2, d2 = (m & 2) ? .15 : -.15, d3 = (m & 4) ? .3 : -.3;
            // team-0 view: values drift with the luck so far
            const double v1 = .5, r1 = v1 + d1, v2 = r1 + .02, r2 = v2 + d2, v3 = r2 - .01, r3 = v3 + d3;
            const std::vector<ToyStep> s = {{0, v1, r1}, {1, 1 - v2, 1 - r2}, {0, v3, r3}};
            const double res = r3 > .5 ? 1.0 : 0.0;
            const auto p = toy_targets(s, res, TDMode::kTDLambda, lambda, exclude);
            const auto c = toy_targets(s, res, TDMode::kTDLambdaControl, lambda, exclude);
            ASSERT_EQ(p.size(), c.size());
            for (size_t i = 0; i < p.size(); ++i) {
                mean_plain[i] += p[i] / 8; mean_corr[i] += c[i] / 8;
                sq_plain[i] += (p[i] - (i == 0 ? r1 : 0)) * (p[i] - (i == 0 ? r1 : 0)) / 8;
                sq_corr[i] += (c[i] - (i == 0 ? r1 : 0)) * (c[i] - (i == 0 ? r1 : 0)) / 8;
            }
        }
        for (int i = 0; i < 3; ++i) EXPECT_NEAR(mean_plain[i], mean_corr[i], 1e-6) << i << " ex " << exclude;
        EXPECT_LT(sq_corr[0], sq_plain[0]);
    }
}
