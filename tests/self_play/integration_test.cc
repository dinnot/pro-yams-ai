#include <gtest/gtest.h>
#include "self_play/orchestrator.h"
#include "self_play/training_data.h"
#include "solver/precomputed_tables.h"
#include "model/inference.h"
#include "model/pro_yams_net.h"

#include <chrono>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

// ---------------------------------------------------------------------------
// Shared setup — init once since PrecomputedTables takes ~350ms.
// ---------------------------------------------------------------------------
static PrecomputedTables* g_tables = nullptr;
static std::shared_ptr<InferenceEngine> g_engine;

static void ensure_init() {
    if (!g_tables) {
        // Limit PyTorch threading to avoid TBB/OpenMP initialization overhead.
        // The first forward() call in a new thread can hang for 60+ seconds
        // after another PyTorch process has run (shared TBB state teardown).
        torch::set_num_threads(1);
        at::set_num_interop_threads(1);

        g_tables = new PrecomputedTables();
        init_precomputed_tables(*g_tables);

        ModelConfig cfg;
        cfg.hidden_layers = 1;
        cfg.hidden_width  = 32;
        auto model = std::make_shared<ProYamsNet>(cfg);
        initialize_weights(*model);
        model->eval();
        g_engine = std::make_shared<InferenceEngine>(
            model, torch::Device(torch::kCPU));

        // Warm up PyTorch from multiple threads: TBB initializes per-thread
        // on first use, so warming from new threads pre-initializes the
        // coordinator's TBB context and prevents multi-second first-call latency.
        std::vector<float> dummy(kTensorSize, 0.0f);
        double dummy_out = 0.0;
        g_engine->batch_inference(dummy.data(), 1, &dummy_out);
        // Run warm-up from two background threads to cover coordinator + workers.
        for (int t = 0; t < 2; ++t) {
            std::thread([&] {
                g_engine->batch_inference(dummy.data(), 1, &dummy_out);
            }).join();
        }
    }
}

// ---------------------------------------------------------------------------
// Integration: small pool of games completes end-to-end.
// ---------------------------------------------------------------------------
TEST(IntegrationTest, GamesCompleteWithNN) {
    ensure_init();

    SelfPlayConfig cfg;
    cfg.num_workers         = 2;
    cfg.num_games           = 4;
    cfg.max_inference_batch = 1024;
    cfg.min_games_per_batch = 1;
    cfg.batch_timeout_ms    = 10;

    SolverConfig solver_cfg{0.0, 0.0, false};

    SelfPlayOrchestrator orch(cfg, *g_tables, *g_engine, solver_cfg);
    orch.start();

    // Collect all 4 completed games (with generous timeout).
    std::vector<GameInstance*> completed;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(240);

    while (completed.size() < 4 &&
           std::chrono::steady_clock::now() < deadline) {
        GameInstance* buf[4];
        int n = orch.collect_completed(buf, 4);
        for (int i = 0; i < n; ++i)
            completed.push_back(buf[i]);
        if (n == 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    orch.stop();

    ASSERT_EQ(static_cast<int>(completed.size()), 4);

    for (GameInstance* g : completed) {
        EXPECT_EQ(g->trajectory_length, GameInstance::kMaxTrajectorySteps)
            << "Expected 156 trajectory steps for game " << g->game_id;
        double r = g->result;
        EXPECT_TRUE(r == 0.0 || r == 0.5 || r == 1.0)
            << "Invalid result: " << r;
    }
}

// ---------------------------------------------------------------------------
// Repeated solver config publication while several CPU workers play games.
// ---------------------------------------------------------------------------
TEST(IntegrationTest, ConcurrentSolverConfigUpdatesWhileGamesComplete) {
    ensure_init();

    constexpr int kNumGames = 4;

    SelfPlayConfig cfg;
    cfg.num_workers         = 4;
    cfg.num_games           = kNumGames;
    cfg.max_inference_batch = 1024;
    cfg.min_games_per_batch = 1;
    cfg.batch_timeout_ms    = 2;

    SolverConfig config;
    SelfPlayOrchestrator orch(cfg, *g_tables, *g_engine, config);
    orch.start();

    GameInstance* completed[kNumGames]{};
    int count = 0;
    int updates = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    while (count < kNumGames && std::chrono::steady_clock::now() < deadline) {
        // Vary both numeric fields and heap-backed strings without enabling logging.
        const int variant = updates % 4;
        config.exploration_enabled = true;
        config.placement_temperature = 0.05 * (1 + variant);
        config.hold_temperature = 0.05 * (4 - variant);
        config.heuristic_weight = 0.25 * variant;
        config.debug_log_path = std::string(32 * (1 + variant), 'a' + variant);
        orch.update_solver_config(config);
        ++updates;

        count += orch.collect_completed(completed + count, kNumGames - count);
        if (count < kNumGames)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    orch.stop();

    EXPECT_GE(updates, 8);
    ASSERT_EQ(count, kNumGames);
    for (const GameInstance* game : completed) {
        ASSERT_NE(game, nullptr);
        ASSERT_NE(game->current_turn_config, nullptr);
        // All fields in the final turn must come from the same update.
        const auto& snapshot = *game->current_turn_config;
        ASSERT_FALSE(snapshot.debug_log_path.empty());
        const int variant = snapshot.debug_log_path.front() - 'a';
        ASSERT_GE(variant, 0);
        ASSERT_LT(variant, 4);
        EXPECT_EQ(snapshot.debug_log_path, std::string(32 * (1 + variant), 'a' + variant));
        EXPECT_EQ(snapshot.placement_temperature, 0.05 * (1 + variant));
        EXPECT_EQ(snapshot.hold_temperature, 0.05 * (4 - variant));
        EXPECT_EQ(snapshot.heuristic_weight, 0.25 * variant);
        ASSERT_EQ(game->trajectory_length, GameInstance::kMaxTrajectorySteps);
        EXPECT_TRUE(game->result == 0.0 || game->result == 0.5 || game->result == 1.0);
        for (const auto& step : game->trajectory) {
            EXPECT_TRUE(step.player == 0 || step.player == 1);
            EXPECT_TRUE(std::isfinite(step.value));
        }
    }
}

// ---------------------------------------------------------------------------
// Training data extraction from completed games.
// ---------------------------------------------------------------------------
TEST(IntegrationTest, TrainingDataExtraction_ValidSamples) {
    ensure_init();

    SelfPlayConfig cfg;
    cfg.num_workers         = 2;
    cfg.num_games           = 2;
    cfg.max_inference_batch = 1024;
    cfg.min_games_per_batch = 1;
    cfg.batch_timeout_ms    = 10;

    SolverConfig solver_cfg{0.0, 0.0, false};

    SelfPlayOrchestrator orch(cfg, *g_tables, *g_engine, solver_cfg);
    orch.start();

    // Wait for at least 1 completed game.
    GameInstance* completed[2] = {nullptr, nullptr};
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(240);
    int n_done = 0;
    while (n_done < 2 && std::chrono::steady_clock::now() < deadline) {
        n_done += orch.collect_completed(completed + n_done, 2 - n_done);
        if (n_done < 2)
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    orch.stop();
    ASSERT_GE(n_done, 1);

    GameInstance* g = completed[0];
    ASSERT_NE(g, nullptr);

    int traj_len = g->trajectory_length;
    ASSERT_GT(traj_len, 0);

    std::vector<TrainingSample> samples(traj_len);

    // TD(0)
    int ns = extract_training_samples(*g, TDMode::kTD0, 0.0,
                                       false, 4000.0, false,
                                       samples.data(), traj_len);
    EXPECT_EQ(ns, traj_len);
    for (int i = 0; i < ns; ++i) {
        EXPECT_GE(samples[i].target, 0.0);
        EXPECT_LE(samples[i].target, 1.0);
    }

    // MC
    std::vector<TrainingSample> mc_samples(traj_len);
    extract_training_samples(*g, TDMode::kMC, 0.0, false, 4000.0, false,
                             mc_samples.data(), traj_len);
    // MC targets should differ from TD(0) for at least some steps.
    bool any_diff = false;
    for (int i = 0; i < ns; ++i)
        if (std::abs(samples[i].target - mc_samples[i].target) > 1e-6)
            any_diff = true;
    EXPECT_TRUE(any_diff) << "MC and TD(0) targets should differ";
}

// ---------------------------------------------------------------------------
// Recycle game — recycled game runs again without errors.
// ---------------------------------------------------------------------------
TEST(IntegrationTest, RecycleGame_RunsAgain) {
    ensure_init();

    SelfPlayConfig cfg;
    cfg.num_workers         = 2;
    cfg.num_games           = 2;
    cfg.max_inference_batch = 1024;
    cfg.min_games_per_batch = 1;
    cfg.batch_timeout_ms    = 10;

    SolverConfig solver_cfg{0.0, 0.0, false};

    SelfPlayOrchestrator orch(cfg, *g_tables, *g_engine, solver_cfg);
    orch.start();

    // Collect one completed game.
    GameInstance* done = nullptr;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(240);
    while (!done && std::chrono::steady_clock::now() < deadline) {
        done = nullptr;
        int n = orch.collect_completed(&done, 1);
        if (n == 0) {
            done = nullptr;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    ASSERT_NE(done, nullptr);

    // Recycle it — should complete again.
    orch.recycle_game(done, 0xDEADBEEF);

    GameInstance* done2 = nullptr;
    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(240);
    while (!done2 && std::chrono::steady_clock::now() < deadline) {
        int n = orch.collect_completed(&done2, 1);
        if (n == 0) {
            done2 = nullptr;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    orch.stop();
    ASSERT_NE(done2, nullptr);
    EXPECT_EQ(done2->trajectory_length, GameInstance::kMaxTrajectorySteps);
}

#include "self_play/random_seed.h"
#include "engine/game_flow.h"

TEST(IntegrationTest, SeededAndLegacyInitialGamesUseTheirExpectedStreams) {
    ensure_init();
    for(std::optional<uint64_t> root:{std::optional<uint64_t>{},std::optional<uint64_t>{3280000000ULL}}) {
        SelfPlayConfig cfg;cfg.num_workers=2;cfg.num_games=4;cfg.max_inference_batch=1024;
        cfg.min_games_per_batch=1;cfg.seed=root;
        SolverConfig solver;
        SelfPlayOrchestrator orch(cfg,*g_tables,*g_engine,solver);orch.start();
        std::vector<GameInstance*> completed;
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(60);
        while(completed.size()<4 && std::chrono::steady_clock::now()<deadline) {
            GameInstance* buffer[4];int n=orch.collect_completed(buffer,4);
            for(int i=0;i<n;++i)completed.push_back(buffer[i]);
            if(!n)std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        orch.stop();ASSERT_EQ(completed.size(),4);
        for(auto* game:completed) {
            uint64_t seed=root?training_random::derive(*root,training_random::Stream::Game,game->game_id)
                :0x1234567890ABCDEFULL+static_cast<uint64_t>(game->game_id)*6364136223846793005ULL;
            RNG rng(seed);GameState expected{};GameContext context{};init_game<Yams1v1>(expected,context,rng);
            for(int c=0;c<6;++c)EXPECT_EQ(game->state.board.coefficients[c],expected.board.coefficients[c]);
            EXPECT_EQ(game->trajectory[0].player,expected.board.current_player);
        }
    }
}

TEST(IntegrationTest, ExperimentSeedSeparatesGameReplayAndOpponentStreams) {
    using namespace training_random;
    const uint64_t root=3280000000ULL;
    EXPECT_NE(derive(root,Stream::Game),derive(root+1,Stream::Game));
    EXPECT_NE(derive(root,Stream::Game),derive(root,Stream::Replay));
    EXPECT_NE(derive(root,Stream::Replay),derive(root,Stream::Opponent));
    RNG first(derive(root,Stream::Replay)),repeat(derive(root,Stream::Replay));
    for(int i=0;i<100;++i)EXPECT_EQ(first.next(),repeat.next());
    // The first recycled game's index follows every initial game slot.
    EXPECT_NE(derive(root,Stream::Game,127),derive(root,Stream::Game,128));
}
