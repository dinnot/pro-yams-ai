// ===========================================================================
// selfplay_buffer_gen — dump a replay buffer of afterstate tensors at the
// CURRENT tensor version, using an OLDER checkpoint to drive play.
//
// Purpose: measure whether a newly-added tensor group carries information.
// capacity_probe showed that selfplay10's held-out BCE floor (~0.4997) moves
// with neither capacity (20x params) nor data (18x samples) — it sits at the
// Bayes floor *conditional on the input representation*. The only remaining
// way to lower it is a representation that distinguishes states the old one
// aliased. This tool produces the data needed to test exactly that.
//
// The trick: versioned_nn_play_turn generates the full latest-version tensor
// and prefix-slices it to the model's own input_size for the forward pass. So
// a 986-input (V1, pre-Group-G) checkpoint can drive play at its normal
// strength while we record the full 1010-wide V2 tensor for every afterstate.
// The resulting buffer therefore has:
//   - states drawn from a selfplay10-strength policy (on-distribution), and
//   - the new feature columns populated.
//
// Feed it to capacity_probe twice — once with --input-width 986 and once at
// the full width — and the two runs differ in exactly one thing: whether the
// new columns are visible. Same games, same targets, same split, same batch
// sequence. Any gap is the feature's information content.
//
// Targets are Monte Carlo (final game outcome from the placing player's
// perspective), matching TDMode::kMC with use_duel_margin_maximization=false
// — i.e. selfplay10's sigmoid+BCE setup.
//
// Usage:
//   selfplay_buffer_gen --checkpoint checkpoints/mlp-256/selfplay10/checkpoint_step_500000 \
//                       --games 8000 --out /tmp/v2.buffer --threads 12
// ===========================================================================

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <torch/torch.h>

#include "engine/duel.h"
#include "engine/game_flow.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"   // is_terminal
#include "engine/tensor.h"
#include "eval/evaluator.h"   // get_game_result_for_player
#include "model/pro_yams_net.h"
#include "model/trainer.h"
#include "self_play/training_data.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/versioned_nn_play_turn.h"
#include "training/replay_buffer.h"

namespace {

// One game's worth of recorded afterstates, before the outcome is known.
template <typename Traits>
struct PendingStep {
    std::vector<float> tensor;  // Traits::kTensorSize (latest layout)
    int                player;
};

// -------------------------------------------------------------------------
// Play one self-play game, recording the afterstate tensor after every
// placement from the perspective of the player who made it.
//
// NOTE: this regenerates the tensor from the fully-updated board/context after
// the placement lands, whereas the live training pipeline stores the tensor
// that generate_tensor_batch produced for the chosen candidate (a cell-write
// on a cloned board, without full GameContext cache maintenance). The
// post-placement tensor is the more faithful afterstate of the two. Either way
// it is a constant across both arms of the A/B, so it cannot bias the result.
// -------------------------------------------------------------------------
template <typename Traits>
void play_and_record(ProYamsNet& model, torch::Device device,
                     const PrecomputedTables& tables, RNG& rng,
                     std::vector<TrainingSampleT<Traits>>& out) {
    GameStateT<Traits>   state;
    GameContextT<Traits> ctx;
    SolverBuffers buffers{};
    SolverConfig  greedy_cfg;   // defaults = greedy, matching selfplay10's temp 0.001

    std::vector<float> tensor_buffer(
        static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);

    std::vector<PendingStep<Traits>> steps;
    steps.reserve(Traits::kTotalCells);

    init_game<Traits>(state, ctx, rng);

    while (!is_terminal<Traits>(state.board)) {
        const int placing = static_cast<int>(state.board.current_player);
        versioned_nn_play_turn<Traits>(model, device, state, ctx, tables,
                                       buffers, tensor_buffer, greedy_cfg, rng);

        PendingStep<Traits> step;
        step.tensor.resize(Traits::kTensorSize);
        step.player = placing;
        generate_tensor<Traits>(state.board, ctx, placing, tables, step.tensor.data());
        steps.push_back(std::move(step));
    }

    for (const auto& s : steps) {
        TrainingSampleT<Traits> sample;
        std::memcpy(sample.state, s.tensor.data(),
                    Traits::kTensorSize * sizeof(float));
        sample.target = get_game_result_for_player<Traits>(state, ctx, s.player);
        out.push_back(sample);
    }
}

struct Options {
    std::string checkpoint;
    std::string out;
    int      games   = 8000;
    int      threads = 12;
    uint64_t seed    = 20260801;
};

void usage() {
    std::cout <<
        "selfplay_buffer_gen — dump a latest-tensor-version replay buffer using an\n"
        "older checkpoint to drive play (prefix-sliced input).\n\n"
        "Required:\n"
        "  --checkpoint STEM    checkpoint stem (no .model suffix)\n"
        "  --out PATH           output .buffer path\n\n"
        "Options:\n"
        "  --games N            games to play (default 8000, ~156 samples each)\n"
        "  --threads N          worker threads (default 12)\n"
        "  --seed N             base RNG seed (default 20260801)\n";
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
            return argv[++i];
        };
        try {
            if      (a == "--checkpoint") opt.checkpoint = next("--checkpoint");
            else if (a == "--out")        opt.out = next("--out");
            else if (a == "--games")      opt.games = std::stoi(next("--games"));
            else if (a == "--threads")    opt.threads = std::stoi(next("--threads"));
            else if (a == "--seed")       opt.seed = std::stoull(next("--seed"));
            else if (a == "-h" || a == "--help") { usage(); return 0; }
            else { std::cerr << "unknown argument: " << a << "\n\n"; usage(); return 2; }
        } catch (const std::exception& e) {
            std::cerr << "selfplay_buffer_gen: " << e.what() << "\n";
            return 2;
        }
    }
    if (opt.checkpoint.empty() || opt.out.empty()) { usage(); return 2; }

    using Traits = Yams1v1;

    const torch::Device device = torch::cuda::is_available()
                                 ? torch::Device(torch::kCUDA)
                                 : torch::Device(torch::kCPU);

    std::cout << "Building precomputed tables ...\n" << std::flush;
    PrecomputedTables tables;
    init_precomputed_tables(tables);

    ModelConfig mc;
    try {
        mc = ModelTrainer::config_from_checkpoint(opt.checkpoint);
    } catch (const std::exception& e) {
        std::cerr << "selfplay_buffer_gen: cannot read checkpoint metadata: "
                  << e.what() << "\n";
        return 1;
    }

    ModelTrainer trainer(mc, device);
    try {
        trainer.load_weights(opt.checkpoint);
    } catch (const std::exception& e) {
        std::cerr << "selfplay_buffer_gen: cannot load weights: " << e.what() << "\n";
        return 1;
    }
    ProYamsNet& model = trainer.model_mut();
    model.eval();

    std::cout << "checkpoint  " << opt.checkpoint << "\n"
              << "  input_size   " << mc.input_size
              << "  (current layout is " << Traits::kTensorSize << ")\n"
              << "  hidden       " << mc.hidden_layers << " x " << mc.hidden_width
              << "  arch " << mc.architecture << "\n"
              << "  device       " << (device.is_cuda() ? "cuda" : "cpu") << "\n";
    if (mc.input_size > Traits::kTensorSize) {
        std::cerr << "selfplay_buffer_gen: checkpoint is WIDER than the current "
                     "tensor layout — prefix slicing is not defined\n";
        return 1;
    }
    if (mc.input_size == Traits::kTensorSize) {
        std::cout << "  note: checkpoint already matches the current layout; the\n"
                     "        recorded buffer will carry no new columns.\n";
    }

    const int nthreads = std::clamp(opt.threads, 1, std::max(1, opt.games));
    std::vector<std::vector<TrainingSampleT<Traits>>> partials(
        static_cast<size_t>(nthreads));

    std::cout << "\nPlaying " << opt.games << " games on " << nthreads
              << " threads ...\n" << std::flush;
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(nthreads));
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
            auto& local = partials[static_cast<size_t>(t)];
            local.reserve(static_cast<size_t>(opt.games / nthreads + 1) *
                          Traits::kTotalCells);
            for (int g = t; g < opt.games; g += nthreads) {
                RNG rng(opt.seed + static_cast<uint64_t>(g));
                play_and_record<Traits>(model, device, tables, rng, local);
            }
        });
    }
    for (auto& th : pool) th.join();

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int64_t total = 0;
    for (const auto& p : partials) total += static_cast<int64_t>(p.size());
    if (total <= 0) {
        std::cerr << "selfplay_buffer_gen: produced no samples\n";
        return 1;
    }

    std::cout << "  " << opt.games << " games -> " << total << " samples in "
              << std::fixed << std::setprecision(1) << secs << "s ("
              << std::setprecision(1) << (opt.games / std::max(1e-9, secs))
              << " games/s)\n";

    ReplayBufferT<Traits> buffer(static_cast<int>(total));
    for (const auto& p : partials) {
        if (!p.empty()) buffer.add_batch(p.data(), static_cast<int>(p.size()));
    }

    // Sanity: MC targets must be win/loss/draw in [0,1] for the BCE arm.
    {
        double lo = 1.0, hi = 0.0, sum = 0.0;
        for (const auto& p : partials) {
            for (const auto& s : p) {
                lo = std::min(lo, s.target);
                hi = std::max(hi, s.target);
                sum += s.target;
            }
        }
        std::cout << "  target range [" << std::setprecision(4) << lo << ", " << hi
                  << "]  mean " << (sum / static_cast<double>(total)) << "\n";
    }

    try {
        buffer.save(opt.out);
    } catch (const std::exception& e) {
        std::cerr << "selfplay_buffer_gen: save failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "\nWrote " << opt.out << " (" << buffer.size()
              << " samples x " << Traits::kTensorSize << " floats)\n";
    return 0;
}
