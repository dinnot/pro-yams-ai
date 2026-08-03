// ===========================================================================
// rollout_calibration — how wrong is the value head, really?
//
// The training loss has sat at ~0.486 across two separate 200k+ step runs.
// That is equally consistent with two very different worlds:
//
//   (a) the net has learned to predict its own play essentially perfectly,
//       and 0.486 is just the entropy of a coin-ish outcome, or
//   (b) real prediction error remains and something (capacity, features,
//       optimisation) is stopping the net from removing it.
//
// Self-play loss cannot separate those, because it never sees ground truth --
// only a 0/1 sample from the true win probability. Neither can a calibration
// check: BCE == E[H(p_hat)] merely says the net is honest about its own
// uncertainty, not that the uncertainty is irreducible.
//
// Monte Carlo rollouts give the missing quantity. Freeze a position, play it
// out X times with the same policy, and the empirical win rate estimates the
// TRUE win probability under that policy. Then:
//
//     BCE_measured  =  E[H(p_true)]  +  E[KL(p_true || p_hat)]
//                      ^^^^^^^^^^^^     ^^^^^^^^^^^^^^^^^^^^^^
//                      irreducible      model error == headroom
//
// DEBIASING MATTERS. p_emp carries binomial noise, so the naive squared error
// overstates the model's error by exactly the sampling variance:
//
//     E[(p_hat - p_emp)^2] = MSE_true + p(1-p)/X
//
// and p_emp(1-p_emp)/(X-1) is an unbiased estimate of that variance, so it can
// be subtracted off. Likewise E[H(p_emp)] underestimates E[H(p_true)] by about
// 1/(2X) (Jensen on a concave H; second-order term is H''·Var/2 = -1/(2X)).
// Both corrections are applied. Without them, at X=1000 the noise floor alone
// is ~2.5e-4 MSE -- potentially the entire signal.
//
// SCOPE: this measures V^pi accuracy -- how well the net predicts ITS OWN
// play. A net could predict itself perfectly and still play badly, because
// strength lives in the ranking of afterstates under argmax, not in the
// calibration of the value. It answers "has self-prediction saturated?", which
// is the question the loss plateau raises, and not "is it strong".
//
// Usage:
//   rollout_calibration --checkpoint checkpoints/.../checkpoint_step_500000 \
//                       --positions 1000 --rollouts 1000 --threads 14
//
// DEVICE: defaults to CPU so this can run alongside a training job without
// touching the GPU. Pass --device cuda when the GPU is free -- rollout cost is
// dominated by per-turn NN inference, so it converts almost directly into
// sample size. Note the calls serialise on InferenceEngine-style locking inside
// libtorch, so more threads past a point buys little on CUDA; the win comes
// from each individual forward being faster.
// ===========================================================================

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <torch/torch.h>

#include "engine/game_flow.h"
#include "engine/game_state.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "eval/evaluator.h"
#include "model/pro_yams_net.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

using Traits = Yams1v1;

struct Probe {
    double p_hat = 0.0;   // net's predicted win prob for the player to move
    double p_emp = 0.0;   // empirical win rate over X rollouts
    int    rollouts = 0;
};

double binary_entropy(double p) {
    if (p <= 0.0 || p >= 1.0) return 0.0;
    return -(p * std::log(p) + (1.0 - p) * std::log(1.0 - p));
}

// Predict the win probability for `player` in the current board position by
// evaluating the afterstate tensor exactly as the training pipeline does.
double predict(ProYamsNet& model, torch::Device device,
               const GameStateT<Traits>& state, const GameContextT<Traits>& ctx,
               int player, const PrecomputedTables& tables,
               std::vector<float>& scratch) {
    generate_tensor<Traits>(state.board, ctx, player, tables, scratch.data());
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(scratch.data(), {1, Traits::kTensorSize},
                                  torch::kFloat32);
    const int in = model.config().input_size;
    if (in > 0 && in < Traits::kTensorSize) {
        input = input.slice(1, 0, in).contiguous();
    }
    return model.forward(input.to(device)).template item<float>();
}

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt, device_arg = "cpu";
    int positions = 500, rollouts = 1000, threads = 12;
    uint64_t seed = 4242;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if      (a == "--checkpoint" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--positions"  && i + 1 < argc) positions = std::stoi(argv[++i]);
        else if (a == "--rollouts"   && i + 1 < argc) rollouts = std::stoi(argv[++i]);
        else if (a == "--threads"    && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--device"     && i + 1 < argc) device_arg = argv[++i];
        else if (a == "--seed"       && i + 1 < argc) seed = std::stoull(argv[++i]);
        else {
            std::cerr << "usage: rollout_calibration --checkpoint STEM "
                         "[--positions N] [--rollouts X] [--threads N] "
                         "[--device cpu|cuda]\n";
            return 2;
        }
    }
    if (ckpt.empty()) { std::cerr << "--checkpoint required\n"; return 2; }
    if (rollouts < 2) { std::cerr << "--rollouts must be >= 2 (debiasing needs X>1)\n"; return 2; }

    // CPU by default so this can run alongside a training job; --device cuda
    // when the machine is free. Fail loudly rather than silently falling back,
    // otherwise a "cuda" run that quietly used CPU would look like the GPU
    // bought nothing.
    bool want_cuda = (device_arg == "cuda" || device_arg == "gpu");
    if (want_cuda && !torch::cuda::is_available()) {
        std::cerr << "rollout_calibration: --device " << device_arg
                  << " requested but CUDA is not available\n";
        return 1;
    }
    const torch::Device device(want_cuda ? torch::kCUDA : torch::kCPU);

    std::cout << "Building precomputed tables ...\n" << std::flush;
    PrecomputedTables tables;
    init_precomputed_tables(tables);

    ModelConfig cfg = ModelTrainer::config_from_checkpoint(ckpt);
    ModelTrainer trainer(cfg, device);
    trainer.load_weights(ckpt);
    ProYamsNet& model = trainer.model_mut();
    model.eval();

    std::cout << "checkpoint " << ckpt << "  input_size " << cfg.input_size
              << "  hidden " << cfg.hidden_layers << "x" << cfg.hidden_width << "\n"
              << positions << " positions x " << rollouts << " rollouts, "
              << threads << " threads, device "
              << (device.is_cuda() ? "cuda" : "cpu") << "\n\n" << std::flush;

    std::vector<Probe> probes(static_cast<size_t>(positions));
    std::atomic<int> done{0};
    const int nthreads = std::clamp(threads, 1, std::max(1, positions));

    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
            std::vector<float> scratch(Traits::kTensorSize);
            std::vector<float> tbuf(
                static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);
            SolverBuffers buffers{};
            SolverConfig greedy;

            for (int i = t; i < positions; i += nthreads) {
                RNG rng(seed + static_cast<uint64_t>(i) * 7919ULL);

                // --- play a game to a random cut point ---------------------
                GameStateT<Traits> state;
                GameContextT<Traits> ctx;
                init_game<Traits>(state, ctx, rng);
                const int cut = 1 + static_cast<int>(rng.uniform_int(
                    0, Traits::kTotalCells - 2));
                int placed = 0;
                while (!is_terminal<Traits>(state.board) && placed < cut) {
                    versioned_nn_play_turn<Traits>(model, device, state, ctx, tables,
                                                   buffers, tbuf, greedy, rng);
                    ++placed;
                }
                if (is_terminal<Traits>(state.board)) { probes[i].rollouts = 0; continue; }

                // Snapshot AFTER a completed turn: the position is a clean
                // decision point for whoever is about to move.
                const GameStateT<Traits>   snap_state = state;
                const GameContextT<Traits> snap_ctx   = ctx;
                const int mover = static_cast<int>(snap_state.board.current_player);

                probes[i].p_hat = predict(model, device, snap_state, snap_ctx,
                                          mover, tables, scratch);

                // --- roll the SAME position out X times --------------------
                double wins = 0.0;
                for (int r = 0; r < rollouts; ++r) {
                    GameStateT<Traits>   s = snap_state;
                    GameContextT<Traits> c = snap_ctx;
                    RNG rr(seed ^ (static_cast<uint64_t>(i) << 32) ^
                           static_cast<uint64_t>(r) * 2654435761ULL);
                    while (!is_terminal<Traits>(s.board)) {
                        versioned_nn_play_turn<Traits>(model, device, s, c, tables,
                                                       buffers, tbuf, greedy, rr);
                    }
                    const double res =
                        get_game_result_for_player<Traits>(s, c, mover);
                    wins += res;   // 1.0 win, 0.5 draw, 0.0 loss
                }
                probes[i].p_emp = wins / rollouts;
                probes[i].rollouts = rollouts;

                const int d = ++done;
                if (d % 25 == 0) {
                    static std::mutex m;
                    std::lock_guard<std::mutex> lk(m);
                    std::cout << "  " << d << "/" << positions << " positions\r"
                              << std::flush;
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    std::cout << "\n\n";

    // ---- aggregate -------------------------------------------------------
    double sum_sq = 0.0, sum_abs = 0.0, sum_var = 0.0;
    double sum_H_emp = 0.0, sum_bce = 0.0;
    int n = 0;
    for (const auto& p : probes) {
        if (p.rollouts == 0) continue;
        const double e = p.p_hat - p.p_emp;
        sum_sq  += e * e;
        sum_abs += std::abs(e);
        // Unbiased estimate of Var(p_emp) = p(1-p)/X.
        sum_var += p.p_emp * (1.0 - p.p_emp) / (p.rollouts - 1);
        sum_H_emp += binary_entropy(p.p_emp);
        const double ph = std::min(1.0 - 1e-9, std::max(1e-9, p.p_hat));
        sum_bce += -(p.p_emp * std::log(ph) + (1.0 - p.p_emp) * std::log(1.0 - ph));
        ++n;
    }
    if (n == 0) { std::cerr << "no usable positions\n"; return 1; }

    const double mse_raw   = sum_sq / n;
    const double noise     = sum_var / n;
    const double mse_true  = mse_raw - noise;           // debiased
    const double H_floor   = sum_H_emp / n + 0.5 / rollouts;  // Jensen correction
    const double bce_meas  = sum_bce / n;

    std::cout << std::fixed << std::setprecision(5)
              << "positions used            " << n << "\n\n"
              << "PREDICTION ERROR (vs rollout ground truth)\n"
              << "  mean |p_hat - p_emp|    " << (sum_abs / n) << "\n"
              << "  raw MSE                 " << mse_raw << "\n"
              << "  rollout noise floor     " << noise
              << "   (subtracted; = p(1-p)/X)\n"
              << "  DEBIASED MSE            " << std::max(0.0, mse_true) << "\n"
              << "  implied RMSE            " << std::sqrt(std::max(0.0, mse_true))
              << "   <- typical win-prob error\n\n"
              << "LOSS DECOMPOSITION (nats)\n"
              << "  irreducible E[H(p_true)] " << H_floor << "\n"
              << "  BCE against p_true       " << bce_meas << "\n"
              << "  headroom (BCE - floor)   " << (bce_meas - H_floor) << "\n\n"
              << "Compare the floor against the ~0.486 self-play training loss.\n"
              << "A floor near 0.486 means the plateau is irreducible outcome\n"
              << "noise; a floor well below it means real prediction error is\n"
              << "left on the table.\n";
    return 0;
}
