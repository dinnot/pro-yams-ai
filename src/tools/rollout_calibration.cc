// ===========================================================================
// rollout_calibration — how well does the value head predict its own play?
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
// TURN BUCKETS. Prediction difficulty is not uniform across a game: a position
// one placement from the end is nearly decided, an opening position is nearly
// a coin flip. A single aggregate number averages those together and hides
// where the error actually lives, so every statistic is also reported per
// bucket of "placements already made" (1v1 games are kTotalCells placements
// long). Cut points are STRATIFIED -- positions are dealt round-robin to the
// buckets rather than drawn uniformly over the whole game -- so each bucket
// gets the same sample size and therefore the same error bars.
//
// SCOPE: this measures V^pi accuracy -- how well the net predicts ITS OWN
// play. A net could predict itself perfectly and still play badly, because
// strength lives in the ranking of afterstates under argmax, not in the
// calibration of the value. It answers "has self-prediction saturated?", which
// is the question the loss plateau raises, and not "is it strong".
//
// Usage:
//   rollout_calibration --checkpoint checkpoints/.../checkpoint_step_500000 \
//                       --positions 1000 --rollouts 500 --threads 16 \
//                       --device cuda
//
// DEVICE: defaults to CPU so this can run alongside a training job without
// touching the GPU. Pass --device cuda when the GPU is free.
//
// BATCHING: a turn costs exactly one forward -- solver_get_requests enumerates
// every afterstate, the net scores them together, and the reroll DP that
// follows reuses those numbers. Run one rollout at a time and that forward is
// a few dozen rows, which on a GPU is pure launch overhead (measured: 70% "GPU
// busy" at 1% memory utilisation and a third of the power budget). So rollouts
// are played in lockstep COHORTS: --cohort games step through the same turn
// together and pool their afterstates into a single forward, multiplying the
// batch by ~64x and cutting round-trips by the same factor. Every game from a
// snapshot has the same number of turns left, so the cohort stays in step to
// the end with no ragged tail.
// ===========================================================================

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <torch/torch.h>

// Per-worker CUDA streams. Without these every thread's forward lands on the
// same default stream, so the GPU runs them one at a time no matter how many
// threads submit work -- measured as 72% "GPU busy" at 12% memory utilisation
// with the CPU at 345% of 2400%, i.e. neither side saturated because both were
// waiting on a serialised queue.
#if __has_include(<c10/cuda/CUDAStream.h>)
#  include <c10/cuda/CUDAStream.h>
#  include <c10/cuda/CUDAGuard.h>
#  define ROLLOUT_HAS_CUDA_STREAMS 1
#endif

#include <optional>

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

// Turn buckets over "placements already made" when the position is frozen.
// Half-open lower edges; the last bucket stops at kTotalCells - 1 because a
// position with every cell filled is terminal and has nothing to predict.
constexpr int kNumBuckets = 5;
constexpr int kBucketEdge[kNumBuckets + 1] = {1, 32, 64, 96, 128, Traits::kTotalCells};

struct Probe {
    double p_hat = 0.0;   // net's predicted win prob for the player to move
    double p_emp = 0.0;   // empirical win rate over X rollouts
    int    rollouts = 0;
    int    cut = 0;       // placements already made
    int    bucket = 0;
};

double binary_entropy(double p) {
    if (p <= 0.0 || p >= 1.0) return 0.0;
    return -(p * std::log(p) + (1.0 - p) * std::log(1.0 - p));
}

// Score `rows` pooled afterstate tensors, writing one float per row to `out`.
// Rows are kTensorSize wide; models trained on an older tensor version are fed
// a prefix slice (see engine/game_traits.h's versioning policy). The slice is
// taken on-device: for a 500k-row run the host-side copy it replaces is the
// single largest CPU cost in the loop.
void forward_rows(ProYamsNet& model, torch::Device device, const float* rows,
                  int count, int max_batch, std::vector<float>& out) {
    torch::NoGradGuard no_grad;
    const int in = model.config().input_size;
    out.resize(static_cast<size_t>(count));
    for (int start = 0; start < count; start += max_batch) {
        const int n = std::min(max_batch, count - start);
        auto input = torch::from_blob(
            const_cast<float*>(rows) + static_cast<size_t>(start) * Traits::kTensorSize,
            {n, Traits::kTensorSize}, torch::kFloat32).to(device);
        if (in > 0 && in < Traits::kTensorSize) {
            input = input.slice(/*dim=*/1, /*start=*/0, /*end=*/in).contiguous();
        }
        auto output = model.forward(input).to(torch::kCPU).contiguous();
        std::memcpy(out.data() + start, output.template data_ptr<float>(),
                    static_cast<size_t>(n) * sizeof(float));
    }
}

// Predict the win probability for `player` in the current board position by
// evaluating the afterstate tensor exactly as the training pipeline does.
double predict(ProYamsNet& model, torch::Device device,
               const GameStateT<Traits>& state, const GameContextT<Traits>& ctx,
               int player, const PrecomputedTables& tables,
               std::vector<float>& scratch, std::vector<float>& out) {
    generate_tensor<Traits>(state.board, ctx, player, tables, scratch.data());
    forward_rows(model, device, scratch.data(), 1, 1, out);
    return static_cast<double>(out[0]);
}

// Per-thread working storage for one lockstep cohort of rollouts.
struct Cohort {
    std::vector<GameStateT<Traits>>   states;
    std::vector<GameContextT<Traits>> ctxs;
    std::vector<SolverBuffers>        buffers;
    std::vector<RNG>                  rngs;
    std::vector<int>                  offset;   // row offset, -1 = no forward
    std::vector<float>                rows;     // pooled afterstate tensors
    std::vector<float>                evs;      // pooled forward outputs

    explicit Cohort(int n)
        : states(n), ctxs(n), buffers(n), rngs(n, RNG(0)), offset(n) {}
};

// Play `count` rollouts of the same frozen position to completion, in lockstep.
// Returns the summed result for `mover` (1.0 win, 0.5 draw, 0.0 loss).
double run_cohort(ProYamsNet& model, torch::Device device,
                  const GameStateT<Traits>& snap_state,
                  const GameContextT<Traits>& snap_ctx, int mover,
                  const PrecomputedTables& tables, const SolverConfig& config,
                  Cohort& co, int count, int max_batch, uint64_t pos_seed,
                  int first_rollout) {
    for (int g = 0; g < count; ++g) {
        co.states[g] = snap_state;
        co.ctxs[g]   = snap_ctx;
        // Seeded by ABSOLUTE rollout index, so --cohort is a pure performance
        // knob: any cohort size replays the identical set of rollouts.
        co.rngs[g] = RNG(pos_seed ^ (static_cast<uint64_t>(first_rollout + g) *
                                     2654435761ULL));
    }

    while (true) {
        // --- prepare: enumerate afterstates, pool their tensors -------------
        int total = 0;
        bool any_live = false;
        for (int g = 0; g < count; ++g) {
            if (is_terminal<Traits>(co.states[g].board)) {
                co.offset[g] = -1;
                co.buffers[g].request_count = 0;
                continue;
            }
            any_live = true;
            const size_t need = static_cast<size_t>(total + kMaxAfterstateRequests) *
                                Traits::kTensorSize;
            if (co.rows.size() < need) co.rows.resize(need);
            const int n = versioned_turn_prepare<Traits>(
                co.states[g], co.ctxs[g], tables, co.buffers[g],
                co.rows.data() + static_cast<size_t>(total) * Traits::kTensorSize);
            co.offset[g] = (n > 0) ? total : -1;
            total += n;
        }
        if (!any_live) break;

        // --- one forward for the whole cohort -------------------------------
        if (total > 0) {
            forward_rows(model, device, co.rows.data(), total, max_batch, co.evs);
        }

        // --- finish: scatter values back, resolve rerolls, place ------------
        for (int g = 0; g < count; ++g) {
            if (is_terminal<Traits>(co.states[g].board)) continue;
            if (co.offset[g] >= 0) {
                for (int i = 0; i < co.buffers[g].request_count; ++i) {
                    co.buffers[g].evs[i] =
                        static_cast<double>(co.evs[co.offset[g] + i]);
                }
            }
            versioned_turn_finish<Traits>(co.states[g], co.ctxs[g], tables,
                                          co.buffers[g], config, co.rngs[g]);
        }
    }

    double wins = 0.0;
    for (int g = 0; g < count; ++g) {
        wins += get_game_result_for_player<Traits>(co.states[g], co.ctxs[g], mover);
    }
    return wins;
}

// Aggregated statistics over a set of probes.
struct Stats {
    int    n = 0;
    double sum_sq = 0.0, sum_abs = 0.0, sum_var = 0.0;
    double sum_H_emp = 0.0, sum_bce = 0.0;
    double sum_p_emp = 0.0, sum_p_hat = 0.0;
    int    directional_hits = 0;

    void add(const Probe& p) {
        const double e = p.p_hat - p.p_emp;
        sum_sq  += e * e;
        sum_abs += std::abs(e);
        // Unbiased estimate of Var(p_emp) = p(1-p)/X.
        sum_var += p.p_emp * (1.0 - p.p_emp) / (p.rollouts - 1);
        sum_H_emp += binary_entropy(p.p_emp);
        const double ph = std::min(1.0 - 1e-9, std::max(1e-9, p.p_hat));
        sum_bce += -(p.p_emp * std::log(ph) + (1.0 - p.p_emp) * std::log(1.0 - ph));
        sum_p_emp += p.p_emp;
        sum_p_hat += p.p_hat;
        if ((p.p_hat >= 0.5) == (p.p_emp >= 0.5)) ++directional_hits;
        ++n;
    }

    double mean_abs()  const { return sum_abs / n; }
    double mse_raw()   const { return sum_sq / n; }
    double noise()     const { return sum_var / n; }
    double mse_true()  const { return std::max(0.0, mse_raw() - noise()); }
    double rmse()      const { return std::sqrt(mse_true()); }
    double bce()       const { return sum_bce / n; }
    double dir_acc()   const { return static_cast<double>(directional_hits) / n; }
    // Jensen correction: E[H(p_emp)] underestimates E[H(p_true)] by ~1/(2X).
    double floor_H(int rollouts) const { return sum_H_emp / n + 0.5 / rollouts; }
    double headroom(int rollouts) const { return bce() - floor_H(rollouts); }
};

}  // namespace

int main(int argc, char** argv) {
    std::string ckpt, device_arg = "cpu";
    int positions = 500, rollouts = 1000, threads = 12;
    int cohort = 64, max_batch = 8192;
    uint64_t seed = 4242;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if      (a == "--checkpoint" && i + 1 < argc) ckpt = argv[++i];
        else if (a == "--positions"  && i + 1 < argc) positions = std::stoi(argv[++i]);
        else if (a == "--rollouts"   && i + 1 < argc) rollouts = std::stoi(argv[++i]);
        else if (a == "--threads"    && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--cohort"     && i + 1 < argc) cohort = std::stoi(argv[++i]);
        else if (a == "--max-batch"  && i + 1 < argc) max_batch = std::stoi(argv[++i]);
        else if (a == "--device"     && i + 1 < argc) device_arg = argv[++i];
        else if (a == "--seed"       && i + 1 < argc) seed = std::stoull(argv[++i]);
        else {
            std::cerr << "usage: rollout_calibration --checkpoint STEM "
                         "[--positions N] [--rollouts X] [--threads N] "
                         "[--cohort C] [--max-batch R] [--device cpu|cuda]\n";
            return 2;
        }
    }
    if (ckpt.empty()) { std::cerr << "--checkpoint required\n"; return 2; }
    if (rollouts < 2) { std::cerr << "--rollouts must be >= 2 (debiasing needs X>1)\n"; return 2; }
    if (cohort < 1)   { std::cerr << "--cohort must be >= 1\n"; return 2; }
    if (max_batch < 1){ std::cerr << "--max-batch must be >= 1\n"; return 2; }
    cohort = std::min(cohort, rollouts);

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

    // Parallelism here is across positions, not inside an op. Leaving libtorch's
    // intra-op pool at its default lets every worker thread spawn its own fan-out
    // over all cores, and they spend more time fighting each other than working.
    torch::set_num_threads(1);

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
              << threads << " threads, cohort " << cohort << ", device "
              << (device.is_cuda() ? "cuda" : "cpu") << "\n\n" << std::flush;

    std::vector<Probe> probes(static_cast<size_t>(positions));
    std::atomic<int> done{0};
    const int nthreads = std::clamp(threads, 1, std::max(1, positions));

    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
#ifdef ROLLOUT_HAS_CUDA_STREAMS
            std::optional<c10::cuda::CUDAStreamGuard> stream_guard;
            if (device.is_cuda()) {
                stream_guard.emplace(c10::cuda::getStreamFromPool());
            }
#endif
            std::vector<float> scratch(Traits::kTensorSize);
            std::vector<float> single_out;
            std::vector<float> tbuf(
                static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);
            SolverBuffers buffers{};
            SolverConfig greedy;
            Cohort co(cohort);

            for (int i = t; i < positions; i += nthreads) {
                RNG rng(seed + static_cast<uint64_t>(i) * 7919ULL);

                // --- play a game to a stratified cut point ------------------
                // Round-robin over buckets so each gets equal sample size.
                const int b = i % kNumBuckets;
                const int cut = rng.uniform_int(kBucketEdge[b], kBucketEdge[b + 1] - 1);
                probes[i].cut = cut;
                probes[i].bucket = b;

                GameStateT<Traits> state;
                GameContextT<Traits> ctx;
                init_game<Traits>(state, ctx, rng);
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
                                          mover, tables, scratch, single_out);

                // --- roll the SAME position out X times, in lockstep --------
                double wins = 0.0;
                for (int r = 0; r < rollouts; r += cohort) {
                    const int n = std::min(cohort, rollouts - r);
                    wins += run_cohort(model, device, snap_state, snap_ctx, mover,
                                       tables, greedy, co, n, max_batch,
                                       seed ^ (static_cast<uint64_t>(i) << 32), r);
                }
                probes[i].p_emp = wins / rollouts;
                probes[i].rollouts = rollouts;

                const int d = ++done;
                if (d % 10 == 0) {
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
    Stats all;
    Stats by_bucket[kNumBuckets];
    for (const auto& p : probes) {
        if (p.rollouts == 0) continue;
        all.add(p);
        by_bucket[p.bucket].add(p);
    }
    if (all.n == 0) { std::cerr << "no usable positions\n"; return 1; }

    std::cout << std::fixed << std::setprecision(5)
              << "positions used            " << all.n << "\n\n"
              << "PREDICTION ERROR (vs rollout ground truth)\n"
              << "  [equal weight per position; see TURN-UNIFORM below]\n"
              << "  mean |p_hat - p_emp|    " << all.mean_abs() << "\n"
              << "  raw MSE                 " << all.mse_raw() << "\n"
              << "  rollout noise floor     " << all.noise()
              << "   (subtracted; = p(1-p)/X)\n"
              << "  DEBIASED MSE            " << all.mse_true() << "\n"
              << "  implied RMSE            " << all.rmse()
              << "   <- typical win-prob error\n"
              << "  directional accuracy    " << all.dir_acc()
              << "   <- sign of (p - 0.5) agrees\n\n"
              << "LOSS DECOMPOSITION (nats)\n"
              << "  irreducible E[H(p_true)] " << all.floor_H(rollouts) << "\n"
              << "  BCE against p_true       " << all.bce() << "\n"
              << "  headroom (BCE - floor)   " << all.headroom(rollouts) << "\n\n";

    // ---- per-turn breakdown ----------------------------------------------
    std::cout << "BY TURN BUCKET (placements already made)\n"
              << "  bucket        n   mean p_emp   mean|e|   deb.MSE     RMSE"
                 "   dir.acc     E[H]      BCE  headroom\n";
    for (int b = 0; b < kNumBuckets; ++b) {
        const Stats& s = by_bucket[b];
        std::ostringstream label;
        label << kBucketEdge[b] << "-" << (kBucketEdge[b + 1] - 1);
        std::cout << "  " << std::left << std::setw(9) << label.str() << std::right
                  << std::setw(7) << s.n;
        if (s.n == 0) { std::cout << "        (no positions)\n"; continue; }
        std::cout << std::setprecision(5)
                  << std::setw(13) << s.sum_p_emp / s.n
                  << std::setw(10) << s.mean_abs()
                  << std::setw(10) << s.mse_true()
                  << std::setw(9)  << s.rmse()
                  << std::setw(10) << s.dir_acc()
                  << std::setw(9)  << s.floor_H(rollouts)
                  << std::setw(9)  << s.bce()
                  << std::setw(10) << s.headroom(rollouts) << "\n";
    }

    // ---- turn-uniform reweighting ----------------------------------------
    // Stratification deals equal sample sizes to the buckets, so the aggregate
    // above weights each bucket equally. The buckets are NOT equal width
    // (31/32/32/32/28), so that is not an average over turns -- it over-weights
    // the endgame by ~11% relative and under-weights the middle by ~3%. With
    // E[H] running from ~0.67 in the opening to ~0.31 at the end, that shifts
    // the aggregate by about the size of its own standard error.
    //
    // This matters for the one comparison the tool exists to make. The self-play
    // training loss is a TURN-UNIFORM average -- every game contributes every
    // turn index exactly once -- so it is this reweighting, not the equal-weight
    // one above, that is comparable to ~0.486. Every statistic here is a
    // per-position mean, so a width-weighted average of the bucket means is
    // exactly the turn-uniform quantity.
    double wsum = 0.0, w_abs = 0.0, w_raw = 0.0, w_noise = 0.0;
    double w_H = 0.0, w_bce = 0.0, w_dir = 0.0, w_pemp = 0.0;
    for (int b = 0; b < kNumBuckets; ++b) {
        const Stats& s = by_bucket[b];
        if (s.n == 0) continue;   // renormalise rather than skew the weights
        const double w = kBucketEdge[b + 1] - kBucketEdge[b];
        wsum    += w;
        w_abs   += w * s.mean_abs();
        w_raw   += w * s.mse_raw();
        w_noise += w * s.noise();
        w_H     += w * s.floor_H(rollouts);
        w_bce   += w * s.bce();
        w_dir   += w * s.dir_acc();
        w_pemp  += w * (s.sum_p_emp / s.n);
    }
    if (wsum > 0.0) {
        const double u_mse = std::max(0.0, (w_raw - w_noise) / wsum);
        std::cout << "\nTURN-UNIFORM OVERALL (bucket means reweighted by bucket width)\n"
                  << "  This is the weighting comparable to the self-play training loss.\n"
                  << "  mean p_emp              " << (w_pemp / wsum) << "\n"
                  << "  mean |p_hat - p_emp|    " << (w_abs / wsum) << "\n"
                  << "  DEBIASED MSE            " << u_mse << "\n"
                  << "  implied RMSE            " << std::sqrt(u_mse) << "\n"
                  << "  directional accuracy    " << (w_dir / wsum) << "\n"
                  << "  irreducible E[H(p_true)] " << (w_H / wsum) << "\n"
                  << "  BCE against p_true       " << (w_bce / wsum) << "\n"
                  << "  headroom (BCE - floor)   " << ((w_bce - w_H) / wsum) << "\n";
    }

    std::cout << "\nCompare the floor against the ~0.486 self-play training loss\n"
                 "-- use the TURN-UNIFORM figure, not the equal-weight one.\n"
                 "A floor near 0.486 means the plateau is irreducible outcome\n"
                 "noise; a floor well below it means real prediction error is\n"
                 "left on the table. E[H] is an average over the positions THIS\n"
                 "net's own play visits, so it is only comparable across nets\n"
                 "bucket by bucket -- headroom and debiased MSE are the paired,\n"
                 "directly comparable quantities.\n";
    return 0;
}
