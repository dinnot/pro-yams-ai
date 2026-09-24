#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <optional>
#include <vector>

#include "model/model_config.h"
#include "self_play/coordinator.h"    // SelfPlayConfig
#include "self_play/training_data.h"  // TDMode

// Consecutive non-improving evals required before a learning-rate back-off
// fires (see lr_backoff_* in TrainingConfig).
constexpr int kLrBackoffPatience = 3;

// Evals averaged into one window for the plateau test. The test compares the
// mean of the most recent kLrBackoffWindow evals against the mean of the
// kLrBackoffWindow before it, so 2*kLrBackoffWindow evals of history are
// needed before a back-off can fire.
//
// Why windows instead of "did this eval beat the best so far": the eval win
// rate is a binomial estimate, and the max of N noisy draws sits ~1.9 SE above
// the true mean by construction. Once that ratchet gets ahead of a flat signal
// nothing can beat it, so back-offs fire on noise forever. selfplay10 shows the
// failure exactly — three back-offs (0.00045 -> 0.00015) while best_win_rate
// moved 0.8331 -> 0.8376 and individual evals wandered 0.8249-0.8402 with no
// trend, i.e. a flat true value plus noise. Comparing two disjoint window means
// has no such ratchet: both sides are unbiased estimates of the same quantity.
constexpr int kLrBackoffWindow = 3;

// Improvement must exceed this many standard errors of the window-mean
// DIFFERENCE to count. Guards against declaring improvement (or plateau) on
// binomial noise; the SE is derived from the observed rate and eval_games.
constexpr double kLrBackoffNoiseZ = 1.0;

// ---------------------------------------------------------------------------
// lr_backoff_improving — plateau test for the learning-rate back-off.
//
// `history` holds trailing eval win rates, newest last. Returns true when the
// most recent kLrBackoffWindow evals average statistically-visibly higher than
// the kLrBackoffWindow before them. Returns true (i.e. "no plateau yet") when
// there is not enough history, so a fresh run never backs off early.
//
// Pure function of its inputs so the decision is unit-testable without
// standing up a TrainingLoop.
// ---------------------------------------------------------------------------
inline bool lr_backoff_improving(const std::vector<double>& history,
                                 int eval_games) {
    const size_t w    = static_cast<size_t>(kLrBackoffWindow);
    const size_t span = 2 * w;
    if (history.size() < span) return true;  // insufficient history

    const size_t base = history.size() - span;
    auto mean_of = [&](size_t begin, size_t end) {
        double s = 0.0;
        for (size_t i = begin; i < end; ++i) s += history[i];
        return s / static_cast<double>(end - begin);
    };
    const double older = mean_of(base,     base + w);
    const double newer = mean_of(base + w, base + span);

    const double p     = std::min(0.999, std::max(0.001, newer));
    const int    games = std::max(1, eval_games);
    const double se_w  = std::sqrt(p * (1.0 - p) /
                                   (static_cast<double>(games) * static_cast<double>(w)));
    return newer > older + kLrBackoffNoiseZ * std::sqrt(2.0) * se_w;
}

// ---------------------------------------------------------------------------
// TrainingConfig — all hyperparameters for the training loop.
// ---------------------------------------------------------------------------
struct TrainingConfig {
    // Unset preserves legacy RNG streams; --seed in train mode sets this.
    // A root seed does not make asynchronous scheduling or resume bitwise deterministic.
    std::optional<uint64_t> seed;
    // --- Self-play orchestration ---
    SelfPlayConfig self_play;  // num_workers, num_games, batch params

    // --- Training target ---
    TDMode td_mode   = TDMode::kMC;   // MC targets never go stale in replay buffer
    double td_lambda = 0.0;           // Used only for kTDLambda.
    //
    // 2v2 note: keep td_lambda unchanged from the 1v1 setup (e.g. 0.95). The
    // per-sample TD(λ) variance coefficient is (1-λ)/(1+λ) — a function of λ
    // alone, independent of trajectory length. The 2v2 tuned config lives at
    // config/mlp-512/ (added in the migration's Task 9).

    // --- Duel margin maximization ---
    // When true, targets are tanh(margin/scale) in [-1, 1] instead of win/loss in [0, 1].
    bool   use_duel_margin_maximization = true;
    double duel_margin_maximization_scale = 4000.0;

    // --- Replay buffer ---
    int replay_capacity       = 2'000'000; // Maximum samples stored
    int min_buffer_size       = 10'000;    // Don't train until buffer reaches this size
    int train_batch_size      = 512;       // Samples per gradient step
    double train_steps_per_collect = 0.5; // E.g., 0.5 means 1 step per 2 games

    // --- Model swap and checkpointing ---
    int model_swap_interval   = 100;  // Training steps between inference model updates
    int checkpoint_interval   = 5000; // Training steps between checkpoint saves
    int max_checkpoints       = 5;    // Oldest checkpoints pruned beyond this count

    // --- Exploration (softmax temperature for solver) ---
    double initial_temperature = 1.0;
    double min_temperature     = 0.1;
    double temperature_decay   = 0.9999;  // Applied every training step
    int temperature_decay_start_step = 0; // Steps to wait before decaying temp
    double temperature_decay_start_value = 0.0; // If > 0: jump to this value at decay_start_step, then decay from there

    // --- Heuristic Bootstrapping ---
    double initial_heuristic_weight = 1.0;
    int heuristic_decay_steps       = 50000;
    int heuristic_version           = 2;  // 1 = V1 (greedy), 2 = V2 (DP-driven duel margin)

    // --- Initial epsilon (reserved for future ε-greedy exploration) ---
    double initial_epsilon = 0.0;

    // --- Past-opponent rotation (catastrophic-forgetting mitigation) ---
    // Probability that a freshly-recycled game pits the current model against
    // an older checkpoint sampled from the checkpoint directory at refreshes.
    // 0.0 disables the feature.
    double past_opponent_probability = 0.0;
    // Optional checkpoint stem loaded once as the opponent for recycled games.
    // Empty keeps historical rotation. The initial game cohort retains its
    // existing self-play initialization. Explicit fixed-load errors propagate.
    std::string fixed_opponent_checkpoint;
    // Optional directory sampled for historical opponents instead of
    // checkpoint_dir (a fixed league). Empty keeps the checkpoint directory.
    std::string opponent_pool_dir;
    // Training steps between opponent re-draws; 0 re-draws only at checkpoints.
    int opponent_refresh_interval = 0;
    // Opt-in: self-play plays with an exponential moving average of the
    // weights (decay per training step); EMA snapshots are saved under
    // <checkpoint_dir>/ema/. 0 disables (self-play uses the raw weights).
    double ema_decay = 0.0;
    // Opt-in one-turn exploring starts; repeated root rows adjust its loss weight.
    double counterfactual_start_probability = 0;
    double counterfactual_max_value_gap = .01;
    int counterfactual_root_copies = 1;


    // --- Evaluation ---
    int eval_interval = 1000;   // Training steps between evaluation runs
    int eval_games    = 200;    // Games per evaluation run

    // --- Learning-rate back-off (ReduceLROnPlateau-style) ---
    // When enabled, the trainer watches the eval NN win rate. The plateau test
    // is lr_backoff_improving() above: the mean of the last kLrBackoffWindow
    // evals must beat the mean of the kLrBackoffWindow before it by more than
    // kLrBackoffNoiseZ standard errors. After kLrBackoffPatience (3)
    // consecutive non-improving windows the Adam learning rate is multiplied by
    // lr_backoff_factor and the counter resets; visible improvement also resets
    // it. The LR is never reduced below lr_backoff_min_lr.
    //
    // NOTE: eval_games directly sets the noise floor of this test — the SE of a
    // window mean is sqrt(p(1-p)/(eval_games*kLrBackoffWindow)). Too few games
    // and every window looks flat, so the LR ratchets down on noise.
    bool   lr_backoff_enabled = false;
    double lr_backoff_factor  = 0.5;     // Must be in (0, 1].
    double lr_backoff_min_lr  = 1e-6;    // Floor below which back-off stops.

    // --- Potential-Based Reward Shaping (PBRS) ---
    bool   use_pbrs          = false;
    double pbrs_upper_reward = 0.1;
    double pbrs_clean_reward = 0.2;

    // --- Game rules ---
    // "Lucky Yams": a first-roll five-of-a-kind lets the player write the
    // maximum legal score in any cell. Default on; disable for training runs
    // that prefer the simpler rule the engine was originally built with.
    bool yams_first_roll_bonus = true;

    // --- Developer / Debug ---
    bool debug_mode    = false;
    bool logs_on_start = false; // Log metrics and run eval before first training step

    // --- Paths ---
    std::string checkpoint_dir = "checkpoints";
    std::string log_dir        = ".";              // Directory for CSV logs
    std::string log_path       = "training_log.csv";

    // --- Model architecture ---
    ModelConfig model;
};
