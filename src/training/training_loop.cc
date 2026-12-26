#include "training/training_loop.h"
#include "self_play/random_seed.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <type_traits>
#include <vector>

#include "engine/tensor.h"
#include "eval/evaluator.h"
#include "eval/eval_logging.h"
#include "self_play/training_data.h"
#include "training/compact_rows.h"
#include "training/logging.h"

namespace {

std::vector<std::string> list_checkpoint_stems(const std::string& dir) {
    namespace fs = std::filesystem;
    std::vector<std::pair<int, std::string>> found;
    if (!fs::exists(dir)) return {};

    const std::string prefix = "checkpoint_step_";
    const std::string suffix = ".model";
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind(prefix, 0) != 0) continue;
        if (name.size() <= prefix.size() + suffix.size()) continue;
        if (name.substr(name.size() - suffix.size()) != suffix) continue;
        try {
            int s = std::stoi(name.substr(prefix.size(),
                                          name.size() - prefix.size() - suffix.size()));
            found.emplace_back(s, dir + "/" + name.substr(0, name.size() - suffix.size()));
        } catch (...) {}
    }
    std::sort(found.begin(), found.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::string> out;
    out.reserve(found.size());
    for (auto& p : found) out.push_back(std::move(p.second));
    return out;
}

double avg_us(int64_t total_us, int64_t count) {
    return count > 0 ? static_cast<double>(total_us) / static_cast<double>(count) : 0.0;
}

void write_self_play_debug_stats(std::ofstream& f,
                                 const SelfPlayDebugStatsSnapshot& s,
                                 const char* label) {
    const double avg_req_per_need =
        s.worker_need_requests > 0
            ? static_cast<double>(s.worker_requests) / s.worker_need_requests
            : 0.0;
    const double avg_tensor_batch =
        s.worker_need_requests > 0
            ? static_cast<double>(s.worker_tensors) / s.worker_need_requests
            : 0.0;
    const double avg_heur_req =
        s.heuristic_eval_calls > 0
            ? static_cast<double>(s.heuristic_requests) / s.heuristic_eval_calls
            : 0.0;
    const double avg_coord_batch =
        s.coordinator_batches > 0
            ? static_cast<double>(s.coordinator_tensors) / s.coordinator_batches
            : 0.0;

    f << "--- Self-play worker stats (" << label << ") ---\n"
      << "Worker phases: need_requests=" << s.worker_need_requests
      << " need_resolve=" << s.worker_need_resolve
      << " completed=" << s.worker_completed_games
      << " placements=" << s.worker_placements
      << " rerolls=" << s.worker_rerolls << "\n"
      << "Requests/tensors: requests=" << s.worker_requests
      << " tensors=" << s.worker_tensors
      << " avg_req_per_need=" << avg_req_per_need
      << " avg_tensors_per_need=" << avg_tensor_batch << "\n"
      << "Worker avg us: get_requests=" << avg_us(s.solver_get_requests_us, s.worker_need_requests)
      << " reserve=" << avg_us(s.batch_reserve_us, s.worker_need_requests)
      << " tensor_batch=" << avg_us(s.tensor_batch_us, s.worker_need_requests)
      << " commit=" << avg_us(s.batch_commit_us, s.worker_need_requests)
      << " pure_resolve=" << avg_us(s.pure_resolve_us, s.worker_need_resolve)
      << " heuristic_eval=" << avg_us(s.heuristic_eval_us, s.heuristic_eval_calls)
      << " blend_total=" << avg_us(s.blend_us, s.heuristic_eval_calls)
      << " solver_resolve=" << avg_us(s.solver_resolve_us, s.worker_need_resolve)
      << " chosen_tensor=" << avg_us(s.chosen_tensor_us, s.worker_placements)
      << " action=" << avg_us(s.perform_action_us, s.worker_placements + s.worker_rerolls)
      << "\n"
      << "Heuristic: calls=" << s.heuristic_eval_calls
      << " requests=" << s.heuristic_requests
      << " avg_req=" << avg_heur_req
      << " total_eval_ms=" << (static_cast<double>(s.heuristic_eval_us) / 1000.0)
      << " versions=";
    for (int i = 1; i < 18; ++i) {
        if (s.heuristic_v_counts[i] > 0) {
            f << " V" << i << ":" << s.heuristic_v_counts[i];
        }
    }
    f << "\n"
      << "Coordinator: batches=" << s.coordinator_batches
      << " games=" << s.coordinator_games
      << " tensors=" << s.coordinator_tensors
      << " avg_tensors_per_batch=" << avg_coord_batch
      << " avg_pop_wait_us=" << avg_us(s.coordinator_pop_wait_us, s.coordinator_batches)
      << " avg_inference_us=" << avg_us(s.coordinator_inference_us, s.coordinator_batches)
      << " avg_distribute_us=" << avg_us(s.coordinator_distribute_us, s.coordinator_batches)
      << "\n\n";
}

}  // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

template <typename Traits>
TrainingLoopT<Traits>::TrainingLoopT(const TrainingConfig& config,
                                     const PrecomputedTables& tables,
                                     torch::Device training_device,
                                     torch::Device inference_device)
    : config_(config),
      tables_(tables),
      train_device_(training_device),
      infer_device_(inference_device),
      opponent_rng_(config.seed ? training_random::derive(*config.seed,training_random::Stream::Opponent)
                                : 0xA5A5A5A5C3C3C3C3ULL),
      temperature_(config.initial_temperature),
      epsilon_(config.initial_epsilon),
      heuristic_weight_(config.initial_heuristic_weight),
      start_time_(std::chrono::steady_clock::now()),
      sample_rng_(config.seed ? training_random::derive(*config.seed,training_random::Stream::Replay)
                             : 0xDEADBEEF12345678ULL) {
#ifdef PRO_YAMS_DP_RISK_EXPERIMENT
    if constexpr (std::is_same_v<Traits, Yams1v1>) {
        if (tables_.dp_tables.distilled || tables_.dp_tables.dp_t5.empty())
            throw std::runtime_error("V3 self-play training requires dense DP second moments");
    }
#endif
    // Defensive checks: the ModelConfig must agree with the trait it's being
    // instantiated for. A mismatch here would surface much later as a tensor
    // shape error at the first inference call.
    assert(config_.model.input_size == Traits::kTensorSize &&
           "ModelConfig::input_size must match Traits::kTensorSize");
    constexpr int expected_variant =
        std::is_same_v<Traits, Yams1v1> ? kGameVariant1v1 : kGameVariant2v2;
    assert(config_.model.game_variant == expected_variant &&
           "ModelConfig::game_variant must match the trait");

    buffer_ = std::make_unique<Buffer>(config_.replay_capacity);

    ModelConfig mc = config_.model;
    if (!std::isfinite(config_.counterfactual_start_probability) || config_.counterfactual_start_probability < 0 ||
        config_.counterfactual_start_probability > 1 || !std::isfinite(config_.counterfactual_max_value_gap) ||
        config_.counterfactual_max_value_gap < 0 || config_.counterfactual_max_value_gap > 1 ||
        config_.counterfactual_root_copies < 1 || config_.counterfactual_root_copies > 156 ||
        (config_.counterfactual_start_probability > 0 &&
         (config_.td_mode != TDMode::kMCControl || mc.game_variant != kGameVariant1v1)))
        throw std::invalid_argument("invalid counterfactual training configuration");
    if ((config_.td_mode == TDMode::kMarginMC) != (mc.loss_function == "margin_ce") ||
        (config_.td_mode == TDMode::kMarginMC &&
         (mc.architecture != "margin_distribution" || mc.game_variant != kGameVariant1v1 ||
          config_.use_duel_margin_maximization || config_.use_pbrs || config_.initial_heuristic_weight != 0)))
        throw std::invalid_argument("margin_mc requires unshaped 1v1 margin_distribution/margin_ce training");
    if (!config_.fixed_opponent_checkpoint.empty() &&
        (!std::isfinite(config_.past_opponent_probability) || config_.past_opponent_probability <= 0 ||
         config_.past_opponent_probability > 1))
        throw std::invalid_argument("fixed opponent requires past_opponent_probability in (0,1]");
    if (config_.td_mode == TDMode::kTDLambdaControl &&
        (mc.output_activation != "sigmoid" || config_.initial_temperature != 0.0 ||
         config_.min_temperature != 0.0 || config_.initial_epsilon != 0.0 ||
         config_.initial_heuristic_weight != 0.0 || config_.use_duel_margin_maximization ||
         config_.use_pbrs))
        throw std::invalid_argument("tdlambda_control requires greedy unshaped sigmoid training");
    if (config_.td_mode == TDMode::kTDLambdaControl) mc.unclipped_regression_targets = true;
    if (config_.td_mode == TDMode::kMCControl) {
        if (mc.game_variant != kGameVariant1v1 || mc.loss_function != "mse" ||
            mc.output_activation != "sigmoid" || config_.initial_temperature != 0.0 ||
            config_.min_temperature != 0.0 || config_.temperature_decay_start_value != 0.0 ||
            config_.initial_epsilon != 0.0 || config_.initial_heuristic_weight != 0.0 ||
            config_.use_duel_margin_maximization || config_.use_pbrs)
            throw std::invalid_argument("mc_control requires greedy unshaped 1v1 sigmoid MSE training");
        mc.unclipped_regression_targets = true;
    }
    mc.debug_mode = config_.debug_mode;
    if (mc.debug_mode) {
        mc.debug_log_path = config_.log_dir + "/debug_batch.log";
    }
    trainer_ = std::make_unique<ModelTrainer>(mc, train_device_);

    auto inf_model = trainer_->clone_for_inference(infer_device_);
    inf_model->eval();
    inference_ = std::make_shared<InferenceEngine>(inf_model, infer_device_);

    if (config_.past_opponent_probability > 0.0) {
        opponent_loader_ = std::make_unique<ModelTrainer>(mc, infer_device_);
        auto opp_model = opponent_loader_->clone_for_inference(infer_device_);
        opp_model->eval();
        opponent_inference_ = std::make_shared<InferenceEngine>(opp_model, infer_device_);
    }

    solver_config_.placement_temperature = temperature_;
    solver_config_.hold_temperature      = temperature_;
    solver_config_.exploration_enabled   = (temperature_ > 0.0);
    solver_config_.record_chance_control = uses_chance_controls(config_.td_mode);
    solver_config_.counterfactual_start_probability = config_.counterfactual_start_probability;
    solver_config_.counterfactual_max_value_gap = config_.counterfactual_max_value_gap;
    solver_config_.debug_mode            = config_.debug_mode;
    solver_config_.heuristic_weight      = heuristic_weight_;
    solver_config_.heuristic_version     = config_.heuristic_version;
    solver_config_.use_duel_margin_maximization   = config_.use_duel_margin_maximization;
    solver_config_.duel_margin_maximization_scale = config_.duel_margin_maximization_scale;
    solver_config_.use_pbrs          = config_.use_pbrs;
    solver_config_.pbrs_upper_reward = config_.pbrs_upper_reward;
    solver_config_.pbrs_clean_reward = config_.pbrs_clean_reward;
    solver_config_.debug_log_path        = config_.log_dir + "/debug_game_0.log";

    config_.self_play.debug_mode = config_.debug_mode;
    config_.self_play.seed = config_.seed;
    if (config_.debug_mode) {
        config_.self_play.debug_log_path = config_.log_dir + "/debug_coordinator.log";
    }

    orchestrator_ = std::make_unique<Orchestr>(
        config_.self_play, tables_, *inference_, solver_config_,
        opponent_inference_ ? opponent_inference_.get() : nullptr);
}

// ---------------------------------------------------------------------------
// stop
// ---------------------------------------------------------------------------

template <typename Traits>
void TrainingLoopT<Traits>::stop() {
    stop_flag_.store(true);
}

// ---------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------

template <typename Traits>
TrainingMetrics TrainingLoopT<Traits>::metrics() const {
    TrainingMetrics m;
    m.training_step     = training_step_;
    m.games_played      = games_played_;
    m.samples_in_buffer = buffer_->size();
    m.loss              = last_loss_;
    m.learning_rate     = trainer_ ? trainer_->learning_rate() : 0.0;
    m.temperature       = temperature_;
    m.epsilon           = epsilon_;

    auto now = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(now - start_time_).count();
    if (seconds > 0.001) {
        m.games_per_second = static_cast<double>(games_played_) / seconds;
    } else {
        m.games_per_second = 0.0;
    }
    m.total_samples_trained = total_samples_trained_;

    m.latest_eval_win_rate   = last_eval_win_rate_;
    return m;
}

// ---------------------------------------------------------------------------
// run
// ---------------------------------------------------------------------------

template <typename Traits>
void TrainingLoopT<Traits>::run(int num_steps) {
    if (uses_chance_controls(config_.td_mode) &&
        (temperature_ != 0.0 || epsilon_ != 0.0 || heuristic_weight_ != 0.0))
        throw std::invalid_argument("mc_control cannot resume an exploratory or heuristic policy");
    std::filesystem::create_directories(config_.checkpoint_dir);
    if (!config_.log_dir.empty()) {
        std::filesystem::create_directories(config_.log_dir);
    }
    if (!config_.log_path.empty()) {
        auto log_parent = std::filesystem::path(config_.log_path).parent_path();
        if (!log_parent.empty()) {
            std::filesystem::create_directories(log_parent);
        }
    }

    {
        auto initial_inf_model = trainer_->clone_for_inference(infer_device_);
        initial_inf_model->eval();
        inference_->swap_model(initial_inf_model);
    }

    refresh_opponent_model();

    orchestrator_->start();

    if (config_.logs_on_start) {
        log_metrics(config_.log_path, metrics());

        if (config_.eval_interval > 0) {
            maybe_evaluate();
        }
    }

    while (!stop_flag_.load(std::memory_order_relaxed) &&
           training_step_ < num_steps) {
        auto t_collect_start = std::chrono::steady_clock::now();
        int collected = collect_completed_games();
        auto t_collect_end = std::chrono::steady_clock::now();
        double collect_ms = std::chrono::duration<double, std::milli>(t_collect_end - t_collect_start).count();

        if (buffer_->size() >= config_.min_buffer_size) {
            double steps_per_game = config_.train_steps_per_collect > 0.0 ? config_.train_steps_per_collect : 1.0;

            pending_train_steps_ += static_cast<double>(collected) * steps_per_game;
            int steps_to_do = static_cast<int>(pending_train_steps_);
            pending_train_steps_ -= steps_to_do;

            double total_train_ms = 0;
            for (int i = 0; i < steps_to_do; ++i) {
                auto t_train_start = std::chrono::steady_clock::now();
                do_training_step();
                if (config_.ema_decay > 0.0) trainer_->update_ema(config_.ema_decay);
                auto t_train_end = std::chrono::steady_clock::now();
                total_train_ms += std::chrono::duration<double, std::milli>(t_train_end - t_train_start).count();

                maybe_swap_model();
                if (config_.opponent_refresh_interval > 0 &&
                    training_step_ % config_.opponent_refresh_interval == 0) {
                    refresh_opponent_model();
                }
                maybe_checkpoint();
                maybe_evaluate();
                if (training_step_ >= num_steps || stop_flag_.load(std::memory_order_relaxed)) {
                    break;
                }
            }
            if (steps_to_do > 0 && config_.debug_mode) {
                std::string queue_log_path = config_.log_dir + "/debug_queues.log";
                std::ofstream f(queue_log_path, std::ios::app);
                if (f.is_open()) {
                    f << "Collected " << collected << " games in " << collect_ms << " ms\n"
                      << "Ran " << steps_to_do << " full train steps in " << total_train_ms << " ms\n\n";
                    auto sp_stats = orchestrator_->collect_debug_stats_delta();
                    write_self_play_debug_stats(f, sp_stats, "collect/train interval");
                }
            }
        }

        if (collected == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    orchestrator_->stop();
}

// ---------------------------------------------------------------------------
// collect_completed_games
// ---------------------------------------------------------------------------

template <typename Traits>
int TrainingLoopT<Traits>::collect_completed_games() {
    int n = orchestrator_->collect_completed(collect_buf_, kMaxCollectBatch);
    std::ofstream counterfactual_log;
    if (n > 0 && config_.counterfactual_start_probability > 0) {
        const std::string path = config_.log_dir + "/counterfactual_collection.csv";
        const bool header = !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
        counterfactual_log.open(path, std::ios::app);
        if (!counterfactual_log) throw std::runtime_error("cannot open counterfactual collection log");
        if (header) counterfactual_log << "game,training_step,intervened,first_step,trajectory_steps,learner_rows,extra_root_rows,excluded_player\n";
    }
    const bool past_opp_enabled = orchestrator_->has_opponent_inference()
                                  && opponent_ready_
                                  && config_.past_opponent_probability > 0.0;

    for (int i = 0; i < n; ++i) {
        Instance* g = collect_buf_[i];

        int traj_len = g->trajectory_length;
        if (traj_len > 0) {
            int exclude = g->use_past_opponent ? g->past_opponent_player : -1;
            std::vector<Sample> samples(static_cast<size_t>(traj_len));
            int ns = extract_training_samples<Traits>(*g, config_.td_mode,
                                                     config_.td_lambda,
                                                     config_.use_duel_margin_maximization,
                                                     config_.duel_margin_maximization_scale,
                                                     config_.use_pbrs,
                                                     samples.data(), traj_len,
                                                     exclude, config_.model.auxiliary_duel_weight > 0);
            buffer_->add_batch(samples.data(), ns);
            if (g->counterfactual_applied) {
                if (ns <= 0 || (exclude >= 0 && Traits::are_teammates(
                        g->trajectory[g->first_training_step].player, exclude)))
                    throw std::runtime_error("counterfactual root was excluded from learner samples");
                for (int copy = 1; copy < config_.counterfactual_root_copies; ++copy)
                    buffer_->add_batch(samples.data(), 1);
            }
            if (counterfactual_log.is_open()) {
                counterfactual_log << games_played_ << ',' << training_step_ << ',' << g->counterfactual_applied
                    << ',' << g->first_training_step << ',' << traj_len << ',' << ns << ','
                    << (g->counterfactual_applied ? config_.counterfactual_root_copies-1 : 0) << ',' << exclude << '\n';
                if (!counterfactual_log) throw std::runtime_error("counterfactual collection log write failed");
            }
        }

        ++games_played_;

        bool use_past = false;
        int  past_player = -1;
        if (past_opp_enabled) {
            double activate = opponent_rng_.uniform_double();
            if (activate < config_.past_opponent_probability) {
                use_past = true;
                // Pick a random seat; the worker and trainer treat any seat on
                // the same team as the past opponent (see Traits::are_teammates
                // in worker.cc / training_data.cc). In 1v1 this is one player;
                // in 2v2 it covers an entire team, keeping the current network
                // playing strictly against the past one (no mixed-team self-play).
                past_player = opponent_rng_.uniform_int(0, Traits::kNumPlayers - 1);
            }
        }

        uint64_t new_seed = (static_cast<uint64_t>(games_played_) * 6364136223846793005ULL)
                            ^ (static_cast<uint64_t>(training_step_) * 1442695040888963407ULL);
        if (config_.seed)
            new_seed = training_random::derive(*config_.seed,training_random::Stream::Game,
                static_cast<uint64_t>(config_.self_play.num_games) + static_cast<uint64_t>(games_played_) - 1);
        orchestrator_->recycle_game(g, new_seed, use_past, past_player);
    }
    return n;
}

// ---------------------------------------------------------------------------
// do_training_step
// ---------------------------------------------------------------------------

template <typename Traits>
void TrainingLoopT<Traits>::do_training_step() {
    constexpr int kTSize = Traits::kTensorSize;
    const size_t max_state_count =
        static_cast<size_t>(config_.train_batch_size) * kTSize;
    if (train_states_.size() < max_state_count) {
        train_states_.resize(max_state_count);
    }
    if (train_targets_.size() < static_cast<size_t>(config_.train_batch_size)) {
        train_targets_.resize(static_cast<size_t>(config_.train_batch_size));
    }

    float* auxiliary_targets = nullptr;
    if (config_.model.auxiliary_duel_weight > 0) {
        train_auxiliary_targets_.resize(static_cast<size_t>(config_.train_batch_size)*6);
        auxiliary_targets = train_auxiliary_targets_.data();
    }
    auto t1 = std::chrono::steady_clock::now();
    int n = buffer_->sample_batch_arrays(train_states_.data(), train_targets_.data(),
                                         config_.train_batch_size, sample_rng_, auxiliary_targets);
    auto t2 = std::chrono::steady_clock::now();

    if (n <= 0) return;

    // Replay rows are kTensorSize wide; train_step reads rows of the model's
    // input_size. For a model on an older (narrower) layout, compact each row
    // to its leading input_size columns (append-only prefix). Forward in-place
    // copy is safe because every destination precedes its source.
    compact_rows(train_states_.data(), n, kTSize, trainer_->model().config().input_size);

    auto t3 = std::chrono::steady_clock::now();
    auto t4 = std::chrono::steady_clock::now();

    auto t_start = std::chrono::steady_clock::now();
    // train_step returns the PREVIOUS step's loss (NaN on first call) — the
    // current step's GPU work is queued asynchronously so the next batch's
    // CPU-side sampling overlaps with it. Only update last_loss_ when we
    // actually receive a finite value.
    double prev_loss = trainer_->train_step(
        train_states_.data(), train_targets_.data(), n, auxiliary_targets);
    if (std::isfinite(prev_loss)) {
        last_loss_ = prev_loss;
    }
    auto t_end = std::chrono::steady_clock::now();

    double sample_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    double memcpy_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    double train_ms  = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    if (config_.debug_mode && training_step_ % 200 == 0) {
        std::string queue_log_path = config_.log_dir + "/debug_queues.log";
        std::ofstream f(queue_log_path, std::ios::app);
        if (f.is_open()) {
            f << "--- Queue Sizes & Timing @ Step " << training_step_ << " ---\n"
              << "Available : " << orchestrator_->available_queue_size() << "\n"
              << "Completed : " << orchestrator_->completed_queue_size() << "\n"
              << "Trainer train_step() time: " << train_ms << " ms for batch size " << n << "\n"
              << "sample_batch() time: " << sample_ms << " ms\n"
              << "memcpy loop time: " << memcpy_ms << " ms\n\n";
            auto sp_stats = orchestrator_->collect_debug_stats_delta();
            write_self_play_debug_stats(f, sp_stats, "train-step checkpoint");
        }
    }

    ++training_step_;
    total_samples_trained_ += n;

    if (training_step_ < config_.heuristic_decay_steps) {
        heuristic_weight_ = config_.initial_heuristic_weight *
            (1.0 - static_cast<double>(training_step_) / config_.heuristic_decay_steps);
    } else {
        heuristic_weight_ = 0.0;
    }

    if (training_step_ >= config_.temperature_decay_start_step) {
        if (training_step_ == config_.temperature_decay_start_step &&
            config_.temperature_decay_start_value > 0.0) {
            temperature_ = config_.temperature_decay_start_value;
        } else {
            temperature_ = std::max(config_.min_temperature,
                                    temperature_ * config_.temperature_decay);
        }
    }

    solver_config_.placement_temperature = temperature_;
    solver_config_.hold_temperature      = temperature_;
    solver_config_.exploration_enabled   = (temperature_ > 0.0);
    solver_config_.heuristic_weight      = heuristic_weight_;
    solver_config_.heuristic_version     = config_.heuristic_version;
    solver_config_.use_duel_margin_maximization   = config_.use_duel_margin_maximization;
    solver_config_.duel_margin_maximization_scale = config_.duel_margin_maximization_scale;
    solver_config_.use_pbrs          = config_.use_pbrs;
    solver_config_.pbrs_upper_reward = config_.pbrs_upper_reward;
    solver_config_.pbrs_clean_reward = config_.pbrs_clean_reward;
    orchestrator_->update_solver_config(solver_config_);
}

// ---------------------------------------------------------------------------
// maybe_swap_model
// ---------------------------------------------------------------------------

template <typename Traits>
void TrainingLoopT<Traits>::maybe_swap_model() {
    if (training_step_ % config_.model_swap_interval != 0) return;

    auto new_model = (config_.ema_decay > 0.0 && trainer_->has_ema())
        ? trainer_->clone_ema_for_inference(infer_device_)
        : trainer_->clone_for_inference(infer_device_);
    new_model->eval();
    inference_->swap_model(new_model);
}

// ---------------------------------------------------------------------------
// maybe_checkpoint
// ---------------------------------------------------------------------------

template <typename Traits>
void TrainingLoopT<Traits>::maybe_checkpoint() {
    if (training_step_ % config_.checkpoint_interval != 0) return;

    std::string stem = config_.checkpoint_dir + "/checkpoint_step_"
                       + std::to_string(training_step_);

    trainer_->save_checkpoint(stem, training_step_, temperature_, epsilon_);
    if (config_.ema_decay > 0.0 && trainer_->has_ema()) {
        const std::string ema_dir = config_.checkpoint_dir + "/ema";
        std::filesystem::create_directories(ema_dir);
        trainer_->save_ema_checkpoint(ema_dir + "/checkpoint_step_" + std::to_string(training_step_),
                                      training_step_, temperature_, epsilon_);
    }
    buffer_->save(stem + ".buffer");
    prune_old_checkpoints(config_.checkpoint_dir, config_.max_checkpoints);

    refresh_opponent_model();

    log_metrics(config_.log_path, metrics());
}

// ---------------------------------------------------------------------------
// refresh_opponent_model
// ---------------------------------------------------------------------------

template <typename Traits>
void TrainingLoopT<Traits>::refresh_opponent_model() {
    if (!opponent_inference_ || !opponent_loader_) return;

    if (!config_.fixed_opponent_checkpoint.empty()) {
        if (opponent_ready_) return;
        // A fixed-opponent experiment must fail visibly on a bad checkpoint,
        // rather than silently collecting self-play after a load failure.
        opponent_loader_->load_weights(config_.fixed_opponent_checkpoint);
        auto fixed=opponent_loader_->clone_for_inference(infer_device_);
        fixed->eval();opponent_inference_->swap_model(fixed);
        opponent_ready_=true;
        std::cout << "Loaded fixed opponent weights from: " << config_.fixed_opponent_checkpoint << std::endl;
        return;
    }

    auto stems = list_checkpoint_stems(config_.opponent_pool_dir.empty()
                                           ? config_.checkpoint_dir
                                           : config_.opponent_pool_dir);
    if (stems.empty()) return;

    int idx = opponent_rng_.uniform_int(0, static_cast<int>(stems.size()) - 1);
    try {
        opponent_loader_->load_weights(stems[static_cast<size_t>(idx)]);
        auto opp_clone = opponent_loader_->clone_for_inference(infer_device_);
        opp_clone->eval();
        opponent_inference_->swap_model(opp_clone);
        opponent_ready_ = true;
    } catch (const std::exception& e) {
        (void)e;
    }
}

// ---------------------------------------------------------------------------
// maybe_evaluate — uses the templated evaluator so both 1v1 and 2v2 produce
// in-training eval metrics against the heuristic bot.
// ---------------------------------------------------------------------------

template <typename Traits>
void TrainingLoopT<Traits>::maybe_evaluate() {
    if (config_.eval_interval <= 0) return;
    if (training_step_ % config_.eval_interval != 0) return;

    // Drain the deferred train step so eval reads committed weights. The
    // materialised loss is already cached inside the trainer; the next
    // do_training_step will return it via train_step. No EMA/last_loss_
    // update here to avoid double-counting if eval fires twice.
    trainer_->wait_until_step_complete();

    EvalResult eval = run_evaluation<Traits>(
        trainer_->model_mut(), trainer_->device(),
        tables_, config_.eval_games,
        static_cast<uint64_t>(training_step_));

    log_evaluation(config_.log_dir, training_step_, eval);

    last_eval_win_rate_ = eval.nn_win_rate();

    maybe_backoff_learning_rate(last_eval_win_rate_);
}

// ---------------------------------------------------------------------------
// maybe_backoff_learning_rate — ReduceLROnPlateau on the eval NN win rate.
//
// Plateau test: average the most recent kLrBackoffWindow evals and compare
// against the average of the kLrBackoffWindow evals before them. The run counts
// as improving when the newer mean exceeds the older by more than
// kLrBackoffNoiseZ standard errors of their difference; otherwise the
// non-improvement streak grows. At kLrBackoffPatience consecutive
// non-improving windows the Adam learning rate is multiplied by
// lr_backoff_factor (clamped at lr_backoff_min_lr) and the streak resets. Once
// the LR floor is hit further reductions are skipped, so the counter is left
// reset to avoid log spam.
//
// This deliberately does NOT compare against the best win rate ever seen — see
// kLrBackoffWindow in training_config.h for why that ratchet fires on noise.
// ---------------------------------------------------------------------------
template <typename Traits>
void TrainingLoopT<Traits>::maybe_backoff_learning_rate(double win_rate) {
    if (!config_.lr_backoff_enabled) return;

    // Tracked for the log column only; no longer drives the decision.
    if (win_rate > lr_backoff_best_win_rate_) lr_backoff_best_win_rate_ = win_rate;

    lr_backoff_history_.push_back(win_rate);
    const size_t kSpan = 2 * static_cast<size_t>(kLrBackoffWindow);
    if (lr_backoff_history_.size() > kSpan) {
        lr_backoff_history_.erase(lr_backoff_history_.begin());
    }

    if (lr_backoff_improving(lr_backoff_history_, config_.eval_games)) {
        lr_backoff_no_improve_ = 0;  // genuine, statistically visible progress
        return;
    }

    if (++lr_backoff_no_improve_ < kLrBackoffPatience) return;
    lr_backoff_no_improve_ = 0;  // reset streak after a back-off attempt

    const double current_lr = trainer_->learning_rate();
    if (current_lr <= config_.lr_backoff_min_lr) return;  // already at floor

    const double new_lr = std::max(config_.lr_backoff_min_lr,
                                   current_lr * config_.lr_backoff_factor);
    trainer_->set_learning_rate(new_lr);

    log_lr_backoff(config_.log_dir, training_step_, current_lr, new_lr,
                   lr_backoff_best_win_rate_);
}

// ---------------------------------------------------------------------------
// Explicit instantiations.
// ---------------------------------------------------------------------------
template class TrainingLoopT<Yams1v1>;
template class TrainingLoopT<Yams2v2>;
