// endgame_decided_probe — how well does a checkpoint already value positions
// whose winner is arithmetically forced?
//
// Motivation: a decidedness tensor feature can only pay for itself if the
// network is currently *wrong* on decided positions. This plays representative
// greedy games with the frozen checkpoint, classifies every on-policy afterstate
// with the exact decidedness bound, and reports the checkpoint's error against
// the known truth (1.0 / 0.0) by horizon. Undecided positions are reported for
// context only — they have no cheap ground truth.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <atomic>
#include <mutex>
#include <numeric>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "endgame/decided_bound.h"
#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string json_out;
    int games = 500;
    int batch_games = 64;
    int inference_batch = 8192;
    int gate_horizon = 15;
    int exact_horizon = 0;      // 0 = skip the exact-value pass
    int exact_threads = 8;
    uint64_t seed = 20260806;
    bool lucky_yams = true;
    bool rule_choice_set = false;
};

struct Sample {
    BoardState board{};
    int8_t perspective_player = 0;
    uint16_t horizon = 0;
    EndgameDecision decision = EndgameDecision::kUndecided;
    double prediction = 0.0;
    double exact = -1.0;        // < 0 until the exact pass fills it in
};

void usage() {
    std::cout
        << "endgame_decided_probe — checkpoint accuracy on already-decided positions\n\n"
        << "Required:\n"
        << "  --checkpoint STEM\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH  default checkpoint-dir/config.yaml\n"
        << "  --games N               default 500\n"
        << "  --batch-games N         default 64\n"
        << "  --inference-batch N     default 8192\n"
        << "  --gate-horizon N        report the proposed feature gate, default 15\n"
        << "  --exact-horizon N       exact-solve samples with horizon <= N (0 = off)\n"
        << "  --exact-threads N       workers for the exact pass, default 8\n"
        << "  --seed N                default 20260806\n"
        << "  --json-out PATH         optional machine-readable report\n";
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--checkpoint") opt.checkpoint = next("--checkpoint");
        else if (arg == "--baseline-config") opt.baseline_config = next("--baseline-config");
        else if (arg == "--games") opt.games = std::stoi(next("--games"));
        else if (arg == "--batch-games") opt.batch_games = std::stoi(next("--batch-games"));
        else if (arg == "--inference-batch") opt.inference_batch = std::stoi(next("--inference-batch"));
        else if (arg == "--gate-horizon") opt.gate_horizon = std::stoi(next("--gate-horizon"));
        else if (arg == "--exact-horizon") opt.exact_horizon = std::stoi(next("--exact-horizon"));
        else if (arg == "--exact-threads") opt.exact_threads = std::stoi(next("--exact-threads"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--json-out") opt.json_out = next("--json-out");
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_choice_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_choice_set = true; }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || !opt.rule_choice_set) {
        throw std::runtime_error("--checkpoint and an explicit Lucky Yams ruleset are required");
    }
    if (opt.games <= 0 || opt.batch_games <= 0 || opt.inference_batch <= 0 ||
        opt.gate_horizon < 0) {
        throw std::runtime_error("probe counts must be positive");
    }
    opt.batch_games = std::min(opt.batch_games, opt.games);
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

struct GameSlot {
    explicit GameSlot(uint64_t seed_value) : rng(seed_value) {}
    RNG rng;
    GameState state{};
    GameContext ctx{};
    SolverBuffers buffers{};
};

void run_model(ProYamsNet& model, torch::Device device, float* rows_data, int rows,
               int input_width, std::vector<double>& out) {
    out.resize(static_cast<size_t>(rows));
    if (rows == 0) return;
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(rows_data, {rows, Yams1v1::kTensorSize}, torch::kFloat32);
    if (input_width < Yams1v1::kTensorSize) {
        input = input.slice(1, 0, input_width).contiguous();
    }
    auto output = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
    const float* ptr = output.data_ptr<float>();
    for (int i = 0; i < rows; ++i) out[static_cast<size_t>(i)] = ptr[i];
}

// Play greedy self-play games and keep every on-policy afterstate, exactly the
// states the value net is trained on.
std::vector<Sample> collect_samples(const Options& opt, ProYamsNet& model,
                                    torch::Device device,
                                    const PrecomputedTables& tables) {
    std::vector<Sample> samples;
    SolverConfig greedy;
    for (int begin = 0; begin < opt.games; begin += opt.batch_games) {
        const int cohort = std::min(opt.batch_games, opt.games - begin);
        std::vector<std::unique_ptr<GameSlot>> slots;
        for (int i = 0; i < cohort; ++i) {
            auto slot = std::make_unique<GameSlot>(opt.seed + begin + i);
            init_game<Yams1v1>(slot->state, slot->ctx, slot->rng);
            slots.push_back(std::move(slot));
        }
        std::vector<float> pooled(static_cast<size_t>(cohort) * kMaxAfterstateRequests *
                                  Yams1v1::kTensorSize);
        std::vector<int> offsets(cohort), rows(cohort), placing(cohort);

        while (true) {
            int total_rows = 0, active = 0;
            for (int i = 0; i < cohort; ++i) {
                GameSlot& slot = *slots[static_cast<size_t>(i)];
                if (is_terminal<Yams1v1>(slot.state.board)) { rows[i] = 0; continue; }
                ++active;
                offsets[i] = total_rows;
                placing[i] = slot.state.board.current_player;
                rows[i] = versioned_turn_prepare<Yams1v1>(
                    slot.state, slot.ctx, tables, slot.buffers,
                    pooled.data() + static_cast<size_t>(total_rows) * Yams1v1::kTensorSize);
                total_rows += rows[i];
            }
            if (active == 0) break;
            std::vector<double> values;
            run_model(model, device, pooled.data(), total_rows,
                      model.config().input_size, values);
            for (int i = 0; i < cohort; ++i) {
                GameSlot& slot = *slots[static_cast<size_t>(i)];
                if (is_terminal<Yams1v1>(slot.state.board)) continue;
                for (int j = 0; j < rows[i]; ++j) {
                    slot.buffers.evs[j] = values[static_cast<size_t>(offsets[i] + j)];
                }
                versioned_turn_finish<Yams1v1>(slot.state, slot.ctx, tables,
                                               slot.buffers, greedy, slot.rng);
                Sample sample;
                sample.board = slot.state.board;
                sample.perspective_player = static_cast<int8_t>(placing[i]);
                sample.horizon = static_cast<uint16_t>(
                    Yams1v1::kTotalCells - slot.state.board.cells_filled);
                sample.decision = endgame_decided_bound<Yams1v1>(sample.board);
                samples.push_back(sample);
            }
        }
        std::cout << "played " << std::min(opt.games, begin + cohort) << "/"
                  << opt.games << " games\r" << std::flush;
    }
    std::cout << "\n";
    return samples;
}

void score_samples(std::vector<Sample>& samples, const Options& opt,
                   ProYamsNet& model, torch::Device device,
                   const PrecomputedTables& tables, int input_width) {
    std::vector<float> batch(static_cast<size_t>(opt.inference_batch) *
                             Yams1v1::kTensorSize);
    for (size_t begin = 0; begin < samples.size(); begin += opt.inference_batch) {
        const int n = static_cast<int>(
            std::min<size_t>(opt.inference_batch, samples.size() - begin));
        for (int i = 0; i < n; ++i) {
            const Sample& sample = samples[begin + static_cast<size_t>(i)];
            GameContext ctx;
            rebuild_context_from_board<Yams1v1>(sample.board, ctx);
            generate_tensor<Yams1v1>(sample.board, ctx, sample.perspective_player,
                                     tables,
                                     batch.data() + static_cast<size_t>(i) *
                                                        Yams1v1::kTensorSize);
        }
        std::vector<double> values;
        run_model(model, device, batch.data(), n, input_width, values);
        for (int i = 0; i < n; ++i) {
            samples[begin + static_cast<size_t>(i)].prediction =
                values[static_cast<size_t>(i)];
        }
    }
}

// Exact V* for every sample shallow enough to solve. This is the quantity the
// exact-tail pilot proposes to train on, so it is also the honest measure of how
// much the checkpoint is actually missing in the tail.
void solve_exact(std::vector<Sample>& samples, const Options& opt,
                 const PrecomputedTables& tables) {
    std::vector<size_t> todo;
    for (size_t i = 0; i < samples.size(); ++i) {
        if (samples[i].horizon >= 1 &&
            samples[i].horizon <= static_cast<uint16_t>(opt.exact_horizon)) {
            todo.push_back(i);
        }
    }
    if (todo.empty()) return;
    // Deepest first so the long solves start early and the pool drains evenly.
    std::sort(todo.begin(), todo.end(), [&](size_t a, size_t b) {
        return samples[a].horizon > samples[b].horizon;
    });

    std::atomic<size_t> next{0};
    std::atomic<size_t> done{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    const int workers = std::max(1, std::min<int>(opt.exact_threads,
                                                  static_cast<int>(todo.size())));
    std::vector<std::thread> threads;
    for (int w = 0; w < workers; ++w) {
        threads.emplace_back([&]() {
            try {
                ExactEndgameSolver solver(opt.exact_horizon, tables);
                while (true) {
                    const size_t k = next.fetch_add(1);
                    if (k >= todo.size()) break;
                    Sample& sample = samples[todo[k]];
                    sample.exact = solver.value_afterstate(sample.board,
                                                           sample.perspective_player);
                    const size_t n = done.fetch_add(1) + 1;
                    if (n % 500 == 0) {
                        std::cout << "exact " << n << "/" << todo.size() << "\r" << std::flush;
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!error) error = std::current_exception();
            }
        });
    }
    for (std::thread& t : threads) t.join();
    if (error) std::rethrow_exception(error);
    std::cout << "exact " << todo.size() << "/" << todo.size() << " solved\n";
}

struct ErrorStats {
    uint64_t count = 0;
    double mean_prediction = 0.0;
    double mean_abs_error = 0.0;
    double p50 = 0.0, p90 = 0.0, p95 = 0.0, max = 0.0;
    double bce = 0.0;
    uint64_t over_05 = 0, over_10 = 0, over_25 = 0;
};

double quantile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) return 0.0;
    const size_t idx = static_cast<size_t>(q * static_cast<double>(sorted.size() - 1));
    return sorted[idx];
}

// truth < 0 means "no ground truth" (undecided): prediction stats only.
ErrorStats summarise(const std::vector<const Sample*>& group, double truth) {
    ErrorStats stats;
    stats.count = group.size();
    if (group.empty()) return stats;
    std::vector<double> errors;
    errors.reserve(group.size());
    double pred_sum = 0.0, bce_sum = 0.0;
    constexpr double eps = 1e-7;
    for (const Sample* sample : group) {
        pred_sum += sample->prediction;
        if (truth < 0.0) continue;
        const double p = std::clamp(sample->prediction, eps, 1.0 - eps);
        bce_sum += -truth * std::log(p) - (1.0 - truth) * std::log1p(-p);
        const double err = std::abs(sample->prediction - truth);
        errors.push_back(err);
        if (err > 0.05) ++stats.over_05;
        if (err > 0.10) ++stats.over_10;
        if (err > 0.25) ++stats.over_25;
    }
    stats.mean_prediction = pred_sum / static_cast<double>(group.size());
    if (errors.empty()) return stats;
    std::sort(errors.begin(), errors.end());
    stats.mean_abs_error =
        std::accumulate(errors.begin(), errors.end(), 0.0) / errors.size();
    stats.p50 = quantile(errors, 0.50);
    stats.p90 = quantile(errors, 0.90);
    stats.p95 = quantile(errors, 0.95);
    stats.max = errors.back();
    stats.bce = bce_sum / static_cast<double>(errors.size());
    return stats;
}

ErrorStats summarise_against_exact(const std::vector<const Sample*>& group) {
    ErrorStats stats;
    stats.count = group.size();
    if (group.empty()) return stats;
    std::vector<double> errors;
    errors.reserve(group.size());
    double pred_sum = 0.0, bce_sum = 0.0;
    constexpr double eps = 1e-7;
    for (const Sample* sample : group) {
        pred_sum += sample->prediction;
        const double truth = sample->exact;
        const double p = std::clamp(sample->prediction, eps, 1.0 - eps);
        bce_sum += -truth * std::log(p) - (1.0 - truth) * std::log1p(-p);
        const double err = std::abs(sample->prediction - truth);
        errors.push_back(err);
        if (err > 0.05) ++stats.over_05;
        if (err > 0.10) ++stats.over_10;
        if (err > 0.25) ++stats.over_25;
    }
    stats.mean_prediction = pred_sum / static_cast<double>(group.size());
    std::sort(errors.begin(), errors.end());
    stats.mean_abs_error =
        std::accumulate(errors.begin(), errors.end(), 0.0) / errors.size();
    stats.p50 = quantile(errors, 0.50);
    stats.p90 = quantile(errors, 0.90);
    stats.p95 = quantile(errors, 0.95);
    stats.max = errors.back();
    stats.bce = bce_sum / static_cast<double>(errors.size());
    return stats;
}

Json stats_json(const ErrorStats& s) {
    return Json{{"count", s.count},
                {"mean_prediction", s.mean_prediction},
                {"mean_abs_error", s.mean_abs_error},
                {"p50_abs_error", s.p50},
                {"p90_abs_error", s.p90},
                {"p95_abs_error", s.p95},
                {"max_abs_error", s.max},
                {"bce", s.bce},
                {"count_err_over_0.05", s.over_05},
                {"count_err_over_0.10", s.over_10},
                {"count_err_over_0.25", s.over_25}};
}

bool decided_for_perspective(const Sample& s) {
    return (s.decision == EndgameDecision::kPlayer0Wins) ==
           (s.perspective_player == 0);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
        if (no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
            throw std::runtime_error("PRO_YAMS_NO_DP must be unset: it changes tensor features");
        }
        GameRules rules;
        rules.yams_first_roll_bonus = opt.lucky_yams;
        set_game_rules(rules);

        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoint)) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config).output_activation;
        }
        const endgame_tool::BaselineContract contract =
            endgame_tool::validate_baseline_contract(opt.baseline_config, cfg);
        if (contract.lucky_yams && *contract.lucky_yams != opt.lucky_yams) {
            throw std::runtime_error("requested Lucky Yams rule differs from the baseline YAML");
        }
        const torch::Device device = get_device();
        ModelTrainer loader(cfg, device);
        loader.load_weights(opt.checkpoint);
        ProYamsNet& model = loader.model_mut();
        model.eval();

        std::cout << "building tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        std::vector<Sample> samples = collect_samples(opt, model, device, tables);
        score_samples(samples, opt, model, device, tables, cfg.input_size);
        std::cout << "collected " << samples.size() << " on-policy afterstates\n";
        if (opt.exact_horizon > 0) {
            const auto started = std::chrono::steady_clock::now();
            solve_exact(samples, opt, tables);
            std::cout << "exact pass took "
                      << std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started).count()
                      << "s\n";
        }

        // Group by horizon, then by decided-win / decided-loss / undecided.
        const int max_reported = 24;
        Json by_horizon = Json::object();
        std::vector<const Sample*> gate_win, gate_loss, gate_undecided;
        std::vector<const Sample*> outside_decided;
        for (int h = 0; h <= max_reported; ++h) {
            std::vector<const Sample*> win, loss, undecided;
            for (const Sample& s : samples) {
                if (s.horizon != h) continue;
                if (s.decision == EndgameDecision::kUndecided) undecided.push_back(&s);
                else if (decided_for_perspective(s)) win.push_back(&s);
                else loss.push_back(&s);
            }
            if (win.empty() && loss.empty() && undecided.empty()) continue;
            by_horizon[std::to_string(h)] =
                Json{{"decided_win", stats_json(summarise(win, 1.0))},
                     {"decided_loss", stats_json(summarise(loss, 0.0))},
                     {"undecided", stats_json(summarise(undecided, -1.0))}};
        }
        for (const Sample& s : samples) {
            const bool inside = s.horizon > 0 && s.horizon < opt.gate_horizon;
            if (s.decision == EndgameDecision::kUndecided) {
                if (inside) gate_undecided.push_back(&s);
                continue;
            }
            if (!inside) { if (s.horizon > 0) outside_decided.push_back(&s); continue; }
            if (decided_for_perspective(s)) gate_win.push_back(&s);
            else gate_loss.push_back(&s);
        }

        std::cout << "\nhorizon   dec-win   mean_p   MAE     p95    >0.10 |"
                     "  dec-loss  mean_p   MAE     p95    >0.10 | undecided\n";
        for (int h = 0; h <= max_reported; ++h) {
            const std::string key = std::to_string(h);
            if (!by_horizon.contains(key)) continue;
            const Json& row = by_horizon[key];
            const Json& w = row["decided_win"];
            const Json& l = row["decided_loss"];
            std::cout << std::setw(7) << h
                      << std::setw(10) << w["count"].get<uint64_t>()
                      << std::fixed << std::setprecision(4)
                      << std::setw(9) << w["mean_prediction"].get<double>()
                      << std::setw(8) << w["mean_abs_error"].get<double>()
                      << std::setw(8) << w["p95_abs_error"].get<double>()
                      << std::setw(9) << w["count_err_over_0.10"].get<uint64_t>() << " |"
                      << std::setw(10) << l["count"].get<uint64_t>()
                      << std::setw(9) << l["mean_prediction"].get<double>()
                      << std::setw(8) << l["mean_abs_error"].get<double>()
                      << std::setw(8) << l["p95_abs_error"].get<double>()
                      << std::setw(9) << l["count_err_over_0.10"].get<uint64_t>() << " |"
                      << std::setw(10) << row["undecided"]["count"].get<uint64_t>()
                      << "\n";
        }

        const ErrorStats win_stats = summarise(gate_win, 1.0);
        const ErrorStats loss_stats = summarise(gate_loss, 0.0);
        const uint64_t gate_total =
            win_stats.count + loss_stats.count + gate_undecided.size();
        std::cout << "\nInside the proposed gate (0 < horizon < " << opt.gate_horizon << "):\n"
                  << "  afterstates            " << gate_total << "\n"
                  << "  decided                " << (win_stats.count + loss_stats.count)
                  << " (" << std::setprecision(1)
                  << 100.0 * (win_stats.count + loss_stats.count) /
                         std::max<uint64_t>(1, gate_total) << "%)\n"
                  << std::setprecision(4)
                  << "  decided-win  MAE       " << win_stats.mean_abs_error
                  << "   p95 " << win_stats.p95 << "   BCE " << win_stats.bce << "\n"
                  << "  decided-loss MAE       " << loss_stats.mean_abs_error
                  << "   p95 " << loss_stats.p95 << "   BCE " << loss_stats.bce << "\n"
                  << "  decided err > 0.10     "
                  << (win_stats.over_10 + loss_stats.over_10) << " ("
                  << std::setprecision(2)
                  << 100.0 * (win_stats.over_10 + loss_stats.over_10) /
                         std::max<uint64_t>(1, win_stats.count + loss_stats.count)
                  << "% of decided)\n";

        Json exact_by_horizon = Json::object();
        if (opt.exact_horizon > 0) {
            std::cout << "\nAgainst exact V* (the pilot's actual training target):\n"
                      << "horizon      decided                          undecided\n"
                      << "            n    MAE     p95   >0.10        n    MAE     p95   >0.10   meanExact\n";
            for (int h = 1; h <= opt.exact_horizon; ++h) {
                std::vector<const Sample*> dec, und;
                for (const Sample& s : samples) {
                    if (s.horizon != h || s.exact < 0.0) continue;
                    (s.decision == EndgameDecision::kUndecided ? und : dec).push_back(&s);
                }
                if (dec.empty() && und.empty()) continue;
                const ErrorStats d = summarise_against_exact(dec);
                const ErrorStats u = summarise_against_exact(und);
                double mean_exact = 0.0;
                for (const Sample* s : und) mean_exact += s->exact;
                if (!und.empty()) mean_exact /= static_cast<double>(und.size());
                exact_by_horizon[std::to_string(h)] =
                    Json{{"decided", stats_json(d)}, {"undecided", stats_json(u)},
                         {"undecided_mean_exact", mean_exact}};
                std::cout << std::setw(5) << h
                          << std::setw(7) << d.count << std::fixed << std::setprecision(4)
                          << std::setw(8) << d.mean_abs_error
                          << std::setw(8) << d.p95
                          << std::setw(7) << d.over_10
                          << std::setw(10) << u.count
                          << std::setw(8) << u.mean_abs_error
                          << std::setw(8) << u.p95
                          << std::setw(7) << u.over_10
                          << std::setw(11) << mean_exact << "\n";
            }
            std::vector<const Sample*> all_dec, all_und;
            for (const Sample& s : samples) {
                if (s.exact < 0.0) continue;
                (s.decision == EndgameDecision::kUndecided ? all_und : all_dec).push_back(&s);
            }
            const ErrorStats d = summarise_against_exact(all_dec);
            const ErrorStats u = summarise_against_exact(all_und);
            std::cout << "\nPooled over horizons 1.." << opt.exact_horizon << ":\n"
                      << "  decided    n=" << d.count << "  MAE " << d.mean_abs_error
                      << "  p95 " << d.p95 << "  BCE " << d.bce << "\n"
                      << "  undecided  n=" << u.count << "  MAE " << u.mean_abs_error
                      << "  p95 " << u.p95 << "  BCE " << u.bce << "\n"
                      << "  undecided MAE / decided MAE = "
                      << (d.mean_abs_error > 0 ? u.mean_abs_error / d.mean_abs_error : 0.0)
                      << "x\n";
            exact_by_horizon["pooled_decided"] = stats_json(d);
            exact_by_horizon["pooled_undecided"] = stats_json(u);
        }

        if (!opt.json_out.empty()) {
            Json report;
            report["schema_version"] = 1;
            report["tool"] = "endgame_decided_probe";
            report["git"] = endgame_tool::git_identity();
            report["checkpoint"] = std::filesystem::absolute(opt.checkpoint).string();
            report["checkpoint_hash"] =
                Json{{"algorithm", "fnv1a64"},
                     {"value", endgame_tool::file_hash(opt.checkpoint + ".model")}};
            report["lucky_yams"] = opt.lucky_yams;
            report["games"] = opt.games;
            report["seed"] = opt.seed;
            report["gate_horizon"] = opt.gate_horizon;
            report["samples"] = samples.size();
            report["by_horizon"] = by_horizon;
            report["gate_decided_win"] = stats_json(win_stats);
            report["gate_decided_loss"] = stats_json(loss_stats);
            report["gate_undecided"] = stats_json(summarise(gate_undecided, -1.0));
            report["outside_gate_decided_count"] = outside_decided.size();
            report["exact_horizon"] = opt.exact_horizon;
            report["exact_by_horizon"] = exact_by_horizon;
            endgame_tool::write_json_atomic(opt.json_out, report);
            std::cout << "wrote " << opt.json_out << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_decided_probe: " << error.what() << "\n";
        return 1;
    }
}
