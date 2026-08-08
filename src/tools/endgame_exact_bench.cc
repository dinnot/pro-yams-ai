#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>
#include <torch/version.h>

#include "endgame/exact_solver.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

// Selected at build time so the same source yields the 1v1 and 2v2 benchmarks.
// The endgame solver is templated; only this tool's concrete uses need switching.
#if defined(PRO_YAMS_ENDGAME_2V2)
using G = Yams2v2;
#else
using G = Yams1v1;
#endif


using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string json_out;
    int max_live_depth = 5;
    int roots_per_depth = 100;
    double depth_time_budget = 300.0;
    uint64_t seed = 20260805;
    bool lucky_yams = true;
    bool rule_choice_set = false;
    bool decidedness_pruning = true;
};

struct RootTiming {
    double seconds = 0.0;
    uint64_t live_nodes = 0;
    uint64_t request_afterstates = 0;
    uint64_t terminal_nodes = 0;
    uint64_t decided_prunes = 0;
    uint64_t root_requests = 0;
};

void usage() {
    std::cout
        << "endgame_exact_bench — benchmark exact solving on representative tails\n\n"
        << "Required:\n"
        << "  --checkpoint STEM\n\n"
        << "Options:\n"
        << "  --baseline-config PATH  source training config (default checkpoint-dir/config.yaml)\n"
        << "  --max-live-depth K       default 5\n"
        << "  --roots-per-depth N      default 100\n"
        << "  --depth-time-budget SEC  default 300\n"
        << "  --seed N                 default 20260805\n"
        << "  --json-out PATH          optional machine-readable report\n"
        << "  --no-decidedness-pruning  measure the unpruned brute-force cost\n"
        << "  --lucky-yams | --no-lucky-yams  explicit ruleset (required)\n";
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
        else if (arg == "--max-live-depth") opt.max_live_depth = std::stoi(next("--max-live-depth"));
        else if (arg == "--roots-per-depth") opt.roots_per_depth = std::stoi(next("--roots-per-depth"));
        else if (arg == "--depth-time-budget") opt.depth_time_budget = std::stod(next("--depth-time-budget"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--json-out") opt.json_out = next("--json-out");
        else if (arg == "--no-decidedness-pruning") opt.decidedness_pruning = false;
        else if (arg == "--decidedness-pruning") opt.decidedness_pruning = true;
        else if (arg == "--lucky-yams") {
            opt.lucky_yams = true;
            opt.rule_choice_set = true;
        } else if (arg == "--no-lucky-yams") {
            opt.lucky_yams = false;
            opt.rule_choice_set = true;
        }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || !opt.rule_choice_set) {
        throw std::runtime_error(
            "--checkpoint and an explicit Lucky Yams ruleset are required");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    if (opt.max_live_depth <= 0 || opt.max_live_depth >= G::kTotalCells ||
        opt.roots_per_depth <= 0 || opt.depth_time_budget <= 0.0) {
        throw std::runtime_error("benchmark counts and budgets must be positive");
    }
    return opt;
}

std::vector<std::vector<BoardStateT<G>>> sample_roots(
    const Options& opt, ProYamsNet& model, torch::Device device,
    const PrecomputedTables& tables) {
    std::vector<std::vector<BoardStateT<G>>> roots(
        static_cast<size_t>(opt.max_live_depth + 1));
    SolverConfig greedy;
    std::vector<float> tensor_buffer(
        static_cast<size_t>(kMaxAfterstateRequests) * G::kTensorSize);

    for (int game = 0; game < opt.roots_per_depth; ++game) {
        RNG rng(opt.seed + static_cast<uint64_t>(game));
        GameStateT<G> state{};
        GameContextT<G> ctx{};
        SolverBuffers buffers{};
        init_game<G>(state, ctx, rng);
        while (!is_terminal<G>(state.board)) {
            versioned_nn_play_turn<G>(model, device, state, ctx, tables,
                                             buffers, tensor_buffer, greedy, rng);
            const int horizon =
                G::kTotalCells - static_cast<int>(state.board.cells_filled);
            if (horizon >= 1 && horizon <= opt.max_live_depth) {
                roots[static_cast<size_t>(horizon)].push_back(state.board);
            }
        }
    }
    for (int depth = 1; depth <= opt.max_live_depth; ++depth) {
        if (roots[static_cast<size_t>(depth)].size() !=
            static_cast<size_t>(opt.roots_per_depth)) {
            throw std::runtime_error("failed to sample one actual root per game/depth");
        }
    }
    return roots;
}

double percentile(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t index = static_cast<size_t>(
        std::floor(q * static_cast<double>(values.size() - 1)));
    return values[index];
}

uint64_t sum_field(const std::vector<RootTiming>& values,
                   uint64_t RootTiming::*field) {
    uint64_t total = 0;
    for (const RootTiming& value : values) total += value.*field;
    return total;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
        if (no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
            throw std::runtime_error("PRO_YAMS_NO_DP must be unset for representative NN play");
        }
        GameRules rules;
        rules.yams_first_roll_bonus = opt.lucky_yams;
        set_game_rules(rules);

        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.checkpoint);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoint)) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config)
                    .output_activation;
        }
        const endgame_tool::BaselineContract baseline =
            endgame_tool::validate_baseline_contract<G>(opt.baseline_config, cfg);
        if (baseline.lucky_yams && *baseline.lucky_yams != opt.lucky_yams) {
            throw std::runtime_error(
                "requested Lucky Yams rule differs from the baseline YAML");
        }
        const torch::Device device = get_device();
        ModelTrainer loader(cfg, device);
        loader.load_weights(opt.checkpoint);
        ProYamsNet& model = loader.model_mut();
        model.eval();

        std::cout << "Building tables and sampling " << opt.roots_per_depth
                  << " real games ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);
        const auto roots = sample_roots(opt, model, device, tables);

        Json report;
        report["schema_version"] = 1;
        report["tool"] = "endgame_exact_bench";
        report["git"] = endgame_tool::git_identity();
        report["checkpoint"] = std::filesystem::absolute(opt.checkpoint).string();
        report["checkpoint_hash"] = Json{{"algorithm", "fnv1a64"},
                                          {"value", endgame_tool::file_hash(
                                               opt.checkpoint + ".model")}};
        report["baseline_config"] =
            std::filesystem::absolute(opt.baseline_config).string();
        report["baseline_config_hash"] = Json{
            {"algorithm", "fnv1a64"},
            {"value", endgame_tool::file_hash(opt.baseline_config)}};
        report["model"] = Json{{"game_variant", cfg.game_variant},
                                {"tensor_version", cfg.tensor_version},
                                {"input_width", cfg.input_size},
                                {"architecture", cfg.architecture},
                                {"hidden_layers", cfg.hidden_layers},
                                {"hidden_width", cfg.hidden_width},
                                {"output_activation", cfg.output_activation},
                                {"loss_function", baseline.loss_function}};
        report["device"] = device.is_cuda() ? "cuda" : "cpu";
        report["libtorch_version"] = TORCH_VERSION;
        report["roots_per_depth"] = opt.roots_per_depth;
        report["maximum_live_depth"] = opt.max_live_depth;
        report["depth_time_budget_seconds"] = opt.depth_time_budget;
        report["seed"] = opt.seed;
        report["lucky_yams"] = opt.lucky_yams;
        report["decidedness_pruning"] = opt.decidedness_pruning;
        report["depths"] = Json::array();

        std::cout << "\ndepth  roots  median_s  p90_s  max_s  live_nodes  requests  terminals   prunes  root_req_p50\n";
        for (int depth = 1; depth <= opt.max_live_depth; ++depth) {
            ExactEndgameSolverT<G> solver(depth, tables);
            solver.set_decidedness_pruning(opt.decidedness_pruning);
            std::vector<RootTiming> timings;
            double depth_seconds = 0.0;
            bool budget_exceeded = false;
            for (const BoardStateT<G>& board : roots[static_cast<size_t>(depth)]) {
                const ExactLiveEvaluationT<G> value = solver.evaluate_live_pre_roll(board);
                const ExactSolveStats stats = solver.stats();
                timings.push_back({stats.elapsed_seconds, stats.live_nodes,
                                   stats.request_afterstates, stats.terminal_nodes,
                                   stats.decided_prunes,
                                   value.immediate_requests.size()});
                depth_seconds += stats.elapsed_seconds;
                if (depth_seconds >= opt.depth_time_budget) {
                    budget_exceeded = true;
                    break;
                }
            }
            std::vector<double> seconds;
            seconds.reserve(timings.size());
            double maximum = 0.0;
            for (const RootTiming& timing : timings) {
                seconds.push_back(timing.seconds);
                maximum = std::max(maximum, timing.seconds);
            }
            const double median = percentile(seconds, 0.50);
            const double p90 = percentile(seconds, 0.90);
            const uint64_t live_nodes = sum_field(timings, &RootTiming::live_nodes);
            const uint64_t requests = sum_field(timings, &RootTiming::request_afterstates);
            const uint64_t terminals = sum_field(timings, &RootTiming::terminal_nodes);
            const uint64_t prunes = sum_field(timings, &RootTiming::decided_prunes);
            std::vector<double> root_request_counts;
            root_request_counts.reserve(timings.size());
            uint64_t root_requests = 0;
            uint64_t root_requests_max = 0;
            for (const RootTiming& timing : timings) {
                root_requests += timing.root_requests;
                root_requests_max = std::max(root_requests_max,
                                             timing.root_requests);
                root_request_counts.push_back(
                    static_cast<double>(timing.root_requests));
            }
            std::cout << std::setw(5) << depth << std::setw(7) << timings.size()
                      << std::setw(10) << std::fixed << std::setprecision(4) << median
                      << std::setw(8) << p90 << std::setw(8) << maximum
                      << std::setw(13) << live_nodes << std::setw(10) << requests
                      << std::setw(11) << terminals << std::setw(10) << prunes
                      << std::setw(14)
                      << percentile(root_request_counts, 0.50) << "\n";
            report["depths"].push_back(
                Json{{"live_depth", depth},
                     {"roots_solved", timings.size()},
                     {"budget_exceeded", budget_exceeded},
                     {"summed_seconds", depth_seconds},
                     {"median_seconds", median},
                     {"p90_seconds", p90},
                     {"maximum_seconds", maximum},
                     {"live_nodes", live_nodes},
                     {"request_afterstates", requests},
                     {"terminal_nodes", terminals},
                     {"decided_prunes", prunes},
                     {"root_requests_total", root_requests},
                     {"root_requests_median", percentile(root_request_counts, 0.50)},
                     {"root_requests_p90", percentile(root_request_counts, 0.90)},
                     {"root_requests_maximum", root_requests_max}});
            if (budget_exceeded) {
                std::cout << "Stopped after live depth " << depth
                          << " exceeded its time budget.\n";
                break;
            }
        }
        if (!opt.json_out.empty()) {
            endgame_tool::write_json_atomic(opt.json_out, report);
            std::cout << "Wrote " << opt.json_out << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_exact_bench: " << error.what() << "\n";
        return 1;
    }
}
