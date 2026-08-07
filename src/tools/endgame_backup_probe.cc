// ---------------------------------------------------------------------------
// endgame_backup_probe — is a backed-up value better than the net's own?
//
// Doc 21 §3. The propagation thesis is that a network fitted to exact values on
// D_1..D_K can produce targets for D_{K+1} that are better than what it already
// predicts there — i.e. that one ply of expectimax over V_K adds information.
// Everything downstream depends on that being true, and it is cheap to check at
// K=7, because D_7 is the deepest shell we can still solve exactly. So for every
// D_7 position with a known V*, compare three numbers:
//
//   exact       V*, from the solver
//   direct      what the network says about the D_7 position itself
//   backed-up   1 - PreRollExpectimax(V, next turn), i.e. enumerate the D_6
//               children, value them with the SAME network, and run the real
//               dice DP over them
//
// If backed-up is closer to exact than direct, the backup manufactures accuracy
// out of search and there is something to propagate. If it is not, training on
// backed-up targets cannot help and the curriculum stops here.
//
// This is deliberately measured before any training: it is a property of the
// operator, not of a fitted model, and a training run would only obscure it.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "endgame/corpus.h"
#include "endgame/decided_bound.h"
#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusShard;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::string checkpoint;
    std::string baseline_config;
    std::string pool;
    std::string json_out;
    int horizon = 7;
    int max_positions = 0;  // 0 = all
    int chunk = 256;
    bool lucky_yams = true;
    bool rule_choice_set = false;
};

void usage() {
    std::cout
        << "endgame_backup_probe — compare backed-up values against exact V*\n\n"
        << "Required:\n"
        << "  --checkpoint STEM      the V to back up from\n"
        << "  --pool DIR             raw pool holding exact records at --horizon\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH default checkpoint-dir/config.yaml\n"
        << "  --horizon N            shell to probe, default 7\n"
        << "  --max-positions N      cap, default 0 = all\n"
        << "  --chunk N              positions per forward batch, default 256\n"
        << "  --json-out PATH        machine-readable report\n";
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
        else if (arg == "--pool") opt.pool = next("--pool");
        else if (arg == "--horizon") opt.horizon = std::stoi(next("--horizon"));
        else if (arg == "--max-positions") opt.max_positions = std::stoi(next("--max-positions"));
        else if (arg == "--chunk") opt.chunk = std::stoi(next("--chunk"));
        else if (arg == "--json-out") opt.json_out = next("--json-out");
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_choice_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_choice_set = true; }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.checkpoint = endgame_tool::normalize_checkpoint_stem(opt.checkpoint);
    if (opt.checkpoint.empty() || opt.pool.empty() || !opt.rule_choice_set) {
        throw std::runtime_error("--checkpoint, --pool and an explicit Lucky Yams rule are required");
    }
    if (opt.horizon < 1 || opt.chunk < 1) throw std::runtime_error("invalid counts");
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoint).parent_path() / "config.yaml").string();
    }
    return opt;
}

struct ErrorStats {
    size_t count = 0;
    double mae = 0.0;
    double bce = 0.0;
    double p95 = 0.0;
    double floor = 0.0;
};

ErrorStats summarise(const std::vector<double>& predictions,
                     const std::vector<double>& targets) {
    ErrorStats out;
    out.count = predictions.size();
    if (out.count == 0) return out;
    std::vector<double> errors;
    errors.reserve(out.count);
    double mae = 0.0, bce = 0.0, floor = 0.0;
    constexpr double eps = 1e-7;
    for (size_t i = 0; i < out.count; ++i) {
        const double y = targets[i];
        const double p = std::clamp(predictions[i], eps, 1.0 - eps);
        mae += std::abs(p - y);
        errors.push_back(std::abs(p - y));
        bce += -y * std::log(p) - (1.0 - y) * std::log1p(-p);
        if (y > 0.0 && y < 1.0) floor += -(y * std::log(y) + (1.0 - y) * std::log1p(-y));
    }
    out.mae = mae / static_cast<double>(out.count);
    out.bce = bce / static_cast<double>(out.count);
    out.floor = floor / static_cast<double>(out.count);
    const size_t idx = static_cast<size_t>(0.95 * static_cast<double>(out.count - 1));
    std::nth_element(errors.begin(), errors.begin() + static_cast<ptrdiff_t>(idx), errors.end());
    out.p95 = errors[idx];
    return out;
}

void print_row(const char* label, const ErrorStats& s) {
    std::cout << std::fixed << std::setprecision(5)
              << std::setw(12) << label
              << std::setw(9) << s.count
              << std::setw(10) << s.mae
              << std::setw(10) << s.p95
              << std::setw(10) << s.bce
              << std::setw(10) << (s.bce - s.floor) << "\n";
}

Json stats_json(const ErrorStats& s) {
    return Json{{"count", s.count}, {"mae", s.mae}, {"p95_abs_error", s.p95},
                {"bce", s.bce}, {"entropy_floor", s.floor}, {"kl", s.bce - s.floor}};
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        if (const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
            no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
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
        const torch::Device device = torch::cuda::is_available()
                                         ? torch::Device(torch::kCUDA)
                                         : torch::Device(torch::kCPU);
        ModelTrainer loader(cfg, device);
        loader.load_weights(opt.checkpoint);
        ProYamsNet& model = loader.model_mut();
        model.eval();

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        const Json manifest =
            endgame_tool::load_json(std::filesystem::path(opt.pool) / "pool_manifest.json");
        std::vector<CorpusRecord> records;
        for (const Json& shard : manifest.at("pool").at("shards")) {
            CorpusShard loaded = endgame::read_corpus_shard(
                (std::filesystem::path(opt.pool) / shard.at("path").get<std::string>()).string(), {});
            for (CorpusRecord& record : loaded.records) {
                if (record.target_kind != TargetKind::kExact) continue;
                if (record.horizon != opt.horizon) continue;
                records.push_back(std::move(record));
                if (opt.max_positions > 0 &&
                    records.size() >= static_cast<size_t>(opt.max_positions)) {
                    break;
                }
            }
            if (opt.max_positions > 0 &&
                records.size() >= static_cast<size_t>(opt.max_positions)) {
                break;
            }
        }
        if (records.empty()) throw std::runtime_error("no exact records at that horizon");
        std::cout << "Probing " << records.size() << " D_" << opt.horizon
                  << " positions with known V*\n" << std::flush;

        std::vector<double> exact, direct, backed;
        std::vector<int> decided_flag;
        exact.reserve(records.size());
        direct.reserve(records.size());
        backed.reserve(records.size());

        std::vector<float> pooled;
        std::vector<double> values;
        SolverBuffers buffers{};
        torch::NoGradGuard no_grad;

        for (size_t begin = 0; begin < records.size(); begin += opt.chunk) {
            const size_t end = std::min(records.size(), begin + static_cast<size_t>(opt.chunk));
            // Layout per position: its own tensor first (for the direct
            // prediction), then one per D_{h-1} child (for the backup).
            std::vector<int> child_offset(end - begin);
            std::vector<int> child_count(end - begin);
            std::vector<int> self_offset(end - begin);
            std::vector<std::vector<AfterstateRequest>> requests(end - begin);
            int rows = 0;
            for (size_t i = begin; i < end; ++i) {
                const CorpusRecord& record = records[i];
                GameContext ctx;
                rebuild_context_from_board<Yams1v1>(record.board, ctx);

                pooled.resize(static_cast<size_t>(rows + 1 + kMaxAfterstateRequests) *
                              Yams1v1::kTensorSize);
                self_offset[i - begin] = rows;
                generate_tensor<Yams1v1>(record.board, ctx, record.perspective_player,
                                         tables,
                                         pooled.data() + static_cast<size_t>(rows) *
                                                             Yams1v1::kTensorSize);
                ++rows;

                GameState live{};
                live.board = record.board;
                live.rolls_left = 2;
                solver_get_requests<Yams1v1>(live, ctx, tables, buffers);
                child_offset[i - begin] = rows;
                child_count[i - begin] = buffers.request_count;
                requests[i - begin].assign(buffers.requests,
                                           buffers.requests + buffers.request_count);
                for (int c = 0; c < buffers.request_count; ++c) {
                    const auto child = exact_make_canonical_afterstate<Yams1v1>(
                        record.board, ctx, buffers.requests[c]);
                    GameContext child_ctx;
                    rebuild_context_from_board<Yams1v1>(child.board, child_ctx);
                    generate_tensor<Yams1v1>(child.board, child_ctx,
                                             child.perspective_player, tables,
                                             pooled.data() + static_cast<size_t>(rows) *
                                                                 Yams1v1::kTensorSize);
                    ++rows;
                }
            }

            auto input = torch::from_blob(pooled.data(), {rows, Yams1v1::kTensorSize},
                                          torch::kFloat32);
            if (cfg.input_size < Yams1v1::kTensorSize) {
                input = input.slice(1, 0, cfg.input_size).contiguous();
            }
            auto out = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
            const float* ptr = out.data_ptr<float>();

            for (size_t i = begin; i < end; ++i) {
                const CorpusRecord& record = records[i];
                GameContext ctx;
                rebuild_context_from_board<Yams1v1>(record.board, ctx);
                GameState live{};
                live.board = record.board;
                live.rolls_left = 2;
                solver_get_requests<Yams1v1>(live, ctx, tables, buffers);
                for (int c = 0; c < buffers.request_count; ++c) {
                    buffers.evs[c] = ptr[child_offset[i - begin] + c];
                }
                const double pre_roll = solver_compute_pre_roll_ev<Yams1v1>(
                    record.board, ctx, tables, buffers);
                // A non-terminal afterstate's perspective is the player who
                // just placed, and the pre-roll value belongs to the player to
                // move, so the two are complements.
                backed.push_back(1.0 - pre_roll);
                direct.push_back(ptr[self_offset[i - begin]]);
                exact.push_back(record.target);
                decided_flag.push_back(
                    endgame_decided_bound<Yams1v1>(record.board) != EndgameDecision::kUndecided);
            }
            std::cout << "  " << end << "/" << records.size() << "\r" << std::flush;
        }
        std::cout << "\n";

        auto subset = [&](const std::vector<double>& v, int want) {
            std::vector<double> out;
            for (size_t i = 0; i < v.size(); ++i) {
                if (want < 0 || decided_flag[i] == want) out.push_back(v[i]);
            }
            return out;
        };

        std::cout << "\n" << std::setw(12) << "" << std::setw(9) << "n"
                  << std::setw(10) << "MAE" << std::setw(10) << "p95"
                  << std::setw(10) << "BCE" << std::setw(10) << "KL" << "\n";
        Json report;
        report["tool"] = "endgame_backup_probe";
        report["checkpoint"] = std::filesystem::absolute(opt.checkpoint).string();
        report["pool"] = std::filesystem::absolute(opt.pool).string();
        report["horizon"] = opt.horizon;
        for (const auto& [label, want] :
             {std::pair{"ALL", -1}, std::pair{"decided", 1}, std::pair{"undecided", 0}}) {
            const auto e = subset(exact, want);
            if (e.empty()) continue;
            const ErrorStats d = summarise(subset(direct, want), e);
            const ErrorStats b = summarise(subset(backed, want), e);
            std::cout << "-- " << label << "\n";
            print_row("direct", d);
            print_row("backed-up", b);
            std::cout << std::setw(12) << "improvement"
                      << std::setw(9) << ""
                      << std::setw(9) << std::setprecision(1)
                      << 100.0 * (1.0 - b.mae / d.mae) << "%"
                      << std::setw(19) << ""
                      << std::setw(9) << 100.0 * (1.0 - (b.bce - b.floor) / (d.bce - d.floor))
                      << "%\n" << std::setprecision(5);
            report[label] = Json{{"direct", stats_json(d)}, {"backed_up", stats_json(b)}};
        }
        if (!opt.json_out.empty()) {
            endgame_tool::write_json_atomic(opt.json_out, report);
            std::cout << "wrote " << opt.json_out << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_backup_probe: " << error.what() << "\n";
        return 1;
    }
}
