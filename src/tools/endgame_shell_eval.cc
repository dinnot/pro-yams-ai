// ---------------------------------------------------------------------------
// endgame_shell_eval — per-shell accuracy against exact V*, for many checkpoints.
//
// The march's strength curve is V-shaped: parity at D_7, -27 ELO by D_27,
// recovering to -8 by D_87, drifting to -14 by D_155. One explanation is that
// training shell k does not add accuracy so much as MOVE it -- each shell's
// fitting degrades the estimate at other horizons, so the tournament is reading
// a redistribution rather than a gain or loss.
//
// Shells 1..7 have exact labels, so that half of the claim is directly
// measurable: score every checkpoint on the same exact records and watch what
// the march did to the endgame it started from. If endgame accuracy decays
// monotonically as the march proceeds, retention was not holding and the
// mechanism is confirmed for the region we can see.
//
// Deliberately evaluation-only: forwards over stored positions, no backups, no
// training, so a whole ladder costs seconds.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "endgame/corpus.h"
#include "endgame/decided_bound.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusShard;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::vector<std::string> checkpoints;
    std::string baseline_config;
    // Repeatable: the exact D_8 records live in the K=8 batches, not in the
    // K=7 pool, so scoring D_8 -- the one horizon trained purely on backed-up
    // labels, and therefore the only honest test of the backup target -- means
    // merging pools the way endgame_sweep does.
    std::vector<std::string> pools;
    std::string json_out;
    int max_per_shell = 20000;
    int max_horizon = 8;
    bool lucky_yams = true;
    bool rule_choice_set = false;
};

void usage() {
    std::cout
        << "endgame_shell_eval — per-shell KL against exact V*, many checkpoints\n"
        << "  (table shows mean KL(V* || p); MAE is kept in --json-out)\n\n"
        << "Required:\n"
        << "  --checkpoint STEM      repeatable; evaluated in the order given\n"
        << "  --pool DIR             pool holding exact records; REPEATABLE --\n"
        << "                         pass the K=8 batches too to score D_8\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH default first-checkpoint-dir/config.yaml\n"
        << "  --max-per-shell N      positions per shell, default 20000\n"
        << "  --max-horizon K        deepest shell with exact labels, default 8\n"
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
        if (arg == "--checkpoint") {
            opt.checkpoints.push_back(endgame_tool::normalize_checkpoint_stem(next("--checkpoint")));
        }
        else if (arg == "--baseline-config") opt.baseline_config = next("--baseline-config");
        else if (arg == "--pool") opt.pools.push_back(next("--pool"));
        else if (arg == "--max-per-shell") opt.max_per_shell = std::stoi(next("--max-per-shell"));
        else if (arg == "--max-horizon") opt.max_horizon = std::stoi(next("--max-horizon"));
        else if (arg == "--json-out") opt.json_out = next("--json-out");
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_choice_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_choice_set = true; }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (opt.checkpoints.empty() || opt.pools.empty() || !opt.rule_choice_set) {
        throw std::runtime_error("--checkpoint, --pool and an explicit Lucky Yams rule are required");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoints.front()).parent_path() / "config.yaml").string();
    }
    return opt;
}

struct Shell {
    std::vector<float> states;      // input rows, packed
    std::vector<double> targets;    // exact V*
    std::vector<uint8_t> decided;
    size_t count = 0;
};

// KL(y || p) for a Bernoulli, the natural divergence between a true win
// probability and a predicted one. It is exactly 0 when p == y, so against
// exact V* targets the floor is a real zero -- unlike BCE, whose floor is the
// target's own entropy H(y) and therefore moves with corpus composition.
//
// MAE is the wrong functional for this question in a second way too: it is
// linear in the error, so it treats being wrong by 0.01 near p=0.5 the same as
// near p=0.99, when only the latter reliably flips a decision.
double bernoulli_kl(double y, double p) {
    // Saturated targets are the common case here (88.9% of D_1 is 0 or 1),
    // and for those KL reduces to -log(1-p) or -log(p), which diverges if the
    // network is confidently wrong. Clamp so one bad row cannot swamp a mean.
    constexpr double kEps = 1e-6;
    p = std::clamp(p, kEps, 1.0 - kEps);
    y = std::clamp(y, 0.0, 1.0);
    double kl = 0.0;
    if (y > 0.0)   kl += y * std::log(y / p);
    if (y < 1.0)   kl += (1.0 - y) * std::log((1.0 - y) / (1.0 - p));
    return kl;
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

        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.checkpoints.front());
        if (!ModelTrainer::checkpoint_has_output_activation(opt.checkpoints.front())) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config).output_activation;
        }
        const torch::Device device =
            torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        std::map<int, Shell> shells;
        std::map<int, size_t> seen;
        std::vector<std::pair<std::filesystem::path, Json>> shard_list;
        // Per-horizon stride, derived from the manifests' own counts rather
        // than fixed. A fixed stride throws away records at horizons that hold
        // FEWER than --max-per-shell, which is exactly the case for D_8 -- the
        // one column that tests the backup -- and needlessly widens its error
        // bars. Counts are of all records, not just exact ones, so the stride
        // is a slight over-estimate and the shell simply fills short.
        std::map<int, size_t> available;
        for (const std::string& dir : opt.pools) {
            const std::filesystem::path pool_dir(dir);
            const Json manifest = endgame_tool::load_json(pool_dir / "pool_manifest.json");
            for (const Json& shard : manifest.at("pool").at("shards")) {
                shard_list.emplace_back(pool_dir, shard);
            }
            for (const auto& [k, v] : manifest.at("pool").at("counts").at("by_horizon").items()) {
                available[std::stoi(k)] += v.get<size_t>();
            }
        }
        std::map<int, size_t> stride;
        for (const auto& [h, n] : available) {
            stride[h] = std::max<size_t>(
                1, n / std::max(1, opt.max_per_shell));
        }
        for (const auto& [pool_dir, shard] : shard_list) {
            CorpusShard loaded = endgame::read_corpus_shard(
                (pool_dir / shard.at("path").get<std::string>()).string(), {});
            for (const CorpusRecord& record : loaded.records) {
                if (record.target_kind != TargetKind::kExact) continue;
                if (record.horizon < 1 || record.horizon > opt.max_horizon) continue;
                Shell& shell = shells[record.horizon];
                if (shell.count >= static_cast<size_t>(opt.max_per_shell)) continue;
                // Stride rather than take-the-first, so a capped shell is a
                // spread of the pool.
                if (seen[record.horizon]++ % stride[record.horizon] != 0) continue;
                GameContext ctx;
                rebuild_context_from_board<Yams1v1>(record.board, ctx);
                std::array<float, Yams1v1::kTensorSize> full{};
                generate_tensor<Yams1v1>(record.board, ctx, record.perspective_player,
                                         tables, full.data());
                shell.states.insert(shell.states.end(), full.begin(),
                                    full.begin() + cfg.input_size);
                shell.targets.push_back(record.target);
                shell.decided.push_back(
                    endgame_decided_bound<Yams1v1>(record.board) != EndgameDecision::kUndecided);
                ++shell.count;
            }
        }
        for (const auto& [h, s] : shells) {
            std::cout << "  D_" << h << ": " << s.count << " exact positions\n";
        }

        Json report;
        report["tool"] = "endgame_shell_eval";
        {
            Json pool_list = Json::array();
            for (const std::string& d : opt.pools) {
                pool_list.push_back(std::filesystem::absolute(d).string());
            }
            report["pools"] = std::move(pool_list);
        }
        report["checkpoints"] = Json::array();

        std::cout << "\n" << std::setw(26) << "checkpoint";
        for (const auto& [h, s] : shells) std::cout << std::setw(9) << ("D_" + std::to_string(h));
        std::cout << std::setw(10) << "mean" << "\n";
        std::cout << std::fixed << std::setprecision(5);

        torch::NoGradGuard no_grad;
        for (const std::string& stem : opt.checkpoints) {
            ModelTrainer holder(cfg, device);
            holder.load_weights(stem);
            ProYamsNet& model = holder.model_mut();
            model.eval();

            Json entry;
            entry["checkpoint"] = stem;
            Json by_shell = Json::object();
            double sum = 0.0;
            int n_shells = 0;
            std::cout << std::setw(26) << std::filesystem::path(stem).filename().string();
            for (const auto& [h, shell] : shells) {
                auto input = torch::from_blob(
                    const_cast<float*>(shell.states.data()),
                    {static_cast<long>(shell.count), cfg.input_size}, torch::kFloat32);
                auto out = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
                const float* p = out.data_ptr<float>();
                double mae = 0.0, mae_dec = 0.0, mae_und = 0.0;
                double kl = 0.0, kl_dec = 0.0, kl_und = 0.0;
                size_t n_dec = 0, n_und = 0;
                for (size_t i = 0; i < shell.count; ++i) {
                    const double e = std::abs(static_cast<double>(p[i]) - shell.targets[i]);
                    const double d = bernoulli_kl(shell.targets[i], p[i]);
                    mae += e;
                    kl += d;
                    if (shell.decided[i]) { mae_dec += e; kl_dec += d; ++n_dec; }
                    else                  { mae_und += e; kl_und += d; ++n_und; }
                }
                mae /= static_cast<double>(shell.count);
                kl  /= static_cast<double>(shell.count);
                by_shell[std::to_string(h)] = Json{
                    {"kl", kl},
                    {"kl_decided", n_dec ? kl_dec / static_cast<double>(n_dec) : 0.0},
                    {"kl_undecided", n_und ? kl_und / static_cast<double>(n_und) : 0.0},
                    {"mae", mae},
                    {"mae_decided", n_dec ? mae_dec / static_cast<double>(n_dec) : 0.0},
                    {"mae_undecided", n_und ? mae_und / static_cast<double>(n_und) : 0.0},
                    {"count", shell.count}};
                sum += kl;
                ++n_shells;
                std::cout << std::setw(9) << kl;
            }
            std::cout << std::setw(10) << (sum / n_shells) << "\n" << std::flush;
            entry["by_shell"] = std::move(by_shell);
            entry["mean_kl"] = sum / n_shells;
            report["checkpoints"].push_back(std::move(entry));
        }

        if (!opt.json_out.empty()) {
            endgame_tool::write_json_atomic(opt.json_out, report);
            std::cout << "\nwrote " << opt.json_out << "\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_shell_eval: " << error.what() << "\n";
        return 1;
    }
}
