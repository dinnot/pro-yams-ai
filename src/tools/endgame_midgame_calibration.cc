// ---------------------------------------------------------------------------
// endgame_midgame_calibration — value error past the exact frontier.
//
// Doc 22 §3.4: the propagation march ran 149 shells with no measurement outside
// D_1..D_7, on a statistic that could not tell "the backup corrected the value"
// from "the backup changed the value". It lost 14 ELO and we could not say
// where. This is the missing instrument.
//
// For a fixed set of positions at chosen horizons, play each out X times with
// the checkpoint's own policy and random dice. The empirical win rate estimates
// V^pi at that position; compare it to what the network predicted.
//
// WHAT THIS MEASURES, PRECISELY. V^pi, not V*. The network is trained by TD to
// predict its own play, so this asks "is it consistent with what actually
// happens when it plays", not "is it right". A network can be perfectly
// self-consistent and weak. Label these numbers *calibration*, never *error* --
// past D_8 there is no ground truth and pretending otherwise is how the last
// run wasted three hours.
//
// EACH CHECKPOINT ROLLS OUT WITH ITS OWN POLICY, so the targets differ between
// checkpoints. The positions are shared, which is what makes the comparison
// meaningful; the targets cannot be, because V^pi is a property of the policy.
//
// DEBIASING MATTERS AND MAE IS UNUSABLE HERE. With X rollouts the empirical
// p_hat carries binomial noise, and the three statistics behave differently:
//
//   BCE(p, p_hat)   unbiased -- linear in the target
//   KL              biased by +1/(2X); subtract it
//   MSE             biased by +p(1-p)/X; subtract p_hat(1-p_hat)/(X-1)
//   MAE             biased by ~sqrt(2 p(1-p) / (pi X)), which at X=2500 and
//                   p~0.5 is ~0.008 -- comparable to the errors being measured,
//                   and with no clean correction. Not reported.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <torch/torch.h>

#include "endgame/corpus.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusShard;
using endgame_tool::Json;

struct Options {
    std::vector<std::string> checkpoints;
    std::string baseline_config;
    std::string pool;
    std::string json_out;
    std::vector<int> horizons{12, 20, 30, 50, 80, 120};
    int positions_per_horizon = 200;
    int rollouts = 2500;
    int cohort = 1024;
    uint64_t seed = 20260808;
    bool lucky_yams = true;
    bool rule_choice_set = false;
};

void usage() {
    std::cout
        << "endgame_midgame_calibration — V^pi calibration past the exact frontier\n\n"
        << "Required:\n"
        << "  --checkpoint STEM         repeatable; each rolls out with its own policy\n"
        << "  --pool DIR                pool supplying the shared position set\n"
        << "  --lucky-yams | --no-lucky-yams\n\n"
        << "Options:\n"
        << "  --baseline-config PATH    default first-checkpoint-dir/config.yaml\n"
        << "  --horizons a,b,c          default 12,20,30,50,80,120\n"
        << "  --positions-per-horizon N default 200\n"
        << "  --rollouts N              per position, default 2500 (noise floor 1/(2X))\n"
        << "  --cohort N                rollouts in flight per forward, default 1024\n"
        << "  --seed N                  default 20260808\n"
        << "  --json-out PATH           machine-readable report\n\n"
        << "Cost is positions x rollouts x horizon placements. The default set is\n"
        << "~156M placements per checkpoint; at ~31k placements/s that is ~1.4h.\n";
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
        else if (arg == "--pool") opt.pool = next("--pool");
        else if (arg == "--horizons") {
            opt.horizons.clear();
            const std::string v = next("--horizons");
            size_t begin = 0;
            while (begin <= v.size()) {
                const size_t comma = v.find(',', begin);
                opt.horizons.push_back(std::stoi(
                    v.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin)));
                if (comma == std::string::npos) break;
                begin = comma + 1;
            }
        }
        else if (arg == "--positions-per-horizon") opt.positions_per_horizon = std::stoi(next("--positions-per-horizon"));
        else if (arg == "--rollouts") opt.rollouts = std::stoi(next("--rollouts"));
        else if (arg == "--cohort") opt.cohort = std::stoi(next("--cohort"));
        else if (arg == "--seed") opt.seed = std::stoull(next("--seed"));
        else if (arg == "--json-out") opt.json_out = next("--json-out");
        else if (arg == "--lucky-yams") { opt.lucky_yams = true; opt.rule_choice_set = true; }
        else if (arg == "--no-lucky-yams") { opt.lucky_yams = false; opt.rule_choice_set = true; }
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (opt.checkpoints.empty() || opt.pool.empty() || !opt.rule_choice_set) {
        throw std::runtime_error("--checkpoint, --pool and an explicit Lucky Yams rule are required");
    }
    if (opt.rollouts < 2 || opt.cohort < 1 || opt.positions_per_horizon < 1) {
        throw std::runtime_error("counts are out of range");
    }
    for (const int h : opt.horizons) {
        if (h < 1 || h >= Yams1v1::kTotalCells) throw std::runtime_error("horizon out of range");
    }
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.checkpoints.front()).parent_path() / "config.yaml").string();
    }
    return opt;
}

struct Position {
    BoardState board{};
    int8_t perspective_player = 0;
    int horizon = 0;
    double prediction = 0.0;
    uint64_t wins2 = 0;   // twice the win count, so a draw is 1 and stays integral
    uint64_t played = 0;
};

/// One rollout in flight. Cohorts step through the same turn together so each
/// forward covers hundreds of games instead of one -- a single rollout's turn is
/// a few dozen rows, which on a GPU is pure launch overhead.
struct Rollout {
    size_t position = 0;
    GameState state{};
    GameContext ctx{};
    SolverBuffers buffers{};
    RNG rng{0};
    bool active = false;
};

double binary_entropy(double y) {
    if (y <= 0.0 || y >= 1.0) return 0.0;
    return -(y * std::log(y) + (1.0 - y) * std::log1p(-y));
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

        // Shared position set. Same boards for every checkpoint -- the targets
        // cannot be shared (V^pi belongs to the policy) but the positions must
        // be, or the comparison is between different samples.
        const std::filesystem::path pool_dir(opt.pool);
        const Json manifest = endgame_tool::load_json(pool_dir / "pool_manifest.json");
        std::map<int, std::vector<Position>> by_horizon;
        {
            std::mt19937_64 pick(opt.seed);
            std::map<int, std::vector<Position>> candidates;
            for (const Json& shard : manifest.at("pool").at("shards")) {
                CorpusShard loaded = endgame::read_corpus_shard(
                    (pool_dir / shard.at("path").get<std::string>()).string(), {});
                for (const CorpusRecord& record : loaded.records) {
                    if (std::find(opt.horizons.begin(), opt.horizons.end(), record.horizon) ==
                        opt.horizons.end()) {
                        continue;
                    }
                    Position p;
                    p.board = record.board;
                    p.perspective_player = record.perspective_player;
                    p.horizon = record.horizon;
                    candidates[record.horizon].push_back(p);
                }
            }
            for (auto& [h, list] : candidates) {
                std::shuffle(list.begin(), list.end(), pick);
                list.resize(std::min(list.size(),
                                     static_cast<size_t>(opt.positions_per_horizon)));
                by_horizon[h] = std::move(list);
            }
        }
        std::vector<Position> positions;
        for (auto& [h, list] : by_horizon) {
            for (Position& p : list) positions.push_back(p);
        }
        if (positions.empty()) throw std::runtime_error("no positions at those horizons");
        uint64_t placements = 0;
        for (const Position& p : positions) placements += static_cast<uint64_t>(p.horizon);
        placements *= static_cast<uint64_t>(opt.rollouts);
        std::cout << positions.size() << " positions across " << by_horizon.size()
                  << " horizons, " << opt.rollouts << " rollouts each\n"
                  << "  ~" << (placements / 1000000) << "M placements per checkpoint\n"
                  << std::flush;

        Json report;
        report["tool"] = "endgame_midgame_calibration";
        report["git"] = endgame_tool::git_identity();
        report["pool"] = std::filesystem::absolute(pool_dir).string();
        report["rollouts"] = opt.rollouts;
        report["positions_per_horizon"] = opt.positions_per_horizon;
        report["measures"] = "V^pi calibration, not accuracy against V*";
        report["checkpoints"] = Json::array();

        for (const std::string& stem : opt.checkpoints) {
            ModelTrainer holder(cfg, device);
            holder.load_weights(stem);
            ProYamsNet& model = holder.model_mut();
            model.eval();
            torch::NoGradGuard no_grad;

            std::vector<Position> live = positions;
            // Predictions first: one batched forward over the whole set.
            {
                std::vector<float> rows(live.size() * static_cast<size_t>(Yams1v1::kTensorSize));
                for (size_t i = 0; i < live.size(); ++i) {
                    GameContext ctx;
                    rebuild_context_from_board<Yams1v1>(live[i].board, ctx);
                    std::array<float, Yams1v1::kTensorSize> full{};
                    generate_tensor<Yams1v1>(live[i].board, ctx, live[i].perspective_player,
                                             tables, full.data());
                    std::memcpy(rows.data() + i * Yams1v1::kTensorSize, full.data(),
                                Yams1v1::kTensorSize * sizeof(float));
                }
                auto t = torch::from_blob(rows.data(),
                                          {static_cast<long>(live.size()), Yams1v1::kTensorSize},
                                          torch::kFloat32);
                if (cfg.input_size < Yams1v1::kTensorSize) t = t.slice(1, 0, cfg.input_size).contiguous();
                auto out = model.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
                for (size_t i = 0; i < live.size(); ++i) live[i].prediction = out.data_ptr<float>()[i];
            }

            // Rollouts, cohorted. Slots are refilled as games finish so the
            // batch stays full to the end rather than draining.
            const uint64_t total_rollouts =
                static_cast<uint64_t>(live.size()) * static_cast<uint64_t>(opt.rollouts);
            std::vector<Rollout> slots(static_cast<size_t>(opt.cohort));
            size_t next_position = 0;
            int next_rollout = 0;
            uint64_t finished = 0;
            SolverConfig greedy;
            std::vector<float> pooled(static_cast<size_t>(opt.cohort) *
                                      kMaxAfterstateRequests * Yams1v1::kTensorSize);
            std::vector<int> offsets(opt.cohort), rows_n(opt.cohort);
            std::vector<double> values;
            uint64_t rng_counter = 0;
            const auto started = std::chrono::steady_clock::now();

            auto refill = [&](Rollout& slot) {
                while (next_position < live.size()) {
                    if (next_rollout >= opt.rollouts) { ++next_position; next_rollout = 0; continue; }
                    slot.position = next_position;
                    ++next_rollout;
                    slot.state = GameState{};
                    slot.state.board = live[next_position].board;
                    rebuild_context_from_board<Yams1v1>(slot.state.board, slot.ctx);
                    slot.rng = RNG(opt.seed ^ (0x9e3779b97f4a7c15ULL * ++rng_counter));
                    start_turn<Yams1v1>(slot.state, slot.rng);
                    slot.active = true;
                    return true;
                }
                slot.active = false;
                return false;
            };
            for (Rollout& slot : slots) refill(slot);

            while (true) {
                int total_rows = 0, active = 0;
                for (int i = 0; i < opt.cohort; ++i) {
                    Rollout& slot = slots[static_cast<size_t>(i)];
                    rows_n[i] = 0;
                    if (!slot.active) continue;
                    ++active;
                    offsets[i] = total_rows;
                    const int n = versioned_turn_prepare<Yams1v1>(
                        slot.state, slot.ctx, tables, slot.buffers,
                        pooled.data() + static_cast<size_t>(total_rows) * Yams1v1::kTensorSize);
                    rows_n[i] = n;
                    total_rows += n;
                }
                if (active == 0) break;

                values.resize(static_cast<size_t>(total_rows));
                if (total_rows > 0) {
                    auto t = torch::from_blob(pooled.data(), {total_rows, Yams1v1::kTensorSize},
                                              torch::kFloat32);
                    if (cfg.input_size < Yams1v1::kTensorSize) t = t.slice(1, 0, cfg.input_size).contiguous();
                    auto out = model.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
                    for (int i = 0; i < total_rows; ++i) values[static_cast<size_t>(i)] = out.data_ptr<float>()[i];
                }

                for (int i = 0; i < opt.cohort; ++i) {
                    Rollout& slot = slots[static_cast<size_t>(i)];
                    if (!slot.active) continue;
                    for (int j = 0; j < rows_n[i]; ++j) {
                        slot.buffers.evs[j] = values[static_cast<size_t>(offsets[i] + j)];
                    }
                    versioned_turn_finish<Yams1v1>(slot.state, slot.ctx, tables, slot.buffers,
                                                    greedy, slot.rng);
                    if (is_terminal<Yams1v1>(slot.state.board)) {
                        const int duel = get_game_result<Yams1v1>(slot.state, slot.ctx);
                        // compute_duel is from player 0's perspective.
                        const int p0 = (duel > 0) ? 2 : (duel < 0) ? 0 : 1;
                        Position& pos = live[slot.position];
                        pos.wins2 += (pos.perspective_player == 0) ? p0 : (2 - p0);
                        ++pos.played;
                        ++finished;
                        if (finished % 200000 == 0) {
                            std::cout << "  " << (100.0 * finished / total_rollouts)
                                      << "%\r" << std::flush;
                        }
                        refill(slot);
                    }
                }
            }
            std::cout << "  done in "
                      << std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - started).count() / 60.0
                      << " min\n" << std::flush;

            // Aggregate per horizon with the corrections that matter.
            const double x = static_cast<double>(opt.rollouts);
            std::map<int, std::vector<const Position*>> grouped;
            for (const Position& p : live) grouped[p.horizon].push_back(&p);
            Json per_horizon = Json::object();
            std::cout << "\n" << std::setw(24) << std::filesystem::path(stem).filename().string()
                      << std::setw(8) << "n" << std::setw(12) << "RMSE*"
                      << std::setw(12) << "KL*" << std::setw(12) << "mean p_hat" << "\n";
            std::cout << std::fixed << std::setprecision(5);
            for (const auto& [h, list] : grouped) {
                double mse = 0.0, kl = 0.0, mean_p = 0.0;
                for (const Position* p : list) {
                    const double phat = static_cast<double>(p->wins2) / (2.0 * static_cast<double>(p->played));
                    const double pred = std::clamp(p->prediction, 1e-7, 1.0 - 1e-7);
                    // Subtract the sampling variance rather than reporting it as error.
                    mse += (pred - phat) * (pred - phat) - phat * (1.0 - phat) / (x - 1.0);
                    kl += (-phat * std::log(pred) - (1.0 - phat) * std::log1p(-pred))
                          - binary_entropy(phat) - 1.0 / (2.0 * x);
                    mean_p += phat;
                }
                const double n = static_cast<double>(list.size());
                per_horizon[std::to_string(h)] =
                    Json{{"positions", list.size()},
                         {"debiased_mse", mse / n},
                         {"debiased_rmse", std::sqrt(std::max(0.0, mse / n))},
                         {"debiased_kl", kl / n},
                         {"mean_empirical_winrate", mean_p / n}};
                std::cout << std::setw(24) << ("D_" + std::to_string(h))
                          << std::setw(8) << list.size()
                          << std::setw(12) << std::sqrt(std::max(0.0, mse / n))
                          << std::setw(12) << (kl / n)
                          << std::setw(12) << (mean_p / n) << "\n";
            }
            report["checkpoints"].push_back(Json{{"checkpoint", stem},
                                                  {"by_horizon", std::move(per_horizon)}});
            if (!opt.json_out.empty()) endgame_tool::write_json_atomic(opt.json_out, report);
        }

        std::cout << "\n* debiased: MSE by p(1-p)/X, KL by 1/(2X). MAE is not reported --\n"
                     "  its bias is ~0.008 at X=2500 and has no clean correction.\n";
        if (!opt.json_out.empty()) std::cout << "wrote " << opt.json_out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_midgame_calibration: " << error.what() << "\n";
        return 1;
    }
}
