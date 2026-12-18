// Frozen-policy target A/B: identical games, positions and minibatches in both
// arms. Only historical-opponent games switch TD(lambda) to terminal MC.
// This is an offline pilot, not a replacement for the online training loop.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <torch/torch.h>
#include <nlohmann/json.hpp>
#include "engine/duel.h"
#include "engine/game_rules.h"
#include "engine/scoring.h"
#include "model/trainer.h"
#include "self_play/training_data.h"
#include "tools/pooled_inference.h"
#include "tools/versioned_nn_play_turn.h"

using G = Yams1v1;
using Json = nlohmann::json;
namespace fs = std::filesystem;

struct Options {
    std::string mode, data, parent, out, device = "cpu";
    std::vector<std::string> history;
    int games = 8000, workers = 12, verify = 16, steps = 1000, batch = 4096;
    uint64_t seed = 1810000000, batch_seed = 1820000000;
    double lr = 1e-5;
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

std::shared_ptr<ProYamsNet> load(const std::string& stem) {
    auto c = ModelTrainer::config_from_checkpoint(stem);
    require(c.game_variant == kGameVariant1v1 && c.output_activation == "sigmoid" &&
            is_compatible_tensor_layout<G>(c.tensor_version, c.input_size),
            "need a compatible versioned 1v1 probability checkpoint: " + stem);
    ModelTrainer t(c, torch::kCPU);
    t.load_weights(stem);
    return t.clone_for_inference(torch::kCPU);
}

template<class T> void write_array(const fs::path& path, const std::vector<T>& a) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(a.data()), a.size() * sizeof(T));
    f.close();
    require(bool(f), "cannot write " + path.string());
}

template<class T> std::vector<T> read_array(const fs::path& path, size_t n) {
    require(fs::file_size(path) == n * sizeof(T), "wrong data length: " + path.string());
    std::vector<T> a(n);
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(a.data()), a.size() * sizeof(T));
    require(bool(f), "cannot read " + path.string());
    return a;
}

void write_json(const fs::path& path, const Json& j) {
    std::ofstream f(path);
    f << j.dump(2) << '\n';
    f.close();
    require(bool(f), "cannot write " + path.string());
}

void generate(const Options& o) {
    require(o.games > 0 && o.games % (10 * o.history.size()) == 0,
            "games must balance the historical pool and both seats");
    require(!fs::exists(o.data), "refusing to overwrite data directory");
    fs::create_directories(o.data);
    auto parent = load(o.parent);
    parent->eval();
    std::vector<std::shared_ptr<ProYamsNet>> history;
    for (const auto& path : o.history) { history.push_back(load(path)); history.back()->eval(); }
    const int width = parent->config().input_size;
    const size_t n = static_cast<size_t>(o.games) * G::kTotalCells * 9 / 10;
    std::vector<float> states(n * width);
    std::vector<double> targets(n * 2);
    std::vector<int> margins(o.games);
    std::vector<Json> audits(std::min(o.verify, o.games));
    auto tables = std::make_unique<PrecomputedTables>();
    init_precomputed_tables(*tables);
    require(!tables->dp_tables.dp_t1.empty() && !tables->dp_tables.dp_t4.empty() &&
            !tables->dp_tables.dp_mid.empty() && !tables->dp_tables.dp_low.empty(),
            "real DP tables required");
    std::atomic<int> next{0}, completed{0}, verified{0};
    std::atomic<bool> abort{false};
    std::mutex mutex;
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    auto worker = [&] {
        try {
            torch::NoGradGuard ng;
            auto game = std::make_unique<GameInstanceT<G>>();
            std::vector<float> rows(static_cast<size_t>(kMaxAfterstateRequests) * G::kTensorSize);
            std::vector<float> values;
            std::vector<TrainingSampleT<G>> a(G::kTotalCells), b(G::kTotalCells);
            int i;
            while (!abort && (i = next.fetch_add(1)) < o.games) {
                const bool past = i % 5 == 0;
                const int excluded = past ? (i / 5) % 2 : -1;
                auto& opponent = *history[(i / 10) % history.size()];
                auto& g = *game;
                g.rng = RNG(o.seed + i);
                init_game<G>(g.state, g.ctx, g.rng);
                g.trajectory_length = 0;
                while (!is_terminal<G>(g.state.board)) {
                    const int player = g.state.board.current_player;
                    auto& model = player == excluded ? opponent : *parent;
                    const int count = versioned_turn_prepare<G>(g.state, g.ctx, *tables,
                                                               g.solver_buffers, rows.data());
                    require(count > 0, "unexpected empty request set");
                    endgame_tool::pooled_forward<G>(model, torch::kCPU, rows.data(), count,
                                                    model.config().input_size, values);
                    for (int j = 0; j < count; ++j) {
                        require(std::isfinite(values[j]) && values[j] >= 0 && values[j] <= 1,
                                "invalid model probability");
                        g.solver_buffers.evs[j] = values[j];
                    }
                    require(g.trajectory_length < G::kTotalCells, "trajectory overflow");
                    auto& step = g.trajectory[g.trajectory_length];
                    step.player = player;
                    step.is_exploratory = false;
                    step.pbrs_reward = 0;
                    bool first = true;
                    while (true) {
                        SolverConfig cfg;
                        cfg.compute_pre_roll_ev = first;
                        auto r = solver_resolve<G>(g.state, g.ctx, *tables, g.solver_buffers,
                                                   cfg, g.rng);
                        if (first) step.value = r.pre_roll_ev;
                        first = false;
                        require(std::isfinite(step.value) && step.value >= 0 && step.value <= 1,
                                "invalid pre-roll bootstrap");
                        require(!r.is_exploratory, "greedy pilot unexpectedly explored");
                        if (r.should_place) {
                            require(r.chosen_request_idx >= 0 && r.chosen_request_idx < count,
                                    "invalid chosen afterstate");
                            // Exactly the training worker's chosen-request tensor path.
                            generate_tensor_batch<G>(g.state.board, g.ctx, player,
                                &g.solver_buffers.requests[r.chosen_request_idx], 1,
                                *tables, step.tensor);
                            require(std::memcmp(step.tensor,
                                rows.data() + static_cast<size_t>(r.chosen_request_idx) * G::kTensorSize,
                                sizeof(step.tensor)) == 0, "chosen tensor changed during rerolls");
                            perform_placement<G>(g.state, g.ctx, r.placement.column,
                                                 r.placement.row, g.rng);
                            ++g.trajectory_length;
                            break;
                        }
                        require(can_reroll<G>(g.state, g.ctx), "illegal reroll");
                        perform_reroll<G>(g.state, r.hold_mask, g.rng);
                    }
                }
                require(g.trajectory_length == G::kTotalCells, "incomplete trajectory");
                margins[i] = g.final_duel_margin = compute_duel<G>(g.state.board, g.ctx);
                g.result = g.final_duel_margin > 0 ? 1.0 : g.final_duel_margin < 0 ? 0.0 : 0.5;
                int na = extract_training_samples<G>(g, TDMode::kTDLambda, .95, false, 4000,
                                                       false, a.data(), G::kTotalCells, excluded);
                int nb = extract_training_samples<G>(g, past ? TDMode::kMC : TDMode::kTDLambda,
                                                       .95, false, 4000, false, b.data(),
                                                       G::kTotalCells, excluded);
                require(na == nb && na == G::kTotalCells / (past ? 2 : 1), "sample count mismatch");
                const size_t offset = static_cast<size_t>(i) * G::kTotalCells -
                                      static_cast<size_t>((i + 4) / 5) * G::kTotalCells / 2;
                require(offset + na <= n, "sample offset overflow");
                for (int j = 0; j < na; ++j) {
                    require(std::memcmp(a[j].state, b[j].state, sizeof(a[j].state)) == 0,
                            "A/B positions differ");
                    require(past || a[j].target == b[j].target, "nonhistorical targets differ");
                    if (past) require(b[j].target == (excluded == 1 ? g.result : 1 - g.result),
                                      "historical MC target is not learner outcome");
                    std::memcpy(states.data() + (offset + j) * width, a[j].state, width * sizeof(float));
                    targets[2 * (offset + j)] = a[j].target;
                    targets[2 * (offset + j) + 1] = b[j].target;
                }
                if (i < o.verify) {
                    Json steps = Json::array();
                    for (int t = 0; t < g.trajectory_length; ++t)
                        steps.push_back({{"player", g.trajectory[t].player},
                                         {"pre_roll_value", g.trajectory[t].value}});
                    audits[i] = {{"game", i}, {"seed", o.seed + i}, {"excluded", excluded},
                        {"p0_result", g.result}, {"sample_offset", offset}, {"sample_count", na},
                        {"steps", steps}};
                    GameStateT<G> state;
                    GameContextT<G> ctx;
                    RNG rng(o.seed + i);
                    init_game<G>(state, ctx, rng);
                    SolverBuffers buffers{};
                    SolverConfig cfg;
                    while (!is_terminal<G>(state.board)) {
                        auto& model = state.board.current_player == excluded ? opponent : *parent;
                        versioned_nn_play_turn<G>(model, torch::kCPU, state, ctx, *tables,
                                                  buffers, rows, cfg, rng);
                    }
                    require(compute_duel<G>(state.board, ctx) == margins[i], "reference margin mismatch");
                    ++verified;
                }
                int done = ++completed;
                if (done % 512 == 0) {
                    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    std::lock_guard<std::mutex> lock(mutex);
                    std::cout << "generated " << done << '/' << o.games << " gps " << done / seconds << std::endl;
                }
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(mutex);
            if (error.empty()) error = e.what();
            abort = true;
        }
    };
    std::vector<std::thread> threads;
    for (int w = 0; w < o.workers; ++w) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    require(error.empty(), error);
    require(completed == o.games && verified == std::min(o.verify, o.games), "generation incomplete");
    write_array(fs::path(o.data) / "states.f32", states);
    write_array(fs::path(o.data) / "targets.f64", targets);
    write_array(fs::path(o.data) / "margins.i32", margins);
    write_json(fs::path(o.data) / "audits.json", audits);
    Json report = {{"complete", true}, {"format", "target_ab_1v1_v1_native_endian"},
        {"parent", o.parent}, {"history", o.history}, {"games", o.games}, {"samples", n},
        {"width", width}, {"seed_start", o.seed}, {"workers", o.workers},
        {"verified_reference_games", verified.load()}, {"historical_games", o.games / 5},
        {"td_lambda", .95}, {"exploration", false}, {"lucky_yams", true}, {"real_dp", true},
        {"target_columns", {"tdlambda", "mc_only_historical"}},
        {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()}};
    write_json(fs::path(o.data) / "manifest.json", report);
    std::cout << report.dump(2) << std::endl;
}

void train(const Options& o) {
    require(!fs::exists(o.out), "refusing to overwrite training output directory");
    std::ifstream f(fs::path(o.data) / "manifest.json");
    Json m; f >> m;
    require(m.at("complete") == true && m.at("format") == "target_ab_1v1_v1_native_endian",
            "incomplete or incompatible dataset");
    require(m.at("parent") == o.parent, "training parent differs from dataset");
    auto cfg = ModelTrainer::config_from_checkpoint(o.parent);
    require(cfg.input_size == m.at("width").get<int>() && cfg.output_activation == "sigmoid",
            "parent incompatible with dataset");
    cfg.learning_rate = o.lr;
    cfg.loss_function = "bce";
    const size_t n = m.at("samples").get<size_t>();
    require(n > 0 && n <= INT32_MAX, "invalid sample count");
    auto states = read_array<float>(fs::path(o.data) / "states.f32", n * cfg.input_size);
    auto targets = read_array<double>(fs::path(o.data) / "targets.f64", n * 2);
    for (float x : states) require(std::isfinite(x), "nonfinite feature");
    for (double x : targets) require(std::isfinite(x) && x >= 0 && x <= 1, "invalid target");
    torch::Device device(o.device);
    require(!device.is_cuda() || torch::cuda::is_available(), "CUDA unavailable");
    fs::create_directories(o.out);
    write_json(fs::path(o.out) / "training_protocol.json", {{"parent", o.parent},
        {"data", o.data}, {"steps", o.steps}, {"batch", o.batch}, {"batch_seed", o.batch_seed},
        {"learning_rate", o.lr}, {"device", o.device}, {"fresh_optimizer", true},
        {"checkpoint_steps", {250, o.steps}}, {"dataset_manifest", m}});
    std::vector<float> batch(static_cast<size_t>(o.batch) * cfg.input_size);
    std::vector<double> labels(o.batch);
    const std::vector<std::string> arms = {"tdlambda", "mc_historical"};
    Json arm_reports = Json::array();
    for (int arm = 0; arm < 2; ++arm) {
        torch::manual_seed(1830000000);
        ModelTrainer trainer(cfg, device);
        trainer.load_weights(o.parent);
        RNG rng(o.batch_seed); // Identical sample sequence in both arms.
        uint64_t sequence_hash = 1469598103934665603ULL;
        for (int step = 1; step <= o.steps; ++step) {
            for (int j = 0; j < o.batch; ++j) {
                const int idx = rng.uniform_int(0, static_cast<int>(n) - 1);
                sequence_hash = (sequence_hash ^ static_cast<uint64_t>(idx)) * 1099511628211ULL;
                std::memcpy(batch.data() + static_cast<size_t>(j) * cfg.input_size,
                            states.data() + static_cast<size_t>(idx) * cfg.input_size,
                            cfg.input_size * sizeof(float));
                labels[j] = targets[2 * static_cast<size_t>(idx) + arm];
            }
            trainer.train_step(batch.data(), labels.data(), o.batch);
            if (step % 250 == 0 || step == o.steps) {
                double loss = trainer.wait_until_step_complete();
                require(std::isfinite(loss), "nonfinite training loss");
                std::cout << arms[arm] << " step " << step << " loss " << loss << std::endl;
            }
            if (step == 250 || step == o.steps) {
                const std::string path = (fs::path(o.out) / (arms[arm] + "_" + std::to_string(step))).string();
                trainer.save_checkpoint(path, step, 0, 0);
            }
        }
        arm_reports.push_back({{"arm", arms[arm]}, {"sample_sequence_hash", sequence_hash}});
    }
    require(arm_reports[0]["sample_sequence_hash"] == arm_reports[1]["sample_sequence_hash"],
            "A/B sample sequences differ");
    write_json(fs::path(o.out) / "complete.json", {{"complete", true}, {"steps_per_arm", o.steps},
                                                {"arms", arm_reports}});
}

int main(int argc, char** argv) try {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { require(++i < argc, "missing value for " + a); return argv[i]; };
        if (a == "--mode") o.mode = next();
        else if (a == "--data") o.data = next();
        else if (a == "--parent") o.parent = next();
        else if (a == "--history") o.history.push_back(next());
        else if (a == "--out") o.out = next();
        else if (a == "--device") o.device = next();
        else if (a == "--games") o.games = std::stoi(next());
        else if (a == "--workers") o.workers = std::stoi(next());
        else if (a == "--verify-reference") o.verify = std::stoi(next());
        else if (a == "--steps") o.steps = std::stoi(next());
        else if (a == "--batch") o.batch = std::stoi(next());
        else if (a == "--seed") o.seed = std::stoull(next());
        else if (a == "--batch-seed") o.batch_seed = std::stoull(next());
        else if (a == "--lr") o.lr = std::stod(next());
        else throw std::runtime_error("unknown argument: " + a);
    }
    require(!o.data.empty() && !o.parent.empty() && o.workers > 0 && o.verify >= 0 &&
            o.steps > 0 && o.batch > 0 && std::isfinite(o.lr) && o.lr > 0, "invalid/missing options");
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    set_game_rules(GameRules{});
    if (o.mode == "generate") {
        require(!o.history.empty(), "need --history checkpoints");
        generate(o);
    } else if (o.mode == "train") {
        require(!o.out.empty(), "need --out directory");
        train(o);
    } else throw std::runtime_error("--mode must be generate or train");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "target_ab_1v1: " << e.what() << std::endl;
    return 1;
}
