#include "tools/source_action_tape_1v1.h"
// Evaluate captured, reachable midgame alternatives with frozen-policy terminal
// continuations. Each root is reconstructed from its original game seed first.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>
#include <torch/torch.h>
#include <nlohmann/json.hpp>
#ifdef PRO_YAMS_CUDA_STREAMS
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "engine/game_rules.h"
#include "engine/scoring.h"
#include "model/trainer.h"
#include "tools/pooled_inference.h"
#include "tools/versioned_nn_play_turn.h"

using G = Yams1v1;
using Json = nlohmann::json;

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

struct Action { int column, row, score, request; };
struct Root {
    GameStateT<G> state{};
    GameContextT<G> ctx{};
    uint64_t game_seed;
    std::vector<Action> actions;
    int native = -1;
};

#ifdef TURN_COUPLED_ROLLOUT
// Each logical turn gets the same dice stream in every alternative branch.
// The engine has already rolled incidental next-turn dice during placement;
// replace them before any solver observes them, then continue from the same
// five consumed draws. Reroll-count differences cannot drift subsequent turns.
// This is a separately built experiment, not a change to the locked generator.
void align_next_turn(GameStateT<G>& state, RNG& rng, uint64_t trial_seed) {
    if (is_terminal<G>(state.board)) return;
    rng = RNG(trial_seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(state.board.cells_filled));
    start_turn<G>(state, rng);
}
#endif

Root load_root(const Json& j) {
    Root r;
    r.game_seed = j.at("game_seed").get<uint64_t>();
    require(j.at("cells").size() == 2 && j.at("coefficients").size() == 6 &&
            j.at("dice").size() == 5, "invalid root dimensions");
    int filled = 0;
    for (int p = 0; p < 2; ++p) {
        require(j.at("cells")[p].size() == 6, "invalid columns");
        for (int c = 0; c < 6; ++c) {
            require(j.at("cells")[p][c].size() == 13, "invalid rows");
            for (int row = 0; row < 13; ++row) {
                const int v = j.at("cells")[p][c][row];
                require(v >= -1 && v <= 100, "invalid cell value");
                r.state.board.cells[p][c][row] = v;
                filled += v != -1;
            }
        }
    }
    std::vector<int> coefficients;
    for (int c = 0; c < 6; ++c) {
        int v = j.at("coefficients")[c];
        coefficients.push_back(v);
        r.state.board.coefficients[c] = v;
    }
    std::sort(coefficients.begin(), coefficients.end());
    require(coefficients == std::vector<int>({8,10,12,14,16,18}), "invalid coefficients");
    int player = j.at("current_player");
    require(player == 0 || player == 1, "invalid player");
    r.state.board.current_player = player;
    require(filled == j.at("cells_filled").get<int>() && filled >= 32 && filled <= 124,
            "invalid midgame filled count");
    r.state.board.cells_filled = filled;
    require(j.at("rolls_left") == 0, "pilot requires final-roll decisions");
    r.state.rolls_left = 0;
    for (int d = 0; d < 5; ++d) {
        int v = j.at("dice")[d];
        require(v >= 1 && v <= 6, "invalid dice");
        r.state.dice[d] = v;
    }
    rebuild_context_from_board<G>(r.state.board, r.ctx);
    for (const auto& a : j.at("alternatives")) {
        Action action{a.at("column"), a.at("row"), a.at("score"), a.at("request_index")};
        require(action.column >= 0 && action.column < 6 && action.row >= 0 && action.row < 13,
                "invalid action coordinates");
        bool legal = false;
        const auto& placements = r.ctx.legal_no_turbo[player];
        for (int p = 0; p < placements.count; ++p)
            if (placements.placements[p].column == action.column &&
                placements.placements[p].row == action.row) legal = true;
        require(legal, "saved alternative is not currently legal");
        require(calculate_score<G>(action.row, r.state.dice, player, action.column,
                                    r.state.board, r.ctx) == action.score, "saved score mismatch");
        if (action.request == j.at("native_request").get<int>() && r.native < 0)
            r.native = r.actions.size();
        r.actions.push_back(action);
    }
    require(r.native >= 0 && r.actions.size() >= 2, "need native and alternative actions");
    return r;
}

void reconstruct_source(Root& root, ProYamsNet& model, const PrecomputedTables& tables) {
    GameStateT<G> state;
    GameContextT<G> ctx;
    RNG rng(root.game_seed);
    init_game<G>(state, ctx, rng);
    SolverBuffers buffers{};
    SolverConfig greedy;
    std::vector<float> rows(static_cast<size_t>(kMaxAfterstateRequests) * G::kTensorSize), values;
    while (state.board.cells_filled < root.state.board.cells_filled)
        versioned_nn_play_turn<G>(model, torch::kCPU, state, ctx, tables, buffers, rows, greedy, rng);
    require(state.board.current_player == root.state.board.current_player &&
        std::memcmp(state.board.cells, root.state.board.cells, sizeof(state.board.cells)) == 0 &&
        std::memcmp(state.board.coefficients, root.state.board.coefficients, sizeof(state.board.coefficients)) == 0,
        "saved board does not match original Sweep-v1 game");
    const int count = versioned_turn_prepare<G>(state, ctx, tables, buffers, rows.data());
    require(count > 0, "source turn has no requests");
    endgame_tool::pooled_forward<G>(model, torch::kCPU, rows.data(), count,
                                    model.config().input_size, values);
    for (int i = 0; i < count; ++i) buffers.evs[i] = values[i];
    while (state.rolls_left > 0) {
        const auto result = solver_resolve<G>(state, ctx, tables, buffers, greedy, rng);
        require(!result.should_place && can_reroll<G>(state, ctx), "source policy never reaches saved final roll");
        perform_reroll<G>(state, result.hold_mask, rng);
    }
    require(std::memcmp(state.dice, root.state.dice, sizeof(state.dice)) == 0, "saved dice mismatch");
    const auto native = solver_resolve<G>(state, ctx, tables, buffers, greedy, rng);
    const auto& action = root.actions[root.native];
    require(native.should_place && native.placement.column == action.column &&
            native.placement.row == action.row && native.score == action.score,
            "saved native action is not the actual policy choice");
    // Preserve the original incremental legal-cache ordering, including ties.
    root.ctx = ctx;
}

// Conditional on the board before a fresh turn, the exact turn DP computes
// E[NN(selected afterstate)] under this frozen greedy policy. Therefore the
// realized-minus-expected difference has mean zero, even with an imperfect NN.
// Subtract its root-player-perspective sum from the REAL terminal outcome.
// The forced initial branch action is conditioned on, so is not corrected.
double resolve_controlled_turn(GameStateT<G>& state, GameContextT<G>& ctx,
                              const PrecomputedTables& tables, SolverBuffers& buffers,
                              RNG& rng, int root_player) {
    const int actor = state.board.current_player;
    require(state.rolls_left == 2, "control variate must start at a fresh turn");
    const int count = buffers.request_count;
    require(count > 0, "control-variate turn has no requests");
    const double expected = solver_compute_pre_roll_ev<G>(state.board, ctx, tables, buffers);
    require(std::isfinite(expected) && expected >= -1e-9 && expected <= 1+1e-9,
            "invalid expected control value");
    SolverConfig greedy;
    while (true) {
        const auto result = solver_resolve<G>(state, ctx, tables, buffers, greedy, rng);
        if (result.should_place) {
            require(result.chosen_request_idx >= 0 && result.chosen_request_idx < count,
                    "invalid control-variate chosen request");
            const double realized = buffers.evs[result.chosen_request_idx];
            require(std::isfinite(realized) && realized >= 0 && realized <= 1,
                    "invalid realized control value");
            perform_placement<G>(state, ctx, result.placement.column, result.placement.row, rng);
            return (actor == root_player ? 1 : -1) * (realized - expected);
        }
        require(can_reroll<G>(state, ctx), "control-variate illegal reroll");
        perform_reroll<G>(state, result.hold_mask, rng);
    }
}

void reconstruct_taped_source(Root& root,const Json& source,const PrecomputedTables& tables) {
    require(source.at("source_action_tape_format")=="v1: hold mask 0..31; placement 128+13*column+row","unknown source tape");
    GameStateT<G> state{};GameContextT<G> ctx{};
    replay_source_action_tape(root.game_seed,source.at("source_action_tape").get<std::vector<int>>(),state,ctx);
    require(state.board.current_player==root.state.board.current_player && state.board.cells_filled==root.state.board.cells_filled &&
        state.rolls_left==root.state.rolls_left && std::memcmp(state.dice,root.state.dice,sizeof(state.dice))==0 &&
        std::memcmp(state.board.cells,root.state.board.cells,sizeof(state.board.cells))==0 &&
        std::memcmp(state.board.coefficients,root.state.board.coefficients,sizeof(state.board.coefficients))==0,
        "source tape does not reconstruct saved decision");
    // Captured request indices were prepared once at the start of the turn,
    // before either reroll. Rebuild that request map including Turbo, while
    // retaining the verified final-roll state for continuation.
    auto request_state=state;request_state.rolls_left=2;
    SolverBuffers buffers{};solver_get_requests<G>(request_state,ctx,tables,buffers);
    for(const auto& a:root.actions) {
        require(a.request>=0 && a.request<buffers.request_count,"saved request index outside reconstructed requests");
        const auto& request=buffers.requests[a.request];
        require(request.placement.column==a.column && request.placement.row==a.row && request.score==a.score,"source request ordering differs");
    }
    root.ctx=ctx;
}

int main(int argc, char** argv) try {
    std::string positions, parent, output, device_name = "cpu";
    int rollouts = 256, workers = 12, cohort = 1, max_batch = 4096;
    uint64_t seed = 2110000000;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { require(++i < argc, "missing value for " + a); return argv[i]; };
        if (a == "--positions") positions = next();
        else if (a == "--parent") parent = next();
        else if (a == "--out") output = next();
        else if (a == "--rollouts") rollouts = std::stoi(next());
        else if (a == "--workers") workers = std::stoi(next());
        else if (a == "--device") device_name = next();
        else if (a == "--cohort") cohort = std::stoi(next());
        else if (a == "--max-batch") max_batch = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
        else throw std::runtime_error("unknown argument: " + a);
    }
    require(!positions.empty() && !parent.empty() && !output.empty() && rollouts > 1 && workers > 0 &&
            cohort > 0 && max_batch > 0,
            "need positions, parent, out, positive workers and at least two rollouts");
    require(!std::filesystem::exists(output) && !std::filesystem::exists(output + ".samples.csv") &&
            !std::filesystem::exists(output + ".afterstates.f32"),
            "refusing to overwrite output");
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    torch::NoGradGuard ng;
    torch::Device device(device_name);
    require(device.is_cpu() || device.is_cuda(), "device must be CPU or CUDA");
    require(!device.is_cuda() || torch::cuda::is_available(), "CUDA unavailable");
    set_game_rules(GameRules{});
    auto cfg = ModelTrainer::config_from_checkpoint(parent);
    require(cfg.game_variant == kGameVariant1v1 && cfg.output_activation == "sigmoid" &&
            is_compatible_tensor_layout<G>(cfg.tensor_version, cfg.input_size), "invalid parent model");
    ModelTrainer trainer(cfg, torch::kCPU);
    trainer.load_weights(parent);
    auto model = trainer.clone_for_inference(torch::kCPU);
    model->eval();
    // Source reconstruction and saved feature checks retain their original CPU
    // policy. Continuations can use a separately identified batched GPU policy.
    auto continuation_model = device.is_cpu() ? model : trainer.clone_for_inference(device);
    continuation_model->eval();
    // Two FP32 implementations can round in opposite directions. Use an FP64
    // reference for rare disagreements, keeping a 1e-4 bound on the
    // continuation prediction's error. CPU FP32 is a comparison path, not an
    // exact oracle; its own rounding must not reject a more accurate result.
    std::shared_ptr<ProYamsNet> precision_reference;
    if (device.is_cuda() || cohort != 1) {
        precision_reference = trainer.clone_for_inference(torch::kCPU);
        precision_reference->to(torch::kFloat64);
        precision_reference->eval();
    }
    auto tables = std::make_unique<PrecomputedTables>();
    init_precomputed_tables(*tables);
    require(!tables->dp_tables.dp_t1.empty() && !tables->dp_tables.dp_t4.empty() &&
            !tables->dp_tables.dp_mid.empty() && !tables->dp_tables.dp_low.empty(), "real DP required");
    std::ifstream input(positions);
    Json source; input >> source;
    require(source.is_array() && !source.empty(), "empty positions");
    std::vector<Root> roots;
    for (const auto& j : source) {
        roots.push_back(load_root(j));
        reconstruct_taped_source(roots.back(),j,*tables);
    }
    // Keep the exact actor-perspective candidate tensors for the subsequent
    // learning phase. Rows follow the report's root/action order, at the
    // original model width, without introducing newer input features.
    std::ofstream features(output + ".afterstates.f32", std::ios::binary);
    std::vector<float> feature(G::kTensorSize);
    std::vector<float> prediction;
    size_t feature_rows = 0;
    double max_feature_error = 0;
    for (size_t ri = 0; ri < roots.size(); ++ri) {
        const auto& root = roots[ri];
        for (size_t ai = 0; ai < root.actions.size(); ++ai) {
            const auto& action = root.actions[ai];
            AfterstateRequest request{{static_cast<int8_t>(action.column), static_cast<int8_t>(action.row)},
                                       static_cast<int8_t>(action.score)};
            generate_tensor_batch<G>(root.state.board, root.ctx, root.state.board.current_player,
                                     &request, 1, *tables, feature.data());
            endgame_tool::pooled_forward<G>(*model, torch::kCPU, feature.data(), 1,
                                            cfg.input_size, prediction);
            double delta = std::abs(prediction[0] - source[ri]["alternatives"][ai]["nn_value"].get<double>());
            max_feature_error = std::max(max_feature_error, delta);
            require(delta <= 1e-5, "saved afterstate does not reproduce recorded NN value");
            features.write(reinterpret_cast<const char*>(feature.data()), cfg.input_size * sizeof(float));
            ++feature_rows;
        }
    }
    features.close();
    require(bool(features), "cannot write branch afterstate tensors");
    require(seed <= UINT64_MAX - roots.size() * static_cast<uint64_t>(rollouts), "seed overflow");
    struct Job { int root, action, trial; };
    std::vector<Job> jobs;
    std::vector<size_t> offsets;
    for (size_t r = 0; r < roots.size(); ++r) {
        offsets.push_back(jobs.size());
        for (size_t a = 0; a < roots[r].actions.size(); ++a)
            for (int t = 0; t < rollouts; ++t) jobs.push_back({static_cast<int>(r), static_cast<int>(a), t});
    }
    std::vector<int8_t> scores(jobs.size(), -1); // Twice terminal score: 0, 1, 2.
    std::vector<double> controls(jobs.size());
    std::atomic<size_t> next{0}, completed{0};
    std::atomic<int> reference_verified{0};
    std::atomic<int> reference_mismatches{0};
    std::atomic<int> reference_value_turns{0};
    std::atomic<bool> abort{false};
    std::mutex mutex;
    std::string error;
    double max_reference_value_error = 0;
    Json precision_checks = Json::array();
    const auto start = std::chrono::steady_clock::now();
    auto worker = [&] {
        try {
            torch::NoGradGuard guard;
#ifdef PRO_YAMS_CUDA_STREAMS
            std::optional<c10::cuda::CUDAStreamGuard> stream;
            if (device.is_cuda()) stream.emplace(c10::cuda::getStreamFromPool(false, device.index()));
#endif
            std::vector<GameStateT<G>> states(cohort);
            std::vector<GameContextT<G>> ctxs(cohort);
            std::vector<SolverBuffers> buffers(cohort);
            std::vector<RNG> rngs(cohort, RNG(0));
            std::vector<int> row_offsets(cohort);
            SolverConfig greedy;
            std::vector<float> rows, values, chunk, reference_values;
            size_t first;
            while (!abort && (first = next.fetch_add(cohort)) < jobs.size()) {
                const int count = std::min(static_cast<size_t>(cohort), jobs.size()-first);
                for (int g = 0; g < count; ++g) {
                    const auto& job = jobs[first+g];
                    const auto& root = roots[job.root];
                    states[g] = root.state;
                    ctxs[g] = root.ctx;
                    rngs[g] = RNG(seed + static_cast<uint64_t>(job.root)*rollouts + job.trial);
                    const auto& action = root.actions[job.action];
                    require(perform_placement<G>(states[g], ctxs[g], action.column, action.row, rngs[g]) == action.score,
                            "branch action scored differently");
#ifdef TURN_COUPLED_ROLLOUT
                    align_next_turn(states[g], rngs[g], seed + static_cast<uint64_t>(job.root)*rollouts + job.trial);
#endif
                }
                while (!abort) {
                    int total = 0;
                    for (int g = 0; g < count; ++g) {
                        row_offsets[g] = -1;
                        if (is_terminal<G>(states[g].board)) continue;
                        row_offsets[g] = total;
                        const auto need = static_cast<size_t>(total+kMaxAfterstateRequests)*G::kTensorSize;
                        if (rows.size() < need) rows.resize(need);
                        total += versioned_turn_prepare<G>(states[g], ctxs[g], *tables, buffers[g],
                            rows.data()+static_cast<size_t>(total)*G::kTensorSize);
                    }
                    if (!total) break;
                    values.resize(total);
                    for (int begin = 0; begin < total; begin += max_batch) {
                        const int n = std::min(max_batch, total-begin);
                        endgame_tool::pooled_forward<G>(*continuation_model, device,
                            rows.data()+static_cast<size_t>(begin)*G::kTensorSize,
                            n, cfg.input_size, chunk);
                        std::copy(chunk.begin(), chunk.end(), values.begin()+begin);
                    }
                    for (int g = 0; g < count; ++g) {
                        if (row_offsets[g] < 0) continue;
                        const auto& job = jobs[first+g];
                        auto& buf = buffers[g];
                        const int offset = row_offsets[g];
                        // Compare identical live inputs, not only trajectories:
                        // tiny CPU/GPU rounding can change near-tied moves.
                        if (job.root < 64 && job.trial < 2 && (device.is_cuda() || cohort != 1)) {
                            endgame_tool::pooled_forward<G>(*model, torch::kCPU,
                                rows.data()+static_cast<size_t>(offset)*G::kTensorSize,
                                buf.request_count, cfg.input_size, reference_values);
                            double delta = 0;
                            for (int i = 0; i < buf.request_count; ++i)
                                delta = std::max(delta, std::abs(double(values[offset+i])-reference_values[i]));
                            double cpu_oracle_error = 0, gpu_oracle_error = 0;
                            bool precision_ok = delta <= 1e-5;
                            if (delta > 1e-5) {
                                auto input = torch::from_blob(rows.data()+static_cast<size_t>(offset)*G::kTensorSize,
                                    {buf.request_count, G::kTensorSize}, torch::kFloat32)
                                    .slice(1, 0, cfg.input_size).to(torch::kFloat64).contiguous();
                                auto oracle = precision_reference->forward(input).contiguous().view({-1});
                                for (int i = 0; i < buf.request_count; ++i) {
                                    const double q = oracle.data_ptr<double>()[i];
                                    require(std::isfinite(q), "nonfinite FP64 reference");
                                    cpu_oracle_error = std::max(cpu_oracle_error, std::abs(q-reference_values[i]));
                                    gpu_oracle_error = std::max(gpu_oracle_error, std::abs(q-values[offset+i]));
                                }
                                // 1e-5 disagreements trigger diagnosis; 1e-4 is
                                // the explicit FP32 error bound. Saved cases
                                // established that valid FP32 rounding can
                                // exceed 1e-5 even with TF32 disabled.
                                precision_ok = gpu_oracle_error <= 1e-4;
                                std::lock_guard<std::mutex> lock(mutex);
                                precision_checks.push_back({{"root", job.root}, {"action", job.action}, {"trial", job.trial},
                                    {"cells_filled", states[g].board.cells_filled}, {"raw_difference", delta},
                                    {"cpu_error_vs_fp64", cpu_oracle_error}, {"gpu_error_vs_fp64", gpu_oracle_error}});
                            }
                            if (!precision_ok) {
                                std::lock_guard<std::mutex> lock(mutex);
                                const std::string prefix = output + ".mismatch";
                                if (!std::filesystem::exists(prefix + ".json")) {
                                    auto dump = [&](const std::string& suffix, const float* data, size_t n) {
                                        std::ofstream f(prefix+suffix, std::ios::binary);
                                        f.write(reinterpret_cast<const char*>(data), n*sizeof(float));
                                        require(bool(f), "cannot write probability diagnostic");
                                    };
                                    dump(".rows.f32", rows.data(), static_cast<size_t>(total)*G::kTensorSize);
                                    dump(".gpu.f32", values.data(), total);
                                    dump(".cpu.f32", reference_values.data(), buf.request_count);
                                    Json diagnostic = {{"parent", parent}, {"root", job.root}, {"trial", job.trial},
                                        {"cells_filled", states[g].board.cells_filled}, {"total_rows", total},
                                        {"row_stride", G::kTensorSize}, {"input_width", cfg.input_size},
                                        {"offset", offset}, {"count", buf.request_count}, {"max_batch", max_batch},
                                        {"max_probability_difference", delta},
                                        {"cpu_error_vs_fp64", cpu_oracle_error}, {"gpu_error_vs_fp64", gpu_oracle_error},
                                        {"allow_tf32_cublas", at::globalContext().allowTF32CuBLAS()}};
                                    std::ofstream f(prefix+".json"); f << diagnostic.dump(2) << '\n';
                                }
                                throw std::runtime_error("batched/CPU probability mismatch " + std::to_string(delta) +
                                                         "; retained failing inputs in " + prefix);
                            }
                            ++reference_value_turns;
                            std::lock_guard<std::mutex> lock(mutex);
                            max_reference_value_error = std::max(max_reference_value_error, delta);
                        }
                        for (int i = 0; i < buf.request_count; ++i) {
                            require(std::isfinite(values[offset+i]) && values[offset+i] >= 0 && values[offset+i] <= 1,
                                    "invalid continuation probability");
                            buf.evs[i] = values[offset+i];
                        }
                        controls[first+g] += resolve_controlled_turn(states[g], ctxs[g], *tables, buf,
                            rngs[g], roots[job.root].state.board.current_player);
#ifdef TURN_COUPLED_ROLLOUT
                        align_next_turn(states[g], rngs[g], seed + static_cast<uint64_t>(job.root)*rollouts + job.trial);
#endif
                    }
                }
                for (int g = 0; g < count; ++g) {
                    const size_t id = first+g;
                    const auto& job = jobs[id];
                    const auto& root = roots[job.root];
                    const auto& state = states[g];
                    const auto& ctx = ctxs[g];
                    const auto& action = root.actions[job.action];
                    require(state.board.cells_filled == G::kTotalCells, "nonterminal continuation");
                    const int margin = compute_duel<G>(state.board, ctx) *
                                       (root.state.board.current_player == 0 ? 1 : -1);
                    scores[id] = margin > 0 ? 2 : margin < 0 ? 0 : 1;
                    if (job.root < 64 && job.trial < 2) {
                        auto ref_state = root.state;
                        auto ref_ctx = root.ctx;
                        RNG ref_rng(seed + static_cast<uint64_t>(job.root)*rollouts + job.trial);
                        perform_placement<G>(ref_state, ref_ctx, action.column, action.row, ref_rng);
#ifdef TURN_COUPLED_ROLLOUT
                        align_next_turn(ref_state, ref_rng, seed + static_cast<uint64_t>(job.root)*rollouts + job.trial);
#endif
                        while (!is_terminal<G>(ref_state.board)) {
                            versioned_nn_play_turn<G>(*model, torch::kCPU, ref_state, ref_ctx,
                                                      *tables, buffers[g], rows, greedy, ref_rng);
#ifdef TURN_COUPLED_ROLLOUT
                            align_next_turn(ref_state, ref_rng, seed + static_cast<uint64_t>(job.root)*rollouts + job.trial);
#endif
                        }
                        const bool same = compute_duel<G>(ref_state.board, ref_ctx) == compute_duel<G>(state.board, ctx);
                        reference_mismatches += !same;
                        if (device.is_cpu() && cohort == 1)
                            require(same, "control-variate instrumentation changed the continuation policy");
                        ++reference_verified;
                    }
                    const auto done = ++completed;
                    if (done % 2048 == 0 || done == jobs.size()) {
                        double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                        std::lock_guard<std::mutex> lock(mutex);
                        std::cout << "continued " << done << '/' << jobs.size() << " cps " << done/seconds << std::endl;
                    }
                }
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(mutex);
            if (error.empty()) error = e.what();
            abort = true;
        }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < workers; ++i) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    require(error.empty(), error);
    require(completed == jobs.size(), "incomplete continuations");
    std::sort(precision_checks.begin(), precision_checks.end(), [](const Json& a, const Json& b) {
        return std::make_tuple(a["root"].get<int>(), a["action"].get<int>(), a["trial"].get<int>(), a["cells_filled"].get<int>()) <
               std::make_tuple(b["root"].get<int>(), b["action"].get<int>(), b["trial"].get<int>(), b["cells_filled"].get<int>());
    });
    std::ofstream csv(output + ".samples.csv");
    csv << "root,action,trial,seed,score,control,adjusted_score\n" << std::setprecision(17);
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        require(scores[i] >= 0 && scores[i] <= 2, "missing terminal result");
        csv << j.root << ',' << j.action << ',' << j.trial << ','
            << seed + static_cast<uint64_t>(j.root)*rollouts + j.trial << ',' << scores[i]*.5
            << ',' << controls[i] << ',' << scores[i]*.5-controls[i] << '\n';
    }
    csv.close();
    require(bool(csv), "cannot write rollout CSV");
    Json results = Json::array();
    for (size_t r = 0; r < roots.size(); ++r) {
        Json actions = Json::array();
        for (size_t a = 0; a < roots[r].actions.size(); ++a) {
            double sum = 0, delta_sum = 0, delta_sq = 0, adjusted_sum = 0,
                   adjusted_delta_sum = 0, adjusted_delta_sq = 0, control_sum = 0;
            for (int t = 0; t < rollouts; ++t) {
                const double value = .5*scores[offsets[r] + a*rollouts + t];
                const double native = .5*scores[offsets[r] + roots[r].native*rollouts + t];
                const double delta = value - native;
                sum += value; delta_sum += delta; delta_sq += delta*delta;
                const double adjusted = value - controls[offsets[r] + a*rollouts + t];
                const double adjusted_native = native - controls[offsets[r] + roots[r].native*rollouts + t];
                const double d = adjusted - adjusted_native;
                adjusted_sum += adjusted; adjusted_delta_sum += d; adjusted_delta_sq += d*d;
                control_sum += controls[offsets[r] + a*rollouts + t];
            }
            double mean = delta_sum/rollouts;
            double se = std::sqrt(std::max(0., (delta_sq-rollouts*mean*mean)/(rollouts-1)/rollouts));
            double adjusted_mean = adjusted_delta_sum/rollouts;
            double adjusted_se = std::sqrt(std::max(0., (adjusted_delta_sq-rollouts*adjusted_mean*adjusted_mean)/(rollouts-1)/rollouts));
            actions.push_back({{"action", a}, {"score", sum/rollouts}, {"delta_vs_native", mean},
                {"paired_se", se}, {"ci95_delta", {mean-1.96*se, mean+1.96*se}},
                {"adjusted_score", adjusted_sum/rollouts}, {"mean_control", control_sum/rollouts},
                {"adjusted_delta", adjusted_mean}, {"adjusted_paired_se", adjusted_se},
                {"adjusted_ci95_delta", {adjusted_mean-1.96*adjusted_se, adjusted_mean+1.96*adjusted_se}}});
        }
        results.push_back({{"root", r}, {"native_action", roots[r].native}, {"actions", actions}});
    }
    Json report = {{"complete", true}, {"parent", parent}, {"positions", positions},
        {"source_games_verified", roots.size()}, {"rollouts_per_action", rollouts},
        {"seed_start", seed}, {"continuations", jobs.size()}, {"workers", workers},
        {"device", device_name}, {"cohort", cohort}, {"max_batch", max_batch},
        {"lucky_yams", true}, {"dp_mode", "real"},
        {"control_coefficient", 1.0}, {"control_model", parent},
        {"reference_continuations_verified", reference_verified.load()},
        {"reference_margin_mismatches", reference_mismatches.load()},
        {"max_reference_value_error", max_reference_value_error},
        {"reference_value_turns_checked", reference_value_turns.load()},
        {"reference_fp64_checks", precision_checks}, {"reference_fp64_tolerance", 1e-4},
        {"reference_fp64_mode", "continuation_only"},
        {"source_device", "engine_replay"}, {"reference_device", "cpu"},
        {"afterstate_rows", feature_rows}, {"afterstate_width", cfg.input_size},
        {"max_saved_feature_nn_error", max_feature_error},
        {"coupling", "shared sequential RNG seed per root/trial; no assumed variance reduction"},
        {"results", results},
        {"elapsed_seconds", std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()}};
#ifdef TURN_COUPLED_ROLLOUT
    report["source_reconstruction"] = "seeded legal-action tape; source NN policy is not re-evaluated";
    report["reference_root_limit"] = 64;
    report["coupling"] = "shared turn stream: RNG(root_trial_seed + 0x9e3779b97f4a7c15 * cells_filled), modulo 2^64";
#endif
    std::ofstream out(output); out << report.dump(2) << '\n'; out.close();
    require(bool(out), "cannot write report");
    std::cout << "Completed " << jobs.size() << " continuations for " << roots.size() << " verified roots\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "branch_rollout_1v1: " << e.what() << '\n';
    return 1;
}
