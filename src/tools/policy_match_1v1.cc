// Headless, seeded 1v1 matches. Repeated --a/--b checkpoints form an equal
// probability-output ensemble. All dice/placements use the existing engine.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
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
#include "engine/duel.h"
#include "engine/game_rules.h"
#include "engine/scoring.h"
#include "eval/evaluator.h"
#include "model/trainer.h"
#include "tools/pooled_inference.h"
#include "tools/versioned_nn_play_turn.h"

using G = Yams1v1;
using Json = nlohmann::json;
using Models = std::vector<std::shared_ptr<ProYamsNet>>;

Models load_models(const std::vector<std::string>& paths, torch::Device device) {
    Models models;
    for (const auto& path : paths) {
        auto cfg = ModelTrainer::config_from_checkpoint(path);
        if (cfg.game_variant != kGameVariant1v1 || cfg.output_activation != "sigmoid" ||
            !is_compatible_tensor_layout<G>(cfg.tensor_version, cfg.input_size))
            throw std::runtime_error("expected compatible versioned 1v1 probability model: " + path);
        ModelTrainer trainer(cfg, device);
        trainer.load_weights(path);
        models.push_back(trainer.clone_for_inference(device));
        models.back()->eval();
    }
    return models;
}

void forward(const Models& models, torch::Device device, const std::vector<float>& rows,
             int count, int max_batch, std::vector<double>& values) {
    values.assign(count, 0.0);
    std::vector<float> tmp;
    for (const auto& model : models) {
        for (int start = 0; start < count; start += max_batch) {
            int n = std::min(max_batch, count - start);
            endgame_tool::pooled_forward<G>(*model, device,
                rows.data() + static_cast<size_t>(start) * G::kTensorSize,
                n, model->config().input_size, tmp);
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(tmp[i]) || tmp[i] < 0 || tmp[i] > 1)
                    throw std::runtime_error("invalid model probability");
                values[start+i] += static_cast<double>(tmp[i]) / models.size();
            }
        }
    }
}

#ifdef FINAL_PLACEMENT_SEARCH
#include "tools/final_placement_search_1v1.h"
#endif

// Independent existing evaluator path, for smoke verification with single nets.
int reference_game(const Models& a, const Models& b, torch::Device device,
                   const PrecomputedTables& tables, uint64_t seed, int a_seat) {
    GameStateT<G> state;
    GameContextT<G> ctx;
    RNG rng(seed);
    init_game<G>(state, ctx, rng);
    SolverBuffers buffers{};
    std::vector<float> rows(static_cast<size_t>(kMaxAfterstateRequests) * G::kTensorSize);
    SolverConfig greedy;
    while (!is_terminal<G>(state.board)) {
        auto& model = state.board.current_player == a_seat ? *a[0] : *b[0];
        nn_play_turn<G>(model, device, state, ctx, tables, buffers, rows, greedy, rng);
    }
    return compute_duel<G>(state.board, ctx) * (a_seat == 0 ? 1 : -1);
}

int main(int argc, char** argv) try {
    std::vector<std::string> paths[2];
    std::string output, device_name = "cuda";
    int games = 10000, workers = 12, cohort = 16, max_batch = 4096, verify = 0;
    uint64_t seed = 910000000;
#ifdef FINAL_PLACEMENT_SEARCH
    PlacementSearchConfig search;
    PlacementSearchStats search_stats;
#endif
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--a") paths[0].push_back(next());
        else if (arg == "--b") paths[1].push_back(next());
        else if (arg == "--out") output = next();
        else if (arg == "--device") device_name = next();
        else if (arg == "--games") games = std::stoi(next());
        else if (arg == "--workers") workers = std::stoi(next());
        else if (arg == "--cohort") cohort = std::stoi(next());
        else if (arg == "--max-batch") max_batch = std::stoi(next());
        else if (arg == "--verify-reference") verify = std::stoi(next());
#ifdef FINAL_PLACEMENT_SEARCH
        else if (arg == "--search-top-k") search.top_k = std::stoi(next());
        else if (arg == "--search-mix") search.mix = std::stod(next());
        else if (arg == "--capture-games") search.capture_games = std::stoi(next());
        else if (arg == "--verify-chance") search.verify_chance = std::stoi(next());
        else if (arg == "--proposal-only") {
            const auto value = next();
            if (value != "0" && value != "1") throw std::runtime_error("proposal-only must be 0 or 1");
            search.proposal_only = value == "1";
        }
#endif
        else if (arg == "--seed") seed = std::stoull(next());
        else throw std::runtime_error("unknown option " + arg);
    }
    if (paths[0].empty() || paths[1].empty() || output.empty() || games <= 0 ||
        games % 2 || workers <= 0 || cohort <= 0 || max_batch <= 0 || verify < 0 ||
        seed > std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(games))
        throw std::runtime_error("require --a STEM --b STEM --out FILE, positive even games and valid sizes");
    if (verify && (paths[0].size() != 1 || paths[1].size() != 1))
        throw std::runtime_error("reference verification requires single-model participants");
#ifdef FINAL_PLACEMENT_SEARCH
    if (search.top_k < 0 || !std::isfinite(search.mix) || search.mix < 0 || search.mix > 1 ||
        search.capture_games < 0 || search.verify_chance < 0 ||
        (verify && search.top_k > 1 && search.mix > 0 && !search.proposal_only))
        throw std::runtime_error("invalid search settings; native reference requires top-k <= 1 or zero mix");
    if (std::filesystem::exists(output + ".decisions.json"))
        throw std::runtime_error("refusing to overwrite decisions");
    std::vector<Json> disagreements(std::min(games, search.capture_games));
    std::vector<Json> sampled_decisions(std::min(games, search.capture_games));
#endif
    if (std::filesystem::exists(output) || std::filesystem::exists(output + ".games.csv"))
        throw std::runtime_error("refusing to overwrite existing results");
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    torch::Device device(device_name);
    if (device.is_cuda() && !torch::cuda::is_available())
        throw std::runtime_error("CUDA unavailable; use --device cpu explicitly");
    set_game_rules(GameRules{});
    auto tables = std::make_unique<PrecomputedTables>();
    init_precomputed_tables(*tables);
    if (tables->dp_tables.dp_t1.empty() || tables->dp_tables.dp_t4.empty() ||
        tables->dp_tables.dp_mid.empty() || tables->dp_tables.dp_low.empty())
        throw std::runtime_error("real DP cache is required");
    Models models[2] = {load_models(paths[0], device), load_models(paths[1], device)};
    std::vector<int> margins(games, std::numeric_limits<int>::min());
    std::atomic<int> next_game{0}, completed{0}, verified{0}, reference_mismatches{0};
    std::atomic<bool> abort{false};
    std::mutex mutex;
    std::string error;
    double max_reference_value_error = 0.0;
    auto start_time = std::chrono::steady_clock::now();
    auto worker = [&]() {
        try {
            torch::NoGradGuard no_grad;
#ifdef PRO_YAMS_CUDA_STREAMS
            std::optional<c10::cuda::CUDAStreamGuard> guard;
            if (device.is_cuda()) guard.emplace(c10::cuda::getStreamFromPool(false, device.index()));
#endif
            std::vector<GameStateT<G>> states(cohort);
            std::vector<GameContextT<G>> ctxs(cohort);
            std::vector<SolverBuffers> buffers(cohort);
            std::vector<RNG> rngs(cohort, RNG(0));
            std::vector<int> offsets(cohort), sides(cohort);
            std::vector<float> rows[2];
            std::vector<double> values[2];
            SolverConfig greedy;
#ifdef FINAL_PLACEMENT_SEARCH
            auto search_scratch = std::make_unique<PlacementSearchScratch>();
#endif
            int first;
            while (!abort && (first = next_game.fetch_add(cohort)) < games) {
                const int count = std::min(cohort, games - first);
                for (int g = 0; g < count; ++g) {
                    rngs[g] = RNG(seed + first + g);
                    init_game<G>(states[g], ctxs[g], rngs[g]);
                }
                while (!is_terminal<G>(states[0].board)) {
                    int totals[2] = {0, 0};
                    for (int g = 0; g < count; ++g) {
                        int side = states[g].board.current_player == (first+g)%2 ? 0 : 1;
                        sides[g] = side;
                        offsets[g] = totals[side];
                        auto need = static_cast<size_t>(totals[side] + kMaxAfterstateRequests) * G::kTensorSize;
                        if (rows[side].size() < need) rows[side].resize(need);
                        totals[side] += versioned_turn_prepare<G>(states[g], ctxs[g], *tables,
                            buffers[g], rows[side].data() + static_cast<size_t>(offsets[g])*G::kTensorSize);
                    }
                    for (int side = 0; side < 2; ++side)
                        forward(models[side], device, rows[side], totals[side], max_batch, values[side]);
                    for (int g = 0; g < count; ++g) {
                        // Batch shapes can change floating-point rounding. Validate
                        // values on IDENTICAL positions before comparing trajectories.
                        if (first+g < verify && buffers[g].request_count > 0) {
                            const int n = buffers[g].request_count, side = sides[g];
                            std::vector<float> single;
                            endgame_tool::pooled_forward<G>(*models[side][0], device,
                                rows[side].data() + static_cast<size_t>(offsets[g])*G::kTensorSize,
                                n, models[side][0]->config().input_size, single);
                            double delta = 0;
                            for (int r=0; r<n; ++r)
                                delta = std::max(delta, std::abs(single[r]-values[side][offsets[g]+r]));
                            if (delta > 1e-5) throw std::runtime_error("pooled/reference probability mismatch " + std::to_string(delta));
                            std::lock_guard<std::mutex> lock(mutex);
                            max_reference_value_error = std::max(max_reference_value_error, delta);
                        }
                        for (int r = 0; r < buffers[g].request_count; ++r)
                            buffers[g].evs[r] = values[sides[g]][offsets[g]+r];
                        int before = states[g].board.cells_filled;
#ifdef FINAL_PLACEMENT_SEARCH
                        const int game_id = first + g;
                        Json decision;
                        const bool capture = game_id < static_cast<int>(disagreements.size()) &&
                            (disagreements[game_id].is_null() || sampled_decisions[game_id].is_null());
                        if (sides[g] == 0) {
                            placement_search_finish(states[g], ctxs[g], *tables, buffers[g], greedy,
                                rngs[g], models[0], device, max_batch, search, *search_scratch,
                                search_stats, capture ? &decision : nullptr);
                        } else {
                            versioned_turn_finish<G>(states[g], ctxs[g], *tables, buffers[g], greedy, rngs[g]);
                        }
                        if (!decision.is_null()) {
                            decision["game_index"] = game_id;
                            decision["game_seed"] = seed + game_id;
                            if (decision["changed"] == true && disagreements[game_id].is_null())
                                disagreements[game_id] = decision;
                            const int target_filled = 32 + 2*(game_id % 46);
                            if (decision["cells_filled"].get<int>() >= target_filled &&
                                sampled_decisions[game_id].is_null()) sampled_decisions[game_id] = decision;
                        }
#else
                        versioned_turn_finish<G>(states[g], ctxs[g], *tables, buffers[g], greedy, rngs[g]);
#endif
                        if (states[g].board.cells_filled != before+1)
                            throw std::runtime_error("turn did not advance exactly one placement");
                    }
                }
                for (int g = 0; g < count; ++g) {
                    if (!is_terminal<G>(states[g].board)) throw std::runtime_error("cohort desynchronized");
                    int id = first+g, a_seat = id%2;
                    margins[id] = compute_duel<G>(states[g].board, ctxs[g]) * (a_seat == 0 ? 1 : -1);
                    if (id < verify) {
                        int ref = reference_game(models[0], models[1], device, *tables, seed+id, a_seat);
                        if (ref != margins[id]) ++reference_mismatches;
                        ++verified;
                    }
                }
                int done = completed.fetch_add(count) + count;
                if (done % 512 < count || done == games) {
                    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start_time).count();
                    std::lock_guard<std::mutex> lock(mutex);
                    std::cerr << "completed " << done << '/' << games << " gps " << done/seconds << '\n';
                }
            }
        } catch (const std::exception& e) {
            abort = true;
            std::lock_guard<std::mutex> lock(mutex);
            if (error.empty()) error = e.what();
        }
    };
    std::vector<std::thread> threads;
    for (int i = 0; i < workers; ++i) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    if (!error.empty()) throw std::runtime_error(error);
    if (completed != games) throw std::runtime_error("incomplete match");
    int wins=0, losses=0, draws=0;
    double sum=0, sum_sq=0, margin_sum=0;
    std::ofstream csv(output + ".games.csv");
    if (!csv) throw std::runtime_error("cannot write games CSV");
    csv << "game,seed,a_seat,margin_a\n";
    for (int i=0; i<games; ++i) {
        int m=margins[i];
        wins += m>0; losses += m<0; draws += m==0;
        double result=m>0 ? 1.0 : m<0 ? 0.0 : 0.5;
        sum+=result; sum_sq+=result*result; margin_sum+=m;
        csv << i << ',' << seed+i << ',' << i%2 << ',' << m << '\n';
    }
    double rate=sum/games, se=std::sqrt(std::max(0.0, (sum_sq-games*rate*rate)/(games-1)/games));
    Json report={{"a",paths[0]}, {"b",paths[1]}, {"games",games}, {"wins_a",wins},
        {"wins_b",losses}, {"draws",draws}, {"score_a",rate}, {"ci95",{rate-1.96*se,rate+1.96*se}},
        {"seed_start",seed}, {"seed_end_exclusive",seed+games}, {"device",device_name},
        {"workers",workers}, {"cohort",cohort}, {"max_batch",max_batch},
        {"verified_reference_games",verified.load()}, {"avg_margin_a",margin_sum/games},
        {"reference_margin_mismatches",reference_mismatches.load()},
        {"max_reference_value_error",max_reference_value_error},
        {"lucky_yams",true}, {"dp_mode","real"}, {"complete",true},
        {"elapsed_seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start_time).count()}};
#ifdef FINAL_PLACEMENT_SEARCH
    report["search"] = {{"top_k", search.top_k}, {"mix", search.mix},
        {"extra_diverse_challenger", search.top_k > 1}, {"min_remaining", 32}, {"max_remaining", 124},
        {"leaf_policy", paths[0]}, {"proposal_only", search.proposal_only},
        {"decisions", search_stats.decisions.load()},
        {"changed", search_stats.changed.load()}, {"candidate_evaluations", search_stats.candidates.load()},
        {"chance_checks", search_stats.chance_checks.load()}};
    Json captures = Json::array();
    for (size_t i = 0; i < disagreements.size(); ++i) {
        if (!disagreements[i].is_null()) {
            disagreements[i]["selection"] = "first_disagreement_in_game";
            captures.push_back(disagreements[i]);
        }
        if (!sampled_decisions[i].is_null()) {
            sampled_decisions[i]["selection"] = "first_search_at_or_after_stratified_turn";
            captures.push_back(sampled_decisions[i]);
        }
    }
    std::ofstream captured(output + ".decisions.json");
    captured << captures.dump(2) << '\n';
    captured.close();
    if (!captured) throw std::runtime_error("cannot write captured decisions");
    report["captured_decisions"] = captures.size();
#endif
    std::ofstream out(output);
    if (!out) throw std::runtime_error("cannot write report");
    out << report.dump(2) << '\n';
    std::cout << report.dump(2) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "policy_match_1v1: " << e.what() << '\n';
    return 2;
}
