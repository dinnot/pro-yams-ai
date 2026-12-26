// Duplicate-seed matches: play every source seed in both candidate seats (1v1)
// or with the candidate anchoring both teams (2v2; -DPAIRED_MATCH_2V2).
// Confidence intervals use seed-pair averages. Optional logical-turn dice
// alignment changes only Monte Carlo coupling, not the intended chance law.
#include <algorithm>
#include <array>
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

#ifdef PAIRED_MATCH_2V2
using G = Yams2v2;
constexpr int kVariant = kGameVariant2v2;
#else
using G = Yams1v1;
constexpr int kVariant = kGameVariant1v1;
#endif
// Candidate A anchors seat/team `a_anchor`; in 2v2 it drives both seats of that team.
inline bool is_a_mover(int player, int a_anchor) { return G::are_teammates(player, a_anchor); }
using Json = nlohmann::json;
using Models = std::vector<std::shared_ptr<ProYamsNet>>;

Models load_models(const std::vector<std::string>& paths, torch::Device device) {
    Models models;
    for (const auto& path : paths) {
        auto cfg = ModelTrainer::config_from_checkpoint(path);
        if (cfg.game_variant != kVariant || cfg.output_activation != "sigmoid" ||
            !is_compatible_tensor_layout<G>(cfg.tensor_version, cfg.input_size))
            throw std::runtime_error("expected compatible versioned probability model of this variant: " + path);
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


uint64_t game_seed(uint64_t base,int game) { return base+static_cast<uint64_t>(game/2); }
void align_turn(GameStateT<G>& state,RNG& rng,uint64_t seed) {
    if (is_terminal<G>(state.board)) return;
    rng=RNG(seed+0x9e3779b97f4a7c15ULL*static_cast<uint64_t>(state.board.cells_filled));
    start_turn<G>(state,rng);
}

// Independent existing evaluator path, for smoke verification with single nets.
int reference_game(const Models& a, const Models& b, torch::Device device,
                   const PrecomputedTables& tables, uint64_t seed, int a_seat, bool turn_coupling) {
    GameStateT<G> state;
    GameContextT<G> ctx;
    RNG rng(seed);
    init_game<G>(state, ctx, rng);
    SolverBuffers buffers{};
    std::vector<float> rows(static_cast<size_t>(kMaxAfterstateRequests) * G::kTensorSize);
    SolverConfig greedy;
    while (!is_terminal<G>(state.board)) {
        auto& model = is_a_mover(state.board.current_player, a_seat) ? *a[0] : *b[0];
        nn_play_turn<G>(model, device, state, ctx, tables, buffers, rows, greedy, rng);
        if (turn_coupling) align_turn(state,rng,seed);
    }
    return compute_duel<G>(state.board, ctx) * (G::are_teammates(a_seat, 0) ? 1 : -1);
}

int main(int argc, char** argv) try {
    std::vector<std::string> paths[2];
    std::string output, device_name = "cuda";
    int games = 10000, workers = 12, cohort = 16, max_batch = 4096, verify = 0;
    uint64_t seed = 910000000;
    double turbo_bonus = 0;
    bool turn_coupling=false;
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
        else if (arg == "--turn-coupling") {
            const auto value=next();
            if(value!="0" && value!="1")throw std::runtime_error("turn-coupling must be 0 or 1");
            turn_coupling=value=="1";
        }
        else if (arg == "--turbo-bonus") turbo_bonus = std::stod(next());
        else if (arg == "--seed") seed = std::stoull(next());
        else throw std::runtime_error("unknown option " + arg);
    }
    if (paths[0].empty() || paths[1].empty() || output.empty() || games < 4 ||
        games % 2 || workers <= 0 || cohort <= 0 || max_batch <= 0 || verify < 0 ||
        (cohort != 1 && cohort % 2) ||
        seed > std::numeric_limits<uint64_t>::max() - static_cast<uint64_t>(games))
        throw std::runtime_error("require --a STEM --b STEM --out FILE, positive even games and valid sizes");
    if (verify && (paths[0].size() != 1 || paths[1].size() != 1))
        throw std::runtime_error("reference verification requires single-model participants");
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
    // SS/LS mutual-destruction tracking: a committed positive LS that later
    // reads 0 was wiped (its SS scratched). Per game and side (0 = A, 1 = B):
    // count, and LS points x column coefficient lost.
    std::vector<std::array<int, 2>> ls_wipes(games, {0, 0});
    std::vector<std::array<int, 2>> ls_wiped_value(games, {0, 0});
    // Wipes whose SS had already been poisoned (shared SS floor >= own LS before
    // the scratching move): the blunder Group P targets. The rest are
    // self-inflicted (own dice never fitted the band below the LS).
    std::vector<std::array<int, 2>> ls_wipes_poisoned(games, {0, 0});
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
            int first;
            while (!abort && (first = next_game.fetch_add(cohort)) < games) {
                const int count = std::min(cohort, games - first);
                for (int g = 0; g < count; ++g) {
                    rngs[g] = RNG(game_seed(seed,first+g));
                    init_game<G>(states[g], ctxs[g], rngs[g]);
                }
                while (!is_terminal<G>(states[0].board)) {
                    int totals[2] = {0, 0};
                    for (int g = 0; g < count; ++g) {
                        int side = is_a_mover(states[g].board.current_player, (first+g)%2) ? 0 : 1;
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
                        // Experiment: side A values each scoring Turbo placement slightly higher.
                        if (turbo_bonus != 0 && sides[g] == 0)
                            for (int r = 0; r < buffers[g].request_count; ++r)
                                if (buffers[g].requests[r].placement.column == kColTurbo && buffers[g].requests[r].score > 0) {
                                    const double p = buffers[g].evs[r];
                                    buffers[g].evs[r] = p + turbo_bonus * p * (1 - p);
                                }
                        int before = states[g].board.cells_filled;
                        int8_t ls_before[G::kNumPlayers][kNumColumns];
                        int8_t ss_floor_before[kNumColumns];
                        for (int c = 0; c < kNumColumns; ++c)
                            ss_floor_before[c] = ctxs[g].golden_max[c][kRowSS];
                        for (int p = 0; p < G::kNumPlayers; ++p)
                            for (int c = 0; c < kNumColumns; ++c)
                                ls_before[p][c] = states[g].board.cells[p][c][kRowLS];
                        versioned_turn_finish<G>(states[g], ctxs[g], *tables, buffers[g], greedy, rngs[g]);
                        for (int p = 0; p < G::kNumPlayers; ++p)
                            for (int c = 0; c < kNumColumns; ++c)
                                if (ls_before[p][c] > 0 && states[g].board.cells[p][c][kRowLS] == 0) {
                                    const int side = is_a_mover(p, (first+g)%2) ? 0 : 1;
                                    ++ls_wipes[first+g][side];
                                    ls_wiped_value[first+g][side] +=
                                        ls_before[p][c] * states[g].board.coefficients[c];
                                    if (ss_floor_before[c] >= ls_before[p][c])
                                        ++ls_wipes_poisoned[first+g][side];
                                }
                        if(turn_coupling)align_turn(states[g],rngs[g],game_seed(seed,first+g));
                        if (states[g].board.cells_filled != before+1)
                            throw std::runtime_error("turn did not advance exactly one placement");
                    }
                }
                for (int g = 0; g < count; ++g) {
                    if (!is_terminal<G>(states[g].board)) throw std::runtime_error("cohort desynchronized");
                    int id = first+g, a_seat = id%2;
                    margins[id] = compute_duel<G>(states[g].board, ctxs[g]) * (G::are_teammates(a_seat, 0) ? 1 : -1);
                    if (id < verify) {
                        int ref = reference_game(models[0], models[1], device, *tables, game_seed(seed,id), a_seat, turn_coupling);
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
    csv << "game,pair,seed,a_seat,margin_a,ls_wipes_a,ls_wipes_b,ls_poisoned_a,ls_poisoned_b\n";
    for (int i=0; i<games; ++i) {
        int m=margins[i];
        wins += m>0; losses += m<0; draws += m==0;
        double result=m>0 ? 1.0 : m<0 ? 0.0 : 0.5;
        sum+=result; sum_sq+=result*result; margin_sum+=m;
        csv << i << ',' << i/2 << ',' << game_seed(seed,i) << ',' << i%2 << ',' << m << ','
            << ls_wipes[i][0] << ',' << ls_wipes[i][1] << ','
            << ls_wipes_poisoned[i][0] << ',' << ls_wipes_poisoned[i][1] << '\n';
    }
    const int pairs=games/2;
    if(pairs<2)throw std::runtime_error("need at least two independent pairs");
    const double rate=sum/games;
    double paired_ss=0;
    auto score=[](int margin){return margin>0?1.:margin<0?0.:.5;};
    for(int pair=0;pair<pairs;++pair) {
        const double value=.5*(score(margins[2*pair])+score(margins[2*pair+1]));
        paired_ss+=(value-rate)*(value-rate);
    }
    const double se=std::sqrt(paired_ss/(pairs-1)/pairs);
    Json report={{"a",paths[0]}, {"b",paths[1]}, {"games",games}, {"wins_a",wins},
        {"wins_b",losses}, {"draws",draws}, {"score_a",rate}, {"ci95",{rate-1.96*se,rate+1.96*se}},
        {"seed_start",seed}, {"seed_end_exclusive",seed+games/2}, {"device",device_name},
        {"workers",workers}, {"cohort",cohort}, {"max_batch",max_batch},
        {"verified_reference_games",verified.load()}, {"avg_margin_a",margin_sum/games},
        {"reference_margin_mismatches",reference_mismatches.load()},
        {"max_reference_value_error",max_reference_value_error},
        {"lucky_yams",true}, {"dp_mode","real"}, {"complete",true},
        {"turbo_bonus",turbo_bonus}, {"elapsed_seconds",std::chrono::duration<double>(std::chrono::steady_clock::now()-start_time).count()}};
    double wipes[2] = {0, 0}, wiped_value[2] = {0, 0}, poisoned[2] = {0, 0};
    int games_with_wipe[2] = {0, 0};
    for (int i = 0; i < games; ++i)
        for (int side = 0; side < 2; ++side) {
            wipes[side] += ls_wipes[i][side];
            wiped_value[side] += ls_wiped_value[i][side];
            games_with_wipe[side] += ls_wipes[i][side] > 0;
            poisoned[side] += ls_wipes_poisoned[i][side];
        }
    report["ls_wipes_per_game"] = {wipes[0] / games, wipes[1] / games};
    report["ls_wiped_value_per_game"] = {wiped_value[0] / games, wiped_value[1] / games};
    report["games_with_ls_wipe"] = {games_with_wipe[0], games_with_wipe[1]};
    report["ls_wipes_poisoned_per_game"] = {poisoned[0] / games, poisoned[1] / games};
    report["ls_wipe_unit"] = "[A, B]; per side per game; value = LS points x column coefficient";
    report["paired_seeds"]=true;
    report["independent_pairs"]=pairs;
    report["turn_coupling"]=turn_coupling;
    report["interval_unit"]="independent seed-pair average";
    report["chance_stream"]=turn_coupling?
        "Native initial coefficient shuffle and first roll; later turns reset RNG(seed+0x9e3779b97f4a7c15*cells_filled), modulo 2^64":
        "Native continuous game RNG";
    std::ofstream out(output);
    if (!out) throw std::runtime_error("cannot write report");
    out << report.dump(2) << '\n';
    std::cout << report.dump(2) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "policy_match_paired: " << e.what() << '\n';
    return 2;
}
