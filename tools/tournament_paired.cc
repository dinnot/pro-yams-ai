// Round-robin tournament on the pooled, duplicate-seed match engine of
// tools/policy_match_paired.cc. Participants are versioned NN checkpoints or
// heuristic bots. Every pairing plays `games_per_pair` games: each source seed
// twice with the anchors swapped (1v1 seats; 2v2 teams, one participant driving
// both seats of its team). Optional logical-turn dice alignment as in the
// paired evaluator. Writes one CSV row per game; ratings are fitted offline
// (tools/tournament_paired_report.py).
//
// Participants file: one per line, TAB-separated:  name  nn|heuristic  path|version
// Build: -DPAIRED_MATCH_2V2 for 2v2.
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
#include <sstream>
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
#include "heuristic/heuristic_bot.h"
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
using Json = nlohmann::json;

struct Participant {
    std::string name, kind, spec;
    std::shared_ptr<ProYamsNet> model;       // nn
    HeuristicVersion heuristic = HeuristicVersion::V2;
};

inline bool is_a_mover(int player, int a_anchor) { return G::are_teammates(player, a_anchor); }
uint64_t game_seed(uint64_t base, int game) { return base + static_cast<uint64_t>(game / 2); }
void align_turn(GameStateT<G>& state, RNG& rng, uint64_t seed) {
    if (is_terminal<G>(state.board)) return;
    rng = RNG(seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(state.board.cells_filled));
    start_turn<G>(state, rng);
}

std::vector<Participant> load_participants(const std::string& file, torch::Device device) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot read participants file " + file);
    std::vector<Participant> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::stringstream ss(line);
        Participant p;
        if (!std::getline(ss, p.name, '\t') || !std::getline(ss, p.kind, '\t') ||
            !std::getline(ss, p.spec, '\t'))
            throw std::runtime_error("bad participants line: " + line);
        if (p.kind == "nn") {
            auto cfg = ModelTrainer::config_from_checkpoint(p.spec);
            if (cfg.game_variant != kVariant || cfg.output_activation != "sigmoid" ||
                cfg.input_size != tensor_size_for_version<G>(cfg.tensor_version) ||
                cfg.input_size > G::kTensorSize)
                throw std::runtime_error("unsupported model for this build: " + p.spec);
            ModelTrainer trainer(cfg, device);
            trainer.load_weights(p.spec);
            p.model = trainer.clone_for_inference(device);
            p.model->eval();
        } else if (p.kind == "heuristic") {
            const int v = std::stoi(p.spec);
            if (v < 1 || v > 17) throw std::runtime_error("heuristic version 1..17: " + line);
            p.heuristic = static_cast<HeuristicVersion>(v);
        } else {
            throw std::runtime_error("kind must be nn or heuristic: " + line);
        }
        out.push_back(std::move(p));
    }
    if (out.size() < 2) throw std::runtime_error("need at least two participants");
    return out;
}

struct GameRecord {
    int pair = -1, i = -1, j = -1, game = -1, anchor = -1, margin_i = 0;
    uint64_t seed = 0;
    std::array<int, 2> wipes{0, 0}, poisoned{0, 0};
};

int main(int argc, char** argv) try {
    std::string participants_file, output, device_name = "cuda";
    int games_per_pair = 1000, workers = 24, cohort = 32, max_batch = 4096;
    uint64_t seed = 20000000000ULL;
    bool turn_coupling = true;
    for (int a = 1; a < argc; ++a) {
        std::string arg = argv[a];
        auto next = [&]() -> std::string {
            if (++a >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[a];
        };
        if (arg == "--participants") participants_file = next();
        else if (arg == "--out") output = next();
        else if (arg == "--device") device_name = next();
        else if (arg == "--games-per-pair") games_per_pair = std::stoi(next());
        else if (arg == "--workers") workers = std::stoi(next());
        else if (arg == "--cohort") cohort = std::stoi(next());
        else if (arg == "--max-batch") max_batch = std::stoi(next());
        else if (arg == "--seed") seed = std::stoull(next());
        else if (arg == "--turn-coupling") turn_coupling = next() == "1";
        else throw std::runtime_error("unknown option " + arg);
    }
    if (participants_file.empty() || output.empty() || games_per_pair < 2 || games_per_pair % 2 ||
        cohort <= 0 || cohort % 2 || workers <= 0)
        throw std::runtime_error("require --participants FILE --out PREFIX, even games-per-pair and cohort");
    if (std::filesystem::exists(output + ".games.csv"))
        throw std::runtime_error("refusing to overwrite existing results");
    torch::set_num_threads(1);
    torch::set_num_interop_threads(1);
    torch::Device device(device_name);
    set_game_rules(GameRules{});
    auto tables = std::make_unique<PrecomputedTables>();
    init_precomputed_tables(*tables);
    if (tables->dp_tables.dp_t1.empty()) throw std::runtime_error("real DP cache is required");
    auto participants = load_participants(participants_file, device);
    const int n = static_cast<int>(participants.size());

    // Work items: (pair, first game) chunks of `cohort` games from one pairing.
    std::vector<std::pair<int, int>> pairs;
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) pairs.push_back({i, j});
    struct Chunk { int pair, first, count; };
    std::vector<Chunk> chunks;
    for (int p = 0; p < static_cast<int>(pairs.size()); ++p)
        for (int g = 0; g < games_per_pair; g += cohort)
            chunks.push_back({p, g, std::min(cohort, games_per_pair - g)});
    // Interleave pairings so partial progress covers every pairing evenly.
    std::stable_sort(chunks.begin(), chunks.end(),
                     [](const Chunk& x, const Chunk& y) { return x.first < y.first; });
    const size_t total_games = pairs.size() * static_cast<size_t>(games_per_pair);
    std::vector<GameRecord> records(total_games);

    std::atomic<size_t> next_chunk{0}, completed{0};
    std::atomic<bool> abort{false};
    std::mutex mutex;
    std::string error;
    const auto start_time = std::chrono::steady_clock::now();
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
            std::vector<char> nn_move(cohort);
            std::vector<float> rows[2];
            std::vector<double> values[2];
            std::vector<float> tmp;
            std::vector<GameRecord> local(cohort);
            SolverConfig greedy;
            size_t c;
            while (!abort && (c = next_chunk.fetch_add(1)) < chunks.size()) {
                const Chunk ch = chunks[c];
                const auto [pi, pj] = pairs[ch.pair];
                const Participant* who[2] = {&participants[pi], &participants[pj]};
                const uint64_t pair_seed = seed + static_cast<uint64_t>(ch.pair) * 1000003ULL;
                for (int g = 0; g < ch.count; ++g) {
                    const int id = ch.first + g;
                    rngs[g] = RNG(game_seed(pair_seed, id));
                    init_game<G>(states[g], ctxs[g], rngs[g]);
                    local[g] = GameRecord{};
                    local[g].pair = ch.pair; local[g].i = pi; local[g].j = pj;
                    local[g].game = id; local[g].anchor = id % 2;
                    local[g].seed = game_seed(pair_seed, id);
                }
                while (!is_terminal<G>(states[0].board)) {
                    int totals[2] = {0, 0};
                    int8_t ls_before[64][G::kNumPlayers][kNumColumns];
                    int8_t floor_before[64][kNumColumns];
                    for (int g = 0; g < ch.count; ++g) {
                        for (int p = 0; p < G::kNumPlayers; ++p)
                            for (int col = 0; col < kNumColumns; ++col)
                                ls_before[g][p][col] = states[g].board.cells[p][col][kRowLS];
                        for (int col = 0; col < kNumColumns; ++col)
                            floor_before[g][col] = ctxs[g].golden_max[col][kRowSS];
                        const int side = is_a_mover(states[g].board.current_player, local[g].anchor) ? 0 : 1;
                        sides[g] = side;
                        nn_move[g] = who[side]->kind == "nn";
                        if (!nn_move[g]) continue;
                        offsets[g] = totals[side];
                        auto need = static_cast<size_t>(totals[side] + kMaxAfterstateRequests) * G::kTensorSize;
                        if (rows[side].size() < need) rows[side].resize(need);
                        totals[side] += versioned_turn_prepare<G>(states[g], ctxs[g], *tables, buffers[g],
                            rows[side].data() + static_cast<size_t>(offsets[g]) * G::kTensorSize);
                    }
                    for (int side = 0; side < 2; ++side) {
                        if (totals[side] == 0) continue;
                        auto& model = *who[side]->model;
                        values[side].assign(totals[side], 0.0);
                        for (int s = 0; s < totals[side]; s += max_batch) {
                            const int m = std::min(max_batch, totals[side] - s);
                            endgame_tool::pooled_forward<G>(model, device,
                                rows[side].data() + static_cast<size_t>(s) * G::kTensorSize,
                                m, model.config().input_size, tmp);
                            for (int r = 0; r < m; ++r) {
                                if (!std::isfinite(tmp[r]) || tmp[r] < 0 || tmp[r] > 1)
                                    throw std::runtime_error("invalid model probability");
                                values[side][s + r] = tmp[r];
                            }
                        }
                    }
                    for (int g = 0; g < ch.count; ++g) {
                        const int before = states[g].board.cells_filled;
                        if (nn_move[g]) {
                            for (int r = 0; r < buffers[g].request_count; ++r)
                                buffers[g].evs[r] = values[sides[g]][offsets[g] + r];
                            versioned_turn_finish<G>(states[g], ctxs[g], *tables, buffers[g], greedy, rngs[g]);
                        } else {
                            heuristic_play_turn<G>(states[g], ctxs[g], *tables, buffers[g], rngs[g],
                                                   who[sides[g]]->heuristic);
                        }
                        if (turn_coupling) align_turn(states[g], rngs[g], local[g].seed);
                        if (states[g].board.cells_filled != before + 1)
                            throw std::runtime_error("turn did not advance exactly one placement");
                        for (int p = 0; p < G::kNumPlayers; ++p)
                            for (int col = 0; col < kNumColumns; ++col)
                                if (ls_before[g][p][col] > 0 && states[g].board.cells[p][col][kRowLS] == 0) {
                                    const int side = is_a_mover(p, local[g].anchor) ? 0 : 1;
                                    ++local[g].wipes[side];
                                    if (floor_before[g][col] >= ls_before[g][p][col]) ++local[g].poisoned[side];
                                }
                    }
                }
                for (int g = 0; g < ch.count; ++g) {
                    if (!is_terminal<G>(states[g].board)) throw std::runtime_error("cohort desynchronized");
                    local[g].margin_i = compute_duel<G>(states[g].board, ctxs[g]) *
                                        (G::are_teammates(local[g].anchor, 0) ? 1 : -1);
                    records[static_cast<size_t>(ch.pair) * games_per_pair + local[g].game] = local[g];
                }
                const size_t done = completed.fetch_add(ch.count) + ch.count;
                if (done % 4096 < static_cast<size_t>(ch.count) || done == total_games) {
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
                    std::lock_guard<std::mutex> lock(mutex);
                    std::cerr << "completed " << done << '/' << total_games << " gps " << done / sec << std::endl;
                }
            }
        } catch (const std::exception& e) {
            abort = true;
            std::lock_guard<std::mutex> lock(mutex);
            if (error.empty()) error = e.what();
        }
    };
    if (cohort > 64) throw std::runtime_error("cohort must be <= 64");
    std::vector<std::thread> threads;
    for (int w = 0; w < workers; ++w) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    if (!error.empty()) throw std::runtime_error(error);
    if (completed != total_games) throw std::runtime_error("incomplete tournament");

    std::ofstream csv(output + ".games.csv");
    csv << "pair,i,j,game,seed,anchor,margin_i,wipes_i,wipes_j,poisoned_i,poisoned_j\n";
    for (const auto& r : records)
        csv << r.pair << ',' << r.i << ',' << r.j << ',' << r.game << ',' << r.seed << ','
            << r.anchor << ',' << r.margin_i << ',' << r.wipes[0] << ',' << r.wipes[1] << ','
            << r.poisoned[0] << ',' << r.poisoned[1] << '\n';
    Json meta = {{"variant", kVariant == kGameVariant2v2 ? "2v2" : "1v1"},
                 {"participants", Json::array()}, {"games_per_pair", games_per_pair},
                 {"pairs", pairs.size()}, {"games", total_games}, {"seed", seed},
                 {"turn_coupling", turn_coupling}, {"device", device_name},
                 {"elapsed_seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count()}};
    for (const auto& p : participants)
        meta["participants"].push_back({{"name", p.name}, {"kind", p.kind}, {"spec", p.spec}});
    std::ofstream(output + ".json") << meta.dump(2) << '\n';
    std::cout << meta.dump(2) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "tournament_paired: " << e.what() << '\n';
    return 2;
}
