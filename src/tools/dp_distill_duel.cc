// ===========================================================================
// dp_distill_duel — measure how much game strength is lost when the solver's
// DP-table-driven decisions (reroll expectimax + tensor Group E/F features)
// use pro-yams's distilled on-device DP artifacts (models/dp-features/*)
// instead of the real dp_v1.bin tables.
//
// Same NN checkpoint plays itself: one side's PrecomputedTables carries the
// real dp_tables, the other carries a dense materialization of the distilled
// artifacts (see scratchpad/materialize_distilled_dp.py, which decodes
// t1.dpml/t4.dpml/mid.q8/low.q8 + patches.bin exactly as pro-yams's own
// distill.py would and packs them into dp_tables.cc's on-disk cache layout —
// so this tool needs zero engine changes, just a second cache file). Seats
// alternate which side is "real" across games to cancel positional bias.
//
// dp_t5 (variance) is zero in the distilled cache: not shipped by dp-distill
// and not consumed by the NN tensor / solver_resolve path (only the
// heuristic bot's get_E_raw_var touches it), so it never affects this duel.
// ===========================================================================

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "engine/duel.h"
#include "engine/game_flow.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "eval/evaluator.h"
#include "model/pro_yams_net.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

struct DuelResult {
    int total_games    = 0;
    int real_wins       = 0;
    int distilled_wins  = 0;
    int draws           = 0;
    int real_wins_as_p0 = 0;
    int real_wins_as_p1 = 0;
    int games_as_p0     = 0;
    int games_as_p1     = 0;
    double margin_sum   = 0.0;  // real - distilled, from real's perspective

    double real_win_rate() const {
        return total_games > 0 ? static_cast<double>(real_wins) / total_games : 0.0;
    }
};

template <typename Traits>
double play_duel_game(ProYamsNet& model, torch::Device device,
                       const PrecomputedTables& tables_real,
                       const PrecomputedTables& tables_distilled,
                       int real_player, RNG& rng, int& out_margin) {
    GameStateT<Traits>   state;
    GameContextT<Traits> ctx;
    SolverBuffers buffers{};
    SolverConfig  greedy_cfg;

    std::vector<float> tensor_buffer(
        static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);

    init_game<Traits>(state, ctx, rng);

    while (!is_terminal<Traits>(state.board)) {
        int player = static_cast<int>(state.board.current_player);
        const bool is_real_seat = Traits::are_teammates(player, real_player);
        const PrecomputedTables& tables = is_real_seat ? tables_real : tables_distilled;
        versioned_nn_play_turn<Traits>(model, device, state, ctx, tables,
                                        buffers, tensor_buffer, greedy_cfg, rng);
    }

    int duel = compute_duel<Traits>(state.board, ctx);
    if (!Traits::are_teammates(real_player, 0)) duel = -duel;
    out_margin = duel;
    return get_game_result_for_player<Traits>(state, ctx, real_player);
}

template <typename Traits>
DuelResult run_dp_distill_duel(ProYamsNet& model, torch::Device device,
                                const PrecomputedTables& tables_real,
                                const PrecomputedTables& tables_distilled,
                                int num_games, uint64_t base_seed, int num_threads) {
    model.eval();

    DuelResult total;
    total.total_games = num_games;
    if (num_games <= 0) return total;

    const int nthreads = std::clamp(num_threads, 1, num_games);
    std::vector<DuelResult> partials(nthreads);
    std::vector<std::thread> pool;
    pool.reserve(nthreads);

    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&, t]() {
            DuelResult& res = partials[t];
            for (int i = t; i < num_games; i += nthreads) {
                RNG rng(base_seed + static_cast<uint64_t>(i));
                int real_player = i % 2;
                if (real_player == 0) res.games_as_p0++;
                else                  res.games_as_p1++;

                int margin = 0;
                double outcome = play_duel_game<Traits>(
                    model, device, tables_real, tables_distilled, real_player, rng, margin);
                res.margin_sum += margin;

                if (outcome == 1.0) {
                    res.real_wins++;
                    if (real_player == 0) res.real_wins_as_p0++;
                    else                  res.real_wins_as_p1++;
                } else if (outcome == 0.0) {
                    res.distilled_wins++;
                } else {
                    res.draws++;
                }
            }
        });
    }
    for (auto& th : pool) th.join();

    for (const auto& p : partials) {
        total.real_wins       += p.real_wins;
        total.distilled_wins  += p.distilled_wins;
        total.draws           += p.draws;
        total.real_wins_as_p0 += p.real_wins_as_p0;
        total.real_wins_as_p1 += p.real_wins_as_p1;
        total.games_as_p0     += p.games_as_p0;
        total.games_as_p1     += p.games_as_p1;
        total.margin_sum      += p.margin_sum;
    }
    return total;
}

template <typename Traits>
int run_variant(const std::string& label, const std::string& checkpoint_path,
                 const PrecomputedTables& tables_real,
                 const PrecomputedTables& tables_distilled,
                 int num_games, uint64_t seed, int num_threads, torch::Device device) {
    ModelConfig ckpt_cfg = ModelTrainer::config_from_checkpoint(checkpoint_path);
    ModelTrainer trainer(ckpt_cfg, device);
    int step = 0;
    double temp = 1.0, eps = 0.0;
    trainer.load_checkpoint(checkpoint_path, step, temp, eps);

    std::cout << "[" << label << "] checkpoint=" << checkpoint_path
              << " step=" << step << " games=" << num_games << " threads=" << num_threads
              << "\n";

    auto t0 = std::chrono::steady_clock::now();
    DuelResult r = run_dp_distill_duel<Traits>(trainer.model_mut(), device,
                                                tables_real, tables_distilled,
                                                num_games, seed, num_threads);
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    constexpr bool is_2v2 = std::is_same_v<Traits, Yams2v2>;
    std::cout << "\n=== " << label << " (" << (is_2v2 ? "2v2" : "1v1")
              << ", " << r.total_games << " games, " << secs << "s"
              << ", " << (r.total_games / std::max(secs, 1e-9)) << " games/s) ===\n"
              << "  real-tables win rate:      " << r.real_win_rate() << "\n"
              << "  distilled-tables win rate: "
              << (r.total_games > 0 ? static_cast<double>(r.distilled_wins) / r.total_games : 0.0)
              << "\n"
              << "  draws:                     " << r.draws << "\n"
              << "  real win rate as P0/team0: "
              << (r.games_as_p0 > 0 ? static_cast<double>(r.real_wins_as_p0) / r.games_as_p0 : 0.0)
              << "\n"
              << "  real win rate as P1/team1: "
              << (r.games_as_p1 > 0 ? static_cast<double>(r.real_wins_as_p1) / r.games_as_p1 : 0.0)
              << "\n"
              << "  avg duel margin (real - distilled): "
              << (r.total_games > 0 ? r.margin_sum / r.total_games : 0.0) << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    torch::set_num_threads(1);
    at::set_num_interop_threads(1);

    int num_games = 10000;
    uint64_t seed = 0;
    int num_threads = 16;
    // Note: no ".model" suffix -- ModelTrainer::load_checkpoint appends it.
    std::string ckpt_1v1 = "/home/sorin/pro-yams/models/weights/1v1/best";
    std::string ckpt_2v2 = "/home/sorin/pro-yams/models/weights/2v2/best";
    std::string real_cache = "cache/dp_tables/dp_v1.bin";
    std::string distilled_cache = "cache/dp_tables/dp_v1_distilled.bin";
    std::string only_variant;  // "" = both

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--games") num_games = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--threads") num_threads = std::stoi(next());
        else if (a == "--ckpt-1v1") ckpt_1v1 = next();
        else if (a == "--ckpt-2v2") ckpt_2v2 = next();
        else if (a == "--real-cache") real_cache = next();
        else if (a == "--distilled-cache") distilled_cache = next();
        else if (a == "--variant") only_variant = next();
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 1;
        }
    }

    torch::Device device = torch::cuda::is_available()
                           ? torch::Device(torch::kCUDA)
                           : torch::Device(torch::kCPU);
    std::cout << "device=" << (device.is_cuda() ? "cuda" : "cpu") << "\n";

    std::cout << "Building golden tables + loading real dp_tables from " << real_cache << " ...\n";
    ::setenv("DP_TABLES_CACHE", real_cache.c_str(), 1);
    PrecomputedTables tables_real;
    init_precomputed_tables(tables_real);

    std::cout << "Building golden tables + loading distilled dp_tables from "
              << distilled_cache << " ...\n";
    ::setenv("DP_TABLES_CACHE", distilled_cache.c_str(), 1);
    PrecomputedTables tables_distilled;
    init_precomputed_tables(tables_distilled);
    ::unsetenv("DP_TABLES_CACHE");

    int rc = 0;
    if (only_variant.empty() || only_variant == "1v1") {
        rc |= run_variant<Yams1v1>("1v1", ckpt_1v1, tables_real, tables_distilled,
                                    num_games, seed, num_threads, device);
    }
    if (only_variant.empty() || only_variant == "2v2") {
        rc |= run_variant<Yams2v2>("2v2", ckpt_2v2, tables_real, tables_distilled,
                                    num_games, seed, num_threads, device);
    }
    return rc;
}
