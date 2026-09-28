// dp_cache_profile — where does a distilled-DP decision spend its time, and
// what does exact memoisation (CachingDpBackend) buy?
//
// Plays the same seeded games three times on CPU with the distilled backend:
//   plain    — DistilledDpBackend as deployed on the VPS
//   profile  — wrapped, counting only: DP calls/turn, distinct keys/turn, DP time
//   cached   — wrapped with exact caching
// and checks that `cached` ends every game on exactly the same board as `plain`.
//
// Usage: dp_cache_profile --variant 1v1|2v2 --ckpt STEM [--games N] [--seed S]
//                         [--artifacts DIR] [--max-entries N]
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "engine/game_flow.h"
#include "engine/game_traits.h"
#include "engine/scoring.h"
#include "model/trainer.h"
#include "solver/dp_tables_caching.h"
#include "solver/dp_tables_distilled.h"
#include "solver/precomputed_tables.h"
#include "tools/versioned_nn_play_turn.h"

namespace {

struct Run {
    std::vector<double> turn_us;
    std::vector<uint64_t> board_hash;   // one per game
    double wall_s = 0;
};

template <typename Traits>
uint64_t hash_board(const BoardStateT<Traits>& b) {
    uint64_t h = 1469598103934665603ULL;
    for (int p = 0; p < Traits::kNumPlayers; ++p)
        for (int c = 0; c < kNumColumns; ++c)
            for (int r = 0; r < kNumRows; ++r) {
                h ^= static_cast<uint8_t>(b.cells[p][c][r]);
                h *= 1099511628211ULL;
            }
    return h;
}

template <typename Traits>
Run play(ProYamsNet& model, const PrecomputedTables& tables, int games, uint64_t seed,
         const std::function<void()>& per_turn = {}) {
    Run run;
    torch::Device cpu(torch::kCPU);
    const auto w0 = std::chrono::steady_clock::now();
    for (int g = 0; g < games; ++g) {
        RNG rng(seed + static_cast<uint64_t>(g));
        GameStateT<Traits> state;
        GameContextT<Traits> ctx;
        SolverBuffers buffers{};
        SolverConfig greedy;
        std::vector<float> rows(static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);
        init_game<Traits>(state, ctx, rng);
        while (!is_terminal<Traits>(state.board)) {
            const auto t0 = std::chrono::steady_clock::now();
            versioned_nn_play_turn<Traits>(model, cpu, state, ctx, tables, buffers, rows, greedy, rng);
            run.turn_us.push_back(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count());
            if (per_turn) per_turn();
        }
        run.board_hash.push_back(hash_board<Traits>(state.board));
    }
    run.wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
    return run;
}

double pct(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[std::min(v.size() - 1, static_cast<size_t>(q * v.size()))];
}

void summary(const char* label, const Run& r) {
    double sum = 0;
    for (double x : r.turn_us) sum += x;
    std::cout << label << ": turns " << r.turn_us.size() << "  mean " << sum / r.turn_us.size() / 1000
              << " ms  p50 " << pct(r.turn_us, .5) / 1000 << " ms  p95 " << pct(r.turn_us, .95) / 1000
              << " ms  wall " << r.wall_s << " s\n";
}

template <typename Traits>
int run(const std::string& ckpt, int games, uint64_t seed, const std::string& artifacts, size_t max_entries,
        size_t curve_capacity) {
    torch::Device cpu(torch::kCPU);
    torch::set_num_threads(1);
    auto cfg = ModelTrainer::config_from_checkpoint(ckpt);
    ModelTrainer trainer(cfg, cpu);
    trainer.load_weights(ckpt);
    auto model = trainer.clone_for_inference(cpu);
    model->eval();
    torch::NoGradGuard no_grad;

    ::setenv("PRO_YAMS_NO_DP", "1", 1);
    // mode: 0 plain, 1 profile (count only), 2 point cache, 3 curve cache, 4 curve + point cache
    auto make_tables = [&](int mode) {
        auto t = std::make_unique<PrecomputedTables>();
        init_precomputed_tables(*t);
        auto inner = std::make_unique<DistilledDpBackend>(artifacts, cpu);
        if (mode >= 3) inner->set_curve_cache_capacity(curve_capacity);
        if (mode == 0 || mode == 3) t->dp_tables.distilled = std::move(inner);
        else t->dp_tables.distilled = std::make_unique<CachingDpBackend>(std::move(inner), mode != 1, max_entries);
        return t;
    };

    auto plain_tables = make_tables(0);
    Run plain = play<Traits>(*model, *plain_tables, games, seed);
    summary("plain  ", plain);

    auto prof_tables = make_tables(1);
    auto* prof = static_cast<CachingDpBackend*>(prof_tables->dp_tables.distilled.get());
    std::array<double, 6> calls{}, distinct{};
    double dp_seconds = 0;
    Run profile = play<Traits>(*model, *prof_tables, games, seed, [&] {
        const auto s = prof->stats();
        for (int m = 0; m < 6; ++m) { calls[m] += s.calls[m]; distinct[m] += s.misses[m]; }
        dp_seconds += s.inner_seconds;
        prof->reset_stats();            // distinct keys are counted per turn
    });
    summary("profile", profile);
    const char* names[6] = {"upper_prob", "upper_ev", "middle_prob", "middle_ev", "lower_prob", "lower_ev"};
    const double turns = static_cast<double>(profile.turn_us.size());
    double total_turn_s = 0;
    for (double x : profile.turn_us) total_turn_s += x / 1e6;
    std::cout << "  DP time share: " << 100 * dp_seconds / total_turn_s << "% of turn time\n";
    for (int m = 0; m < 6; ++m)
        std::cout << "  " << names[m] << ": " << calls[m] / turns << " calls/turn, "
                  << distinct[m] / turns << " distinct/turn\n";

    auto cache_tables = make_tables(2);
    auto* cache = static_cast<CachingDpBackend*>(cache_tables->dp_tables.distilled.get());
    Run cached = play<Traits>(*model, *cache_tables, games, seed);
    summary("cached ", cached);
    const auto cs = cache->stats();
    uint64_t c = 0, m = 0;
    for (int k = 0; k < 6; ++k) { c += cs.calls[k]; m += cs.misses[k]; }
    std::cout << "  hit rate " << 100.0 * (c - m) / std::max<uint64_t>(c, 1) << "%, entries " << cs.entries
              << " (cap " << max_entries << ", clears " << cs.clears << "), approx memory "
              << cs.entries * 48 / 1e6 << " MB\n";
    auto identical = [&](const Run& r) {
        int same = 0;
        for (size_t g = 0; g < plain.board_hash.size(); ++g) same += plain.board_hash[g] == r.board_hash[g];
        std::cout << "  identical final boards vs plain: " << same << "/" << plain.board_hash.size() << "\n";
        return same == static_cast<int>(plain.board_hash.size());
    };
    bool ok = identical(cached);

    auto curve_tables = make_tables(3);
    Run curve = play<Traits>(*model, *curve_tables, games, seed);
    summary("curve  ", curve);
    std::cout << "  curve cache capacity " << curve_capacity << " per table (~"
              << curve_capacity * (100 + 212) * 4 / 1e6 << " MB max)\n";
    ok = identical(curve) && ok;

    auto both_tables = make_tables(4);
    Run both = play<Traits>(*model, *both_tables, games, seed);
    summary("curve+point", both);
    ok = identical(both) && ok;
    return ok ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
    std::string variant = "1v1", ckpt, artifacts = "/home/sorin/pro-yams/models/dp-features";
    int games = 2;
    uint64_t seed = 7;
    size_t max_entries = 1u << 18, curve_capacity = 4096;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--variant") variant = next();
        else if (a == "--ckpt") ckpt = next();
        else if (a == "--games") games = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--artifacts") artifacts = next();
        else if (a == "--max-entries") max_entries = std::stoull(next());
        else if (a == "--curve-capacity") curve_capacity = std::stoull(next());
    }
    if (ckpt.empty()) { std::cerr << "--ckpt required\n"; return 2; }
    return variant == "2v2" ? run<Yams2v2>(ckpt, games, seed, artifacts, max_entries, curve_capacity)
                            : run<Yams1v1>(ckpt, games, seed, artifacts, max_entries, curve_capacity);
}
