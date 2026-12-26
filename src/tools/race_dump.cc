// race_dump — sanity statistics for the Group R inputs over heuristic games, and tensor speed.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "engine/duel.h"
#include "engine/scoring.h"
#include "engine/game_flow.h"
#include "engine/placement.h"
#include "engine/tensor.h"
#include "heuristic/heuristic_bot.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
// race_dump rows OUT GAMES: one random afterstate per turn, 2v2, packed float32.
static void rows2v2(const PrecomputedTables& tables, const char* path, int games) {
    using T = Yams2v2; std::FILE* f = std::fopen(path, "wb");
    std::vector<float> x(static_cast<size_t>(kMaxAfterstateRequests) * T::kTensorSize);
    for (int g = 0; g < games; ++g) {
        RNG rng(5000 + g); GameStateT<T> s; GameContextT<T> c; init_game<T>(s, c, rng); SolverBuffers b{};
        while (!is_terminal<T>(s.board)) {
            GameStateT<T> p = s; p.rolls_left = 0; solver_get_requests<T>(p, c, tables, b);
            const int r = rng.uniform_int(0, b.request_count - 1);
            generate_tensor_batch<T>(s.board, c, s.board.current_player, &b.requests[r], 1, tables, x.data());
            std::fwrite(x.data(), sizeof(float), T::kTensorSize, f);
            heuristic_play_turn<T>(s, c, tables, b, rng, HeuristicVersion::V2);
        }
    }
    std::fclose(f);
}
template <typename T> void run(const PrecomputedTables& tables, int games) {
    const int N = T::kTensorSize, base = N - T::kGroupRSize;
    std::vector<float> x(static_cast<size_t>(kMaxAfterstateRequests) * N);
    std::vector<double> lo(N, 1e9), hi(N, -1e9), sum(N); long n = 0, bad = 0; double us = 0; long reqs = 0;
    for (int g = 0; g < games; ++g) {
        RNG rng(900 + g); GameStateT<T> s; GameContextT<T> c; init_game<T>(s, c, rng); SolverBuffers b{};
        while (!is_terminal<T>(s.board)) {
            GameStateT<T> p = s; p.rolls_left = 0; solver_get_requests<T>(p, c, tables, b);
            std::fill(x.begin(), x.end(), std::nanf(""));
            auto t0 = std::chrono::steady_clock::now();
            generate_tensor_batch<T>(s.board, c, s.board.current_player, b.requests, b.request_count, tables, x.data());
            us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(); reqs += b.request_count;
            for (int r = 0; r < b.request_count; ++r) { ++n; for (int f = 0; f < N; ++f) { const float v = x[size_t(r) * N + f];
                if (!std::isfinite(v)) { ++bad; continue; } lo[f] = std::min<double>(lo[f], v); hi[f] = std::max<double>(hi[f], v); sum[f] += v; } }
            heuristic_play_turn<T>(s, c, tables, b, rng, HeuristicVersion::V2);
        }
    }
    std::printf("size %d afterstates %ld non-finite %ld  us/afterstate %.2f\n", N, n, bad, us / reqs);
    long dead = 0; double worst = 0; for (int f = base; f < N; ++f) { dead += hi[f] - lo[f] < 1e-6; worst = std::max(worst, std::max(std::abs(lo[f]), hi[f])); }
    std::printf("group R: constant inputs %ld, largest |value| %.2f\n", dead, worst);
    for (int f = 0; f < 38; ++f) { double l = 1e9, h = -1e9, m = 0; for (int c = 0; c < 6; ++c) { l = std::min(l, lo[base + c * 38 + f]); h = std::max(h, hi[base + c * 38 + f]); m += sum[base + c * 38 + f] / n / 6; }
        std::printf("%2d %.3f %.3f %.3f%s", f, l, m, h, f % 4 == 3 ? "\n" : "  | "); }
    std::puts("");
}
int main(int argc, char** argv) { PrecomputedTables t; init_precomputed_tables(t);
    if (argc == 4 && std::string(argv[1]) == "rows") { rows2v2(t, argv[2], std::atoi(argv[3])); return 0; }
    run<Yams1v1>(t, 6); run<Yams2v2>(t, 3); }
