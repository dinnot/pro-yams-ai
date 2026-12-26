// batch_tensor_check — does generate_tensor_batch (the incremental path the
// solver and every server use) produce the same afterstate tensors as
// apply_placement + generate_tensor (the full path the fixtures test), at
// real mid-game positions? Plays heuristic games and compares every afterstate
// request at every turn. Reports mismatching positions per tensor offset range.
// --time: also time both paths (per afterstate tensor) -- the batch path
// recomputes only the placed column's per-column data, the full path all of it,
// and both write every feature, so the difference isolates the per-column cost.
// Usage: batch_tensor_check --variant 1v1|2v2 [--games N] [--seed S] [--time]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "engine/game_flow.h"
#include "engine/placement.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "heuristic/heuristic_bot.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"

namespace {
template <typename Traits>
int run(int games, uint64_t seed, bool time_paths) {
    using Clock = std::chrono::steady_clock;
    double batch_us = 0, full_us = 0;
    PrecomputedTables tables;
    init_precomputed_tables(tables);
    std::vector<float> batch(static_cast<size_t>(kMaxAfterstateRequests) * Traits::kTensorSize);
    std::vector<float> single(Traits::kTensorSize);
    long positions = 0, requests = 0, bad_requests = 0;
    double worst = 0;
    int worst_offset = -1;
    std::map<int, long> bad_by_offset;
    for (int g = 0; g < games; ++g) {
        RNG rng(seed + g);
        GameStateT<Traits> state;
        GameContextT<Traits> ctx;
        init_game<Traits>(state, ctx, rng);
        SolverBuffers buffers{};
        while (!is_terminal<Traits>(state.board)) {
            // Final-roll requests for the current dice (what the solver batches).
            GameStateT<Traits> probe = state;
            probe.rolls_left = 0;
            solver_get_requests<Traits>(probe, ctx, tables, buffers);
            const int p = state.board.current_player;
            const int n = buffers.request_count;
            const auto t0 = Clock::now();
            generate_tensor_batch<Traits>(state.board, ctx, p, buffers.requests, n, tables, batch.data());
            batch_us += std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            for (int i = 0; i < n; ++i) {
                BoardStateT<Traits> b = state.board;
                GameContextT<Traits> c = ctx;
                apply_placement<Traits>(p, buffers.requests[i].placement.column, buffers.requests[i].placement.row,
                                        buffers.requests[i].score, b, c);
                const auto t1 = Clock::now();
                generate_tensor<Traits>(b, c, p, tables, single.data());
                full_us += std::chrono::duration<double, std::micro>(Clock::now() - t1).count();
                bool bad = false;
                for (int f = 0; f < Traits::kTensorSize; ++f) {
                    const double d = std::abs(batch[static_cast<size_t>(i) * Traits::kTensorSize + f] - single[f]);
                    if (d > 1e-5) { bad = true; ++bad_by_offset[f]; }
                    if (d > worst) { worst = d; worst_offset = f; }
                }
                bad_requests += bad;
                ++requests;
            }
            ++positions;
            heuristic_play_turn<Traits>(state, ctx, tables, buffers, rng, HeuristicVersion::V2);
        }
    }
    std::cout << "positions " << positions << "  afterstates " << requests << "  mismatching afterstates "
              << bad_requests << "  worst |diff| " << worst << " at offset " << worst_offset
              << "  (kTensorSize " << Traits::kTensorSize << ")\n";
    if (time_paths && requests > 0)
        std::cout << "per afterstate tensor: batch path " << batch_us / requests << " us, full path "
                  << full_us / requests << " us (single-threaded)\n";
    int shown = 0;
    std::vector<std::pair<long, int>> top;
    for (auto& [f, c] : bad_by_offset) top.push_back({c, f});
    std::sort(top.rbegin(), top.rend());
    for (auto& [c, f] : top) { if (shown++ >= 12) break; std::cout << "  offset " << f << ": " << c << " mismatches\n"; }
    return bad_requests == 0 ? 0 : 3;
}
}  // namespace

int main(int argc, char** argv) {
    std::string variant = "1v1";
    int games = 3;
    uint64_t seed = 99;
    bool time_paths = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--variant") variant = next();
        else if (a == "--games") games = std::stoi(next());
        else if (a == "--seed") seed = std::stoull(next());
        else if (a == "--time") time_paths = true;
    }
    return variant == "2v2" ? run<Yams2v2>(games, seed, time_paths) : run<Yams1v1>(games, seed, time_paths);
}
