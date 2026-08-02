// ===========================================================================
// dp_t5_probe — can the upper-section variance table be shrunk, or skipped?
//
// Adding a variance feature to the NN tensor requires Var(X) for the upper
// section, which today comes from dp_t5 (E[X^2], 79 x 5 x 6400 x 112 floats =
// 1.13 GB dense). dp_t5 ships in neither the distilled bundle nor the
// DPDistilledBackend interface, so a tensor consuming it would silently read
// zeros on the on-device path (get_upper_ev_sq returns 0 when a backend is
// set) — train/serve skew with no error raised.
//
// Before building a distillation pipeline for it, this asks the cheaper
// question: is sigma PREDICTABLE from what the bundle already ships? Upper EV
// (dp_t4) is already distilled to t4.dpml, and (T, variant, current_sum,
// per-cell fill state) are free at query time. If sigma is a smooth function
// of those, no new artifact is needed — just a closed form both paths compute
// identically.
//
// SAMPLING: the table's `sc` axis is a QUANTIZED 6-cell state while `S` is the
// exact current upper sum, so the two are correlated — drawing them
// independently lands on (state, sum) pairs that never occur and reads
// meaningless cells (they show up as negative variances). This therefore
// samples the way the tensor generator does: play real games with the
// heuristic bot, and at every afterstate replicate compute_pc_data's query
// (build_Sc -> apportion_turns -> get_upper_ev / get_upper_ev_sq) for each
// (player, column). That also yields the right distribution for judging
// approximation error — accuracy only matters where the queries actually land.
//
// No libtorch: the heuristic bot supplies a realistic policy, matching
// golden_gen / tensor_fixture_gen's dependency shape.
//
// Usage:
//   dp_t5_probe --games 300 --out /tmp/t5.csv
// ===========================================================================

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "engine/board_state.h"
#include "engine/game_context.h"
#include "engine/game_flow.h"
#include "engine/game_state.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "heuristic/heuristic_bot.h"
#include "solver/dp_eval.h"
#include "solver/dp_tables.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"   // SolverBuffers

namespace {

using Traits = Yams1v1;

struct Sample {
    int   T, variant, TU, S, EU, n_scratch, banked, sc;
    float eu, eu_sq;
};

void emit(std::ofstream& f, const Sample& r) {
    const double var = std::max(0.0,
        static_cast<double>(r.eu_sq) - static_cast<double>(r.eu) * r.eu);
    f << r.T << ',' << r.variant << ',' << r.TU << ',' << r.S << ',' << r.sc << ','
      << r.EU << ',' << r.n_scratch << ',' << r.banked << ','
      << r.eu << ',' << r.eu_sq << ',' << var << ',' << std::sqrt(var) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    int games = 300;
    std::string out = "t5_probe.csv";
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--games" && i + 1 < argc) games = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else { std::cerr << "usage: dp_t5_probe [--games N] [--out PATH] [--seed N]\n"; return 2; }
    }

    std::cout << "Loading dense DP tables (~3.4 GB cache) ...\n" << std::flush;
    PrecomputedTables tables;
    init_precomputed_tables(tables);
    const DPTables& dp = tables.dp_tables;
    if (dp.dp_t4.empty() || dp.dp_t5.empty()) {
        std::cerr << "dp_t5_probe: dense dp_t4/dp_t5 not loaded\n";
        return 1;
    }

    std::ofstream f(out);
    if (!f) { std::cerr << "dp_t5_probe: cannot write " << out << "\n"; return 1; }
    f << "T,variant,TU,S,sc,EU,n_scratch,banked,eu,eu_sq,var,sigma\n";

    int64_t rows = 0, negative = 0;
    for (int g = 0; g < games; ++g) {
        GameStateT<Traits>   state;
        GameContextT<Traits> ctx;
        RNG rng(seed + static_cast<uint64_t>(g));
        SolverBuffers hbuffers{};
        init_game<Traits>(state, ctx, rng);

        while (!is_terminal<Traits>(state.board)) {
            heuristic_play_turn<Traits>(state, ctx, tables, hbuffers, rng);

            const int filled_total = state.board.cells_filled;
            for (int p = 0; p < Traits::kNumPlayers; ++p) {
                int player_filled = 0;
                for (int c = 0; c < kNumColumns; ++c)
                    for (int r = 0; r < kNumRows; ++r)
                        if (state.board.cells[p][c][r] != kCellEmpty) ++player_filled;

                for (int col = 0; col < kNumColumns; ++col) {
                    int8_t Sc_U[6], Sc_M[3], Sc_L[5];
                    int EU, EM, EL;
                    build_Sc<Traits>(p, col, state.board, ctx, Sc_U, Sc_M, Sc_L, EU, EM, EL);
                    if (EU == 0) continue;   // upper resolved: variance is 0 by construction

                    // Mirror compute_pc_data's three horizon tiers.
                    const int T_min = EU + EM + EL;
                    const int T_max = std::max(T_min, 78 - player_filled);
                    const int Ts[3] = {T_min, (T_min + T_max) / 2, T_max};
                    const Variant v = get_variant(col);
                    const int S = ctx.upper_sum[p][col];

                    int n_scratch = 0, banked = 0;
                    for (int i = 0; i < 6; ++i) {
                        if (Sc_U[i] == 0) ++n_scratch;
                        else if (Sc_U[i] > 0) banked += Sc_U[i];
                    }

                    for (int ti = 0; ti < 3; ++ti) {
                        int TU, TM, TL;
                        apportion_turns(Ts[ti], EU, EM, EL, TU, TM, TL);
                        const float eu    = get_upper_ev   (dp, v, Sc_U, TU, S);
                        const float eu_sq = get_upper_ev_sq(dp, v, Sc_U, TU, S);
                        if (!(eu > -1e10f) || !(eu_sq > -1e10f)) continue;
                        if (static_cast<double>(eu_sq) - static_cast<double>(eu) * eu < -1e-3)
                            ++negative;
                        emit(f, Sample{Ts[ti], static_cast<int>(v), TU, S, EU,
                                    n_scratch, banked, encode_upper(Sc_U), eu, eu_sq});
                        ++rows;
                    }
                }
            }
            (void)filled_total;
        }
    }

    std::cout << "Wrote " << rows << " rows from " << games << " games to " << out << "\n";
    std::cout << "  materially negative variances: " << negative
              << " (" << (100.0 * static_cast<double>(negative) /
                          static_cast<double>(std::max<int64_t>(1, rows)))
              << "%)\n";
    return 0;
}
