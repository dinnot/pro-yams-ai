// Read-only descriptor probe. Optimize a fixed within-column allocation of
// the same existing DP opportunity budget, not actual full-game turn usage.
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "tools/dp_risk_from_tensor_1v1.h"

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: probe_dp_turn_allocation V4_STATES_F32");
    auto tables = std::make_unique<PrecomputedTables>(); init_precomputed_tables(*tables);
    std::ifstream input(argv[1],std::ios::binary);
    std::array<float,1340> x;
    size_t row = 0, samples = 0;
    std::cout << "row,filled,player,column,tier,budget,empty_upper,empty_middle,empty_lower,old_upper,old_middle,old_lower,best_upper,best_middle,best_lower,old_ev,best_ev\n";
    while (input.read(reinterpret_cast<char*>(x.data()),sizeof(x))) {
        const size_t index = row++;
        if (index%32) continue;
        const auto board = dp_risk::board_from_v1(x.data());
        GameContextT<Yams1v1> ctx{}; rebuild_context_from_board<Yams1v1>(board,ctx);
        int remaining[2]{};
        for (int p = 0; p < 2; ++p) for (int c = 0; c < 6; ++c) for (int r = 0; r < 13; ++r)
            remaining[p] += board.cells[p][c][r] == kCellEmpty;
        for (int p = 0; p < 2; ++p) for (int c = 0; c < 6; ++c) {
            int8_t su[6],sm[3],sl[5]; int eu,em,el;
            build_Sc<Yams1v1>(p,c,board,ctx,su,sm,sl,eu,em,el);
            const int empty = eu+em+el;
            const int budgets[3] = {empty,(empty+remaining[p])/2,remaining[p]};
            const auto variant = get_variant(c);
            double u[79]{},m[79]{},l[79]{};
            for (int t = eu; t <= remaining[p]; ++t) u[t]=get_upper_ev(tables->dp_tables,variant,su,t,ctx.upper_sum[p][c]);
            for (int t = em; t <= remaining[p]; ++t) m[t]=get_middle_ev(tables->dp_tables,variant,sm,t);
            for (int t = el; t <= remaining[p]; ++t) l[t]=get_lower_ev(tables->dp_tables,variant,sl,t);
            for (int tier = 0; tier < 3; ++tier) {
                const int budget = budgets[tier]; int tu,tm,tl;
                apportion_turns(budget,eu,em,el,tu,tm,tl);
                const double old = u[tu]+m[tm]+l[tl];
                double best = old; int bu=tu,bm=tm,bl=tl;
                for (int a = eu; a <= budget-em-el; ++a) for (int b = em; b <= budget-a-el; ++b) {
                    const int cc = budget-a-b;
                    const double value = u[a]+m[b]+l[cc];
                    if (value > best) {best=value;bu=a;bm=b;bl=cc;}
                }
                if (!std::isfinite(best) || !std::isfinite(old) || old < -1e8)
                    throw std::runtime_error("invalid DP query");
                std::cout << index << ',' << board.cells_filled << ',' << p << ',' << c << ',' << tier << ',' << budget << ','
                    << eu << ',' << em << ',' << el << ',' << tu << ',' << tm << ',' << tl << ',' << bu << ',' << bm << ',' << bl << ',' << old << ',' << best << '\n';
            }
        }
        ++samples;
    }
    if (!input.eof() || input.gcount() || !samples) throw std::runtime_error("invalid sample file");
} catch (const std::exception& e) {std::cerr << e.what() << '\n';return 1;}
