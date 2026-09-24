// Read-only exact one-turn capability probe. These binary scoring objectives
// are descriptive proxies, not win probabilities or full-game optimal values.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include "engine/tensor.h"
#include "solver/solver.h"
#include "tools/dp_risk_from_tensor_1v1.h"

using G = Yams1v1;
int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: probe_turn_flexibility V4_F32");
    auto tables = std::make_unique<PrecomputedTables>(); init_precomputed_tables(*tables);
    auto buffers = std::make_unique<SolverBuffers>();
    std::ifstream input(argv[1],std::ios::binary);
    if (!input) throw std::runtime_error("cannot open input");
    std::array<float,1340> x;
    size_t row=0,solves=0;
    double elapsed=0;
    std::cout << std::setprecision(17) << "row,filled,player,goal,all,c0,c1,c2,c3,c4,c5,premium,seconds\n";
    while (input.read(reinterpret_cast<char*>(x.data()),sizeof(x))) {
        auto board=dp_risk::board_from_v1(x.data());
        GameContextT<G> ctx{}; rebuild_context_from_board<G>(board,ctx);
        for (int p=0;p<2;++p) {
            GameStateT<G> state{}; state.board=board; state.board.current_player=p;
            state.rolls_left=2; for (auto& d:state.dice) d=1;
            solver_get_requests<G>(state,ctx,*tables,*buffers);
            if (!buffers->request_count) throw std::runtime_error("empty player board");
            auto eval=[&](int goal,int column) {
                for (int i=0;i<buffers->request_count;++i) {
                    const auto& r=buffers->requests[i];
                    const bool allowed=column<0 || r.placement.column==column;
                    buffers->evs[i]=allowed && (goal==-1 || (goal>=0 && r.score>0 &&
                        (goal==0 || 5*r.score>=4*kMaxScorePerRow[r.placement.row])));
                }
                buffers->dp_computed=false;
                const double v=solver_compute_pre_roll_ev<G>(state.board,ctx,*tables,*buffers);
                ++solves;
                if (!std::isfinite(v) || v < -1e-12 || v>1+1e-12)
                    throw std::runtime_error("invalid probability");
                return v;
            };
            if (row<8 && (std::abs(eval(-1,-1)-1)>1e-12 || std::abs(eval(-2,-1))>1e-12))
                throw std::runtime_error("constant objective identity failed");
            std::array<double,7> previous{};
            for (int goal=0;goal<2;++goal) {
                const auto begin=std::chrono::steady_clock::now();
                std::array<double,7> v;
                for (int c=-1;c<6;++c) v[c+1]=eval(goal,c);
                const double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
                elapsed+=dt;
                const double best=*std::max_element(v.begin()+1,v.end());
                if (v[0]+1e-12<best) throw std::runtime_error("union monotonicity failed");
                if (goal==1) for (int c=0;c<7;++c)
                    if (v[c]>previous[c]+1e-12) throw std::runtime_error("threshold monotonicity failed");
                std::cout << row << ',' << board.cells_filled << ',' << p << ',' << goal;
                for (double value:v) std::cout << ',' << value;
                std::cout << ',' << v[0]-best << ',' << dt << '\n';
                previous=v;
            }
        }
        ++row;
    }
    if (!input.eof() || input.gcount() || !row) throw std::runtime_error("invalid input length");
    std::cerr << "boards=" << row << " solves=" << solves << " dp_seconds=" << elapsed << '\n';
} catch (const std::exception& e) {std::cerr << e.what() << '\n';return 1;}
