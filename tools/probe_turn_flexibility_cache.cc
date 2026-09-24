// Prototype exact binary-goal memoization. Validate every result against the
// frozen native operator; benchmark separately after validation warms the cache.
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "engine/tensor.h"
#include "engine/game_rules.h"
#include "solver/solver.h"
#include "tools/dp_risk_from_tensor_1v1.h"
using G=Yams1v1;
using Mask=std::array<uint64_t,4>;
struct Operator {
    const PrecomputedTables& t;
    Mask raw[13][101]{};
    std::unordered_map<std::string,double> cache;
    size_t calls=0,misses=0;
    Operator(const PrecomputedTables& tables):t(tables) {
        for (int r=0;r<13;++r) for (int sid=0;sid<252;++sid)
            raw[r][t.score_tables.dice_score[sid][r]][sid/64]|=uint64_t(1)<<(sid%64);
    }
    double solve(const Mask& stop,const Mask& final,bool lucky,bool turbo_only) {
        std::string key(65,'\0');std::memcpy(key.data(),stop.data(),32);
        std::memcpy(key.data()+32,final.data(),32);key[64]=lucky+2*turbo_only;
        ++calls;
        if (auto it=cache.find(key);it!=cache.end()) return it->second;
        ++misses;
        double v0[252],v1[252],v2[252],held[792];
        auto bit=[](const Mask& m,int sid){return double((m[sid/64]>>(sid%64))&1);};
        for (int sid=0;sid<252;++sid) v0[sid]=bit(final,sid);
        auto transition=[&](const double* in) {
            for (int hid=0;hid<t.num_held_configs;++hid) {
                double value=0;
                for (int i=0;i<t.transition_count[hid];++i) {
                    const auto& tr=t.all_transitions[t.transition_offset[hid]+i];
                    value+=tr.probability*in[tr.target_state_id];
                }
                held[hid]=value;
            }
        };
        transition(v0);
        for (int sid=0;sid<252;++sid) {
            v1[sid]=bit(stop,sid);
            if (!turbo_only) for (int m=0;m<32;++m) v1[sid]=std::max(v1[sid],held[t.moves[sid][m]]);
        }
        transition(v1);
        for (int sid=0;sid<252;++sid) {
            v2[sid]=bit(stop,sid);
            for (int m=0;m<32;++m) v2[sid]=std::max(v2[sid],held[t.moves[sid][m]]);
            if (game_rules().yams_first_roll_bonus && t.id_to_state[sid][0]==t.id_to_state[sid][4]) v2[sid]=lucky;
        }
        double value=0;const int hid=t.moves[0][0];
        for (int i=0;i<t.transition_count[hid];++i) {
            const auto& tr=t.all_transitions[t.transition_offset[hid]+i];
            value+=tr.probability*v2[tr.target_state_id];
        }
        cache.emplace(std::move(key),value);return value;
    }
    std::array<double,7> evaluate(const BoardStateT<G>& board,const GameContextT<G>& ctx,SolverBuffers& b) {
        Mask cols[6]{};bool luck[6]{};
        for (int i=0;i<b.request_count;++i) {
            const auto& r=b.requests[i];
            if (r.score<=0 || 5*r.score<4*kMaxScorePerRow[r.placement.row]) continue;
            for (int w=0;w<4;++w) cols[r.placement.column][w]|=raw[r.placement.row][r.score][w];
        }
        for (int i=0;i<b.num_legal_cells;++i) {
            const int c=b.cell_cols[i],r=b.cell_rows[i];
            const int score=calculate_yams_bonus_score<G>(r,board.current_player,c,board,ctx);
            luck[c]=luck[c] || (score>0 && 5*score>=4*kMaxScorePerRow[r]);
        }
        std::array<double,7> result;
        for (int selected=-1;selected<6;++selected) {
            Mask stop{},final{};bool lucky=false;
            for (int c=0;c<6;++c) if (selected<0 || selected==c) {
                lucky=lucky || luck[c];
                for (int w=0;w<4;++w) {stop[w]|=cols[c][w];if(c!=kColTurbo)final[w]|=cols[c][w];}
            }
            result[selected+1]=solve(stop,final,lucky,ctx.non_turbo_cells_remaining[board.current_player]==0);
        }
        return result;
    }
};
int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("usage: probe_turn_flexibility_cache V4_F32");
    auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);
    auto b=std::make_unique<SolverBuffers>();Operator op(*tables);
    std::ifstream input(argv[1],std::ios::binary);std::array<float,1340>x;
    std::vector<BoardStateT<G>> boards;
    while(input.read(reinterpret_cast<char*>(x.data()),sizeof(x)))boards.push_back(dp_risk::board_from_v1(x.data()));
    if(!input.eof() || input.gcount() || boards.empty())throw std::runtime_error("bad input");
    double max_error=0,cold_seconds=0,warm_seconds=0;
    for(int pass=0;pass<2;++pass) for(auto board:boards) {
        GameContextT<G> ctx{};rebuild_context_from_board<G>(board,ctx);
        for(int p=0;p<2;++p) {
            board.current_player=p;GameStateT<G> state{};state.board=board;state.rolls_left=2;
            for(auto& d:state.dice)d=1;
            const auto start=std::chrono::steady_clock::now();
            solver_get_requests<G>(state,ctx,*tables,*b);const auto value=op.evaluate(board,ctx,*b);
            const double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            (pass?warm_seconds:cold_seconds)+=dt;
            if(pass==0)for(int c=-1;c<6;++c) {
                for(int i=0;i<b->request_count;++i) {
                    const auto& r=b->requests[i];b->evs[i]=(c<0 || r.placement.column==c) && r.score>0 && 5*r.score>=4*kMaxScorePerRow[r.placement.row];
                }
                const double reference=solver_compute_pre_roll_ev<G>(board,ctx,*tables,*b);
                max_error=std::max(max_error,std::abs(reference-value[c+1]));
            }
        }
    }
    if(max_error>1e-12)throw std::runtime_error("native reference mismatch");
    std::cout << "boards=" << boards.size() << " calls=" << op.calls << " unique_keys=" << op.misses
              << " native_max_error=" << max_error << " cold_seconds=" << cold_seconds << " warm_seconds=" << warm_seconds << '\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
