#pragma once
// Exact one-turn probability of a legal score >= 80% of the row maximum.
// Proxy features only: not win probabilities. Cache size is bounded per thread.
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
#include "engine/scoring.h"
namespace turn_flexibility {
using G=Yams1v1;
using Mask=std::array<uint64_t,4>;
struct Operator {
    const PrecomputedTables& t;
    Mask raw[13][101]{};
    struct Entry { std::array<uint64_t,8> masks{}; uint8_t flags=255; double value=0; };
    std::vector<Entry> cache=std::vector<Entry>(8192);
    size_t calls=0,misses=0;
    Operator(const PrecomputedTables& tables):t(tables) {
        for (int r=0;r<13;++r) for (int sid=0;sid<252;++sid)
            raw[r][t.score_tables.dice_score[sid][r]][sid/64]|=uint64_t(1)<<(sid%64);
    }
    double solve(const Mask& stop,const Mask& final,bool lucky,bool turbo_only) {
        std::array<uint64_t,8> masks;
        std::copy(stop.begin(),stop.end(),masks.begin());
        std::copy(final.begin(),final.end(),masks.begin()+4);
        const uint8_t flags=lucky+2*turbo_only+4*game_rules().yams_first_roll_bonus;
        uint64_t hash=1469598103934665603ULL;
        for (auto word:masks) {hash^=word;hash*=1099511628211ULL;}
        hash^=flags;hash*=1099511628211ULL;
        hash^=hash>>33;hash*=0xff51afd7ed558ccdULL;hash^=hash>>33;
        hash*=0xc4ceb9fe1a85ec53ULL;hash^=hash>>33;
        auto& entry=cache[hash%cache.size()];
        ++calls;
        if(entry.flags==flags && entry.masks==masks)return entry.value;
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
        entry.masks=masks;entry.flags=flags;entry.value=value;return value;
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

inline std::array<float,16> features(const BoardStateT<G>& board,const GameContextT<G>& ctx,
                                    int actor,const PrecomputedTables& tables) {
    // Each worker owns its kernel/cache. No shared mutable solver state.
    thread_local std::unique_ptr<Operator> op;
    thread_local std::unique_ptr<SolverBuffers> buffers;
    if(!op || &op->t!=&tables) {op=std::make_unique<Operator>(tables);buffers=std::make_unique<SolverBuffers>();}
    std::array<float,16> result{};
    for(int side=0;side<2;++side) {
        GameStateT<G> state{};state.board=board;state.board.current_player=(actor+side)%2;
        state.rolls_left=2;for(auto& d:state.dice)d=1;
        solver_get_requests<G>(state,ctx,tables,*buffers);
        if(!buffers->request_count)continue; // No next turn on a completed sheet.
        const auto values=op->evaluate(state.board,ctx,*buffers);
        for(int i=0;i<7;++i)result[side*8+i]=values[i];
        result[side*8+7]=values[0]-*std::max_element(values.begin()+1,values.end());
    }
    return result;
}
} // namespace turn_flexibility
