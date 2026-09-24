// Bounded extra-opportunity extension of corrected native middle-race diagnostic.
// Spare opportunities permit a zero-section-payoff pass (use another column).
// This is a restricted scheduling approximation, not full-board gameplay.
#pragma once
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include "engine/context_rebuild.h"
#include "engine/duel.h"
#include "engine/placement.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"

namespace middle_race_spare {
using State = std::array<int,4>; // SS0, LS0, SS1, LS1
struct Value { double select=0, actual=0; };
Value operator+(Value a, Value b) { return {a.select+b.select,a.actual+b.actual}; }
Value operator*(double p, Value a) { return {p*a.select,p*a.actual}; }
bool better(Value a,Value b) { return a.select>b.select+1e-12; }
unsigned key(State s,int p=0) {
    unsigned v=p;
    for(int x:s) v=(v<<5)|unsigned(x+1);
    return v;
}

struct Probe {
    const PrecomputedTables& t;
    int col, rolls;
    std::array<int,2> clean_bonus;
    bool coupled, lucky;
    std::unordered_map<uint64_t,double> self_cache,duel_cache[4],leaf_cache;
    size_t checked_leaves=0;

    BoardState1v1 board(State s,int p,GameContextT<Yams1v1>& ctx) const {
        BoardState1v1 b{};
        b.current_player=p; b.cells_filled=Yams1v1::kTotalCells;
        for(int c=0;c<6;++c) {
            b.coefficients[c]=kCoefficients[c];
            for(int q=0;q<2;++q)for(int r=0;r<13;++r)b.cells[q][c][r]=kMaxScorePerRow[r];
        }
        for(int q=0;q<2;++q) {
            if(!clean_bonus[q])b.cells[q][col][kRowY]=0;
            for(int r=0;r<2;++r) {
                b.cells[q][col][kRowSS+r]=s[2*q+r];
                b.cells_filled-=s[2*q+r]<0;
            }
        }
        rebuild_context_from_board<Yams1v1>(b,ctx);
        if(!coupled)for(int r=0;r<2;++r)ctx.golden_max[col][kRowSS+r]=std::max(0,s[2*p+r]);
        return b;
    }
    State afterstate(State s,int p,int r,int score) const {
        GameContextT<Yams1v1> ctx{};auto b=board(s,p,ctx);
        apply_placement<Yams1v1>(p,col,kRowSS+r,score,b,ctx,false);
        State after{};
        for(int q=0;q<2;++q)for(int j=0;j<2;++j)after[2*q+j]=b.cells[q][col][kRowSS+j];
        return after;
    }
    double own(State s,int p) const {
        return s[2*p]+s[2*p+1]+clean_bonus[p]*(s[2*p]>0 && s[2*p+1]>0);
    }
    double leaf(State s) {
        unsigned k=key(s);
        if(auto it=leaf_cache.find(k);it!=leaf_cache.end())return it->second;
        for(int x:s)if(x<0)throw std::runtime_error("nonterminal leaf");
        double v=own(s,0)-own(s,1);
        GameContextT<Yams1v1> ctx{};auto b=board(s,0,ctx);
        const int outside_offset=100*(int(clean_bonus[0]>0)-int(clean_bonus[1]>0));
        if(compute_duel_column<Yams1v1>(b,ctx,col)!=(v+outside_offset)*b.coefficients[col])
            throw std::runtime_error("native terminal payoff mismatch");
        ++checked_leaves;return leaf_cache[k]=v;
    }
    template<class Child>
    double turn(State s,int p,Child child,Value pass={-1e100,0}) {
        GameContextT<Yams1v1> ctx{};auto b=board(s,p,ctx);
        std::array<Value,252> stop,current,next;
        std::map<unsigned,Value> children;
        auto placement=[&](int d,bool bonus) {
            Value best{-1e100,0};
            for(int r=0;r<2;++r)if(s[2*p+r]<0) {
                int score=bonus?calculate_yams_bonus_score<Yams1v1>(kRowSS+r,p,col,b,ctx):
                    validate_score<Yams1v1>(kRowSS+r,t.score_tables.dice_score[d][kRowSS+r],p,col,b,ctx);
                State after=afterstate(s,p,r,score);unsigned k=key(after);
                auto it=children.find(k);
                if(it==children.end())it=children.emplace(k,child(after)).first;
                if(better(it->second,best))best=it->second;
            }
            if(better(pass,best))best=pass; // Place wins selection ties.
            if(best.select < -1e90)throw std::runtime_error("actor has no legal cell");
            return best;
        };
        auto is_lucky=[&](int d) {return lucky && t.id_to_state[d][0]==t.id_to_state[d][4];};
        for(int d=0;d<252;++d)stop[d]=current[d]=placement(d,rolls==1 && is_lucky(d));
        for(int remaining=1;remaining<rolls;++remaining) {
            std::vector<Value> held(t.num_held_configs);
            for(int h=0;h<t.num_held_configs;++h) {
                auto tr=&t.all_transitions[t.transition_offset[h]];
                for(int j=0;j<t.transition_count[h];++j)held[h]=held[h]+tr[j].probability*current[tr[j].target_state_id];
            }
            for(int d=0;d<252;++d) {
                Value best=(remaining==rolls-1 && is_lucky(d))?placement(d,true):stop[d];
                for(int m=0;m<32;++m)if(better(held[t.moves[d][m]],best))best=held[t.moves[d][m]];
                next[d]=best;
            }
            current=next;
        }
        Value result;int h=t.moves[0][0];auto tr=&t.all_transitions[t.transition_offset[h]];
        for(int j=0;j<t.transition_count[h];++j)result=result+tr[j].probability*current[tr[j].target_state_id];
        return result.actual;
    }
    double self(State s,int p,int spare=0) {
        if(spare<0 || spare>2)throw std::runtime_error("spare budget outside diagnostic range");
        if(s[2*p]>=0 && s[2*p+1]>=0)return own(s,p);
        uint64_t k=key(s,p)|(uint64_t(spare)<<21);
        if(auto it=self_cache.find(k);it!=self_cache.end())return it->second;
        Value pass{-1e100,0};
        if(spare) {double a=self(s,p,spare-1);pass={a,a};}
        double v=turn(s,p,[&](State after) {double a=self(after,p,spare);return Value{a,a};},pass);
        return self_cache[k]=v;
    }
    double duel(State s,int p,int mask,int spare0=0,int spare1=0) {
        if(spare0<0 || spare0>2 || spare1<0 || spare1>2)throw std::runtime_error("invalid spare budgets");
        bool done=true;for(int x:s)done &= x>=0;
        if(done)return leaf(s);
        if(s[2*p]>=0 && s[2*p+1]>=0)return duel(s,1-p,mask,spare0,spare1);
        uint64_t k=key(s,p)|(uint64_t(spare0)<<21)|(uint64_t(spare1)<<23);auto& cache=duel_cache[mask];
        if(auto it=cache.find(k);it!=cache.end())return it->second;
        const int spare=p?spare1:spare0;
        Value pass{-1e100,0};
        if(spare) {
            double a=duel(s,1-p,mask,spare0-(p==0),spare1-(p==1));
            pass={(mask&(1<<p))?(p?-a:a):self(s,p,spare-1),a};
        }
        double v=turn(s,p,[&](State after) {
            double a=duel(after,1-p,mask,spare0,spare1);
            return Value{(mask&(1<<p))?(p?-a:a):self(after,p,spare),a};
        },pass);
        return cache[k]=v;
    }
    // Independent ordered-dice enumeration, restricted to one empty cell/player,
    // one roll. No held-transition tables or dynamic-programming turn operator.
    double oracle(State s,int p) {
        bool done=true;for(int x:s)done &= x>=0;if(done)return leaf(s);
        int r=-1;for(int j=0;j<2;++j)if(s[2*p+j]<0) {
            if(r>=0)throw std::runtime_error("oracle needs one cell");r=j;
        }
        GameContextT<Yams1v1> ctx{};auto b=board(s,p,ctx);std::map<int,int> counts;
        for(int i=0;i<7776;++i) {
            int n=i;int8_t dice[5];for(int j=0;j<5;++j) {dice[j]=1+n%6;n/=6;}
            int score=(lucky && is_five_of_a_kind(dice))?
                calculate_yams_bonus_score<Yams1v1>(kRowSS+r,p,col,b,ctx):
                calculate_score<Yams1v1>(kRowSS+r,dice,p,col,b,ctx);
            ++counts[score];
        }
        double v=0;for(auto [score,count]:counts) {State after=afterstate(s,p,r,score);v+=(count/7776.)*oracle(after,1-p);}
        return v;
    }
};


} // namespace middle_race_spare
