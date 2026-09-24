// Read-only exact isolated-lower-section probe. No NN training or gameplay.
// Recompute joint score/no-scratch outcomes under one policy, at T=empty cells.
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <tuple>
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "solver/dp_tables_internal.h"
#include "tools/dp_risk_from_tensor_1v1.h"

struct Outcome {double points=0,clean=0,squared=0;};
Outcome operator+(Outcome a,Outcome b) {return {a.points+b.points,a.clean+b.clean,a.squared+b.squared};}
Outcome operator*(double a,Outcome b) {return {a*b.points,a*b.clean,a*b.squared};}

struct Probe {
    const PrecomputedTables& tables;
    std::map<std::tuple<int,int,bool,int>,Outcome> cache;
    const double bonuses[4]={0,100,200,0}; // last: maximize clean, then points

    bool better(Outcome a,Outcome b,int mode) {
        if (mode==3) {
            if (std::abs(a.clean-b.clean)>1e-12) return a.clean>b.clean;
            return a.points>b.points;
        }
        const double delta=a.points+bonuses[mode]*a.clean-b.points-bonuses[mode]*b.clean;
        if (std::abs(delta)>1e-12) return delta>0;
        return a.squared<b.squared;
    }

    Outcome solve(Variant variant,int sc,bool eligible,int mode) {
        const auto key=std::make_tuple(int(variant),sc,eligible,mode);
        if (auto it=cache.find(key);it!=cache.end())return it->second;
        int8_t state[5];decode_lower(sc,state);
        if (std::all_of(state,state+5,[](int x){return x==-1;}))return {0,eligible?1.0:0.0,0};
        const auto cells=get_valid_cells(variant,state,5);
        std::array<Outcome,kNumDiceStates> placement,current,next;
        for (int d=0;d<kNumDiceStates;++d) {
            Outcome best{-1e20,-1e20,1e20};
            for (int c:cells) {
                constexpr int rows[5]={kRowFH,kRowK,kRowSTR,kRowU8,kRowY};
                int raw=tables.score_tables.dice_score[d][rows[c]];
                int score=raw>=state[c]?raw:0;
                int8_t next_state[5];std::copy(state,state+5,next_state);next_state[c]=-1;
                auto future=solve(variant,encode_lower(next_state),eligible && score>0,mode);
                Outcome value{score+future.points,future.clean,
                    double(score*score)+2*score*future.points+future.squared};
                if (better(value,best,mode))best=value;
            }
            placement[d]=current[d]=best;
        }
        for (int r=0;r<(variant==Variant::TURBO?1:2);++r) {
            std::vector<Outcome> held(tables.num_held_configs);
            for (int h=0;h<tables.num_held_configs;++h) {
                const auto* tr=&tables.all_transitions[tables.transition_offset[h]];
                for (int k=0;k<tables.transition_count[h];++k)
                    held[h]=held[h]+tr[k].probability*current[tr[k].target_state_id];
            }
            for (int d=0;d<kNumDiceStates;++d) {
                auto best=placement[d];
                for (int m=0;m<kNumHoldMasks;++m) {
                    auto value=held[tables.moves[d][m]];
                    if (better(value,best,mode))best=value;
                }
                next[d]=best;
            }
            current=next;
        }
        Outcome result;
        const int h=tables.moves[0][0];
        const auto* tr=&tables.all_transitions[tables.transition_offset[h]];
        for (int k=0;k<tables.transition_count[h];++k)
            result=result+tr[k].probability*current[tr[k].target_state_id];
        return cache[key]=result;
    }
};

int main(int argc,char** argv) try {
    if (argc!=2)throw std::runtime_error("need V4 states file");
    auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);
    Probe probe{*tables,{}};
    std::ifstream input(argv[1],std::ios::binary);std::array<float,1340>x;
    std::cout<<std::setprecision(12)<<"state_row,player,column,empty,variant,sc,dp_ev,dp_clean,raw_policy_ev,raw_policy_clean,clean_policy_ev,clean_policy_clean,bonus100_ev,bonus100_clean,bonus200_ev,bonus200_clean\n";
    int row=0,count=0;
    while(input.read(reinterpret_cast<char*>(x.data()),sizeof(x))) {
        int index=row++;if(index%64)continue;
        auto board=dp_risk::board_from_v1(x.data());GameContextT<Yams1v1>ctx{};
        rebuild_context_from_board<Yams1v1>(board,ctx);
        for(int p=0;p<2;++p)for(int c=0;c<6;++c) {
            // Existing lower scratches already make a no-scratch bonus moot.
            bool scratched=false;for(int r=kRowFH;r<=kRowY;++r)scratched|=board.cells[p][c][r]==0;
            if(scratched)continue;
            int8_t su[6],sm[3],sl[5];int eu,em,el;
            build_Sc<Yams1v1>(p,c,board,ctx,su,sm,sl,eu,em,el);if(!el)continue;
            auto v=get_variant(c);int sc=encode_lower(sl);
            Outcome out[4];for(int m=0;m<4;++m)out[m]=probe.solve(v,sc,true,m);
            double ev=get_lower_ev(tables->dp_tables,v,sl,el),prob=get_lower_prob(tables->dp_tables,v,sl,el);
            if(std::abs(ev-out[0].points)>5e-4 || std::abs(prob-out[3].clean)>5e-5)
                throw std::runtime_error("independent recurrence disagrees with existing DP optima");
            std::cout<<index<<','<<p<<','<<c<<','<<el<<','<<int(v)<<','<<sc<<','<<ev<<','<<prob<<','
                <<out[0].points<<','<<out[0].clean<<','<<out[3].points<<','<<out[3].clean<<','
                <<out[1].points<<','<<out[1].clean<<','<<out[2].points<<','<<out[2].clean<<'\n';++count;
        }
    }
    if(!input.eof() || input.gcount() || !count)throw std::runtime_error("invalid states");
    std::cerr<<"Verified "<<count<<" section queries; "<<probe.cache.size()<<" cached joint subproblems.\n";
} catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
