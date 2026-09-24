#include "middle_race_spare_probe.h"

int main() try {
    auto t=std::make_unique<PrecomputedTables>();init_precomputed_tables(*t);double max_error=0;int checked=0;
    for(bool lucky:{false,true})for(bool coupled:{false,true})for(int mask=0;mask<4;++mask) {
        middle_race_spare::Probe p{*t,kColFree,1,{mask&1?200:0,mask&2?200:0},coupled,lucky,{},{},{}};
        for(auto s:{middle_race_spare::State{-1,30,23,27},middle_race_spare::State{23,-1,24,28}}) {
            int row=s[0]<0?0:1;GameContextT<Yams1v1> ctx{};auto b=p.board(s,0,ctx);
            std::array<double,7776> terminal;
            for(int i=0;i<7776;++i) {
                int n=i;int8_t dice[5];for(int j=0;j<5;++j) {dice[j]=1+n%6;n/=6;}
                int score=lucky && is_five_of_a_kind(dice)?calculate_yams_bonus_score<Yams1v1>(kRowSS+row,0,kColFree,b,ctx):
                    calculate_score<Yams1v1>(kRowSS+row,dice,0,kColFree,b,ctx);
                terminal[i]=p.own(p.afterstate(s,0,row,score),0);
            }
            double previous=0;
            for(int spare=0;spare<=2;++spare) {
                double expected=0;for(double value:terminal)expected+=(spare?std::max(value,previous):value)/7776.;
                max_error=std::max(max_error,std::abs(expected-p.self(s,0,spare)));
                for(int actor=0;actor<2;++actor)
                    max_error=std::max(max_error,std::abs(expected-p.own(s,1)-p.duel(s,actor,3,spare,0)));
                previous=expected;++checked;
            }
        }
    }
    if(max_error>1e-8)throw std::runtime_error("ordered-dice optional-pass oracle mismatch");
    std::cout<<std::setprecision(14)<<"ordered_optional_pass_cases="<<checked<<" max_error="<<max_error<<'\n';return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
