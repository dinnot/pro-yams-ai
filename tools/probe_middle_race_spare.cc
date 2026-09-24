#include "middle_race_spare_probe.h"
#include "middle_race_dp_probe.h"
#include <fstream>

int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("need output CSV");
    auto t=std::make_unique<PrecomputedTables>();init_precomputed_tables(*t);
    std::ofstream out(argv[1]);out<<std::setprecision(14)
        <<"column,bonus0,bonus1,coupled,spare0,spare1,joint_margin,independent_margin,first_self_value,second_self_value\n";
    double zero_error=0,symmetry_error=0,control_error=0;size_t leaves=0;
    for(int col:{kColFree,kColTurbo})for(int bonus_mask=0;bonus_mask<4;++bonus_mask)for(bool coupled:{false,true}) {
        std::array<int,2> bonus{bonus_mask&1?200:0,bonus_mask&2?200:0};
        middle_race_spare::Probe p{*t,col,col==kColFree?3:2,bonus,coupled,true,{},{},{}};
        middle_race_spare::Probe swapped{*t,col,col==kColFree?3:2,{bonus[1],bonus[0]},coupled,true,{},{},{}};
        middle_race::Probe old{*t,col,col==kColFree?3:2,bonus,coupled,true,{},{},{}};
        middle_race::State root{-1,-1,-1,-1};
        for(auto s:{root,middle_race::State{24,-1,-1,-1},middle_race::State{-1,27,-1,-1},middle_race::State{24,28,-1,-1}}) {
            for(int actor=0;actor<2;++actor) {
                zero_error=std::max(zero_error,std::abs(p.self(s,actor,0)-old.self(s,actor)));
                for(int mask=0;mask<4;++mask)
                    zero_error=std::max(zero_error,std::abs(p.duel(s,actor,mask,0,0)-old.duel(s,actor,mask)));
            }
        }
        double grid[3][3];
        for(int a=0;a<=2;++a)for(int b=0;b<=2;++b) {
            double v=p.duel(root,0,3,a,b),u0=p.self(root,0,a),u1=p.self(root,1,b);grid[a][b]=v;
            symmetry_error=std::max(symmetry_error,std::abs(v+swapped.duel(root,1,3,b,a)));
            if(!coupled)control_error=std::max(control_error,std::abs(v-(u0-u1)));
            out<<col<<','<<bonus[0]<<','<<bonus[1]<<','<<coupled<<','<<a<<','<<b<<','<<v<<','<<u0-u1<<','<<u0<<','<<u1<<std::endl;
        }
        // More passes are optional, hence cannot hurt the player receiving them.
        for(int a=0;a<=2;++a)for(int b=0;b<=2;++b) {
            if(a && grid[a][b]<grid[a-1][b]-1e-8)throw std::runtime_error("own spare monotonicity failed");
            if(b && grid[a][b]>grid[a][b-1]+1e-8)throw std::runtime_error("opponent spare monotonicity failed");
        }
        leaves+=p.checked_leaves+swapped.checked_leaves;
        std::cerr<<"completed column="<<col<<" mask="<<bonus_mask<<" coupled="<<coupled<<std::endl;
    }
    if(zero_error>1e-8 || symmetry_error>1e-8 || control_error>1e-8)throw std::runtime_error("validation failed");
    std::cerr<<std::setprecision(14)<<"zero_spare_max_error="<<zero_error<<" symmetry_max_error="<<symmetry_error
        <<" no_opponent_control_max_error="<<control_error<<" native_checked_leaves="<<leaves<<'\n';
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
