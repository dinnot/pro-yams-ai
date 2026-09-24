// Read-only feature diagnostic on recorded reachable decisions; no training.
#include "middle_race_spare_probe.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include "engine/placement.h"
using Json=nlohmann::json;
using G=Yams1v1;

struct Features {
    std::array<std::unique_ptr<middle_race_spare::Probe>,8> dp;
    int spare;
    Features(const PrecomputedTables& tables,int extra):spare(extra) {
        for(int variant=0;variant<2;++variant)for(int mask=0;mask<4;++mask)
            dp[4*variant+mask]=std::make_unique<middle_race_spare::Probe>(middle_race_spare::Probe{
                tables,variant?kColTurbo:kColFree,variant?2:3,{mask&1?200:0,mask&2?200:0},true,true,{},{},{}});
    }
    std::array<double,4> query(const BoardState1v1& board,int actor) {
        std::array<double,4> result{};
        for(int variant=0;variant<2;++variant) {
            int col=variant?kColTurbo:kColFree,mask=0;middle_race_spare::State s;
            for(int q=0;q<2;++q) {
                int p=q?1-actor:actor;
                for(int r=0;r<2;++r)s[2*q+r]=board.cells[p][col][kRowSS+r];
                int upper_potential=0;bool clean=true;
                for(int r=0;r<6;++r)upper_potential+=board.cells[p][col][r]<0?kMaxScorePerRow[r]:board.cells[p][col][r];
                for(int r=6;r<13;++r)clean &= board.cells[p][col][r]!=0;
                if(clean && upper_potential>=60)mask|=1<<q;
            }
            std::array<double,2> raw{},eligible{};
            for(int i=0;i<2;++i) {
                auto& solver=*dp[4*variant+(i?mask:0)];
                double j0=solver.duel(s,0,3,spare,spare),j1=solver.duel(s,1,3,spare,spare);
                double independent=solver.self(s,0,spare)-solver.self(s,1,spare);
                std::array<double,2> f{(j0+j1)/2-independent,(j1-j0)/2};
                if(i)eligible=f;else raw=f;
            }
            double coefficient=board.coefficients[col];
            result[0]+=coefficient*raw[0];
            result[1]+=coefficient*(eligible[0]-raw[0]);
            result[2]+=coefficient*raw[1];
            result[3]+=coefficient*(eligible[1]-raw[1]);
        }
        return result;
    }
    void validate() {
        middle_race_spare::State root{-1,-1,-1,-1};double max_error=0;
        for(int variant=0;variant<2;++variant)for(int mask=0;mask<4;++mask) {
            int swapped=((mask&1)<<1)|((mask&2)>>1);
            auto& a=*dp[4*variant+mask];auto& b=*dp[4*variant+swapped];
            max_error=std::max(max_error,std::abs(a.duel(root,0,3)+b.duel(root,1,3)));
            for(auto s:{middle_race_spare::State{23,27,-1,-1},middle_race_spare::State{-1,-1,0,0},middle_race_spare::State{0,0,23,27}}) {
                double independent=a.self(s,0,spare)-a.self(s,1,spare);
                for(int p=0;p<2;++p)max_error=std::max(max_error,std::abs(a.duel(s,p,3,spare,spare)-independent));
            }
        }
        if(max_error>1e-8)throw std::runtime_error("symmetry/finished-opponent control failed");
        const double expected[2][2]={{-.99293396160983,-5.961285187421},{-.73632138814959,-4.25830486561}};
        for(int variant=0;variant<2;++variant)for(int clean=0;clean<2;++clean)
            if(std::abs(dp[4*variant+(clean?3:0)]->duel(root,0,3)-expected[variant][clean])>1e-9)
                throw std::runtime_error("corrected v2 minimax regression mismatch");
        std::cerr<<std::setprecision(14)<<"symmetry_and_finished_opponent_max_error="<<max_error<<'\n';
    }
};

int main(int argc,char** argv) try {
    if(argc!=4)throw std::runtime_error("need positions JSON, output CSV, spare budget 0..2");
    auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);int spare=std::stoi(argv[3]);
    if(spare<0 || spare>2)throw std::runtime_error("spare budget outside diagnostic range");
    Features features(*tables,spare);features.validate();
    std::ifstream input(argv[1]);Json roots;input>>roots;std::ofstream out(argv[2]);
    out<<std::setprecision(14)<<"root,action,mean_raw_correction,mean_eligible_clean_correction,next_raw_order_effect,next_eligible_clean_order_effect\n";
    for(size_t i=0;i<roots.size();++i) {
        auto& root=roots[i];BoardState1v1 board{};int actor=root.at("current_player");board.current_player=actor;
        for(int p=0;p<2;++p)for(int c=0;c<6;++c)for(int r=0;r<13;++r) {
            board.cells[p][c][r]=root.at("cells")[p][c][r].get<int>();
            board.cells_filled+=board.cells[p][c][r]>=0;
        }
        for(int c=0;c<6;++c)board.coefficients[c]=root.at("coefficients")[c].get<int>();
        if(board.cells_filled!=root.at("cells_filled").get<int>())throw std::runtime_error("filled count mismatch");
        for(size_t j=0;j<root.at("alternatives").size();++j) {
            auto a=root.at("alternatives")[j];int c=a.at("column"),r=a.at("row"),score=a.at("score");
            if(board.cells[actor][c][r]!=-1)throw std::runtime_error("filled action cell");
            auto after=board;GameContextT<G> ctx{};rebuild_context_from_board<G>(board,ctx);
            int8_t dice[5];for(int d=0;d<5;++d)dice[d]=root.at("dice")[d].get<int>();
            if(calculate_score<G>(r,dice,actor,c,board,ctx)!=score)throw std::runtime_error("native score mismatch");
            apply_placement<G>(actor,c,r,score,after,ctx,false);
            auto f=features.query(after,actor);
            auto swapped=after;for(int c2=0;c2<6;++c2)for(int r2=0;r2<13;++r2)std::swap(swapped.cells[0][c2][r2],swapped.cells[1][c2][r2]);
            auto same=features.query(swapped,1-actor);
            out<<i<<','<<j;for(int k=0;k<4;++k) {
                if(!std::isfinite(f[k]) || std::abs(f[k]-same[k])>1e-9)throw std::runtime_error("canonical feature check failed");
                out<<','<<f[k];
            }
            out<<'\n';
        }
    }
    size_t states=0,leaves=0;for(auto& p:features.dp) {states+=p->duel_cache[3].size();leaves+=p->checked_leaves;}
    std::cerr<<"spare_opportunities="<<spare<<" roots="<<roots.size()<<" cached_minimax_states="<<states<<" native_payoff_leaves="<<leaves<<'\n';
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
