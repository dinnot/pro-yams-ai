// Read-only audit of section-local DP placement options versus native access.
// A DP section opportunity is not necessarily the player's next full-board
// turn: access differences describe the approximation, not an engine bug.
#include <array>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include "engine/legal_moves.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "tools/dp_risk_from_tensor_1v1.h"

int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("usage: probe_section_access STATES986_F32");
    auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);
    std::ifstream in(argv[1],std::ios::binary);std::array<float,986>x;int index=0;
    std::cout<<"index,remaining,player,column,section,empty,native_mask,dp_mask,upper_relaxed_ev,upper_directional_ev,upper_direction\n";
    while(in.read(reinterpret_cast<char*>(x.data()),sizeof(x))){
        auto board=dp_risk::board_from_v1(x.data());GameContextT<Yams1v1>ctx{};
        rebuild_context_from_board<Yams1v1>(board,ctx);
        for(int p=0;p<2;++p)for(int c=0;c<6;++c){
            int8_t su[6],sm[3],sl[5];int eu,em,el;
            build_Sc<Yams1v1>(p,c,board,ctx,su,sm,sl,eu,em,el);
            const int offsets[]={0,6,8},counts[]={6,2,5},empty[]={eu,em,el};
            const int8_t* states[]={su,sm,sl};
            for(int s=0;s<3;++s){
                if(!empty[s])continue;
                unsigned native=0,dp=0;
                for(int i=0;i<ctx.legal_all[p].count;++i){
                    auto move=ctx.legal_all[p].placements[i];
                    if(move.column==c&&move.row>=offsets[s]&&move.row<offsets[s]+counts[s])native|=1u<<(move.row-offsets[s]);
                }
                for(int cell:get_valid_cells(get_variant(c),states[s],counts[s]))dp|=1u<<cell;
                double relaxed=0,directional=0;int direction=0;
                // When an entirely empty upper section is reached from one
                // edge, compare the relaxed any-start DP with a feasible
                // monotone section-completion policy, under fixed thresholds.
                if(s==0&&eu==6&&(c==kColMid||c==kColUpDown)&&(native==1||native==32)){
                    direction=native==32?-1:1;
                    relaxed=get_upper_ev(tables->dp_tables,Variant::UPDOWN,su,eu,ctx.upper_sum[p][c]);
                    directional=get_upper_ev(tables->dp_tables,direction==-1?Variant::UP:Variant::DOWN,su,eu,ctx.upper_sum[p][c]);
                    if(relaxed+1e-3<directional)throw std::runtime_error("relaxed EV below feasible directional policy");
                }
                std::cout<<index<<','<<156-board.cells_filled<<','<<p<<','<<c<<','<<s<<','<<empty[s]<<','<<native<<','<<dp<<','<<relaxed<<','<<directional<<','<<direction<<'\n';
            }
        }
        ++index;
    }
    if(!in.eof()||in.gcount()||!index)throw std::runtime_error("invalid input");
    return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
