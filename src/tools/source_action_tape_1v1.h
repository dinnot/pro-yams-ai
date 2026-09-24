#pragma once
#include <stdexcept>
#include <vector>
#include "engine/game_flow.h"
#include "engine/scoring.h"

inline void replay_source_action_tape(uint64_t seed,const std::vector<int>& tape,
    GameStateT<Yams1v1>& state,GameContextT<Yams1v1>& ctx) {
    RNG rng(seed);init_game<Yams1v1>(state,ctx,rng);
    for(int code:tape) {
        if(is_terminal<Yams1v1>(state.board))throw std::runtime_error("tape continues past terminal");
        if(code>=0 && code<32) {
            if(!can_reroll<Yams1v1>(state,ctx))throw std::runtime_error("tape has illegal reroll");
            perform_reroll<Yams1v1>(state,code,rng);
        } else if(code>=128 && code<206) {
            const int c=(code-128)/13,r=(code-128)%13;bool legal=false;
            const auto& choices=get_legal_placements<Yams1v1>(state,ctx);
            for(int i=0;i<choices.count;++i)legal|=choices.placements[i].column==c && choices.placements[i].row==r;
            if(!legal)throw std::runtime_error("tape has illegal placement");
            perform_placement<Yams1v1>(state,ctx,c,r,rng);
        } else throw std::runtime_error("invalid action tape byte");
    }
}
