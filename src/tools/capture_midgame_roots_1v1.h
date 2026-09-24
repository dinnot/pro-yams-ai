#pragma once
// Capture a greedy decision without running an additional NN search.
struct PlacementSearchConfig {
    int top_k=0;double mix=.5;int capture_games=64,verify_chance=0;bool proposal_only=false;
};
struct PlacementSearchStats {
    std::atomic<int64_t> decisions{0},changed{0},candidates{0},chance_checks{0};
};
struct PlacementSearchScratch {};
inline void placement_search_finish(GameStateT<G>& state,GameContextT<G>& ctx,
    const PrecomputedTables& tables,SolverBuffers& buffers,const SolverConfig& greedy,
    RNG& rng,const Models&,torch::Device,int,const PlacementSearchConfig&,
    PlacementSearchScratch&,PlacementSearchStats& stats,Json* audit,std::vector<int>& tape) {
    while(true) {
        const auto result=solver_resolve<G>(state,ctx,tables,buffers,greedy,rng);
        if(!result.should_place) {
            if(!can_reroll<G>(state,ctx))throw std::runtime_error("illegal capture reroll");
            tape.push_back(result.hold_mask);perform_reroll<G>(state,result.hold_mask,rng);continue;
        }
        const int native=result.chosen_request_idx;
        if(native<0 || native>=buffers.request_count)throw std::runtime_error("invalid native capture action");
        if(audit && state.rolls_left==0 && state.board.cells_filled>=32 && state.board.cells_filled<=124 &&
           buffers.evs[native]>=.1 && buffers.evs[native]<=.9) {
            std::vector<int> others;const int sid=get_dice_state_id(state.dice,tables);
            for(int c=0;c<buffers.num_legal_cells;++c) {
                if(buffers.cell_cols[c]==kColTurbo)continue;
                const int raw=tables.score_tables.dice_score[sid][buffers.cell_rows[c]];
                const int req=raw>0 && buffers.req_map[c][raw]>=0?buffers.req_map[c][raw]:buffers.scratch_map[c];
                if(req>=0 && req!=native && buffers.evs[req]>=buffers.evs[native]-.01)others.push_back(req);
            }
            std::stable_sort(others.begin(),others.end(),[&](int a,int b){return buffers.evs[a]>buffers.evs[b];});
            if(others.size()>3)others.resize(3);
            if(!others.empty()) {
                Json alternatives=Json::array();others.insert(others.begin(),native);
                for(int req:others) {
                    const auto& r=buffers.requests[req];
                    if(calculate_score<G>(r.placement.row,state.dice,state.board.current_player,r.placement.column,state.board,ctx)!=r.score)
                        throw std::runtime_error("capture score mismatch");
                    alternatives.push_back({{"column",r.placement.column},{"row",r.placement.row},{"score",r.score},
                        {"request_index",req},{"nn_value",buffers.evs[req]}});
                }
                Json cells=Json::array(),coefficients=Json::array(),dice=Json::array();
                for(const auto& sheet:state.board.cells) {
                    Json columns=Json::array();for(const auto& col:sheet) {
                        Json rows=Json::array();for(auto value:col)rows.push_back(value);columns.push_back(rows);
                    }cells.push_back(columns);
                }
                for(auto c:state.board.coefficients)coefficients.push_back(c);
                for(auto d:state.dice)dice.push_back(d);
                *audit={{"cells",cells},{"coefficients",coefficients},{"dice",dice},
                    {"current_player",state.board.current_player},{"cells_filled",state.board.cells_filled},
                    {"rolls_left",state.rolls_left},{"native_request",native},{"search_request",native},
                    {"changed",false},{"alternatives",alternatives},{"source_action_tape",tape},
                    {"source_action_tape_format","v1: hold mask 0..31; placement 128+13*column+row"}};
                ++stats.decisions;stats.candidates+=others.size();
            }
        }
        const auto& r=buffers.requests[native];tape.push_back(128+13*r.placement.column+r.placement.row);
        perform_placement<G>(state,ctx,r.placement.column,r.placement.row,rng);return;
    }
}
