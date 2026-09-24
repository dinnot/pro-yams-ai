#include <gtest/gtest.h>
#include <cstring>
#include "tools/source_action_tape_1v1.h"

TEST(SourceActionTape, ReplaysLegalGamesIncludingRerollsAndIncrementalOrder) {
    for(uint64_t seed=3781000000;seed<3781000032;++seed) {
        RNG rng(seed),choices(seed+10000);GameStateT<Yams1v1> state{};GameContextT<Yams1v1> ctx{};
        init_game<Yams1v1>(state,ctx,rng);std::vector<int> tape;
        while(!is_terminal<Yams1v1>(state.board)) {
            if(can_reroll<Yams1v1>(state,ctx) && choices.uniform_int(0,2)>0) {
                int mask=choices.uniform_int(0,31);tape.push_back(mask);perform_reroll<Yams1v1>(state,mask,rng);
            } else {
                const auto& legal=get_legal_placements<Yams1v1>(state,ctx);
                auto move=legal.placements[choices.uniform_int(0,legal.count-1)];
                tape.push_back(128+13*move.column+move.row);perform_placement<Yams1v1>(state,ctx,move.column,move.row,rng);
            }
            GameStateT<Yams1v1> restored{};GameContextT<Yams1v1> other{};
            replay_source_action_tape(seed,tape,restored,other);
            ASSERT_EQ(state.board.current_player,restored.board.current_player);
            ASSERT_EQ(state.board.cells_filled,restored.board.cells_filled);ASSERT_EQ(state.rolls_left,restored.rolls_left);
            ASSERT_EQ(std::memcmp(state.board.cells,restored.board.cells,sizeof(state.board.cells)),0);
            ASSERT_EQ(std::memcmp(state.dice,restored.dice,sizeof(state.dice)),0);
            for(int p=0;p<2;++p) {
                ASSERT_EQ(ctx.non_turbo_cells_remaining[p],other.non_turbo_cells_remaining[p]);
                ASSERT_EQ(ctx.legal_all[p].count,other.legal_all[p].count);
                ASSERT_EQ(ctx.legal_no_turbo[p].count,other.legal_no_turbo[p].count);
                for(int i=0;i<ctx.legal_all[p].count;++i) {
                    EXPECT_EQ(ctx.legal_all[p].placements[i].column,other.legal_all[p].placements[i].column);
                    EXPECT_EQ(ctx.legal_all[p].placements[i].row,other.legal_all[p].placements[i].row);
                }
            }
        }
        tape.push_back(0);EXPECT_THROW(replay_source_action_tape(seed,tape,state,ctx),std::runtime_error);
    }
}
TEST(SourceActionTape, RejectsInvalidEncodingAndMoves) {
    GameStateT<Yams1v1> state{};GameContextT<Yams1v1> ctx{};
    for(int code:{-1,32,127,206,256})EXPECT_THROW(replay_source_action_tape(3781000000,{code},state,ctx),std::runtime_error);
    EXPECT_THROW(replay_source_action_tape(3781000000,{140},state,ctx),std::runtime_error);
    EXPECT_THROW(replay_source_action_tape(3781000000,{0,0,0},state,ctx),std::runtime_error);
}
