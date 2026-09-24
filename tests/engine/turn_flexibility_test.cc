#include <gtest/gtest.h>
#ifdef PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT
#include "engine/turn_flexibility.h"
#include "engine/context_rebuild.h"
#include "engine/board_init.h"

class TurnFlexibility : public ::testing::Test {
protected:
    static inline std::unique_ptr<PrecomputedTables> tables;
    static void SetUpTestSuite(){tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);}
    void verify(BoardStateT<Yams1v1> board) {
        board.cells_filled=0;
        for(const auto& sheet:board.cells)for(const auto& col:sheet)for(auto value:col)board.cells_filled+=value!=kCellEmpty;
        GameContextT<Yams1v1> ctx{};rebuild_context_from_board<Yams1v1>(board,ctx);
        auto buffers=std::make_unique<SolverBuffers>();
        const auto a=turn_flexibility::features(board,ctx,0,*tables);
        const auto b=turn_flexibility::features(board,ctx,1,*tables);
        for(int side=0;side<2;++side) {
            for(int i=0;i<8;++i)EXPECT_EQ(a[side*8+i],b[(1-side)*8+i]);
            GameStateT<Yams1v1> state{};state.board=board;state.board.current_player=side;
            state.rolls_left=2;for(auto& d:state.dice)d=1;
            solver_get_requests<Yams1v1>(state,ctx,*tables,*buffers);
            double best=0;
            for(int c=-1;c<6;++c) {
                double reference=0;
                if(buffers->request_count) {
                    for(int i=0;i<buffers->request_count;++i) {
                        const auto& r=buffers->requests[i];
                        buffers->evs[i]=(c<0 || r.placement.column==c) && r.score>0 && 5*r.score>=4*kMaxScorePerRow[r.placement.row];
                    }
                    reference=solver_compute_pre_roll_ev<Yams1v1>(state.board,ctx,*tables,*buffers);
                }
                EXPECT_NEAR(a[side*8+c+1],reference,4e-8);
                EXPECT_GE(a[side*8+c+1],0);EXPECT_LE(a[side*8+c+1],1);
                if(c>=0)best=std::max(best,reference);
            }
            EXPECT_NEAR(a[side*8+7],double(a[side*8])-best,8e-8);
        }
    }
};
TEST_F(TurnFlexibility, NativeOperatorAndRuleToggle) {
    struct Restore {GameRules rules=game_rules();~Restore(){set_game_rules(rules);}} restore;
    for(bool lucky:{true,false,true}) {
        GameRules rules=restore.rules;rules.yams_first_roll_bonus=lucky;set_game_rules(rules);
        RNG rng(3680000000ULL);GameStateT<Yams1v1> state{};GameContextT<Yams1v1> ctx{};
        init_game<Yams1v1>(state,ctx,rng);verify(state.board);
        // Only Turbo remains: a third roll is not available.
        auto board=state.board;
        for(int p=0;p<2;++p)for(int c=0;c<6;++c)for(int r=0;r<13;++r)
            if(c!=kColTurbo)board.cells[p][c][r]=0;
        verify(board);
        // Completed sheet has no future scoring opportunity.
        for(int r=0;r<13;++r)board.cells[0][kColTurbo][r]=0;
        verify(board);
        for(int r=0;r<13;++r)board.cells[1][kColTurbo][r]=0;
        verify(board);
        // Golden thresholds and SS/LS interlock constrain achievable leaves.
        board=state.board;board.cells[0][kColFree][kRowLS]=25;
        board.cells[1][kColFree][kRowSS]=24;board.cells[1][kColFree][kRow6s]=30;
        verify(board);
    }
}
TEST_F(TurnFlexibility, OlderTensorWidthsRemainExact) {
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(1),986);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(2),1010);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(3),1208);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(4),1340);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(5),1356);
}
#endif
