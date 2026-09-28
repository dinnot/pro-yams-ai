#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "engine/board_init.h"
#include "engine/game_traits.h"
#include "engine/placement.h"
#include "engine/rng.h"
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"

// ---------------------------------------------------------------------------
// Tensor rotational-invariance tests (Task 5 validation).
//
// Canonical view: tensor for player p emits per-player groups in the order
//   [canonical[0]=p, canonical[1]=(p+1)%N, ..., canonical[N-1]=(p+N-1)%N]
// and per-pairing groups in Traits::kCanonicalPairing order.
//
// Invariant: rotating the four sheets cyclically by k and asking for the
// tensor from the (active+k)-th player must produce a BIT-IDENTICAL output
// to the original tensor from active. This proves the network sees no raw
// seat indices.
// ---------------------------------------------------------------------------

class TensorRotationTest : public ::testing::Test {
protected:
    static PrecomputedTables tables;
    static bool initialised;
    static void SetUpTestSuite() {
        if (!initialised) {
            init_precomputed_tables(tables);
            initialised = true;
        }
    }
};
PrecomputedTables TensorRotationTest::tables;
bool TensorRotationTest::initialised = false;

namespace {

// Rotate a 2v2 board+context by k seats. After rotation:
//   new player p holds what player (p - k + N) % N had before.
// Equivalently: old player p's data moves to new player (p + k) % N.
// All per-player fields of board+ctx are permuted accordingly.
void rotate_2v2(BoardState2v2& board, GameContext2v2& ctx, int k) {
    constexpr int N = Yams2v2::kNumPlayers;
    k = ((k % N) + N) % N;
    if (k == 0) return;

    BoardState2v2 nb = board;
    GameContext2v2 nc = ctx;
    for (int p = 0; p < N; ++p) {
        const int src = (p - k + N) % N;
        // Board cells
        for (int c = 0; c < kNumColumns; ++c)
            for (int r = 0; r < kNumRows; ++r)
                nb.cells[p][c][r] = board.cells[src][c][r];
        // Per-player ctx
        for (int c = 0; c < kNumColumns; ++c) {
            nc.upper_sum[p][c]         = ctx.upper_sum[src][c];
            nc.ss_scratched[p][c]      = ctx.ss_scratched[src][c];
            nc.ls_scratched[p][c]      = ctx.ls_scratched[src][c];
            nc.lower_has_scratch[p][c] = ctx.lower_has_scratch[src][c];
        }
        nc.legal_all[p]               = ctx.legal_all[src];
        nc.legal_no_turbo[p]          = ctx.legal_no_turbo[src];
        nc.non_turbo_cells_remaining[p] = ctx.non_turbo_cells_remaining[src];
    }
    // golden_max, coefficients, cells_filled are not per-player.
    board = nb;
    ctx = nc;
}

// Build a populated 2v2 board+ctx: each player has scored a handful of cells
// (different rows/columns per player) so the per-player slots in the tensor
// carry distinguishable signal.
void make_populated_2v2(BoardState2v2& board, GameContext2v2& ctx, uint64_t seed) {
    RNG rng(seed);
    init_board<Yams2v2>(board, rng);
    init_context<Yams2v2>(ctx, board);

    // Choose a few legal placements for each player. Use distinct rows so the
    // sheets are visibly different.
    const int rows_per_player[Yams2v2::kNumPlayers][3] = {
        {kRow1s, kRow6s, kRowFH},   // P0
        {kRow2s, kRowSS, kRowK},    // P1
        {kRow3s, kRowLS, kRowSTR},  // P2
        {kRow4s, kRow5s, kRowU8},   // P3
    };
    const int8_t scores[3] = {5, 28, 50};  // Distinguish placements
    for (int p = 0; p < Yams2v2::kNumPlayers; ++p) {
        for (int k = 0; k < 3; ++k) {
            const int col = kColFree;  // Free column — any order
            const int row = rows_per_player[p][k];
            int8_t score = scores[k];
            // Stagger scores across players so golden_max doesn't block.
            score = static_cast<int8_t>(std::min<int>(100, score + p * 2));
            apply_placement<Yams2v2>(p, col, row, score, board, ctx);
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Rotation by 1: tensor(rot1(board), active=1) == tensor(board, active=0).
// The classic single-step cyclic shift.
// ---------------------------------------------------------------------------
TEST_F(TensorRotationTest, RotationBy1_BitEqual) {
    BoardState2v2 board;
    GameContext2v2 ctx;
    make_populated_2v2(board, ctx, /*seed=*/12345);

    std::vector<float> t_active0(Yams2v2::kTensorSize);
    generate_tensor<Yams2v2>(board, ctx, /*player=*/0, tables, t_active0.data());

    BoardState2v2 rot_board = board;
    GameContext2v2 rot_ctx = ctx;
    rotate_2v2(rot_board, rot_ctx, /*k=*/1);

    std::vector<float> t_active1_rot(Yams2v2::kTensorSize);
    generate_tensor<Yams2v2>(rot_board, rot_ctx, /*player=*/1, tables, t_active1_rot.data());

    ASSERT_EQ(t_active0.size(), t_active1_rot.size());
    for (int i = 0; i < Yams2v2::kTensorSize; ++i) {
        EXPECT_FLOAT_EQ(t_active0[i], t_active1_rot[i])
            << "mismatch at feature " << i;
    }
}

// ---------------------------------------------------------------------------
// Rotation by 2: tensor(rot2(board), active=2) == tensor(board, active=0).
// This is the within-team-PAIR swap: P0↔P2 AND P1↔P3 simultaneously.
// (Swapping only P0↔P2 doesn't preserve the canonical view because P1, P3
//  retain their right/left-neighbor identities — see plan note.)
// ---------------------------------------------------------------------------
TEST_F(TensorRotationTest, RotationBy2_BitEqual) {
    BoardState2v2 board;
    GameContext2v2 ctx;
    make_populated_2v2(board, ctx, /*seed=*/67890);

    std::vector<float> t_active0(Yams2v2::kTensorSize);
    generate_tensor<Yams2v2>(board, ctx, /*player=*/0, tables, t_active0.data());

    BoardState2v2 rot_board = board;
    GameContext2v2 rot_ctx = ctx;
    rotate_2v2(rot_board, rot_ctx, /*k=*/2);

    std::vector<float> t_active2_rot(Yams2v2::kTensorSize);
    generate_tensor<Yams2v2>(rot_board, rot_ctx, /*player=*/2, tables, t_active2_rot.data());

    for (int i = 0; i < Yams2v2::kTensorSize; ++i) {
        EXPECT_FLOAT_EQ(t_active0[i], t_active2_rot[i])
            << "mismatch at feature " << i;
    }
}

// ---------------------------------------------------------------------------
// Rotation by 3: tensor(rot3(board), active=3) == tensor(board, active=0).
// Covers the remaining cyclic step.
// ---------------------------------------------------------------------------
TEST_F(TensorRotationTest, RotationBy3_BitEqual) {
    BoardState2v2 board;
    GameContext2v2 ctx;
    make_populated_2v2(board, ctx, /*seed=*/99999);

    std::vector<float> t_active0(Yams2v2::kTensorSize);
    generate_tensor<Yams2v2>(board, ctx, /*player=*/0, tables, t_active0.data());

    BoardState2v2 rot_board = board;
    GameContext2v2 rot_ctx = ctx;
    rotate_2v2(rot_board, rot_ctx, /*k=*/3);

    std::vector<float> t_active3_rot(Yams2v2::kTensorSize);
    generate_tensor<Yams2v2>(rot_board, rot_ctx, /*player=*/3, tables, t_active3_rot.data());

    for (int i = 0; i < Yams2v2::kTensorSize; ++i) {
        EXPECT_FLOAT_EQ(t_active0[i], t_active3_rot[i])
            << "mismatch at feature " << i;
    }
}

// ---------------------------------------------------------------------------
// Tensor size traits — make sure the layout sums match the declared sizes.
// ---------------------------------------------------------------------------
TEST(TensorTraits, Yams1v1_TensorSizes) {
    // V1 layout (frozen) is the prefix; Group G is appended for V2.
    EXPECT_EQ(Yams1v1::kTensorSizeV1, 986);
    EXPECT_EQ(Yams1v1::kGroupGSize, 24);          // 2 * 2 players * 6 cols
    EXPECT_EQ(Yams1v1::kTensorSizeV2, 986 + 24);
#ifdef PRO_YAMS_POISON_1V1_EXPERIMENT
    EXPECT_EQ(Yams1v1::kTensorSize, 1424);        // V4 1340 + Group P 84
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(4), 1340);
#elif defined(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
    EXPECT_EQ(Yams1v1::kTensorSize, 1356);
#elif defined(PRO_YAMS_DP_DUEL_EXPERIMENT)
    EXPECT_EQ(Yams1v1::kTensorSize, 1340);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(3), 1208);
#elif defined(PRO_YAMS_DP_RISK_EXPERIMENT)
    EXPECT_EQ(Yams1v1::kTensorSize, 1208);
#else
    EXPECT_EQ(Yams1v1::kTensorSize, 1010);
#endif
    EXPECT_EQ(Yams1v1::kNumPairings, 1);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV1), 986);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV2), 1010);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionLatest), Yams1v1::kTensorSize);
}

TEST(TensorTraits, Yams2v2_TensorSizes) {
    // V1: 624 (A) + 48 (B.1) + 336 (B.2) + 312 (C) + 14 (D) + 432 (E) + 360 (F)
    EXPECT_EQ(Yams2v2::kTensorSizeV1, 2126);
    EXPECT_EQ(Yams2v2::kGroupGSize, 48);          // 2 * 4 players * 6 cols
    EXPECT_EQ(Yams2v2::kTensorSizeV2, 2126 + 48); // + Group G = 2174
    EXPECT_EQ(Yams2v2::kGroupPSize, 168);         // 7 * 4 players * 6 cols
    EXPECT_EQ(Yams2v2::kTensorSize, 2174 + 168);  // latest (V3, + Group P) = 2342
    EXPECT_EQ(Yams2v2::kNumPairings, 4);
    EXPECT_EQ(tensor_size_for_version<Yams2v2>(kTensorVersionV1), 2126);
    EXPECT_EQ(tensor_size_for_version<Yams2v2>(kTensorVersionV2), 2174);
    EXPECT_EQ(tensor_size_for_version<Yams2v2>(kTensorVersionV3), 2342);
    EXPECT_EQ(latest_tensor_version_for_game(2), kTensorVersionV3);
}

// Group G (V2) SS/LS interlock poison features. Built on an otherwise-empty
// board so only the placed cells drive the signal. Layout: per-player (canonical
// order) × per-column × {G0 defensive, G1 offensive}, appended after the V1
// prefix at kTensorSizeV1.
TEST_F(TensorRotationTest, GroupG_PoisonFeatures) {
    // Offset of feature k in {0=G0, 1=G1} for canonical player ci, column col.
    auto g_off = [](int ci, int col, int k) {
        return Yams2v2::kTensorSizeV1 + ((ci * kNumColumns) + col) * 2 + k;
    };
    constexpr int kCol = kColFree;   // any-order column → placements are legal

    BoardState2v2 board;
    GameContext2v2 ctx;
    RNG rng(1);
    init_board<Yams2v2>(board, rng);
    init_context<Yams2v2>(ctx, board);

    // P0 commits a beatable LS=25 with SS still open → poisonable.
    apply_placement<Yams2v2>(0, kCol, kRowLS, 25, board, ctx);
    // P1 commits the maximum LS=30 with SS open → NOT poisonable (safe boundary).
    apply_placement<Yams2v2>(1, kCol, kRowLS, 30, board, ctx);

    std::vector<float> out(Yams2v2::kTensorSize);
    generate_tensor<Yams2v2>(board, ctx, /*player=*/0, tables, out.data());

    // Canonical order for active=0 is [P0, P1, P2, P3] = [ci0, ci1, ci2, ci3].
    // P0 (ci0): committed LS=25, SS open, opponents P1/P3 can place SS>=25
    //   → G0 = (30-25)/10 = 0.5; no opponent to poison → G1 = 0.
    EXPECT_FLOAT_EQ(out[g_off(0, kCol, 0)], 0.5f);
    EXPECT_FLOAT_EQ(out[g_off(0, kCol, 1)], 0.0f);
    // P1 (ci1): committed LS=30 → poison window 0 → G0 = 0. Its SS is open and
    //   opponent P0 sits on a committed LS=25 it can reach (max SS 29) → G1 = 0.5.
    EXPECT_FLOAT_EQ(out[g_off(1, kCol, 0)], 0.0f);
    EXPECT_FLOAT_EQ(out[g_off(1, kCol, 1)], 0.5f);
    // P3 (ci3): empty sheet, but open SS → can poison P0's LS=25 → G1 = 0.5.
    EXPECT_FLOAT_EQ(out[g_off(3, kCol, 1)], 0.5f);
    // P2 (ci2): teammate of P0, nothing committed, opponents P1(LS=30 unreachable)
    //   /P3(empty) → no exposure, no leverage.
    EXPECT_FLOAT_EQ(out[g_off(2, kCol, 0)], 0.0f);
    EXPECT_FLOAT_EQ(out[g_off(2, kCol, 1)], 0.0f);
    // A column with no placements is all-zero in Group G.
    EXPECT_FLOAT_EQ(out[g_off(0, kColDown, 0)], 0.0f);
    EXPECT_FLOAT_EQ(out[g_off(0, kColDown, 1)], 0.0f);
}

// 2v2 Group G0 (Fable review 1.3): threats stay opponent-only (the teammate is
// the same team policy); exposure survives a lower scratch; a poison that has
// already landed reads 1.0.
TEST_F(TensorRotationTest, GroupG_2v2UncleanAndRealizedPoison) {
    auto g_off = [](int ci, int col, int k) {
        return Yams2v2::kTensorSizeV1 + ((ci * kNumColumns) + col) * 2 + k;
    };
    constexpr int kCol = kColFree;
    std::vector<float> out(Yams2v2::kTensorSize);
    {
        // Unclean column: P0 LS=25 with a lower scratch; opponents can reach SS>=25.
        BoardState2v2 board; GameContext2v2 ctx; RNG rng(1);
        init_board<Yams2v2>(board, rng); init_context<Yams2v2>(ctx, board);
        apply_placement<Yams2v2>(0, kCol, kRowLS, 25, board, ctx);
        apply_placement<Yams2v2>(0, kCol, kRowY, 0, board, ctx);
        generate_tensor<Yams2v2>(board, ctx, /*player=*/0, tables, out.data());
        EXPECT_FLOAT_EQ(out[g_off(0, kCol, 0)], 0.5f) << "unclean column still exposed";
    }
    {
        // Only the teammate (P2) could still reach SS >= 25: not a threat.
        BoardState2v2 board; GameContext2v2 ctx; RNG rng(1);
        init_board<Yams2v2>(board, rng); init_context<Yams2v2>(ctx, board);
        apply_placement<Yams2v2>(0, kCol, kRowLS, 25, board, ctx);
        apply_placement<Yams2v2>(1, kCol, kRowLS, 20, board, ctx);  // blocks P1's SS
        apply_placement<Yams2v2>(3, kCol, kRowLS, 20, board, ctx);  // blocks P3's SS
        generate_tensor<Yams2v2>(board, ctx, 0, tables, out.data());
        EXPECT_FLOAT_EQ(out[g_off(0, kCol, 0)], 0.0f) << "teammate is not a threat";
        // Teammate nonetheless lands SS=27 >= my LS=25: poison realized -> 1.0.
        apply_placement<Yams2v2>(2, kCol, kRowSS, 27, board, ctx);
        generate_tensor<Yams2v2>(board, ctx, 0, tables, out.data());
        EXPECT_FLOAT_EQ(out[g_off(0, kCol, 0)], 1.0f) << "realized poison";
    }
}

// Group P (2v2 V3): poison risk with one-turn probability, reach and stakes.
TEST_F(TensorRotationTest, GroupP_PoisonRiskFeatures) {
    auto p_off = [](int ci, int col, int k) {
        return Yams2v2::kTensorSizeV2 + ((ci * kNumColumns) + col) * 7 + k;
    };
    const auto& probs = tables.prob_tables;
    std::vector<float> out(Yams2v2::kTensorSize);
    {
        // P0 commits LS=25 in Down (SS open); opponents P1/P3 have empty sheets.
        BoardState2v2 board; GameContext2v2 ctx; RNG rng(1);
        init_board<Yams2v2>(board, rng); init_context<Yams2v2>(ctx, board);
        apply_placement<Yams2v2>(0, kColDown, kRowLS, 25, board, ctx);
        generate_tensor<Yams2v2>(board, ctx, /*player=*/0, tables, out.data());
        const float p25 = static_cast<float>(probs.prob_3rolls[kRowSS][25]);
        const float coef = board.coefficients[kColDown] / 18.0f;
        // Defensive, P0 (ci0): two capable opponents, 6 empty rows above SS.
        EXPECT_NEAR(out[p_off(0, kColDown, 0)], 1 - (1 - p25) * (1 - p25), 1e-6);
        EXPECT_FLOAT_EQ(out[p_off(0, kColDown, 1)], 1.0f / 7.0f);
        EXPECT_FLOAT_EQ(out[p_off(0, kColDown, 2)], 25 / 30.0f * coef);
        EXPECT_FLOAT_EQ(out[p_off(0, kColDown, 3)], coef);
        EXPECT_FLOAT_EQ(out[p_off(0, kColDown, 4)], 0.0f);   // nothing to poison
        // Offensive, P1 (ci1): can push its SS over P0's LS=25.
        EXPECT_FLOAT_EQ(out[p_off(1, kColDown, 4)], p25);
        EXPECT_FLOAT_EQ(out[p_off(1, kColDown, 5)], 1.0f / 7.0f);
        EXPECT_FLOAT_EQ(out[p_off(1, kColDown, 6)], 25 / 30.0f * coef);
        // Teammate P2 (ci2) gets no offensive signal on its own teammate.
        EXPECT_FLOAT_EQ(out[p_off(2, kColDown, 4)], 0.0f);
    }
    {
        // Free column: reach is immediate. Turbo uses the 2-roll table.
        BoardState2v2 board; GameContext2v2 ctx; RNG rng(1);
        init_board<Yams2v2>(board, rng); init_context<Yams2v2>(ctx, board);
        apply_placement<Yams2v2>(0, kColFree, kRowLS, 27, board, ctx);
        apply_placement<Yams2v2>(0, kColTurbo, kRowLS, 27, board, ctx);
        generate_tensor<Yams2v2>(board, ctx, 0, tables, out.data());
        EXPECT_FLOAT_EQ(out[p_off(0, kColFree, 1)], 1.0f);
        const float t27 = static_cast<float>(probs.prob_2rolls[kRowSS][27]);
        EXPECT_NEAR(out[p_off(0, kColTurbo, 0)], 1 - (1 - t27) * (1 - t27), 1e-6);
        // Realized: an opponent lands SS=28 >= 27 in Free -> chance and reach 1.
        apply_placement<Yams2v2>(1, kColFree, kRowSS, 28, board, ctx);
        generate_tensor<Yams2v2>(board, ctx, 0, tables, out.data());
        EXPECT_FLOAT_EQ(out[p_off(0, kColFree, 0)], 1.0f);
        EXPECT_FLOAT_EQ(out[p_off(0, kColFree, 1)], 1.0f);
    }
}

#ifdef PRO_YAMS_POISON_1V1_EXPERIMENT
// 1v1 V6: Group P is appended after V4 (V1..V4 offsets unchanged); one opponent.
TEST_F(TensorRotationTest, GroupP_1v1AppendedAfterV4) {
    EXPECT_EQ(Yams1v1::kTensorSize, Yams1v1::kTensorSizeV4 + 84);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV4), Yams1v1::kTensorSizeV4);
    auto p_off = [](int ci, int col, int k) {
        return Yams1v1::kTensorSizeV4 + ((ci * kNumColumns) + col) * 7 + k;
    };
    BoardStateT<Yams1v1> board; GameContextT<Yams1v1> ctx; RNG rng(1);
    init_board<Yams1v1>(board, rng); init_context<Yams1v1>(ctx, board);
    apply_placement<Yams1v1>(0, kColDown, kRowLS, 25, board, ctx);
    std::vector<float> out(Yams1v1::kTensorSize);
    generate_tensor<Yams1v1>(board, ctx, /*player=*/0, tables, out.data());
    const float p25 = static_cast<float>(tables.prob_tables.prob_3rolls[kRowSS][25]);
    const float coef = board.coefficients[kColDown] / 18.0f;
    EXPECT_FLOAT_EQ(out[p_off(0, kColDown, 0)], p25);          // single opponent
    EXPECT_FLOAT_EQ(out[p_off(0, kColDown, 1)], 1.0f / 7.0f);
    EXPECT_FLOAT_EQ(out[p_off(0, kColDown, 2)], 25 / 30.0f * coef);
    EXPECT_FLOAT_EQ(out[p_off(1, kColDown, 4)], p25);          // opponent can poison
}
#endif
