#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "engine/board_init.h"
#include "engine/board_state.h"
#include "engine/constants.h"
#include "engine/game_context.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "solver/dp_eval.h"
#include "solver/dp_tables.h"
#include "solver/precomputed_tables.h"

namespace {

constexpr Variant kAllVariants[] = {
    Variant::FREE,
    Variant::TURBO,
    Variant::DOWN,
    Variant::UP,
    Variant::UPDOWN,
};

constexpr int kSampleT[] = {0, 1, 2, 3, 5, 6, 8, 12, 20, 40, 78};
constexpr int kSampleR[] = {0, 1, 9, 12, 18, 24, 30, 45, 60, 70, 80, 90, 100};
constexpr int kSampleS[] = {0, 10, 30, 50, 59, 60, 69, 70, 80, 90, 100, 105};

int count_empty(const int8_t Sc[6]) {
    int n = 0;
    for (int i = 0; i < 6; ++i) {
        if (Sc[i] != -1) ++n;
    }
    return n;
}

bool skip_dp_requested() {
    const char* skip = std::getenv("PRO_YAMS_NO_DP");
    return skip && skip[0] && skip[0] != '0';
}

}  // namespace

// ===========================================================================
// Lightweight unit tests (no DP tables allocated / loaded)
// ===========================================================================

TEST(DPFineEncoderTest, RoundTripAllStates) {
    for (int id = 0; id < kDPUpperStatesFine; ++id) {
        int8_t Sc[6];
        decode_upper_fine(id, Sc);
        EXPECT_EQ(encode_upper_fine(Sc), id) << "id=" << id;
    }
    EXPECT_EQ(kDPUpperStatesFine, 15625);
}

TEST(DPFineEncoderTest, InvalidValuesClampToZero) {
    const int8_t zero[6] = {0, 0, 0, 0, 0, 0};
    const int zero_id = encode_upper_fine(zero);

    const int8_t bad_vals[6] = {7, 4, 6, 8, 10, 12};
    for (int i = 0; i < 6; ++i) {
        int8_t sc[6] = {0, 0, 0, 0, 0, 0};
        sc[i] = bad_vals[i];
        EXPECT_EQ(encode_upper_fine(sc), zero_id) << "row=" << i;
    }
}

TEST(DPFineEncoderTest, BuildScUpperFine1v1And2v2) {
    // 1v1: three-of-a-kind thresholds 9/12/15/18 preserved on 3s-6s;
    // two-of-a-kind thresholds 6/8/10/12 still round down to 0.
    {
        BoardState1v1 board;
        GameContext1v1 ctx;
        RNG rng(17);
        init_board(board, rng);
        init_context(ctx, board);

        const int col = kColFree;
        board.cells[0][col][0] = 3;  // filled 1s -> -1
        ctx.golden_max[col][1] = 8;  // 2s -> 8
        ctx.golden_max[col][2] = 9;  // 3s -> 9 (new bucket)
        ctx.golden_max[col][3] = 12; // 4s -> 12 (new bucket)
        ctx.golden_max[col][4] = 15; // 5s -> 15 (new bucket)
        ctx.golden_max[col][5] = 18; // 6s -> 18 (new bucket)

        int8_t Sc_U[6];
        build_Sc_upper_fine<Yams1v1>(0, col, board, ctx, Sc_U);
        EXPECT_EQ(Sc_U[0], -1);
        EXPECT_EQ(Sc_U[1], 8);
        EXPECT_EQ(Sc_U[2], 9);
        EXPECT_EQ(Sc_U[3], 12);
        EXPECT_EQ(Sc_U[4], 15);
        EXPECT_EQ(Sc_U[5], 18);

        // Two-of-a-kind thresholds round down to 0.
        ctx.golden_max[col][2] = 6;
        ctx.golden_max[col][3] = 8;
        ctx.golden_max[col][4] = 10;
        ctx.golden_max[col][5] = 12;
        build_Sc_upper_fine<Yams1v1>(0, col, board, ctx, Sc_U);
        EXPECT_EQ(Sc_U[2], 0);
        EXPECT_EQ(Sc_U[3], 0);
        EXPECT_EQ(Sc_U[4], 0);
        EXPECT_EQ(Sc_U[5], 0);
    }

    // 2v2: explicit instantiation check and threshold snapping.
    {
        BoardState2v2 board;
        GameContext2v2 ctx;
        RNG rng(23);
        init_board(board, rng);
        init_context(ctx, board);

        const int col = kColTurbo;
        board.cells[2][col][2] = 12; // filled 3s for player 2 -> -1
        ctx.golden_max[col][3] = 15; // between 12 and 16 -> rounds down to 12
        ctx.golden_max[col][4] = 20;
        ctx.golden_max[col][5] = 21; // between 18 and 24 -> rounds down to 18

        int8_t Sc_U[6];
        build_Sc_upper_fine<Yams2v2>(2, col, board, ctx, Sc_U);
        EXPECT_EQ(Sc_U[0], 0);
        EXPECT_EQ(Sc_U[1], 0);
        EXPECT_EQ(Sc_U[2], -1);
        EXPECT_EQ(Sc_U[3], 12);
        EXPECT_EQ(Sc_U[4], 20);
        EXPECT_EQ(Sc_U[5], 18);
    }
}

// ===========================================================================
// Heavy fine-DP verification fixture (loads/builds dp_fine_v1.bin once)
// ===========================================================================

class DPFineTableTest : public ::testing::Test {
protected:
    static PrecomputedTables pt;
    static bool initialized;

    static void SetUpTestSuite() {
        if (initialized) return;
        if (skip_dp_requested()) return;
        init_precomputed_tables(pt);
        init_dp_fine_tables(pt.dp_tables, pt);
        initialized = true;
    }

    void SetUp() override {
        if (skip_dp_requested()) {
            GTEST_SKIP() << "PRO_YAMS_NO_DP is set";
        }
        ASSERT_FALSE(pt.dp_tables.dp_t1.empty()) << "Old DP tables must be loaded";
        ASSERT_FALSE(pt.dp_tables.dp_t1_fine.empty()) << "Fine DP tables must be loaded";
    }
};

PrecomputedTables DPFineTableTest::pt;
bool DPFineTableTest::initialized = false;

TEST_F(DPFineTableTest, MatchesOldTablesOnOldBuckets) {
    const DPTables& dp = pt.dp_tables;

    std::vector<std::array<int8_t, 6>> states = {
        { 0,  0,  0,  0,  0,  0},
        { 5, 10, 15, 20, 25, 30},
        {-1,  6, 12, 16, 20, 24},
        { 3, -1,  0, 20, -1, 24},
        {-1, -1, -1, 16,  0, 30},
        {-1, -1, -1, -1, -1, 24},
        {-1, -1, 12, -1, -1, -1},
        {-1, -1, -1, -1, -1, -1},
        { 4,  8, -1, -1, -1, -1},
        { 5, 10, -1, -1,  0,  0},
    };

    // Add deterministic pseudo-random sample of old-bucket states.
    RNG rng(20261223);
    for (int i = 0; i < 20; ++i) {
        int id = static_cast<int>(rng.next() % kDPUpperStates);
        std::array<int8_t, 6> sc{};
        decode_upper(id, sc.data());
        states.push_back(sc);
    }

    for (const auto& sc : states) {
        for (Variant v : kAllVariants) {
            for (int T : kSampleT) {
                for (int R : kSampleR) {
                    float p_old  = get_upper_prob     (dp, v, sc.data(), T, R);
                    float p_fine = get_upper_prob_fine(dp, v, sc.data(), T, R);
                    EXPECT_NEAR(p_fine, p_old, 1e-5f)
                        << "prob mismatch v=" << static_cast<int>(v)
                        << " T=" << T << " R=" << R;
                }
                for (int S : kSampleS) {
                    float e_old    = get_upper_ev        (dp, v, sc.data(), T, S);
                    float e_fine   = get_upper_ev_fine   (dp, v, sc.data(), T, S);
                    float esq_old  = get_upper_ev_sq     (dp, v, sc.data(), T, S);
                    float esq_fine = get_upper_ev_sq_fine(dp, v, sc.data(), T, S);
                    EXPECT_NEAR(e_fine, e_old, 1e-5f)
                        << "ev mismatch v=" << static_cast<int>(v)
                        << " T=" << T << " S=" << S;
                    EXPECT_NEAR(esq_fine, esq_old, 1e-5f)
                        << "ev_sq mismatch v=" << static_cast<int>(v)
                        << " T=" << T << " S=" << S;
                }
            }
        }
    }
}

TEST_F(DPFineTableTest, HandCheckSingleOpenRowNewBucketsAtT1) {
    const DPTables& dp = pt.dp_tables;

    // Specifically check 6s with threshold 18, T=1, FREE and TURBO.
    const int8_t sc_6s_18[6] = {-1, -1, -1, -1, -1, 18};
    const int8_t sc_6s_0 [6] = {-1, -1, -1, -1, -1,  0};
    const double expected_free  = pt.prob_tables.prob_3rolls[5][18];
    const double expected_turbo = pt.prob_tables.prob_2rolls[5][18];

    EXPECT_NEAR(get_upper_prob_fine(dp, Variant::FREE,  sc_6s_18, 1, 18),
                static_cast<float>(expected_free), 1e-5f);
    EXPECT_NEAR(get_upper_prob_fine(dp, Variant::TURBO, sc_6s_18, 1, 18),
                static_cast<float>(expected_turbo), 1e-5f);

    // Confirm threshold 18 is distinct from no-min (0): reaching R=12 is
    // strictly less likely with threshold 18 (must hit >=18), and EV is lower.
    EXPECT_NEAR(get_upper_prob_fine(dp, Variant::FREE, sc_6s_18, 1, 12),
                static_cast<float>(expected_free), 1e-5f);
    EXPECT_LT(get_upper_prob_fine(dp, Variant::FREE, sc_6s_18, 1, 12),
              get_upper_prob_fine(dp, Variant::FREE, sc_6s_0,  1, 12) - 1e-3f);
    EXPECT_LT(get_upper_ev_fine(dp, Variant::FREE, sc_6s_18, 1, 0),
              get_upper_ev_fine(dp, Variant::FREE, sc_6s_0,  1, 0) - 1e-2f);

    // Check all four new 3-of-a-kind buckets (3s=9, 4s=12, 5s=15, 6s=18).
    const struct { int row; int8_t thr; } cases[] = {
        {2, 9}, {3, 12}, {4, 15}, {5, 18},
    };
    for (const auto& tc : cases) {
        int8_t sc[6] = {-1, -1, -1, -1, -1, -1};
        sc[tc.row] = tc.thr;
        EXPECT_NEAR(get_upper_prob_fine(dp, Variant::FREE, sc, 1, tc.thr),
                    static_cast<float>(pt.prob_tables.prob_3rolls[tc.row][tc.thr]), 1e-5f)
            << "FREE row=" << tc.row << " thr=" << static_cast<int>(tc.thr);
        EXPECT_NEAR(get_upper_prob_fine(dp, Variant::TURBO, sc, 1, tc.thr),
                    static_cast<float>(pt.prob_tables.prob_2rolls[tc.row][tc.thr]), 1e-5f)
            << "TURBO row=" << tc.row << " thr=" << static_cast<int>(tc.thr);
    }
}

TEST_F(DPFineTableTest, HigherThresholdNeverRaisesProbOrEV) {
    const DPTables& dp = pt.dp_tables;
    const std::array<std::vector<int8_t>, 6> buckets = {{
        {0,  3,  4,  5},
        {0,  6,  8, 10},
        {0,  9, 12, 15},
        {0, 12, 16, 20},
        {0, 15, 20, 25},
        {0, 18, 24, 30},
    }};

    const std::array<int8_t, 6> bases[] = {
        { 0,  0,  0,  0,  0,  0},
        {-1,  0,  0,  0, -1,  0},
        { 3, -1,  9, 12, 15, 18},
    };
    const int check_T[] = {4, 6, 10, 20};
    const int check_R[] = {0, 12, 18, 30, 60, 80, 100};
    const int check_S[] = {0, 30, 50, 60, 70, 90, 105};

    for (const auto& base : bases) {
        for (int row = 0; row < 6; ++row) {
            if (base[row] == -1) continue;
            const int ec = count_empty(base.data());
            for (std::size_t bi = 0; bi + 1 < buckets[row].size(); ++bi) {
                std::array<int8_t, 6> lo = base;
                std::array<int8_t, 6> hi = base;
                lo[row] = buckets[row][bi];
                hi[row] = buckets[row][bi + 1];

                for (Variant v : kAllVariants) {
                    for (int T : check_T) {
                        if (T < ec) continue;
                        for (int R : check_R) {
                            float p_lo = get_upper_prob_fine(dp, v, lo.data(), T, R);
                            float p_hi = get_upper_prob_fine(dp, v, hi.data(), T, R);
                            EXPECT_LE(p_hi, p_lo + 1e-5f)
                                << "row=" << row << " lo=" << int(lo[row])
                                << " hi=" << int(hi[row]) << " v=" << int(v)
                                << " T=" << T << " R=" << R;
                        }
                        for (int S : check_S) {
                            float e_lo = get_upper_ev_fine(dp, v, lo.data(), T, S);
                            float e_hi = get_upper_ev_fine(dp, v, hi.data(), T, S);
                            EXPECT_LE(e_hi, e_lo + 1e-3f)
                                << "row=" << row << " lo=" << int(lo[row])
                                << " hi=" << int(hi[row]) << " v=" << int(v)
                                << " T=" << T << " S=" << S;
                        }
                    }
                }
            }
        }
    }
}

TEST_F(DPFineTableTest, SecondMomentDominatesSquaredEV) {
    const DPTables& dp = pt.dp_tables;
    const std::array<int8_t, 6> states[] = {
        { 0,  0,  0,  0,  0,  0},
        { 0,  0,  9, 12, 15, 18},
        { 5, 10, 15, 20, 25, 30},
        {-1,  6,  9, 16, 15, 18},
        {-1, -1, -1, -1, -1, 18},
        {-1, -1, -1, -1, -1, -1},
    };
    const int check_T[] = {0, 1, 3, 6, 10, 20, 40, 78};
    const int check_S[] = {0, 20, 45, 59, 60, 70, 80, 90, 100, 105};

    for (const auto& sc : states) {
        const int ec = count_empty(sc.data());
        for (Variant v : kAllVariants) {
            for (int T : check_T) {
                if (T < ec) continue;
                for (int S : check_S) {
                    float ev    = get_upper_ev_fine   (dp, v, sc.data(), T, S);
                    float ev_sq = get_upper_ev_sq_fine(dp, v, sc.data(), T, S);
                    // Float32 transition probabilities and accumulation over up
                    // to 78 turns (3 roll layers/turn) drift by up to ~7.5e-5
                    // relative near ev=605 (ev^2=366025), matching dp_v1.bin.
                    float eps = std::max(1e-3f, 1e-4f * ev * ev);
                    EXPECT_GE(ev_sq, ev * ev - eps)
                        << "v=" << static_cast<int>(v)
                        << " T=" << T << " S=" << S
                        << " ev=" << ev << " ev_sq=" << ev_sq;
                }
            }
        }
    }
}

TEST_F(DPFineTableTest, QueryClampingMatchesContract) {
    const DPTables& dp = pt.dp_tables;
    const int8_t sc[6] = {0, 0, 9, 12, 15, 18};

    EXPECT_EQ(get_upper_prob_fine(dp, Variant::FREE, sc, 10, 0), 1.0f);
    EXPECT_EQ(get_upper_prob_fine(dp, Variant::FREE, sc, 10, -5), 1.0f);
    EXPECT_EQ(get_upper_prob_fine(dp, Variant::FREE, sc, 10, 150),
              get_upper_prob_fine(dp, Variant::FREE, sc, 10, 100));
    EXPECT_EQ(get_upper_prob_fine(dp, Variant::FREE, sc, -3, 30),
              get_upper_prob_fine(dp, Variant::FREE, sc, 0, 30));
    EXPECT_EQ(get_upper_prob_fine(dp, Variant::FREE, sc, 99, 30),
              get_upper_prob_fine(dp, Variant::FREE, sc, 78, 30));

    EXPECT_EQ(get_upper_ev_fine(dp, Variant::TURBO, sc, 10, -5),
              get_upper_ev_fine(dp, Variant::TURBO, sc, 10, 0));
    EXPECT_EQ(get_upper_ev_fine(dp, Variant::TURBO, sc, 10, 200),
              get_upper_ev_fine(dp, Variant::TURBO, sc, 10, 105));
    EXPECT_EQ(get_upper_ev_fine(dp, Variant::TURBO, sc, -1, 50),
              get_upper_ev_fine(dp, Variant::TURBO, sc, 0, 50));
    EXPECT_EQ(get_upper_ev_fine(dp, Variant::TURBO, sc, 100, 50),
              get_upper_ev_fine(dp, Variant::TURBO, sc, 78, 50));

    EXPECT_EQ(get_upper_ev_sq_fine(dp, Variant::UP, sc, 10, -5),
              get_upper_ev_sq_fine(dp, Variant::UP, sc, 10, 0));
    EXPECT_EQ(get_upper_ev_sq_fine(dp, Variant::UP, sc, 10, 200),
              get_upper_ev_sq_fine(dp, Variant::UP, sc, 10, 105));
    EXPECT_EQ(get_upper_ev_sq_fine(dp, Variant::UP, sc, -1, 50),
              get_upper_ev_sq_fine(dp, Variant::UP, sc, 0, 50));
    EXPECT_EQ(get_upper_ev_sq_fine(dp, Variant::UP, sc, 100, 50),
              get_upper_ev_sq_fine(dp, Variant::UP, sc, 78, 50));
}
