#include "engine/game_traits.h"

#include <gtest/gtest.h>

// ---------------------------------------------------------------------------
// Yams1v1 trait
// ---------------------------------------------------------------------------
TEST(GameTraits1v1, BasicConstants) {
    EXPECT_EQ(Yams1v1::kNumPlayers, 2);
    EXPECT_EQ(Yams1v1::kNumTeams, 2);
    EXPECT_EQ(Yams1v1::kCellsPerSheet, 78);
    EXPECT_EQ(Yams1v1::kTotalCells, 156);
}

TEST(GameTraits1v1, AreTeammates_SelfIsTeammate) {
    EXPECT_TRUE(Yams1v1::are_teammates(0, 0));
    EXPECT_TRUE(Yams1v1::are_teammates(1, 1));
}

TEST(GameTraits1v1, AreTeammates_DistinctPlayersAreNot) {
    EXPECT_FALSE(Yams1v1::are_teammates(0, 1));
    EXPECT_FALSE(Yams1v1::are_teammates(1, 0));
}

// ---------------------------------------------------------------------------
// Yams2v2 trait
// ---------------------------------------------------------------------------
TEST(GameTraits2v2, BasicConstants) {
    EXPECT_EQ(Yams2v2::kNumPlayers, 4);
    EXPECT_EQ(Yams2v2::kNumTeams, 2);
    EXPECT_EQ(Yams2v2::kCellsPerSheet, 78);
    EXPECT_EQ(Yams2v2::kTotalCells, 312);
}

TEST(GameTraits2v2, AreTeammates_SelfIsTeammate) {
    for (int p = 0; p < Yams2v2::kNumPlayers; ++p) {
        EXPECT_TRUE(Yams2v2::are_teammates(p, p)) << "p=" << p;
    }
}

TEST(GameTraits2v2, AreTeammates_Team0_IsP0AndP2) {
    EXPECT_TRUE(Yams2v2::are_teammates(0, 2));
    EXPECT_TRUE(Yams2v2::are_teammates(2, 0));
}

TEST(GameTraits2v2, AreTeammates_Team1_IsP1AndP3) {
    EXPECT_TRUE(Yams2v2::are_teammates(1, 3));
    EXPECT_TRUE(Yams2v2::are_teammates(3, 1));
}

TEST(GameTraits2v2, AreTeammates_CrossTeamIsNot) {
    EXPECT_FALSE(Yams2v2::are_teammates(0, 1));
    EXPECT_FALSE(Yams2v2::are_teammates(0, 3));
    EXPECT_FALSE(Yams2v2::are_teammates(1, 2));
    EXPECT_FALSE(Yams2v2::are_teammates(2, 3));
    EXPECT_FALSE(Yams2v2::are_teammates(1, 0));
    EXPECT_FALSE(Yams2v2::are_teammates(3, 0));
    EXPECT_FALSE(Yams2v2::are_teammates(2, 1));
    EXPECT_FALSE(Yams2v2::are_teammates(3, 2));
}

TEST(GameTraits2v2, AreTeammates_SymmetricAcrossAllPairs) {
    for (int p1 = 0; p1 < Yams2v2::kNumPlayers; ++p1) {
        for (int p2 = 0; p2 < Yams2v2::kNumPlayers; ++p2) {
            EXPECT_EQ(Yams2v2::are_teammates(p1, p2),
                      Yams2v2::are_teammates(p2, p1))
                << "asymmetric for (" << p1 << ", " << p2 << ")";
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor layout compatibility helpers
// ---------------------------------------------------------------------------
TEST(GameTraitsTensorLayout, TensorSizeForVersion1v1) {
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV1), Yams1v1::kTensorSizeV1);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV2), Yams1v1::kTensorSizeV2);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionLatest), Yams1v1::kTensorSize);
#ifdef PRO_YAMS_POISON_1V1_EXPERIMENT
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV3), Yams1v1::kTensorSizeV3);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV4), Yams1v1::kTensorSizeV4);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV5), Yams1v1::kTensorSizeV5);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV6), Yams1v1::kTensorSizeV6);
#elif defined(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV3), Yams1v1::kTensorSizeV3);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV4), Yams1v1::kTensorSizeV4);
    EXPECT_EQ(tensor_size_for_version<Yams1v1>(kTensorVersionV5), Yams1v1::kTensorSizeV5);
#endif
}

TEST(GameTraitsTensorLayout, CompatibleTensorLayout1v1) {
    // V1 and V2 are valid ancestors in every build.
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV1, Yams1v1::kTensorSizeV1));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV2, Yams1v1::kTensorSizeV2));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV1));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV2));

    // Invalid versions, mismatched pairs, wider checkpoints, and 2v2 widths.
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(0, Yams1v1::kTensorSizeV1));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(-1, Yams1v1::kTensorSizeV1));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV1, Yams1v1::kTensorSizeV2));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV2, Yams1v1::kTensorSizeV1));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionLatest, Yams1v1::kTensorSize + 1));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV1, Yams2v2::kTensorSizeV1));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(0));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSize + 1));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams2v2::kTensorSizeV1));

#ifdef PRO_YAMS_POISON_1V1_EXPERIMENT
    // V6 extends V4 directly (V1, V2, V3, V4, V6); sibling branch V5 is rejected.
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV3, Yams1v1::kTensorSizeV3));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV4, Yams1v1::kTensorSizeV4));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV6, Yams1v1::kTensorSizeV6));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV3));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV4));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV6));

    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV5, Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV5, Yams1v1::kTensorSizeV6));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV6, Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV5));
#elif defined(PRO_YAMS_TURN_FLEXIBILITY_EXPERIMENT)
    // V5 extends V4 directly (V1..V5); sibling branch V6 is rejected.
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV3, Yams1v1::kTensorSizeV3));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV4, Yams1v1::kTensorSizeV4));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV5, Yams1v1::kTensorSizeV5));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV3));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV4));
    EXPECT_TRUE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV5));

    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV6, Yams1v1::kTensorSizeV6));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV6, Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV6));
#elif defined(PRO_YAMS_DP_DUEL_EXPERIMENT)
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV3, Yams1v1::kTensorSizeV3));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV4, Yams1v1::kTensorSizeV4));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV5, Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV6, Yams1v1::kTensorSizeV6));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV6));
#elif defined(PRO_YAMS_DP_RISK_EXPERIMENT)
    EXPECT_TRUE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV3, Yams1v1::kTensorSizeV3));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV4, Yams1v1::kTensorSizeV4));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV5, Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV6, Yams1v1::kTensorSizeV6));
#else
    // Default V2 build rejects all wider experimental layouts.
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV3, Yams1v1::kTensorSizeV3));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV4, Yams1v1::kTensorSizeV4));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV5, Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams1v1>(kTensorVersionV6, Yams1v1::kTensorSizeV6));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV3));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV4));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV5));
    EXPECT_FALSE(is_compatible_input_width<Yams1v1>(Yams1v1::kTensorSizeV6));
#endif
}

TEST(GameTraitsTensorLayout, CompatibleTensorLayout2v2) {
    EXPECT_TRUE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV1, Yams2v2::kTensorSizeV1));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV2, Yams2v2::kTensorSizeV2));
    EXPECT_TRUE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV3, Yams2v2::kTensorSizeV3));
    EXPECT_TRUE(is_compatible_input_width<Yams2v2>(Yams2v2::kTensorSizeV1));
    EXPECT_TRUE(is_compatible_input_width<Yams2v2>(Yams2v2::kTensorSizeV2));
    EXPECT_TRUE(is_compatible_input_width<Yams2v2>(Yams2v2::kTensorSizeV3));

    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(0, Yams2v2::kTensorSizeV1));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV4, Yams2v2::kTensorSizeV3));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV6, Yams2v2::kTensorSizeV3));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV3, Yams2v2::kTensorSizeV3 + 1));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV1, Yams2v2::kTensorSizeV2));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV2, Yams2v2::kTensorSizeV3));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV3, Yams2v2::kTensorSizeV2));
    EXPECT_FALSE(is_compatible_tensor_layout<Yams2v2>(kTensorVersionV2, Yams1v1::kTensorSizeV2));
    EXPECT_FALSE(is_compatible_input_width<Yams2v2>(Yams2v2::kTensorSizeV3 + 1));
    EXPECT_FALSE(is_compatible_input_width<Yams2v2>(Yams1v1::kTensorSizeV2));
}
