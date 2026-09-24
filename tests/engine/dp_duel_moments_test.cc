#include <gtest/gtest.h>
#include "engine/dp_duel_moments.h"
#include "engine/duel.h"

using namespace dp_duel_moments;
TEST(DPDuelMoments, DeterministicScoresMatchGameCrushAndCleanRules) {
    for (int a : {0,1,149,150,299,300,450,600,750,1200})
        for (int b : {0,1,149,150,300,750})
            for (int ca = 0; ca <= 1; ++ca) for (int cb = 0; cb <= 1; ++cb) {
                const int ka = crush_multiplier(a,b), kb = crush_multiplier(b,a);
                const int k = std::max(ka,kb), bonus = k > 1 ? 100 : 200;
                auto result = estimate({double(a),0},{double(b),0},ca,cb);
                EXPECT_DOUBLE_EQ(result.mean, (a-b+bonus*(ca-cb))*k);
                EXPECT_DOUBLE_EQ(result.variance, 0);
                EXPECT_DOUBLE_EQ(result.directional_crush, ka-kb);
                EXPECT_DOUBLE_EQ(result.crush_probability[0], ka > 1);
                EXPECT_DOUBLE_EQ(result.crush_probability[1], kb > 1);
            }
}
TEST(DPDuelMoments, ZeroOpponentIsCertainFivefoldCrush) {
    auto result = estimate({150,625},{0,0},.8,0);
    EXPECT_DOUBLE_EQ(result.mean, 1150);
    EXPECT_NEAR(result.variance, 25*625+500*500*.8*.2, 1e-8);
    EXPECT_DOUBLE_EQ(result.crush_probability[0], 1);
}
TEST(DPDuelMoments, PerspectiveSymmetryAndProbabilityBounds) {
    for (double ma : {1.,100.,300.,750.}) for (double mb : {1.,150.,600.})
        for (double va : {0.,1.,625.,10000.}) for (double vb : {0.,1.,900.,10000.}) {
            auto a = estimate({ma,va},{mb,vb},.8,.2);
            auto b = estimate({mb,vb},{ma,va},.2,.8);
            EXPECT_NEAR(a.mean, -b.mean, 1e-8);
            EXPECT_NEAR(a.variance, b.variance, 1e-7);
            EXPECT_GE(a.variance, 0);
            EXPECT_NEAR(a.directional_crush, -b.directional_crush, 1e-12);
            EXPECT_NEAR(a.crush_probability[0], b.crush_probability[1], 1e-12);
            EXPECT_GE(a.crush_probability[0], 0);
            EXPECT_LE(a.crush_probability[0]+a.crush_probability[1], 1+1e-12);
        }
}
TEST(DPDuelMoments, LookupCdfHasBoundedErrorAndIsMonotone) {
    double previous = 0;
    for (int i = -100000; i <= 100000; ++i) {
        const double z = i/10000.0;
        const double value = normal_cdf_fast(z);
        EXPECT_NEAR(value, normal_cdf_exact(z), 2.9e-8);
        EXPECT_GE(value, previous);
        previous = value;
    }
}
TEST(DPDuelMoments, RejectsNonphysicalMoments) {
    EXPECT_THROW(estimate({0,1},{1,0},0,0), std::invalid_argument);
    EXPECT_THROW(estimate({-1,0},{1,0},0,0), std::invalid_argument);
    EXPECT_THROW(estimate({1,-1},{1,0},0,0), std::invalid_argument);
    EXPECT_THROW(estimate({1,0},{1,0},1.1,0), std::invalid_argument);
}
