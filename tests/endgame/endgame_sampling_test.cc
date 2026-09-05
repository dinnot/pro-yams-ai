#include <map>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "tools/endgame_sampling.h"

namespace {

struct Candidate {
    int id;
    bool counterfactual;
    uint64_t root_id = 0;
};

std::vector<Candidate> make_candidates(int on_policy, int counterfactual) {
    std::vector<Candidate> result;
    for (int i = 0; i < on_policy; ++i) result.push_back({i, false});
    for (int i = 0; i < counterfactual; ++i) {
        result.push_back({on_policy + i, true});
    }
    return result;
}

void expect_unique(const std::vector<Candidate>& selected) {
    std::set<int> ids;
    for (const auto& candidate : selected) ids.insert(candidate.id);
    EXPECT_EQ(ids.size(), selected.size());
}

TEST(EndgameSamplingTest, MeetsQuotaWhenBothOriginsHaveSupply) {
    const auto input = make_candidates(6, 6);
    const auto selected = endgame_tool::sample_with_origin_quota(
        input, 8, 3, [](const Candidate& c) { return c.counterfactual; });

    ASSERT_EQ(selected.size(), 8u);
    EXPECT_EQ(std::count_if(selected.begin(), selected.end(),
                            [](const Candidate& c) { return c.counterfactual; }),
              3);
    expect_unique(selected);
}

TEST(EndgameSamplingTest, BackfillsCounterfactualShortageWithoutDuplicates) {
    const auto input = make_candidates(8, 2);
    const auto selected = endgame_tool::sample_with_origin_quota(
        input, 8, 4, [](const Candidate& c) { return c.counterfactual; });

    ASSERT_EQ(selected.size(), 8u);
    EXPECT_EQ(std::count_if(selected.begin(), selected.end(),
                            [](const Candidate& c) { return c.counterfactual; }),
              2);
    expect_unique(selected);
}

TEST(EndgameSamplingTest, BackfillsOnPolicyShortageWithoutDuplicates) {
    const auto input = make_candidates(2, 8);
    const auto selected = endgame_tool::sample_with_origin_quota(
        input, 8, 4, [](const Candidate& c) { return c.counterfactual; });

    ASSERT_EQ(selected.size(), 8u);
    EXPECT_EQ(std::count_if(selected.begin(), selected.end(),
                            [](const Candidate& c) { return c.counterfactual; }),
              6);
    expect_unique(selected);
}

TEST(EndgameSamplingTest, NeverSelectsMoreThanInput) {
    const auto input = make_candidates(2, 1);
    const auto selected = endgame_tool::sample_with_origin_quota(
        input, 20, 10, [](const Candidate& c) { return c.counterfactual; });
    EXPECT_EQ(selected.size(), input.size());
    expect_unique(selected);
}

TEST(EndgameSamplingTest, ExactCapNeverSplitsDecisionGroups) {
    const std::vector<Candidate> input{
        {10, false, 1}, {20, false, 2}, {11, true, 1},
        {30, false, 3}, {21, true, 2}, {12, true, 1}};
    const auto selected = endgame_tool::sample_complete_groups(
        input, 4, [](const Candidate& c) { return c.root_id; });

    // Root 1 has three records and fits. Roots 2 (two records) and 3 (one)
    // cannot be combined with it without splitting or exceeding the cap, so
    // root 3 fills the final slot.
    ASSERT_EQ(selected.size(), 4u);
    std::map<uint64_t, int> counts;
    for (const auto& c : selected) ++counts[c.root_id];
    EXPECT_EQ(counts[1], 3);
    EXPECT_EQ(counts[3], 1);
    EXPECT_EQ(counts.count(2), 0u);
}

TEST(EndgameSamplingTest, CompletenessWinsOverPathologicallySmallCap) {
    const std::vector<Candidate> input{{1, false, 7}, {2, true, 7}, {3, true, 7}};
    const auto selected = endgame_tool::sample_complete_groups(
        input, 2, [](const Candidate& c) { return c.root_id; });
    EXPECT_EQ(selected.size(), 3u);
}

}  // namespace
