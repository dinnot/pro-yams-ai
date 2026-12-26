#include "solver/race_tables.h"

#include <algorithm>
#include <array>
#include <vector>

namespace {

constexpr int kRollKinds = 2;  // 0: Turbo (two rolls), 1: normal (three rolls)
constexpr int kMaxScore = 100;

struct TurnDistribution {
    double score[kMaxScore + 1]{};
    double ev = 0.0;
    double non_scratch_probability = 0.0;
};

struct RowRaceValues {
    double ev[kRollKinds][4]{};
    double p[kRollKinds][4]{};
};

// Apply the policy selected for one reroll to a distribution over dice states.
void apply_policy(const PrecomputedTables& tables,
                  const double source[kNumDiceStates],
                  const int16_t policy[kNumDiceStates],
                  double destination[kNumDiceStates]) {
    std::fill(destination, destination + kNumDiceStates, 0.0);
    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        const double mass = source[sid];
        if (mass == 0.0) continue;

        const int hid = policy[sid];
        const int offset = tables.transition_offset[hid];
        const int count = tables.transition_count[hid];
        for (int i = 0; i < count; ++i) {
            const Transition& tr = tables.all_transitions[offset + i];
            destination[tr.target_state_id] += mass * tr.probability;
        }
    }
}

TurnDistribution solve_one_turn(const PrecomputedTables& tables, int row,
                                int threshold, bool turbo) {
    double stop[kNumDiceStates];
    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        const int raw = tables.score_tables.dice_score[sid][row];
        stop[sid] = (raw > 0 && raw >= threshold) ? raw : 0.0;
    }

    // Python's reference visits each distinct held configuration by its
    // lexicographic ID and keeps the first one on ties. The IDs in the
    // precomputed table have the same ordering because they come from a map
    // keyed by held-dice vectors.
    std::array<std::array<int16_t, kNumHoldMasks>, kNumDiceStates> holds{};
    std::array<uint8_t, kNumDiceStates> hold_count{};
    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        std::array<int16_t, kNumHoldMasks> ids{};
        for (int mask = 0; mask < kNumHoldMasks; ++mask)
            ids[mask] = tables.moves[sid][mask];
        std::sort(ids.begin(), ids.end());
        auto end = std::unique(ids.begin(), ids.end());
        hold_count[sid] = static_cast<uint8_t>(end - ids.begin());
        std::copy(ids.begin(), end, holds[sid].begin());
    }

    double v_one[kNumDiceStates];
    int16_t policy_one[kNumDiceStates];
    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        double best = -1.0;
        int best_hid = holds[sid][0];
        for (int hi = 0; hi < hold_count[sid]; ++hi) {
            const int hid = holds[sid][hi];
            const int offset = tables.transition_offset[hid];
            const int count = tables.transition_count[hid];
            double value = 0.0;
            for (int i = 0; i < count; ++i) {
                const Transition& tr = tables.all_transitions[offset + i];
                value += tr.probability * stop[tr.target_state_id];
            }
            if (value > best) {
                best = value;
                best_hid = hid;
            }
        }
        v_one[sid] = best;
        policy_one[sid] = static_cast<int16_t>(best_hid);
    }

    double v_two[kNumDiceStates];
    int16_t policy_two[kNumDiceStates];
    for (int sid = 0; sid < kNumDiceStates; ++sid) {
        if (turbo) continue;
        double best = -1.0;
        int best_hid = holds[sid][0];
        for (int hi = 0; hi < hold_count[sid]; ++hi) {
            const int hid = holds[sid][hi];
            const int offset = tables.transition_offset[hid];
            const int count = tables.transition_count[hid];
            double value = 0.0;
            for (int i = 0; i < count; ++i) {
                const Transition& tr = tables.all_transitions[offset + i];
                value += tr.probability * v_one[tr.target_state_id];
            }
            if (value > best) {
                best = value;
                best_hid = hid;
            }
        }
        v_two[sid] = best;
        policy_two[sid] = static_cast<int16_t>(best_hid);
    }

    const int first_hid = tables.moves[0][0];
    const int first_offset = tables.transition_offset[first_hid];
    const int first_count = tables.transition_count[first_hid];
    double first_roll[kNumDiceStates]{};
    for (int i = 0; i < first_count; ++i) {
        const Transition& tr = tables.all_transitions[first_offset + i];
        first_roll[tr.target_state_id] += tr.probability;
    }

    double final_states[kNumDiceStates]{};
    if (turbo) {
        apply_policy(tables, first_roll, policy_one, final_states);
    } else {
        double after_second[kNumDiceStates];
        apply_policy(tables, first_roll, policy_two, after_second);
        apply_policy(tables, after_second, policy_one, final_states);
    }

    TurnDistribution result;
    for (int sid = 0; sid < kNumDiceStates; ++sid)
        result.score[static_cast<int>(stop[sid])] += final_states[sid];
    for (int score = 1; score <= kMaxScore; ++score) {
        result.ev += score * result.score[score];
        result.non_scratch_probability += result.score[score];
    }
    return result;
}

int canonical_threshold(const std::vector<int>& scores, int threshold) {
    const int positive_threshold = std::max(threshold, 1);
    const auto found = std::lower_bound(scores.begin(), scores.end(), positive_threshold);
    return found == scores.end() ? 0 : *found;
}

}  // namespace

void build_race_tables(const PrecomputedTables& tables, RaceTables& race) {
    for (int turbo = 0; turbo < 2; ++turbo)
        for (int row = 0; row < kNumRows; ++row)
            for (int threshold = 0; threshold <= kMaxScore; ++threshold)
                for (int k = 0; k < 4; ++k) {
                    race.ev[turbo][row][threshold][k] = 0.0f;
                    race.p[turbo][row][threshold][k] = 0.0f;
                }

    for (int row = 0; row < kNumRows; ++row) {
        bool seen[kMaxScore + 1]{};
        for (int sid = 0; sid < kNumDiceStates; ++sid) {
            const int raw = tables.score_tables.dice_score[sid][row];
            if (raw > 0 && raw <= kMaxScore) seen[raw] = true;
        }
        std::vector<int> scores;
        for (int score = 1; score <= kMaxScore; ++score)
            if (seen[score]) scores.push_back(score);

        if (scores.empty()) continue;

        TurnDistribution turns[kRollKinds][kMaxScore + 1]{};
        for (int threshold : scores) {
            turns[0][threshold] = solve_one_turn(tables, row, threshold, true);
            turns[1][threshold] = solve_one_turn(tables, row, threshold, false);
        }

        RowRaceValues row_values[kMaxScore + 1]{};
        for (int start : scores) {
            for (int turbo = 0; turbo < kRollKinds; ++turbo) {
                double threshold_mass[kMaxScore + 1]{};
                threshold_mass[start] = 1.0;

                for (int k = 0; k < 4; ++k) {
                    double ev = 0.0;
                    double probability = 0.0;
                    for (int threshold : scores) {
                        const double mass = threshold_mass[threshold];
                        if (mass == 0.0) continue;
                        ev += mass * turns[turbo][threshold].ev;
                        probability += mass * turns[turbo][threshold].non_scratch_probability;
                    }
                    row_values[start].ev[turbo][k] = ev;
                    row_values[start].p[turbo][k] = probability;

                    if (k == 3) break;
                    double next_mass[kMaxScore + 1]{};
                    for (int threshold : scores) {
                        const double mass = threshold_mass[threshold];
                        if (mass == 0.0) continue;
                        const TurnDistribution& rival = turns[turbo][threshold];
                        next_mass[threshold] += mass * rival.score[0];
                        for (int score : scores) {
                            if (score < threshold) continue;
                            next_mass[score] += mass * rival.score[score];
                        }
                    }
                    std::copy(next_mass, next_mass + kMaxScore + 1, threshold_mass);
                }
            }
        }

        for (int threshold = 0; threshold <= kMaxScore; ++threshold) {
            const int start = canonical_threshold(scores, threshold);
            if (start == 0) continue;
            for (int k = 0; k < 4; ++k) {
                race.ev[0][row][threshold][k] = static_cast<float>(row_values[start].ev[1][k]);
                race.ev[1][row][threshold][k] = static_cast<float>(row_values[start].ev[0][k]);
                race.p[0][row][threshold][k] = static_cast<float>(row_values[start].p[1][k]);
                race.p[1][row][threshold][k] = static_cast<float>(row_values[start].p[0][k]);
            }
        }
    }
}
