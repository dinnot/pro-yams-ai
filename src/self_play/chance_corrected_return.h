#pragma once

#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>

namespace chance_return_experiment {

// Both values must describe the SAME turn policy, in its actor's perspective.
// expected is the full expectation before that turn's first dice roll;
// realized is the value after its actual placement. A greedy expectation is
// not valid for a softmax policy. These semantic requirements belong to the
// caller; checking scalar ranges alone cannot establish them.
struct TurnControl {
    double expected;
    double realized;
    bool actor_on_team_zero;
};

// Outcome regression targets for recorded afterstates. In team-zero terms,
// target[i] = terminal - sum_{j > i} sign(j) * (realized[j] - expected[j]).
// The control at i is excluded because that placement is already conditioned
// on. Every later control has conditional mean zero when its expectation is
// correct, even if its underlying value model is inaccurate or differs from
// other turns' models. Targets are returned in each afterstate actor's view.
//
// Do NOT clip the returned samples to [0,1]: although their conditional mean
// is a win probability, individual corrected observations can be outside it.
// The opt-in mc_control trainer uses this helper with a greedy collection
// path and unclipped MSE regression; ordinary TD/MC modes do not call it.
inline std::vector<double> afterstate_targets(std::span<const TurnControl> turns,
                                              double terminal_team_zero) {
    auto valid_probability = [](double p) {
        return std::isfinite(p) && p >= -1e-6 && p <= 1.0 + 1e-6;
    };
    if (!std::isfinite(terminal_team_zero) || terminal_team_zero < 0.0 ||
        terminal_team_zero > 1.0)
        throw std::invalid_argument("invalid terminal score");
    std::vector<double> targets(turns.size());
    double future_control_team_zero = 0.0;
    for (size_t end = turns.size(); end > 0; --end) {
        const size_t i = end - 1;
        const auto& turn = turns[i];
        if (!valid_probability(turn.expected) || !valid_probability(turn.realized))
            throw std::invalid_argument("invalid turn control probability");
        const double team_zero_target = terminal_team_zero - future_control_team_zero;
        targets[i] = turn.actor_on_team_zero ? team_zero_target : 1.0 - team_zero_target;
        const double sign = turn.actor_on_team_zero ? 1.0 : -1.0;
        future_control_team_zero += sign * (turn.realized - turn.expected);
    }
    return targets;
}

}  // namespace chance_return_experiment
