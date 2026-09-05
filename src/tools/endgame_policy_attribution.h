#pragma once

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "engine/game_flow.h"
#include "engine/game_traits.h"
#include "solver/solver.h"

namespace endgame_tool {

struct PolicyAttribution {
    bool decision_diverged = false;
    double max_regret = 0.0;
};

inline bool same_greedy_action(const SolverResult& a, const SolverResult& b) {
    if (a.should_place != b.should_place) return false;
    return a.should_place ? a.chosen_request_idx == b.chosen_request_idx
                          : a.hold_mask == b.hold_mask;
}

inline double action_value(const SolverResult& action,
                           const SolverBuffers& values) {
    if (action.should_place) {
        if (action.chosen_request_idx < 0 ||
            action.chosen_request_idx >= values.request_count) {
            throw std::runtime_error("verification action has an invalid request index");
        }
        return values.evs[action.chosen_request_idx];
    }
    return values.mask_evs[action.hold_mask];
}

template <typename Traits>
bool verification_states_equal(const GameStateT<Traits>& a,
                               const GameStateT<Traits>& b) {
    return std::memcmp(a.board.cells, b.board.cells, sizeof(a.board.cells)) == 0 &&
           std::memcmp(a.board.coefficients, b.board.coefficients,
                       sizeof(a.board.coefficients)) == 0 &&
           a.board.current_player == b.board.current_player &&
           a.board.cells_filled == b.board.cells_filled &&
           std::memcmp(a.dice, b.dice, sizeof(a.dice)) == 0 &&
           a.rolls_left == b.rolls_left;
}

// Compare two greedy policies from one identical live state. At the first
// changed action, measure how much value each policy gives up by taking the
// other's action. This is the relevant top-two gap even when the changed
// action is a hold/reroll rather than a raw placement afterstate.
template <typename Traits>
PolicyAttribution attribute_greedy_policy_difference(
    GameStateT<Traits> a_state, GameContextT<Traits> a_ctx,
    SolverBuffers a_buffers, RNG a_rng,
    GameStateT<Traits> b_state, GameContextT<Traits> b_ctx,
    SolverBuffers b_buffers, RNG b_rng,
    const PrecomputedTables& tables, const SolverConfig& config) {
    for (int decision = 0; decision < 4; ++decision) {
        const SolverResult a = solver_resolve<Traits>(
            a_state, a_ctx, tables, a_buffers, config, a_rng);
        const SolverResult b = solver_resolve<Traits>(
            b_state, b_ctx, tables, b_buffers, config, b_rng);
        if (!same_greedy_action(a, b)) {
            const double a_regret = std::max(
                0.0, a.expected_value - action_value(b, a_buffers));
            const double b_regret = std::max(
                0.0, b.expected_value - action_value(a, b_buffers));
            return {true, std::max(a_regret, b_regret)};
        }
        if (a.should_place) return {};
        if (!can_reroll<Traits>(a_state, a_ctx) ||
            !can_reroll<Traits>(b_state, b_ctx)) {
            return {};
        }
        perform_reroll<Traits>(a_state, a.hold_mask, a_rng);
        perform_reroll<Traits>(b_state, b.hold_mask, b_rng);
        if (!verification_states_equal<Traits>(a_state, b_state)) {
            throw std::runtime_error(
                "verification states diverged despite the same reroll action");
        }
    }
    throw std::runtime_error("verification turn exceeded its decision horizon");
}

}  // namespace endgame_tool
