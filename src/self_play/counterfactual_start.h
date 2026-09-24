#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "engine/scoring.h"
#include "self_play/game_instance.h"

// Optional exploring starts for outcome learning. Intervene once, at an
// eligible learner final-roll placement after a random midgame threshold.
// Prefix samples are discarded: they precede a non-greedy future action.
// The intervention afterstate itself is a valid root for greedy continuation.
namespace counterfactual_start {

template <typename Traits>
void initialize(GameInstanceT<Traits>& game, const SolverConfig& config) {
    game.counterfactual_threshold = -1;
    game.counterfactual_applied = false;
    game.first_training_step = 0;
    if (config.counterfactual_start_probability > 0) {
        if constexpr (Traits::kNumPlayers != 2)
            throw std::invalid_argument("counterfactual starts currently support only 1v1");
        if (game.rng.uniform_double() < config.counterfactual_start_probability)
            game.counterfactual_threshold = game.rng.uniform_int(32, 124);
    }
}

template <typename Traits>
bool maybe_intervene(GameInstanceT<Traits>& game, const SolverConfig& config,
                     SolverResult& result) {
    if (game.counterfactual_threshold < 0 || game.counterfactual_applied ||
        game.state.board.cells_filled < game.counterfactual_threshold ||
        game.state.board.cells_filled > 124 || game.state.rolls_left != 0 ||
        !result.should_place) return false;
    const int player = game.state.board.current_player;
    if (game.use_past_opponent && Traits::are_teammates(player, game.past_opponent_player))
        return false;
    if (!config.record_chance_control || config.exploration_enabled ||
        config.heuristic_weight != 0 || config.use_duel_margin_maximization || config.use_pbrs)
        throw std::invalid_argument("counterfactual start needs otherwise greedy MC-control play");
    auto& buffers = game.solver_buffers;
    const int native = result.chosen_request_idx;
    if (native < 0 || native >= buffers.request_count)
        throw std::runtime_error("invalid native request at counterfactual root");
    const double native_value = buffers.evs[native];
    if (!std::isfinite(native_value)) throw std::runtime_error("nonfinite native value");
    if (native_value < .1 || native_value > .9) return false;
    const auto& legal = get_legal_placements<Traits>(game.state, game.ctx);
    std::vector<int> candidates;
    for (int i = 0; i < buffers.request_count; ++i) {
        if (i == native) continue;
        const auto& request = buffers.requests[i];
        if (request.placement.column == kColTurbo) continue;
        bool legal_cell = false;
        for (int j = 0; j < legal.count; ++j)
            if (request.placement.column == legal.placements[j].column &&
                request.placement.row == legal.placements[j].row) legal_cell = true;
        if (!legal_cell) continue;
        const int score = calculate_score<Traits>(request.placement.row, game.state.dice,
            player, request.placement.column, game.state.board, game.ctx);
        if (score != request.score) continue;
        const double value = buffers.evs[i];
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite alternative value");
        if (value >= native_value - config.counterfactual_max_value_gap)
            candidates.push_back(i);
    }
    if (candidates.empty()) return false;
    std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
        return buffers.evs[a] != buffers.evs[b] ? buffers.evs[a] > buffers.evs[b] : a < b;
    });
    if (candidates.size() > 3) candidates.resize(3);  // top four including native
    const int selected = candidates[game.rng.uniform_int(0, static_cast<int>(candidates.size())-1)];
    result.placement = buffers.requests[selected].placement;
    result.score = buffers.requests[selected].score;
    result.chosen_request_idx = static_cast<int16_t>(selected);
    result.expected_value = buffers.evs[selected];
    result.is_exploratory = true;
    game.counterfactual_applied = true;
    game.first_training_step = game.trajectory_length;
    return true;
}

} // namespace counterfactual_start
