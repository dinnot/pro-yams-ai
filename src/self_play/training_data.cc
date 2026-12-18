#include "self_play/training_data.h"
#include "self_play/chance_corrected_return.h"
#ifdef PRO_YAMS_AUX_DUEL_EXPERIMENT
#include "self_play/terminal_duel_targets.h"
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>

#include "engine/game_traits.h"

template <typename Traits>
int extract_training_samples(const GameInstanceT<Traits>& game,
                              TDMode td_mode, double td_lambda,
                              bool use_margin, double margin_scale,
                              bool use_pbrs,
                              TrainingSampleT<Traits>* samples, int max_samples,
                              int exclude_player, bool include_auxiliary) {
#ifndef PRO_YAMS_AUX_DUEL_EXPERIMENT
    if (include_auxiliary) throw std::invalid_argument("auxiliary replay payload is disabled");
#endif
    int traj_len = game.trajectory_length;
    const int first = game.first_training_step;
    if (first < 0 || first > traj_len || (first == traj_len && first != 0) ||
        (!game.counterfactual_applied && first != 0) ||
        (game.counterfactual_applied && td_mode != TDMode::kMCControl))
        throw std::invalid_argument("invalid counterfactual training suffix");
    if (td_mode == TDMode::kMarginMC && (use_margin || use_pbrs || include_auxiliary))
        throw std::invalid_argument("margin_mc requires unshaped terminal margins without auxiliary payload");
    std::vector<double> corrected_targets;
    if (td_mode == TDMode::kMCControl) {
        if (use_margin || use_pbrs)
            throw std::invalid_argument("mc_control requires unshaped probability outcomes");
        std::vector<chance_return_experiment::TurnControl> controls;
        controls.reserve(traj_len-first);
        for (int i = first; i < traj_len; ++i) {
            const auto& step = game.trajectory[i];
            if (game.counterfactual_applied && i == first) {
                if (!step.is_exploratory || step.chance_control_valid)
                    throw std::invalid_argument("counterfactual root must mark its invalid turn control");
                // This root is already conditioned on. Its own control never
                // enters any retained target; insert a finite neutral dummy.
                controls.push_back({.5, .5, Traits::are_teammates(step.player, 0)});
                continue;
            }
            if (!step.chance_control_valid || step.is_exploratory)
                throw std::invalid_argument("mc_control requires valid greedy turn controls");
            controls.push_back({step.value, step.chance_realized_value,
                               Traits::are_teammates(step.player, 0)});
        }
        corrected_targets = chance_return_experiment::afterstate_targets(controls, game.result);
    }

    const double terminal_p0 = use_margin
        ? std::tanh(static_cast<double>(game.final_duel_margin) / margin_scale)
        : game.result;

    auto terminal_for = [&](int8_t my_player) -> double {
        const bool same_team_as_p0 = Traits::are_teammates(my_player, 0);
        if (use_margin) {
            return same_team_as_p0 ? terminal_p0 : -terminal_p0;
        }
        return same_team_as_p0 ? terminal_p0 : 1.0 - terminal_p0;
    };

    auto flip = [&](double v) -> double {
        return use_margin ? -v : 1.0 - v;
    };

    // Precompute team-0-perspective TD(λ) targets in a single O(N) backward
    // pass. For each trajectory step i, g_team0[i] is the TD(λ) target as
    // seen from team 0's perspective. Per-step targets for the actual
    // my_player are obtained by flipping when my_player is on team 1.
    //
    // Recursion (no per-step reward, no discount):
    //   g[N-1] = terminal_p0
    //   For i < N-1:
    //     If step i+1 is exploratory   ⇒ g[i] = v_{i+1}           (trace cut)
    //     Else                          ⇒ g[i] = (1-λ)·v_{i+1} + λ·g[i+1]
    //   where v_j = future.value if are_teammates(player_j, 0) else flip(value).
    //
    // The weights in the original forward loop summed to 1, so the previous
    // sum/weight_sum division is unnecessary here — the recursion preserves
    // that property by construction.
    //
    // Past-opponent games: steps of the excluded (frozen, old-network) side are
    // environment transitions. Their values come from a different network, so
    // the recursion bootstraps only from the next KEPT step; the terminal
    // closes the tail. With no excluded side this is the recursion above.
    std::vector<double> g_team0;
    if (td_mode == TDMode::kTDLambda && traj_len > 0) {
        g_team0.resize(traj_len);
        auto excluded = [&](int idx) {
            return exclude_player >= 0 &&
                   Traits::are_teammates(game.trajectory[idx].player, exclude_player);
        };
        int next_kept = -1;
        for (int idx = traj_len - 1; idx >= 0; --idx) {
            if (next_kept < 0) {
                g_team0[idx] = terminal_p0;
            } else {
                const TrajectoryStepT<Traits>& next = game.trajectory[next_kept];
                const double v_next = Traits::are_teammates(next.player, 0)
                    ? next.value
                    : flip(next.value);
                if (next.is_exploratory) {
                    g_team0[idx] = v_next;
                } else {
                    g_team0[idx] = (1.0 - td_lambda) * v_next
                                 + td_lambda * g_team0[next_kept];
                }
            }
            if (!excluded(idx)) next_kept = idx;
        }
    }

#ifdef PRO_YAMS_AUX_DUEL_EXPERIMENT
    // Partial synthetic trajectories can still exercise ordinary target modes;
    // absent terminal supervision is explicitly NaN and rejected by aux training.
    std::array<float,6> auxiliary_team0;
    auxiliary_team0.fill(std::numeric_limits<float>::quiet_NaN());
    if (include_auxiliary)
        auxiliary_team0 = auxiliary_duel::targets<Traits>(game.state.board,game.ctx,0);
#endif
    int out = 0;
    for (int i = first; i < traj_len && out < max_samples; ++i) {
        const TrajectoryStepT<Traits>& step = game.trajectory[i];
        int8_t my_player = step.player;
        // In 2v2, exclude_player names one seat but the whole team plays the
        // past opponent — skip every trajectory step belonging to that team.
        // In 1v1, are_teammates(p, q) reduces to (p == q), preserving prior
        // behaviour exactly.
        if (exclude_player >= 0 &&
            Traits::are_teammates(my_player, exclude_player)) continue;

        std::memcpy(samples[out].state, step.tensor,
                    Traits::kTensorSize * sizeof(float));

        double target = 0.0;

        switch (td_mode) {
        case TDMode::kMarginMC:
            target = Traits::are_teammates(my_player,0) ? static_cast<double>(game.final_duel_margin)
                                                       : -static_cast<double>(game.final_duel_margin);
            break;
        case TDMode::kMCControl:
            target = corrected_targets[i-first];
            break;
        case TDMode::kMC:
            target = terminal_for(my_player);
            break;

        case TDMode::kTD0: {
            int next_idx = i + 1;
            if (exclude_player >= 0) {
                while (next_idx < traj_len &&
                       Traits::are_teammates(game.trajectory[next_idx].player, exclude_player)) {
                    ++next_idx;
                }
            }
            if (next_idx < traj_len) {
                const TrajectoryStepT<Traits>& next = game.trajectory[next_idx];
                target = Traits::are_teammates(next.player, my_player)
                    ? next.value
                    : flip(next.value);
            } else {
                target = terminal_for(my_player);
            }
            break;
        }

        case TDMode::kTDLambda: {
            const double g = g_team0[i];
            target = Traits::are_teammates(my_player, 0) ? g : flip(g);
            break;
        }
        }

        if (std::isnan(target)) target = use_margin ? 0.0 : 0.5;

        if (use_pbrs) {
            target += step.pbrs_reward;
        }

        if (td_mode == TDMode::kMCControl || td_mode == TDMode::kMarginMC) {
            samples[out].target = target;  // Finite corrected observations must not be clipped.
        } else if (use_margin) {
            samples[out].target = std::max(-1.0, std::min(1.0, target));
        } else {
            samples[out].target = std::max(0.0, std::min(1.0, target));
        }
#ifdef PRO_YAMS_AUX_DUEL_EXPERIMENT
        const float sign = Traits::are_teammates(my_player,0) ? 1 : -1;
        for (int c = 0; c < 6; ++c) samples[out].auxiliary_duel[c] = sign*auxiliary_team0[c];
#endif
        ++out;
    }

    return out;
}

// ---------------------------------------------------------------------------
// Explicit instantiations.
// ---------------------------------------------------------------------------

template int extract_training_samples<Yams1v1>(const GameInstanceT<Yams1v1>&,
                                               TDMode, double, bool, double, bool,
                                               TrainingSampleT<Yams1v1>*, int, int, bool);
template int extract_training_samples<Yams2v2>(const GameInstanceT<Yams2v2>&,
                                               TDMode, double, bool, double, bool,
                                               TrainingSampleT<Yams2v2>*, int, int, bool);
