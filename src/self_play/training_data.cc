#include "self_play/training_data.h"
#include "self_play/chance_corrected_return.h"
#ifdef PRO_YAMS_AUX_DUEL_EXPERIMENT
#include "self_play/terminal_duel_targets.h"
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <cassert>
#include <cmath>
#include <cstring>
#include <vector>

#include "engine/game_traits.h"

namespace {
// Target-noise monitor for tdlambda_control: RMS distance between each target
// and the playing network's own value of that afterstate, with and without the
// luck correction, over successive windows. The corrected figure is a live
// self-consistency gauge (lower = better value function); it is not strength.
std::mutex g_noise_mutex;

void report_target_noise(long long n, double corrected, double plain) {
    static long long total = 0, window = 0;
    static double sum_corrected = 0, sum_plain = 0;
    std::lock_guard<std::mutex> lock(g_noise_mutex);
    total += n; window += n; sum_corrected += corrected; sum_plain += plain;
    if (window < (1LL << 21)) return;
    std::fprintf(stderr, "[targets] samples %lld  window rms: corrected %.5f  plain %.5f\n", total,
                 std::sqrt(sum_corrected / window), std::sqrt(sum_plain / window));
    window = 0; sum_corrected = sum_plain = 0;
}

// PRO_YAMS_LUCK_AUDIT=1: is the subtracted luck really zero on average? Mean of
// (realized - expected) from the mover's view, overall / by game third, and of
// (plain - corrected target) for afterstates that leave the mover's Large Sum
// exposed (Group G feature > 0 in some column).
void luck_audit(double luck, double plain_minus_corrected_t0, bool t0, const float* x, int idx, int len) {
    static const bool on = std::getenv("PRO_YAMS_LUCK_AUDIT") != nullptr;
    if (!on) return;
    static std::mutex m;
    static double n[6]{}, sum[6]{}, sq[6]{};
    auto add = [&](int k, double v) { n[k] += 1; sum[k] += v; sq[k] += v * v; };
    const double diff = t0 ? plain_minus_corrected_t0 : -plain_minus_corrected_t0;
    bool exposed = false;
    for (int c = 0; c < 6; ++c) exposed |= x[Yams1v1::kTensorSizeV1 + 2 * c] > 0;
    std::lock_guard<std::mutex> lock(m);
    add(0, luck); add(1 + std::min(2, 3 * idx / len), luck); add(4, diff); if (exposed) add(5, diff);
    if (static_cast<long long>(n[0]) % (1LL << 21) == 0) {
        const char* name[6] = {"luck all", "luck early", "luck middle", "luck late", "plain-corrected all", "plain-corrected LS exposed"};
        for (int k = 0; k < 6; ++k) {
            const double mean = sum[k] / n[k], sd = std::sqrt(std::max(0.0, sq[k] / n[k] - mean * mean));
            std::fprintf(stderr, "[audit] %-27s n %.0f mean %+.6f se(indep) %.6f\n", name[k], n[k], mean, sd / std::sqrt(n[k]));
        }
    }
}
}  // namespace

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

    if (td_mode == TDMode::kTDLambdaControl && (use_margin || use_pbrs))
        throw std::invalid_argument("tdlambda_control requires unshaped probability outcomes");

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
    //
    // kTDLambdaControl: same recursion with the dice luck of every future turn
    // removed. For turn j let v_j be the exact pre-roll expectation and r_j the
    // value of the afterstate actually chosen, both from the network that
    // played the turn: E[r_j - v_j] = 0 under its greedy policy, whatever the
    // network's accuracy. So
    //     g[i] = v_k + lambda (g[k] - r_k) - sum_{excluded j in (i,k)} (r_j - v_j)
    // has the same expectation as TD(lambda) and only Bellman errors as noise.
    std::vector<double> g_team0;
    if (td_mode == TDMode::kTDLambdaControl && traj_len > 0) {
        g_team0.resize(traj_len);
        double noise_corrected = 0.0, noise_plain = 0.0, plain_next = terminal_p0, plain_all = terminal_p0;
        long long noise_n = 0;
        double g_next = terminal_p0;  // target seen from just before the next turn
        for (int idx = traj_len - 1; idx >= 0; --idx) {
            g_team0[idx] = g_next;
            const TrajectoryStepT<Traits>& s = game.trajectory[idx];
            if (!s.chance_control_valid || s.is_exploratory)
                throw std::invalid_argument("tdlambda_control requires valid greedy turn controls");
            const bool t0 = Traits::are_teammates(s.player, 0);
            const double v = t0 ? s.value : 1.0 - s.value;
            const double r = t0 ? s.chance_realized_value : 1.0 - s.chance_realized_value;
            const bool frozen = exclude_player >= 0 &&
                                Traits::are_teammates(s.player, exclude_player);
            luck_audit(s.chance_realized_value - s.value,
                       plain_all - g_team0[idx], t0, s.tensor, idx, traj_len);
            plain_all = (1.0 - td_lambda) * v + td_lambda * plain_all;
            if (!frozen) {
                noise_corrected += (g_team0[idx] - r) * (g_team0[idx] - r);
                noise_plain += (plain_next - r) * (plain_next - r);
                plain_next = (1.0 - td_lambda) * v + td_lambda * plain_next;
                ++noise_n;
            }
            // A frozen opponent's turn only contributes its luck; its values
            // must not be bootstrapped into our targets.
            g_next = frozen ? g_team0[idx] - (r - v)
                            : v + td_lambda * (g_team0[idx] - r);
        }
        report_target_noise(noise_n, noise_corrected, noise_plain);
    }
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

        case TDMode::kTDLambdaControl:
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

        if (uses_chance_controls(td_mode) || td_mode == TDMode::kMarginMC) {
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
