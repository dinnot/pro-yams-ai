#pragma once

// ---------------------------------------------------------------------------
// Group R (PRO_YAMS_RACE_EXPERIMENT; 1v1 tensor V7, 2v2 tensor V4).
//
// The section DPs freeze the score to beat. In reality every other player
// (teammate included: the golden rule is table-wide) who fills a cell first can
// raise it. This group adds, appended after Group P:
//
//   R1 per player x column, 38 features
//     [0..7]   fine-DP P(upper>=60/70/80) and upper EV/100 at T_min, T_mid
//     [8..20]  race-adjusted one-turn success probability per row
//     [21..33] race cost per row: 4 x (EV if first - race EV) / row maximum
//     [34..36] race-adjusted upper points/100, lower points/250,
//              race-adjusted P(clean) at T_min
//     [37]     exact one-turn P(SS legal) including the own-Large-Sum cap
//   R2 per pairing x column x T tier, 5: duel margin mean/sd (tanh), crush
//      probabilities both ways, directional crush — from race-adjusted moments
//   R3 per player x column x T tier, 2: race-adjusted raw mean and sd / 1000
//   R4 per T tier, 2: team-total margin mean and sd (tanh)
//   R5 (2v2 only) per column x T tier, 2: team column margin mean and sd (tanh)
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>

#include "engine/board_state.h"
#include "engine/dp_duel_moments.h"
#include "engine/game_context.h"
#include "engine/game_traits.h"
#include "solver/dp_eval.h"
#include "solver/precomputed_tables.h"
#include "solver/race_tables.h"

namespace race_features {

constexpr int kPerColumn = 38;
constexpr int kRowMax[kNumRows] = {5, 10, 15, 20, 25, 30, 29, 30, 50, 54, 50, 75, 100};

struct Column {
    float f[kPerColumn]{};
    float mu[3]{};      // race-adjusted raw column score, T_min/T_mid/T_max
    float var[3]{};
    float p_clean[3]{};
};

struct Tables {
    RaceTables race;
    // ss_band[turbo][lo][cap]: one-turn P(lo <= SS < cap), optimal holds.
    // cap 30 = no cap. SS below 20 already scores 0 in the score table.
    float ss_band[2][31][31]{};
};

inline void build_ss_band(const PrecomputedTables& t, Tables& out) {
    auto step = [&](const double* from, double* to) {
        double held[1024];
        for (int h = 0; h < t.num_held_configs; ++h) {
            const Transition* tr = t.all_transitions.data() + t.transition_offset[h];
            double e = 0;
            for (int k = 0; k < t.transition_count[h]; ++k)
                e += tr[k].probability * from[tr[k].target_state_id];
            held[h] = e;
        }
        for (int s = 0; s < kNumDiceStates; ++s) {
            double best = 0;
            for (int m = 0; m < kNumHoldMasks; ++m) best = std::max(best, held[t.moves[s][m]]);
            to[s] = best;
        }
        return held[t.moves[0][0]];
    };
    for (int lo = 0; lo <= 30; ++lo) {
        for (int cap = 0; cap <= 30; ++cap) {
            double v0[kNumDiceStates], v1[kNumDiceStates], v2[kNumDiceStates], tmp[kNumDiceStates];
            for (int s = 0; s < kNumDiceStates; ++s) {
                const int x = t.score_tables.dice_score[s][kRowSS];
                v0[s] = (x > 0 && x >= lo && x < cap) ? 1.0 : 0.0;
            }
            step(v0, v1);
            out.ss_band[1][lo][cap] = static_cast<float>(step(v1, v2));
            out.ss_band[0][lo][cap] = static_cast<float>(step(v2, tmp));
        }
    }
}

inline const Tables& tables_for(const PrecomputedTables& t) {
    static const Tables* tables = [&] {
        auto* x = new Tables;
        build_race_tables(t, x->race);
        build_ss_band(t, *x);
        return x;
    }();
    return *tables;
}

// PRO_YAMS_RACE_LEGACY=1 reproduces the inputs of models trained before the
// Mid-start, turn-order, rank-distribution and team-covariance fixes.
inline bool legacy() {
    static const bool on = std::getenv("PRO_YAMS_RACE_LEGACY") != nullptr;
    return on;
}

// Cells `q` must still fill in this column before (col,row) is a legal
// placement (0 = now), assuming the cell itself is empty.
template <typename Traits>
inline int cells_before_legal(const BoardStateT<Traits>& board, int q, int col, int row) {
    const auto& cells = board.cells[q][col];
    switch (col) {
    case kColFree:
    case kColTurbo:
        return 0;
    case kColDown: {
        int n = 0;
        for (int r = 0; r < row; ++r) n += cells[r] == kCellEmpty;
        return n;
    }
    case kColUp: {
        int n = 0;
        for (int r = row + 1; r < kNumRows; ++r) n += cells[r] == kCellEmpty;
        return n;
    }
    default: {
        int best = -1;
        for (int r = 0; r < kNumRows; ++r) {
            if (cells[r] == kCellEmpty) continue;
            const int d = std::abs(r - row);
            const int ring = std::min(d, kNumRows - d);
            if (best < 0 || ring < best) best = ring;
        }
        if (best < 0 && col == kColMid && !legacy()) {
            // Empty Mid must open on row 6s or SS, then grow outward (wraps).
            const auto ring = [&](int start) {
                const int d = std::abs(start - row);
                return std::min(d, kNumRows - d);
            };
            return std::min(ring(kRow6s), ring(kRowSS));
        }
        return best <= 0 ? 0 : best - 1;
    }
    }
}

// Turn order after `mover` has just placed, and turns left, by player id.
// Tensors are always built from the player who just placed.
struct Seats {
    int mover = 0;
    int left[4]{};
};

// Who fills a cell first, from the placements each player still needs before
// it is legal. Fill times over n remaining turns fall in the same round with
// chance about 1/n; the player who moves earlier in the round then wins it, so
// the last turn is exact. Rivals are not independent of each other: they are
// compared with the SAME fill time of the player, integrated over its quantile
// u with P(q ahead | u) = u^((1-w)/w), whose mean is w. Equal players
// therefore get equal chances of every rank.
struct RaceOrder {
    static constexpr int kNodes = 6, kMaxLeft = 32;
    static constexpr double x[kNodes] = {0.033765242898424, 0.169395306766868, 0.380690406958402,
                                         0.619309593041598, 0.830604693233132, 0.966234757101576};
    static constexpr double w[kNodes] = {0.085662246189585, 0.180380786524069, 0.233956967286346,
                                         0.233956967286346, 0.180380786524069, 0.085662246189585};
    struct Entry { float mean, at[kNodes]; };
    Entry e[kNumRows][kNumRows][2][kMaxLeft + 1];
    RaceOrder() {
        for (int dp = 0; dp < kNumRows; ++dp)
            for (int dq = 0; dq < kNumRows; ++dq)
                for (int first = 0; first < 2; ++first)
                    for (int n = 0; n <= kMaxLeft; ++n) {
                        const double b = (dp + 1.0) / (dp + dq + 2.0);
                        const double same = std::min(b, 1 - b) / std::max(1, n);
                        const double m = first ? b + same : b - same;
                        Entry& out = e[dp][dq][first][n];
                        out.mean = static_cast<float>(m);
                        for (int i = 0; i < kNodes; ++i)
                            out.at[i] = m <= 0 ? 0.0f : static_cast<float>(std::pow(x[i], (1 - m) / m));
                    }
    }
};
inline const RaceOrder& race_order() {
    static const RaceOrder* order = new RaceOrder;
    return *order;
}

// ahead[k] = chance that exactly k rivals fill the cell before player p.
template <typename Traits>
inline void rivals_ahead(const BoardStateT<Traits>& board, const Seats& seats,
                         int p, int col, int row, double (&ahead)[4]) {
    constexpr int N = Traits::kNumPlayers;
    const RaceOrder& order = race_order();
    const auto turn = [&](int q) { return (q - seats.mover - 1 + 2 * N) % N; };
    const RaceOrder::Entry* rival[3];
    int rivals = 0;
    const int dp = cells_before_legal<Traits>(board, p, col, row);
    for (int q = 0; q < N; ++q) {
        if (q == p || board.cells[q][col][row] != kCellEmpty) continue;
        const int dq = cells_before_legal<Traits>(board, q, col, row);
        const int n = std::clamp(std::max(seats.left[p], seats.left[q]), 0, RaceOrder::kMaxLeft);
        rival[rivals++] = &order.e[dp][dq][turn(q) < turn(p)][n];
    }
    std::fill(std::begin(ahead), std::end(ahead), 0.0);
    if (rivals < 2) {
        const double m = rivals ? rival[0]->mean : 0.0;
        ahead[0] = 1 - m;
        ahead[1] = m;
        return;
    }
    for (int i = 0; i < RaceOrder::kNodes; ++i) {
        double a[4] = {1, 0, 0, 0};
        for (int r = 0; r < rivals; ++r) {
            const double m = rival[r]->at[i];
            for (int k = 3; k >= 1; --k) a[k] = a[k] * (1 - m) + a[k - 1] * m;
            a[0] *= 1 - m;
        }
        for (int k = 0; k < 4; ++k) ahead[k] += RaceOrder::w[i] * a[k];
    }
}

struct Cell { float ev_first, ev_race, p_race; };

template <typename Traits>
inline Cell race_cell(const BoardStateT<Traits>& board, const GameContextT<Traits>& ctx,
                      const Tables& tb, const Seats& seats, int p, int col, int row, int golden) {
    // Legacy: Poisson-binomial over rivals that fill first; chance that rival q is
    // ahead = (d_p+1)/(d_p+d_q+2), i.e. 1/2 at equal distance.
    double ahead[4] = {1, 0, 0, 0};
    if (!legacy()) rivals_ahead<Traits>(board, seats, p, col, row, ahead);
    else {
    const int dp = cells_before_legal<Traits>(board, p, col, row);
    for (int q = 0; q < Traits::kNumPlayers; ++q) {
        if (q == p || board.cells[q][col][row] != kCellEmpty) continue;
        const int dq = cells_before_legal<Traits>(board, q, col, row);
        const double w = (dp + 1.0) / (dp + dq + 2.0);
        for (int k = 3; k >= 1; --k) ahead[k] = ahead[k] * (1 - w) + ahead[k - 1] * w;
        ahead[0] *= 1 - w;
    }
    }
    const int turbo = col == kColTurbo ? 1 : 0;
    const int g = std::clamp(golden, 0, 100);
    double ev = 0, pr = 0;
    for (int k = 0; k < Traits::kNumPlayers; ++k) {
        ev += ahead[k] * tb.race.ev[turbo][row][g][k];
        pr += ahead[k] * tb.race.p[turbo][row][g][k];
    }
    return {tb.race.ev[turbo][row][g][0], static_cast<float>(ev), static_cast<float>(pr)};
}

inline float unit(float x) { return std::min(1.0f, std::max(0.0f, x)); }

// p_mid / p_low / ev_mid / ev_low / variances: section DP values already
// computed by the caller for the three T tiers.
struct Sections {
    int   turns_upper[3];
    float p_mid[3], p_low[3], ev_ml[3], var_ml[3];
    float filled_lower;
};

template <typename Traits>
inline void compute(const BoardStateT<Traits>& board, const GameContextT<Traits>& ctx,
                    const Seats& seats, int p, int col, const PrecomputedTables& tables,
                    const Sections& s, Column& out) {
    const Tables& tb = tables_for(tables);
    const DPTables& dp = tables.dp_tables;
    const auto& cells = board.cells[p][col];
    const Variant v = get_variant(col);
    const int upper = ctx.upper_sum[p][col];
    std::fill(std::begin(out.f), std::end(out.f), 0.0f);

    const bool ss_dead = ctx.ls_scratched[p][col];
    const bool ls_dead = ctx.ss_scratched[p][col];
    float cost_total = 0, race_upper = 0, race_lower = 0, race_ratio = 1.0f;
    for (int row = 0; row < kNumRows; ++row) {
        if (cells[row] != kCellEmpty) continue;
        if ((row == kRowSS && ss_dead) || (row == kRowLS && ls_dead)) {
            race_ratio = 0;
            continue;
        }
        int golden = ctx.golden_max[col][row];
        if (row == kRowLS) golden = std::max<int>(golden, ctx.golden_max[col][kRowSS] > 0
                                                      ? ctx.golden_max[col][kRowSS] + 1 : 0);
        const Cell c = race_cell<Traits>(board, ctx, tb, seats, p, col, row, golden);
        const float cost = std::max(0.0f, c.ev_first - c.ev_race);
        out.f[8 + row]  = c.p_race;
        out.f[21 + row] = std::min(1.0f, 4.0f * cost / kRowMax[row]);
        cost_total += cost;
        if (row <= kRow6s) race_upper += c.ev_race;
        else {
            race_lower += c.ev_race;
            const float p0 = tb.race.p[col == kColTurbo][row][std::clamp(golden, 0, 100)][0];
            race_ratio *= p0 > 1e-6f ? std::min(1.0f, c.p_race / p0) : 0.0f;
        }
    }
    out.f[34] = unit((upper + race_upper) / 100.0f);
    out.f[35] = unit((s.filled_lower + race_lower) / 250.0f);

    if (cells[kRowSS] != kCellEmpty) out.f[37] = 1.0f;
    else if (!ss_dead) {
        const int ls = cells[kRowLS];
        const int cap = (ls != kCellEmpty && ls > 0) ? std::min(ls, 30) : 30;
        out.f[37] = tb.ss_band[col == kColTurbo][std::clamp<int>(ctx.golden_max[col][kRowSS], 0, 30)][cap];
    }

    if (dp.dp_t1_fine.empty()) return;  // PRO_YAMS_NO_DP unit tests
    int8_t sc[6];
    build_Sc_upper_fine<Traits>(p, col, board, ctx, sc);
    const bool dirty = ctx.lower_has_scratch[p][col];
    for (int t = 0; t < 3; ++t) {
        const int T = s.turns_upper[t];
        if (t > 0 && T == s.turns_upper[t - 1] && s.p_low[t] == s.p_low[t - 1] &&
            s.ev_ml[t] == s.ev_ml[t - 1]) {
            if (t < 2) for (int i = 0; i < 4; ++i) out.f[4 * t + i] = out.f[4 * (t - 1) + i];
            out.mu[t] = out.mu[t - 1]; out.var[t] = out.var[t - 1]; out.p_clean[t] = out.p_clean[t - 1];
            continue;
        }
        const float p60 = get_upper_prob_fine(dp, v, sc, T, std::max(0, 60 - upper));
        const float ev  = get_upper_ev_fine(dp, v, sc, T, upper);
        const float sq  = get_upper_ev_sq_fine(dp, v, sc, T, upper);
        const float eu  = ev > -1e10f ? std::max(0.0f, ev) : 0.0f;
        if (t < 2) {
            out.f[4 * t]     = p60;
            out.f[4 * t + 1] = get_upper_prob_fine(dp, v, sc, T, std::max(0, 70 - upper));
            out.f[4 * t + 2] = get_upper_prob_fine(dp, v, sc, T, std::max(0, 80 - upper));
            out.f[4 * t + 3] = unit(eu / 100.0f);
        }
        const float mu = std::max(0.0f, eu + s.ev_ml[t] + s.filled_lower - cost_total);
        out.mu[t]  = mu;
        out.var[t] = mu > 0 ? std::max(0.0f, ev > -1e10f ? sq - ev * ev : 0.0f) + s.var_ml[t] : 0.0f;
        out.p_clean[t] = dirty ? 0.0f : unit(p60 * s.p_mid[t] * s.p_low[t] * race_ratio);
    }
    out.f[36] = out.p_clean[0];
}

struct Duel { double mean[3], var[3]; float f[15]; };

// Variance of a team's column total. Duels sharing a player move together: for
// scores a,b,c the margins a-b and a-c correlate by Va/sqrt((Va+Vb)(Va+Vc)),
// exact without crushes. duel_var is indexed by pairing, raw_var by canonical player.
template <typename Traits>
inline double team_variance(const double* duel_var, const double* raw_var) {
    double total = 0;
    for (int i = 0; i < Traits::kNumPairings; ++i) {
        total += duel_var[i];
        if (legacy()) continue;
        const int a = Traits::kCanonicalPairingT0[i], b = Traits::kCanonicalPairingT1[i];
        for (int j = 0; j < i; ++j) {
            const int c = Traits::kCanonicalPairingT0[j], d = Traits::kCanonicalPairingT1[j];
            const double shared = a == c ? raw_var[a] : b == d ? raw_var[b] : 0.0;
            if (shared <= 0) continue;
            total += 2 * shared * std::sqrt(duel_var[i] * duel_var[j] /
                                            ((raw_var[a] + raw_var[b]) * (raw_var[c] + raw_var[d])));
        }
    }
    return total;
}

inline Duel duel(const Column& a, const Column& b, int coefficient) {
    Duel d;
    int i = 0;
    for (int t = 0; t < 3; ++t) {
        const auto m = dp_duel_moments::estimate({a.mu[t], a.var[t]}, {b.mu[t], b.var[t]},
                                                 a.p_clean[t], b.p_clean[t]);
        d.mean[t] = coefficient * m.mean;
        d.var[t]  = double(coefficient) * coefficient * m.variance;
        d.f[i++] = std::tanh(d.mean[t] / 15000);
        d.f[i++] = std::tanh(std::sqrt(d.var[t]) / 15000);
        d.f[i++] = m.crush_probability[0];
        d.f[i++] = m.crush_probability[1];
        d.f[i++] = m.directional_crush / 4;
    }
    return d;
}

// Everything after R1 needs all players' columns.
template <typename Traits>
constexpr int size() {
    const int n = Traits::kNumPlayers, pairs = Traits::kNumPairings;
    return n * 6 * kPerColumn + pairs * 6 * 15 + n * 6 * 6 + 6 + (n == 4 ? 36 : 0);
}

}  // namespace race_features
