// ---------------------------------------------------------------------------
// The 1v1 half of the ceiling measurement (doc 25).
//
// 2v2 measured mean one-ply regret of +0.000416 win probability, capping the
// exact-endgame method near +1 ELO there. But 1v1's single sweep is a REAL +3
// ELO (550k-game mega tournament: Sweep-v1 50.75% [50.44,51.06], separating).
// The proposed explanation is that the same 7-ply exact tail covers 4.5% of a
// 156-cell 1v1 game but only 2.2% of a 312-cell 2v2 game, so 1v1 should forfeit
// roughly twice the win probability. This tests that.
//
// The 1v1 corpus is shaped differently from the 2v2 one, so the 2v2 estimator
// (pair consecutive on-policy afterstates) does not apply -- there is exactly
// ONE on-policy record per game. Measured structure:
//
//   kind 1 (OnPolicyRoot)      64,000 records, ALL at D_6, no request
//                              -> the LIVE pre-roll board; target is the exact
//                                 pre-roll value, i.e. optimal play with dice
//                                 probabilities already integrated in.
//   kind 2 (Counterfactual)    D_1..D_5, every record carries a request
//                              -> afterstates. ~13.8 per game at each depth,
//                                 flat rather than exponential, so only the
//                                 on-policy node is expanded at each level.
//
// So one decision per game is recoverable, the D_6 -> D_5 one:
//
//     regret = V_preroll(root, mover) - V*(chosen D_5 child, mover)
//
// The chosen child is not tagged, but it is identifiable: it is the unique D_5
// board that every D_4 record extends by exactly one filled cell. That is
// checked against several D_4 records and required to be unique, so an
// ambiguous game is dropped rather than guessed.
//
// Comparable to the 2v2 tool's D_5 row (+0.000239), since both label a decision
// by the horizon of the afterstate it produces.
//
// Yams1v1 has are_teammates(p,q) == (p==q), so team conversion is the ordinary
// two-player complement.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "endgame/corpus.h"
#include "engine/board_state.h"
#include "engine/constants.h"
#include "engine/game_traits.h"

using namespace endgame;

namespace {

using Board = BoardStateT<Yams1v1>;

struct Rec {
    Board board{};
    double value = 0.0;
    int perspective = -1;
};

struct Game {
    bool has_root = false;
    Rec root;
    // Counterfactual afterstates by horizon, 1..5. Only the on-policy node is
    // expanded at each level, so the chosen node at depth h is recoverable as
    // the unique member of level h that every member of level h-1 extends.
    std::vector<Rec> level[6];
};

// Does `child` equal `parent` plus exactly one newly filled cell?
bool extends_by_one(const Board& parent, const Board& child) {
    if (child.cells_filled != parent.cells_filled + 1) return false;
    int added = 0;
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) {
                const int8_t a = parent.cells[p][c][r];
                const int8_t b = child.cells[p][c][r];
                if (a == kCellEmpty) {
                    if (b != kCellEmpty) ++added;
                } else if (a != b) {
                    return false;  // an already-filled cell changed
                }
            }
        }
    }
    return added == 1;
}

struct Acc {
    long n = 0;
    double sum = 0.0, sumsq = 0.0, worst = 0.0;
    long strictly_worse = 0;
};

void add(Acc& a, double r) {
    ++a.n; a.sum += r; a.sumsq += r * r;
    if (r > 1e-9) ++a.strictly_worse;
    a.worst = std::max(a.worst, r);
}

void report(const char* label, const Acc& a) {
    if (a.n == 0) { std::printf("  %-10s (none)\n", label); return; }
    const double n = static_cast<double>(a.n);
    const double mean = a.sum / n;
    const double se = std::sqrt(std::max(0.0, a.sumsq / n - mean * mean) / n);
    std::printf("  %-10s n=%-7ld  mean regret %+.6f  95%% CI [%+.6f,%+.6f]  "
                "suboptimal %5.2f%%  worst %.4f\n",
                label, a.n, mean, mean - 1.96 * se, mean + 1.96 * se,
                100.0 * a.strictly_worse / n, a.worst);
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> shards;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--shard" && i + 1 < argc) shards.push_back(argv[++i]);
    }
    if (shards.empty()) {
        std::fprintf(stderr, "usage: --shard FILE.exactdb [--shard ...]\n");
        return 2;
    }

    std::unordered_map<uint64_t, Game> games;
    std::map<std::pair<int, int>, long> hist;

    for (const std::string& path : shards) {
        std::printf("reading %s ...\n", path.c_str());
        std::fflush(stdout);
        CorpusShard shard = read_corpus_shard(path);
        std::printf("  %zu records, variant %u, max_exact_horizon %u\n",
                    shard.records.size(), shard.metadata.game_variant,
                    shard.metadata.max_exact_horizon);
        for (const CorpusRecord& r : shard.records) {
            if (r.target_kind != TargetKind::kExact) continue;
            hist[{static_cast<int>(r.origin_kind), r.horizon}]++;
            Game& g = games[r.origin_game_id];
            Rec rec;
            rec.board = r.board;
            rec.value = r.target;
            rec.perspective = r.perspective_player;
            if (r.origin_kind == OriginKind::kOnPolicyRoot) {
                g.has_root = true;
                g.root = rec;
            } else if (r.origin_kind == OriginKind::kImmediateCounterfactual) {
                if (r.horizon >= 1 && r.horizon <= 5) g.level[r.horizon].push_back(rec);
            }
        }
    }

    std::printf("\nexact records by (origin_kind, horizon):\n");
    for (const auto& kv : hist) {
        std::printf("  kind %d  D_%-3d  %ld\n", kv.first.first, kv.first.second, kv.second);
    }
    std::printf("(kind 1=OnPolicyRoot 2=ImmediateCounterfactual 3=Preservation)\n\n");

    std::map<int, Acc> by_h;
    Acc all;
    long games_seen = 0, no_root = 0, unmatched = 0, ambiguous = 0, mismatched = 0;

    // Walk the on-policy chain down the tail. `prev` is the position facing the
    // decider, valued under OPTIMAL play; `chosen` is where the baseline
    // actually went. Their difference is that ply's regret, and the chosen node
    // then becomes the next ply's `prev`.
    for (const auto& gkv : games) {
        const Game& g = gkv.second;
        ++games_seen;
        if (!g.has_root) { ++no_root; continue; }

        Rec prev = g.root;
        int prev_mover = g.root.board.current_player;
        for (int h = 5; h >= 1; --h) {
            const auto& cand = g.level[h];
            const auto& below = g.level[h - 1];   // empty at h==1: chain stops
            if (cand.empty() || below.empty()) break;

            const size_t probes = std::min<size_t>(below.size(), 4);
            int match_idx = -1, matches = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                bool ok = true;
                for (size_t k = 0; k < probes && ok; ++k) {
                    if (!extends_by_one(cand[i].board, below[k].board)) ok = false;
                }
                if (ok) { ++matches; match_idx = static_cast<int>(i); }
            }
            if (matches == 0) { ++unmatched; break; }
            if (matches > 1) { ++ambiguous; break; }

            const Rec& chosen = cand[static_cast<size_t>(match_idx)];
            if (chosen.perspective != prev_mover) { ++mismatched; break; }

            const double prev_for_mover =
                (prev.perspective == prev_mover) ? prev.value : 1.0 - prev.value;
            const double chosen_for_mover =
                (chosen.perspective == prev_mover) ? chosen.value : 1.0 - chosen.value;
            const double regret = prev_for_mover - chosen_for_mover;
            add(all, regret);
            add(by_h[h], regret);

            prev = chosen;
            prev_mover = chosen.board.current_player;
        }
    }

    std::printf("1v1 one-ply policy regret along the on-policy tail\n"
                "(labelled by the horizon of the afterstate the decision produces)\n");
    double total = 0.0;
    for (const auto& kv : by_h) {
        char label[16];
        std::snprintf(label, sizeof(label), "D_%d", kv.first);
        report(label, kv.second);
        if (kv.second.n) total += kv.second.sum / static_cast<double>(kv.second.n);
    }
    std::printf("\n");
    report("ALL", all);
    std::printf("\nsummed mean regret over measured plies: %.6f\n", total);
    std::printf("games %ld | no root %ld | unmatched %ld | ambiguous %ld | perspective mismatch %ld\n",
                games_seen, no_root, unmatched, ambiguous, mismatched);
    if (all.n > 0 && (unmatched + ambiguous) > games_seen / 5) {
        std::printf("WARNING: chosen-child identification failed on >20%% of games;\n"
                    "the surviving sample may be biased. Do not compare to 2v2 yet.\n");
    }
    std::printf("\n2v2 for comparison: D_5 +0.000239, ALL +0.000416, "
                "summed over 7 plies 0.0029\n");
    return 0;
}
