// ---------------------------------------------------------------------------
// Does the baseline actually MISPLAY the exact tail?
//
// Every arm tonight, and every 1v1 arm before it, landed near +2 +- 4 ELO. That
// is equally consistent with "the method works a little" and "there was never
// anything to win". This separates them with no network, GPU, or tournament.
//
// WHAT DOES NOT WORK, and why it is worth recording: comparing the chosen
// afterstate against the best of its sibling group. The solver enumerates
// requests with rolls_left=2, i.e. the start-of-turn legal set with NO concrete
// dice, so a group is the union of placements over ALL dice outcomes. The
// highest-V* sibling usually needs dice the bot never rolled. Scored that way
// the baseline looks catastrophically anti-optimal (2.6% optimal at D_7, below
// chance) purely because the comparison includes unreachable actions.
//
// WHAT WORKS: consecutive chosen afterstates in one game.
//
//   chosen(h+1) is precisely the parent board of the decision that produces
//   horizon h. V*(chosen(h+1)) values that position with EVERYONE, including
//   the upcoming decision, playing optimally. V*(chosen(h)) values it after the
//   baseline actually made that decision, optimal thereafter. The gap is the
//   one-ply loss for the realized dice; averaged over 20,000 games the dice
//   integrate out and the mean IS the policy regret, in win probability.
//
// Perspective: V*(chosen(h+1)) is stored from its placer's seat, so it is
// converted to the DECIDER's team before subtracting. The decider is
// board.current_player of the h+1 afterstate, and is asserted to equal
// perspective_player of the h afterstate -- if that ever fails the two records
// are not consecutive and the number would be meaningless.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <map>
#include <unordered_map>
#include <vector>

#include "tools/endgame_position_file_2v2.h"

namespace {

// 2v2 teams are seats by parity: {0,2} vs {1,3}.
inline bool teammates(int p, int q) { return ((p ^ q) & 1) == 0; }

struct Chosen {
    double value = 0.0;
    int perspective = -1;
    int current = -1;
    bool present = false;
};

struct Acc {
    long n = 0;
    double sum = 0.0;
    double sumsq = 0.0;
    long strictly_worse = 0;   // regret > 1e-9
    double worst = 0.0;
};

void add(Acc& a, double regret) {
    ++a.n;
    a.sum += regret;
    a.sumsq += regret * regret;
    if (regret > 1e-9) ++a.strictly_worse;
    a.worst = std::max(a.worst, regret);
}

void report(const char* label, const Acc& a) {
    if (a.n == 0) { std::printf("  %-8s (none)\n", label); return; }
    const double n = static_cast<double>(a.n);
    const double mean = a.sum / n;
    const double var = std::max(0.0, a.sumsq / n - mean * mean);
    const double se = std::sqrt(var / n);
    std::printf("  %-8s n=%-7ld  mean regret %+.6f  95%% CI [%+.6f,%+.6f]  "
                "suboptimal %5.2f%%  worst %.4f\n",
                label, a.n, mean, mean - 1.96 * se, mean + 1.96 * se,
                100.0 * a.strictly_worse / n, a.worst);
}

}  // namespace

int main(int argc, char** argv) {
    const char* path = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--positions" && i + 1 < argc) path = argv[++i];
    }
    if (!path) { std::fprintf(stderr, "usage: --positions FILE\n"); return 2; }

    std::ifstream in(path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path); return 2; }

    endgame2v2::PositionFileHeader h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || h.magic != endgame2v2::kPositionFileMagic) {
        std::fprintf(stderr, "not a v4 position file\n");
        return 2;
    }
    if (h.header_size != sizeof(h)) in.seekg(h.header_size, std::ios::beg);
    std::printf("corpus: %llu records, %llu roots, exact_through D_%u\n\n",
                (unsigned long long)h.record_count,
                (unsigned long long)h.root_count, h.exact_through);

    // game_id -> horizon -> the chosen afterstate at that horizon.
    std::unordered_map<uint64_t, std::map<int, Chosen>> games;

    endgame2v2::PositionRecord r{};
    while (in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
        if (r.exact == 0) continue;
        if (static_cast<endgame2v2::Origin>(r.origin) != endgame2v2::Origin::kChosen) continue;
        Chosen& c = games[r.game_id][r.horizon];
        c.value = r.target;
        c.perspective = r.perspective_player;
        c.current = r.board.current_player;
        c.present = true;
    }

    std::map<int, Acc> by_h;
    Acc all;
    long mismatched = 0;

    for (const auto& gkv : games) {
        const auto& byh = gkv.second;
        for (const auto& hkv : byh) {
            const int horizon = hkv.first;
            const Chosen& child = hkv.second;
            const auto pit = byh.find(horizon + 1);
            if (pit == byh.end() || !pit->second.present || !child.present) continue;
            const Chosen& parent = pit->second;

            // The seat that decides at the parent must be the seat that placed
            // the child. If not, these records are not consecutive plies.
            const int decider = parent.current;
            if (decider != child.perspective) { ++mismatched; continue; }

            // Parent value is stored from ITS placer's seat; move it to the
            // decider's team before comparing like with like.
            const double parent_for_decider =
                teammates(parent.perspective, decider) ? parent.value : 1.0 - parent.value;
            const double regret = parent_for_decider - child.value;
            add(all, regret);
            add(by_h[horizon], regret);
        }
    }

    std::printf("One-ply policy regret of the baseline, exact V*, by horizon of the\n"
                "resulting afterstate (positive = the baseline gave up win probability)\n");
    for (const auto& kv : by_h) {
        char label[16];
        std::snprintf(label, sizeof(label), "D_%d", kv.first);
        report(label, kv.second);
    }
    std::printf("\n");
    report("ALL", all);
    if (mismatched) {
        std::printf("\nNOTE: %ld pairs skipped (decider != child placer; not consecutive)\n",
                    mismatched);
    }
    return 0;
}
