// Tests for lr_backoff_improving() — the learning-rate back-off plateau test.
//
// The behaviour under test replaced a "did this eval beat the best seen so
// far" check. That check is biased by construction: the max of N noisy
// binomial draws sits ~1.9 SE above the true mean, so once it ratchets ahead
// of a flat signal nothing beats it and back-offs fire on noise forever.
// selfplay10 hit exactly that — three back-offs (0.00045 -> 0.00015) while the
// eval win rate was statistically flat.

#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "training/training_config.h"

namespace {

constexpr int kGames = 10000;  // selfplay10's eval_games

// Replays a win-rate sequence through the full back-off state machine and
// returns how many times a back-off would fire.
int count_backoffs(const std::vector<double>& seq, int eval_games = kGames) {
    std::vector<double> history;
    const size_t span = 2 * static_cast<size_t>(kLrBackoffWindow);
    int streak = 0, fires = 0;
    for (double w : seq) {
        history.push_back(w);
        if (history.size() > span) history.erase(history.begin());
        if (lr_backoff_improving(history, eval_games)) { streak = 0; continue; }
        if (++streak >= kLrBackoffPatience) { streak = 0; ++fires; }
    }
    return fires;
}

std::vector<double> synth(double start, double slope, double sigma,
                          int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, sigma);
    std::vector<double> out;
    out.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out.push_back(start + slope * i + noise(rng));
    return out;
}

}  // namespace

// A run with no history yet must never be declared plateaued, or a fresh run
// would back off before it has evidence.
TEST(LrBackoff, InsufficientHistoryCountsAsImproving) {
    std::vector<double> h;
    for (int i = 0; i < 2 * kLrBackoffWindow - 1; ++i) {
        h.push_back(0.5);
        EXPECT_TRUE(lr_backoff_improving(h, kGames))
            << "size " << h.size() << " should be treated as insufficient";
    }
}

TEST(LrBackoff, ClearImprovementDetected) {
    std::vector<double> h;
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(0.50);
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(0.60);
    EXPECT_TRUE(lr_backoff_improving(h, kGames));
}

TEST(LrBackoff, FlatSignalIsNotImprovement) {
    std::vector<double> h(2 * kLrBackoffWindow, 0.83);
    EXPECT_FALSE(lr_backoff_improving(h, kGames));
}

TEST(LrBackoff, DeclineIsNotImprovement) {
    std::vector<double> h;
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(0.60);
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(0.55);
    EXPECT_FALSE(lr_backoff_improving(h, kGames));
}

// A rise smaller than the binomial noise floor must NOT count as improvement —
// that is the whole point of the noise margin.
TEST(LrBackoff, SubNoiseRiseIsNotImprovement) {
    const double p  = 0.83;
    const double se = std::sqrt(p * (1.0 - p) /
                                (static_cast<double>(kGames) * kLrBackoffWindow));
    const double tiny = 0.1 * se;  // well inside the margin
    std::vector<double> h;
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(p);
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(p + tiny);
    EXPECT_FALSE(lr_backoff_improving(h, kGames));
}

// Fewer eval games => wider noise floor => the same rise stops being visible.
TEST(LrBackoff, NoiseMarginScalesWithEvalGames) {
    std::vector<double> h;
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(0.830);
    for (int i = 0; i < kLrBackoffWindow; ++i) h.push_back(0.836);
    EXPECT_TRUE(lr_backoff_improving(h, 100000));
    EXPECT_FALSE(lr_backoff_improving(h, 200));
}

// The regression that motivated the change: a statistically flat run must not
// be mistaken for improvement, while a genuinely climbing run must never
// trigger a back-off.
TEST(LrBackoff, DoesNotFireOnAGenuinelyImprovingRun) {
    // +0.4pp per eval, well above the ~0.38pp per-eval noise of 10k games.
    for (unsigned seed = 0; seed < 20; ++seed) {
        const auto seq = synth(0.60, 0.004, 0.0038, 23, seed);
        EXPECT_EQ(count_backoffs(seq), 0) << "seed " << seed;
    }
}

TEST(LrBackoff, FiresOnATruePlateau) {
    int total = 0;
    for (unsigned seed = 0; seed < 20; ++seed) {
        total += count_backoffs(synth(0.83, 0.0, 0.0038, 23, seed));
    }
    EXPECT_GT(total, 0) << "a flat run should still reduce the learning rate";
}

// Sanity on the ordering that matters: a plateau must produce strictly more
// back-offs than a clearly improving run of the same length and noise.
TEST(LrBackoff, PlateauBacksOffMoreThanImprovement) {
    int flat = 0, rising = 0;
    for (unsigned seed = 0; seed < 20; ++seed) {
        flat   += count_backoffs(synth(0.83, 0.000, 0.0038, 23, seed));
        rising += count_backoffs(synth(0.60, 0.004, 0.0038, 23, seed));
    }
    EXPECT_GT(flat, rising);
}
