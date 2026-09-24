#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

// Optional DP descriptor math, independent of the game/training pipeline.
// Match each nonnegative raw-score marginal's first two moments with a
// lognormal distribution. Players' scores and clean indicators are assumed
// independent. This is NOT an exact distribution of actual game outcomes:
// scores are discrete/bounded and clean eligibility correlates with raw score.
namespace dp_duel_moments {
struct Score {
    double mean;
    double variance;
};
struct Result {
    double mean;
    double variance;
    std::array<double, 2> crush_probability;
    double directional_crush; // E[K_A-K_B], in [-4,4]
};

inline double normal_cdf_exact(double z) {
    return .5 * std::erfc(-z / std::sqrt(2.0));
}

// Linear interpolation error <= 2.9e-8 on [-10,10], plus double rounding.
// The omitted tails beyond +/-10 are below 8e-24. Shared immutable table.
inline double normal_cdf_fast(double z) {
    constexpr int scale = 1024;
    constexpr int count = 20 * scale;
    static const auto table = [] {
        std::array<double, count + 1> values{};
        for (int i = 0; i <= count; ++i)
            values[i] = normal_cdf_exact(double(i) / scale - 10.0);
        return values;
    }();
    if (z <= -10) return 0;
    if (z >= 10) return 1;
    const double x = (z + 10) * scale;
    const int i = static_cast<int>(x);
    return table[i] + (x-i) * (table[i+1]-table[i]);
}

template <bool Fast = true>
inline Result estimate(Score a, Score b, double clean_a, double clean_b) {
    for (auto s : {a, b}) {
        if (!std::isfinite(s.mean) || !std::isfinite(s.variance) ||
            s.mean < 0 || s.variance < 0 || (s.mean == 0 && s.variance != 0))
            throw std::invalid_argument("invalid nonnegative raw-score moments");
    }
    if (!std::isfinite(clean_a) || !std::isfinite(clean_b) ||
        clean_a < 0 || clean_a > 1 || clean_b < 0 || clean_b > 1)
        throw std::invalid_argument("invalid clean probability");
    const double u = clean_a-clean_b;
    const double vu = clean_a*(1-clean_a)+clean_b*(1-clean_b);
    const double u2 = vu+u*u;
    const double d = a.mean-b.mean;
    const double vd = a.variance+b.variance;
    if (a.mean == 0 || b.mean == 0 || vd == 0) {
        int ka = 1, kb = 1;
        for (int k = 2; k <= 5; ++k) {
            if (a.mean > 0 && a.mean >= k*b.mean) ka = k;
            if (b.mean > 0 && b.mean >= k*a.mean) kb = k;
        }
        const int k = std::max(ka, kb);
        const double q = k*(k > 1 ? 100.0 : 200.0);
        return {k*d+q*u, k*k*vd+q*q*vu,
                {double(ka > 1), double(kb > 1)}, double(ka-kb)};
    }
    const double va = std::log1p(a.variance/(a.mean*a.mean));
    const double vb = std::log1p(b.variance/(b.mean*b.mean));
    const double log_ratio = std::log(a.mean/b.mean)-.5*(va-vb);
    const double sigma = std::sqrt(va+vb);
    auto cdf = [](double z) {
        if constexpr (Fast) return normal_cdf_fast(z);
        else return normal_cdf_exact(z);
    };
    // Exponential tilting: E[A^p B^q I(A>=kB)] equals E[A^p B^q]
    // times a normal tail with its log-ratio mean shifted by p*va-q*vb.
    double edk = d, ed2k2 = d*d+vd;
    double eq = 200, eq2 = 40000, edkq = 200*d;
    std::array<double, 2> crush{};
    double directional = 0;
    for (int k = 2; k <= 5; ++k) {
        const double log_k = std::log(double(k));
        for (int side = 0; side < 2; ++side) {
            const double sign = side == 0 ? 1.0 : -1.0;
            auto tail = [&](int p, int q) {
                return cdf((sign*(log_ratio+p*va-q*vb)-log_k)/sigma);
            };
            const double probability = tail(0, 0);
            const double first = a.mean*tail(1, 0)-b.mean*tail(0, 1);
            const double second = (a.mean*a.mean+a.variance)*tail(2, 0)
                -2*a.mean*b.mean*tail(1, 1)
                +(b.mean*b.mean+b.variance)*tail(0, 2);
            edk += first;
            ed2k2 += (2*k-1)*second;
            edkq += (k == 2 ? 200 : 100*(2*k-1))*first;
            if (k >= 3) {
                eq += 100*probability;
                eq2 += 10000*(2*k-1)*probability;
            }
            if (k == 2) crush[side] = probability;
            directional += sign*probability;
        }
    }
    const double mean = edk+u*eq;
    const double second = ed2k2+2*u*edkq+u2*eq2;
    return {mean, std::max(0.0, second-mean*mean), crush, directional};
}
} // namespace dp_duel_moments
