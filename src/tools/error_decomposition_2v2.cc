// ---------------------------------------------------------------------------
// Is the network's endgame value error COMMON-MODE?
//
// Doc 25 observed that held-out value error against exact V* is ~0.016 while
// actual one-ply policy regret is 0.000416 -- 40x smaller. That can only happen
// if the error is largely shared across the candidates being compared: siblings
// of one decision differ in a single cell, so the network misjudges them all in
// the same direction and the error cancels in the argmax.
//
// If true, it explains every null result without invoking bugs or budgets: the
// sweep minimises a POINTWISE loss (|V_net - V*| per state) while play quality
// depends on the DIFFERENTIAL V_net(a) - V_net(b) within a decision. Shrinking
// the common part lowers the loss and moves no decisions.
//
// This measures it directly. For each complete sibling group:
//
//     err_i    = V_net(i) - V*(i)
//     common   = mean_i(err_i)          <- invisible to argmax
//     diff_i   = err_i - common         <- the only part that can flip a move
//
// and reports RMS(common) against RMS(diff). Common >> differential confirms
// it; comparable magnitudes refute it and the doc-25 recommendation to train a
// ranking loss should be withdrawn.
//
// CAVEAT, and it matters: requests are enumerated at rolls_left=2, so a group
// is the union of placements over ALL dice outcomes, not the set the mover
// actually chose from. That makes the argmax-accuracy column unreliable as a
// policy statistic (see doc 25's "metric that does NOT work"). The error
// decomposition itself is unaffected -- it asks how the network's error is
// structured across nearby states, which is a property of the value function,
// not of the choice set.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "tools/endgame_position_file_2v2.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "tools/endgame_baseline_contract.h"

namespace {
using G = Yams2v2;
constexpr int kMaxForwardRows = 16384;

std::vector<float> forward_rows(ProYamsNet& net, torch::Device device,
                                const std::vector<float>& rows, int n, int width) {
    std::vector<float> out(static_cast<size_t>(std::max(0, n)));
    if (n <= 0) return out;
    torch::NoGradGuard no_grad;
    for (int b = 0; b < n; b += kMaxForwardRows) {
        const int take = std::min(kMaxForwardRows, n - b);
        auto t = torch::from_blob(
            const_cast<float*>(rows.data()) + static_cast<size_t>(b) * G::kTensorSize,
            {take, G::kTensorSize}, torch::kFloat32);
        if (width < G::kTensorSize) t = t.slice(1, 0, width).contiguous();
        auto s = net.forward(t.to(device)).to(torch::kCPU).contiguous().view({-1});
        std::memcpy(out.data() + b, s.data_ptr<float>(), static_cast<size_t>(take) * sizeof(float));
    }
    return out;
}

struct Acc {
    long groups = 0, members = 0;
    double common_sq = 0.0, diff_sq = 0.0, abs_err = 0.0;
    long argmax_agree = 0;
};

void report(const char* label, const Acc& a) {
    if (a.groups == 0) return;
    const double rms_common = std::sqrt(a.common_sq / static_cast<double>(a.groups));
    const double rms_diff = std::sqrt(a.diff_sq / static_cast<double>(a.members));
    std::printf("  %-8s groups=%-7ld members=%-8ld  MAE %.5f  RMS common %.5f  "
                "RMS differential %.5f  ratio %5.1fx  argmax agree %5.1f%%\n",
                label, a.groups, a.members, a.abs_err / static_cast<double>(a.members),
                rms_common, rms_diff,
                rms_diff > 0 ? rms_common / rms_diff : 0.0,
                100.0 * static_cast<double>(a.argmax_agree) / static_cast<double>(a.groups));
}

}  // namespace

int main(int argc, char** argv) {
    std::string checkpoint, baseline_config, positions;
    bool lucky = true;
    int groups_per_horizon = 4000;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&]() { return std::string(argv[++i]); };
        if (a == "--checkpoint") checkpoint = nxt();
        else if (a == "--baseline-config") baseline_config = nxt();
        else if (a == "--positions") positions = nxt();
        else if (a == "--no-lucky-yams") lucky = false;
        else if (a == "--groups-per-horizon") groups_per_horizon = std::stoi(nxt());
    }
    if (checkpoint.empty() || positions.empty()) {
        std::fprintf(stderr, "usage: --checkpoint STEM --positions FILE\n");
        return 2;
    }
    if (baseline_config.empty()) {
        baseline_config = checkpoint.substr(0, checkpoint.find_last_of('/')) + "/config.yaml";
    }

    GameRules rules;
    rules.yams_first_roll_bonus = lucky;
    set_game_rules(rules);
    torch::set_num_threads(6);

    ModelConfig cfg = ModelTrainer::config_from_checkpoint(checkpoint);
    if (!ModelTrainer::checkpoint_has_output_activation(checkpoint)) {
        cfg.output_activation =
            endgame_tool::load_baseline_contract(baseline_config).output_activation;
    }
    endgame_tool::validate_baseline_contract<G>(baseline_config, cfg);
    const torch::Device device =
        torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    ModelTrainer net(cfg, device);
    net.load_weights(checkpoint);
    net.model_mut().eval();

    PrecomputedTables tables;
    init_precomputed_tables(tables);

    std::ifstream in(positions, std::ios::binary);
    endgame2v2::PositionFileHeader h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || h.magic != endgame2v2::kPositionFileMagic) {
        std::fprintf(stderr, "not a v4 position file\n");
        return 2;
    }
    if (h.header_size != sizeof(h)) in.seekg(h.header_size, std::ios::beg);

    std::map<int, Acc> by_h;
    Acc all;
    std::map<int, long> taken;

    std::vector<endgame2v2::PositionRecord> group;
    uint64_t cur_root = 0;
    bool have = false;

    auto flush = [&]() {
        if (group.size() < 2) return;
        const int horizon = group.front().horizon;
        if (taken[horizon] >= groups_per_horizon) return;
        ++taken[horizon];

        const int n = static_cast<int>(group.size());
        std::vector<float> rows(static_cast<size_t>(n) * G::kTensorSize);
        for (int i = 0; i < n; ++i) {
            GameContextT<G> ctx;
            rebuild_context_from_board<G>(group[static_cast<size_t>(i)].board, ctx);
            std::array<float, G::kTensorSize> full{};
            generate_tensor<G>(group[static_cast<size_t>(i)].board, ctx,
                               group[static_cast<size_t>(i)].perspective_player, tables,
                               full.data());
            std::memcpy(rows.data() + static_cast<size_t>(i) * G::kTensorSize, full.data(),
                        G::kTensorSize * sizeof(float));
        }
        const auto pred = forward_rows(net.model_mut(), device, rows, n, cfg.input_size);

        double mean_err = 0.0;
        std::vector<double> err(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            err[static_cast<size_t>(i)] =
                static_cast<double>(pred[static_cast<size_t>(i)]) -
                group[static_cast<size_t>(i)].target;
            mean_err += err[static_cast<size_t>(i)];
        }
        mean_err /= n;

        int best_net = 0, best_exact = 0;
        for (int i = 1; i < n; ++i) {
            if (pred[static_cast<size_t>(i)] > pred[static_cast<size_t>(best_net)]) best_net = i;
            if (group[static_cast<size_t>(i)].target > group[static_cast<size_t>(best_exact)].target)
                best_exact = i;
        }

        for (Acc* a : {&all, &by_h[horizon]}) {
            ++a->groups;
            a->members += n;
            a->common_sq += mean_err * mean_err;
            for (int i = 0; i < n; ++i) {
                const double d = err[static_cast<size_t>(i)] - mean_err;
                a->diff_sq += d * d;
                a->abs_err += std::fabs(err[static_cast<size_t>(i)]);
            }
            if (std::fabs(group[static_cast<size_t>(best_net)].target -
                          group[static_cast<size_t>(best_exact)].target) < 1e-12) {
                ++a->argmax_agree;
            }
        }
    };

    endgame2v2::PositionRecord r{};
    while (in.read(reinterpret_cast<char*>(&r), sizeof(r))) {
        if (r.exact == 0) continue;
        if (static_cast<endgame2v2::Origin>(r.origin) == endgame2v2::Origin::kRootPre) continue;
        if (!have || r.root_id != cur_root) {
            flush();
            group.clear();
            cur_root = r.root_id;
            have = true;
        }
        group.push_back(r);
    }
    flush();

    std::printf("\nNetwork error within sibling groups, decomposed.\n"
                "common = group mean error (invisible to argmax); "
                "differential = deviation from it.\n\n");
    for (const auto& kv : by_h) {
        char label[16];
        std::snprintf(label, sizeof(label), "D_%d", kv.first);
        report(label, kv.second);
    }
    std::printf("\n");
    report("ALL", all);
    std::printf("\nRatio >> 1 means the error is common-mode and cancels in move selection,\n"
                "so pointwise value training cannot reach the policy.\n");
    return 0;
}
