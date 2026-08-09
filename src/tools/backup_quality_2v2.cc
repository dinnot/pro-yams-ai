// ---------------------------------------------------------------------------
// backup_quality_2v2 — how wrong are the labels the sweep actually trains on?
//
// The sweep labels shell k with
//     1 - PreRollExpectimax(S, children evaluated BY THE NETWORK)
// and backup_identity_2v2 already showed that feeding EXACT children reproduces
// exact V* precisely. So any error in the training target comes entirely from
// the network's estimate of the children.
//
// That matters most at the first swept shell. Backing up D_8 uses the network's
// view of D_7 positions -- for which we HAVE exact values in the corpus and do
// not use them -- and at shell 8 the network has had almost no training, so it
// is still the baseline with a D_7 error around 0.093.
//
// This measures, on D_8 positions that carry exact labels:
//   * |backup(network children) - V*|   the error in the training target
//   * |network(S)             - V*|     the error the network already had
//
// If the target error is comparable to the network's own error, the sweep is
// training toward labels no better than what it already believes, and the
// propagation is mostly recycling noise.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"
#include "tools/endgame_position_file_2v2.h"

namespace {
using G = Yams2v2;

double net_value(ProYamsNet& net, torch::Device dev, const BoardStateT<G>& b,
                 int persp, const PrecomputedTables& tables, int width) {
    GameContextT<G> ctx;
    rebuild_context_from_board<G>(b, ctx);
    std::vector<float> row(G::kTensorSize, 0.0f);
    generate_tensor<G>(b, ctx, persp, tables, row.data());
    torch::NoGradGuard ng;
    auto t = torch::from_blob(row.data(), {1, G::kTensorSize}, torch::kFloat32);
    if (width < G::kTensorSize) t = t.slice(1, 0, width).contiguous();
    return net.forward(t.to(dev)).to(torch::kCPU).template data_ptr<float>()[0];
}
}  // namespace

int main(int argc, char** argv) {
    std::string ckpt, cfgpath, positions;
    int limit = 400;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--checkpoint") ckpt = endgame_tool::normalize_checkpoint_stem(argv[++i]);
        else if (a == "--baseline-config") cfgpath = argv[++i];
        else if (a == "--positions") positions = argv[++i];
        else if (a == "--limit") limit = std::stoi(argv[++i]);
    }
    GameRules rules; rules.yams_first_roll_bonus = true; set_game_rules(rules);
    ModelConfig cfg = ModelTrainer::config_from_checkpoint(ckpt);
    auto dev = torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    ModelTrainer holder(cfg, dev);
    holder.load_weights(ckpt);
    holder.model_mut().eval();

    PrecomputedTables tables;
    init_precomputed_tables(tables);

    std::FILE* f = std::fopen(positions.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", positions.c_str()); return 1; }
    endgame2v2::PositionFileHeader hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1) return 1;

    long n = 0;
    double sum_target_err = 0, sum_net_err = 0, sum_abs_move = 0;
    double worst_target = 0;
    endgame2v2::PositionRecord rec{};
    while (n < limit && std::fread(&rec, sizeof(rec), 1, f) == 1) {
        if (rec.exact == 0 || rec.horizon != static_cast<uint16_t>(hdr.exact_through)) continue;

        GameContextT<G> ctx;
        rebuild_context_from_board<G>(rec.board, ctx);
        GameStateT<G> live{};
        live.board = rec.board;
        live.rolls_left = 2;
        auto buf = std::make_unique<SolverBuffers>();
        solver_get_requests<G>(live, ctx, tables, *buf);
        if (buf->request_count == 0) continue;

        // Exactly what the sweep does: children valued by the NETWORK.
        for (int c = 0; c < buf->request_count; ++c) {
            const auto child = exact_make_canonical_afterstate<G>(rec.board, ctx, buf->requests[c]);
            buf->evs[c] = net_value(holder.model_mut(), dev, child.board,
                                    child.perspective_player, tables, cfg.input_size);
        }
        const double backed =
            std::clamp(1.0 - solver_compute_pre_roll_ev<G>(rec.board, ctx, tables, *buf), 0.0, 1.0);
        const double own = net_value(holder.model_mut(), dev, rec.board,
                                     rec.perspective_player, tables, cfg.input_size);

        const double terr = std::fabs(backed - rec.target);
        sum_target_err += terr;
        sum_net_err += std::fabs(own - rec.target);
        sum_abs_move += std::fabs(backed - own);
        worst_target = std::max(worst_target, terr);
        ++n;
    }
    std::fclose(f);

    if (n == 0) { std::printf("no exact records at the frontier horizon\n"); return 1; }
    std::printf("D_%u positions with exact V*: %ld\n\n", hdr.exact_through, n);
    std::printf("  mean |backup(net children) - V*|  = %.5f   <- error in the TRAINING TARGET\n",
                sum_target_err / n);
    std::printf("  mean |network(S)          - V*|  = %.5f   <- error the network already had\n",
                sum_net_err / n);
    std::printf("  mean |backup - network(S)|       = %.5f   <- how far the label moves it\n",
                sum_abs_move / n);
    std::printf("  worst |backup - V*|              = %.5f\n\n", worst_target);
    const double ratio = (sum_net_err > 0) ? sum_target_err / sum_net_err : 0.0;
    std::printf("  target error / existing error    = %.2f  (%s)\n", ratio,
                ratio < 0.7 ? "labels are a clear improvement"
                            : ratio < 1.0 ? "labels only mildly better"
                                          : "LABELS ARE NO BETTER THAN WHAT THE NET ALREADY BELIEVES");
    return 0;
}
