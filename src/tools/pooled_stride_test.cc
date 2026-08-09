// ---------------------------------------------------------------------------
// pooled_stride_test — batched inference must equal per-row inference.
//
// Rows are written at Traits::kTensorSize stride while a checkpoint may consume
// a narrower prefix. Building the Torch view at input_size instead of
// kTensorSize reads a contiguous block and mis-aligns every row after the first
// by (kTensorSize - input_size) floats per row.
//
// That bug shipped in endgame_gen_2v2 and corrupted every 2v2 corpus: the games
// recorded were not the games the network would have played. Row 0 is always
// correct, so any single-row check passes and the fault is invisible until you
// compare a batch against per-row evaluation -- which is what this does.
//
// Passes only if the pooled path agrees with row-by-row evaluation for MANY
// rows, on both a current-width and a narrower-prefix consumer.
// ---------------------------------------------------------------------------
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "endgame/exact_solver.h"
#include "engine/board_init.h"
#include "engine/context_rebuild.h"
#include "engine/game_flow.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/rng.h"
#include "engine/scoring.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_manifest.h"
#include "tools/pooled_inference.h"
#include "tools/versioned_nn_play_turn.h"

namespace {
using G = Yams2v2;

// The ORIGINAL buggy construction, kept so this test can demonstrate it still
// catches the fault rather than merely passing. Builds the view at input_size
// instead of kTensorSize, reading a contiguous block.
void buggy_forward(ProYamsNet& model, torch::Device device, const float* rows,
                   int count, int width, std::vector<float>& out) {
    out.assign(static_cast<size_t>(count), 0.0f);
    if (count <= 0) return;
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(const_cast<float*>(rows), {count, width}, torch::kFloat32);
    auto r = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
    const float* p = r.template data_ptr<float>();
    for (int i = 0; i < count; ++i) out[static_cast<size_t>(i)] = p[i];
}

int check(ProYamsNet& net, torch::Device dev, const std::vector<float>& pooled,
          int rows, int width, const char* label) {
    std::vector<float> batched;
    endgame_tool::pooled_forward<G>(net, dev, pooled.data(), rows, width, batched);

    int bad = 0;
    double worst = 0.0;
    for (int i = 0; i < rows; ++i) {
        std::vector<float> one;
        endgame_tool::pooled_forward<G>(
            net, dev, pooled.data() + static_cast<size_t>(i) * G::kTensorSize, 1, width, one);
        const double d = std::fabs(static_cast<double>(one[0]) - batched[static_cast<size_t>(i)]);
        if (d > 1e-5) { ++bad; worst = std::max(worst, d); }
    }
    std::printf("  %-22s rows=%3d  mismatches=%d  worst=%.6g  %s\n",
                label, rows, bad, worst, bad ? "FAIL" : "ok");
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    std::string ckpt, cfgpath;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--checkpoint") ckpt = endgame_tool::normalize_checkpoint_stem(argv[++i]);
        else if (a == "--baseline-config") cfgpath = argv[++i];
    }
    GameRules rules; rules.yams_first_roll_bonus = true; set_game_rules(rules);
    ModelConfig cfg = ModelTrainer::config_from_checkpoint(ckpt);
    auto dev = torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
    ModelTrainer holder(cfg, dev);
    holder.load_weights(ckpt);
    holder.model_mut().eval();

    PrecomputedTables tables;
    init_precomputed_tables(tables);

    // Pool several turns' afterstates exactly as the generator does: one
    // cohort, many games, rows appended at kTensorSize stride.
    std::vector<float> pooled;
    int total_rows = 0;
    for (uint64_t seed = 1; seed <= 12; ++seed) {
        RNG rng(seed * 7919);
        GameStateT<G> st{};
        GameContextT<G> ctx{};
        init_game<G>(st, ctx, rng);
        for (int t = 0; t < 3; ++t) {
            if (is_terminal<G>(st.board)) break;
            st.rolls_left = 2;
            SolverBuffers buf{};
            pooled.resize(static_cast<size_t>(total_rows + kMaxAfterstateRequests) * G::kTensorSize);
            const int n = versioned_turn_prepare<G>(
                st, ctx, tables, buf,
                pooled.data() + static_cast<size_t>(total_rows) * G::kTensorSize);
            total_rows += n;
            if (n == 0) break;
            const auto after = exact_make_canonical_afterstate<G>(st.board, ctx, buf.requests[0]);
            st.board = after.board;
            rebuild_context_from_board<G>(st.board, ctx);
        }
    }
    std::printf("pooled %d afterstate rows at stride %d\n", total_rows, G::kTensorSize);
    std::printf("checkpoint consumes %d of %d features%s\n\n", cfg.input_size, G::kTensorSize,
                cfg.input_size < G::kTensorSize ? " (narrower prefix)" : "");

    int bad = 0;
    bad += check(holder.model_mut(), dev, pooled, total_rows, cfg.input_size, "checkpoint width");
    // Force the prefix path even if the checkpoint is full width.
    bad += check(holder.model_mut(), dev, pooled, total_rows,
                 std::min(cfg.input_size, G::kTensorSizeV1), "V1 prefix width");

    // Self-check: the old construction MUST fail here, otherwise this test has
    // no power and would have passed while the corpora were being corrupted.
    {
        std::vector<float> buggy;
        buggy_forward(holder.model_mut(), dev, pooled.data(), total_rows, cfg.input_size, buggy);
        std::vector<float> good;
        endgame_tool::pooled_forward<G>(holder.model_mut(), dev, pooled.data(), total_rows,
                                        cfg.input_size, good);
        int differ = 0;
        for (int i = 0; i < total_rows; ++i) {
            if (std::fabs(buggy[static_cast<size_t>(i)] - good[static_cast<size_t>(i)]) > 1e-5) ++differ;
        }
        std::printf("\n  self-check: old buggy construction differs on %d/%d rows (%.1f%%) %s\n",
                    differ, total_rows, 100.0 * differ / total_rows,
                    differ > total_rows / 2 ? "-- test has power" : "-- WARNING: test may be blind");
        if (differ <= total_rows / 2) bad += 1;
    }

    std::printf("\nRESULT: %s\n", bad ? "FAIL — pooled inference disagrees with per-row"
                                      : "OK — pooled inference matches per-row everywhere");
    return bad ? 1 : 0;
}
