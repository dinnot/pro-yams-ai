#pragma once
// ---------------------------------------------------------------------------
// The one correct way to run a pooled batch of afterstate tensors.
//
// Rows are ALWAYS written at Traits::kTensorSize stride (that is what
// versioned_turn_prepare and generate_tensor_batch do), while a checkpoint may
// consume a narrower prefix -- 2126 of 2174 for the 2v2 V1 layout, 986 of 1010
// for 1v1. The view must therefore be built at kTensorSize and then sliced;
// building it at input_size reads a contiguous block and mis-aligns every row
// after the first by (kTensorSize - input_size) floats per row.
//
// That exact bug shipped in endgame_gen_2v2: it constructed
// {count, cfg.input_size} directly, so every 2v2 corpus generated with it holds
// trajectories the network never actually chose. Shared here so the 1v1 and 2v2
// paths cannot drift apart again.
// ---------------------------------------------------------------------------
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "engine/game_traits.h"
#include "model/trainer.h"

namespace endgame_tool {

template <typename Traits>
void pooled_forward(ProYamsNet& model, torch::Device device, const float* rows,
                    int count, int input_width, std::vector<float>& out) {
    // Validated rather than assumed: the stride fault this helper exists to
    // prevent was invisible at runtime and only showed up as bad training data
    // hours later. A width that disagrees with the model is the same class of
    // silent error, so refuse it here.
    if (!is_compatible_input_width<Traits>(input_width)) {
        throw std::runtime_error("pooled_forward: input_width " + std::to_string(input_width) +
                                 " is incompatible with this build's tensor layout (kTensorSize=" +
                                 std::to_string(Traits::kTensorSize) + ")");
    }
    if (input_width != model.config().input_size) {
        throw std::runtime_error("pooled_forward: input_width " + std::to_string(input_width) +
                                 " does not match the model's " +
                                 std::to_string(model.config().input_size));
    }
    out.assign(static_cast<size_t>(count < 0 ? 0 : count), 0.0f);
    if (count <= 0) return;
    torch::NoGradGuard no_grad;
    auto input = torch::from_blob(const_cast<float*>(rows),
                                  {count, Traits::kTensorSize}, torch::kFloat32);
    if (input_width < Traits::kTensorSize) {
        input = input.slice(/*dim=*/1, /*start=*/0, /*end=*/input_width).contiguous();
    }
    auto result = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
    const float* p = result.template data_ptr<float>();
    for (int i = 0; i < count; ++i) out[static_cast<size_t>(i)] = p[i];
}

}  // namespace endgame_tool
