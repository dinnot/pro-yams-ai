#pragma once

#include <torch/torch.h>

// Experimental 1v1 V4 residual. Existing tensor values only: preserve row order,
// share scoring arithmetic across player-columns, then pair the opposing columns.
// Column identity remains explicit because placement rules differ across columns.
struct ColumnResidualImpl : torch::nn::Module {
    torch::nn::Sequential player_column{nullptr}, duel{nullptr}, match_mixer{nullptr};
    torch::nn::Linear output{nullptr};
    torch::Tensor column_identity;

    ColumnResidualImpl() {
        player_column = register_module("player_column", torch::nn::Sequential(
            torch::nn::Linear(83,64), torch::nn::GELU(),
            torch::nn::Linear(64,32), torch::nn::GELU()));
        duel = register_module("duel", torch::nn::Sequential(
            torch::nn::Linear(139,64), torch::nn::GELU(),
            torch::nn::Linear(64,32), torch::nn::GELU()));
        match_mixer = register_module("match_mixer", torch::nn::Sequential(
            torch::nn::Linear(212,128), torch::nn::GELU()));
        output = register_module("output", torch::nn::Linear(128,1));
        column_identity = register_buffer("column_identity", torch::eye(6));
        zero_output();
    }

    void zero_output() {
        torch::NoGradGuard guard;
        output->weight.zero_(); output->bias.zero_();
    }

    torch::Tensor column_metadata(const torch::Tensor& x) {
        const auto n=x.size(0);
        return torch::cat({x.narrow(1,576,6).reshape({n,6,1}),
                          column_identity.unsqueeze(0).expand({n,6,6})},2);
    }

    torch::Tensor pack_player_columns(const torch::Tensor& x) {
        const auto n=x.size(0);
        return torch::cat({
            x.narrow(1,0,312).reshape({n,12,26}),     // A
            x.narrow(1,312,24).reshape({n,12,2}),     // B.1
            x.narrow(1,420,156).reshape({n,12,13}),   // C
            x.narrow(1,590,216).reshape({n,12,18}),   // E
            x.narrow(1,806,180).reshape({n,12,15}),   // F
            x.narrow(1,986,24).reshape({n,12,2}),     // G
            column_metadata(x).repeat({1,2,1})},2);
    }

    torch::Tensor pack_duels(const torch::Tensor& x, const torch::Tensor& tokens) {
        const auto n=x.size(0);
        auto paired=tokens.reshape({n,2,6,32});
        return torch::cat({paired.select(1,0),paired.select(1,1),
            x.narrow(1,336,84).reshape({n,6,14}),     // B.2
            x.narrow(1,1010,198).reshape({n,6,33}),   // H
            x.narrow(1,1208,126).reshape({n,6,21}),   // I per-column
            column_metadata(x)},2);
    }

    torch::Tensor forward(const torch::Tensor& x) {
        auto tokens=player_column->forward(pack_player_columns(x));
        auto columns=duel->forward(pack_duels(x,tokens));
        auto match=torch::cat({columns.flatten(1),x.narrow(1,576,14),
                              x.narrow(1,1334,6)},1);  // D and I global
        return output->forward(match_mixer->forward(match));
    }
};
TORCH_MODULE(ColumnResidual);
