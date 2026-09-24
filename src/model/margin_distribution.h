#pragma once

#include <torch/torch.h>
#include <cmath>

// Opt-in V4 outcome-distribution head. DP moments supply approximate shape
// within each sign; the old win logit retains its role as the initial sign odds.
struct MarginDistributionImpl : torch::nn::Module {
    torch::nn::Linear correction{nullptr};
    torch::Tensor edges;
    torch::Tensor magnitude_edges;

    explicit MarginDistributionImpl(int width) {
        correction = register_module("correction", torch::nn::Linear(width,16));
        edges = register_buffer("edges", torch::tensor({-48000.f,-24000.f,-12000.f,-6000.f,-3000.f,-1500.f,-500.f,
            0.f,500.f,1500.f,3000.f,6000.f,12000.f,24000.f,48000.f}));
        magnitude_edges = register_buffer("magnitude_edges",torch::tensor({500.f,1500.f,3000.f,6000.f,12000.f,24000.f,48000.f}));
        zero_output();
    }

    void zero_output() {
        torch::NoGradGuard guard;
        correction->weight.zero_(); correction->bias.zero_();
    }

    torch::Tensor log_prior(const torch::Tensor& x) {
        auto moments = x.narrow(1,1334,6).reshape({-1,3,2});
        auto mean = torch::atanh(moments.select(2,0).clamp(-.999999,.999999))*60000;
        auto sd = (torch::atanh(moments.select(2,1).clamp(0,.999999))*60000).clamp_min(250);
        auto cdf = .5*torch::erfc(-(edges.reshape({1,1,15})-mean.unsqueeze(2))/(sd.unsqueeze(2)*std::sqrt(2.0)));
        cdf = torch::cat({torch::zeros_like(cdf.narrow(2,0,1)),cdf,torch::ones_like(cdf.narrow(2,0,1))},2);
        auto mass = (cdf.narrow(2,1,16)-cdf.narrow(2,0,16)).mean(1).clamp_min(1e-6);
        return mass.log();
    }

    torch::Tensor win_logit(const torch::Tensor& features, const torch::Tensor& x, const torch::Tensor& base) {
        auto prior = log_prior(x);
        auto adjusted = prior+correction->forward(features);
        // Explicit subtraction preserves the old logits exactly at zero head.
        auto negative = torch::logsumexp(adjusted.narrow(1,0,8),1,true)-torch::logsumexp(prior.narrow(1,0,8),1,true);
        auto positive = torch::logsumexp(adjusted.narrow(1,8,8),1,true)-torch::logsumexp(prior.narrow(1,8,8),1,true);
        return base+positive-negative;
    }

    torch::Tensor class_logits(const torch::Tensor& features, const torch::Tensor& x, const torch::Tensor& base) {
        auto prior = log_prior(x);
        auto adjusted = prior+correction->forward(features);
        return torch::cat({adjusted.narrow(1,0,8)-torch::logsumexp(prior.narrow(1,0,8),1,true),
                          adjusted.narrow(1,8,8)-torch::logsumexp(prior.narrow(1,8,8),1,true)+base},1);
    }

    torch::Tensor loss(const torch::Tensor& logits, const torch::Tensor& raw_margin) {
        auto target = raw_margin.reshape({-1});
        // Magnitude-based boundaries make positive/negative labels symmetric,
        // including exact boundary values. A draw is split across the zero bins.
        auto magnitude = torch::bucketize(target.abs().contiguous(),magnitude_edges,false,true);
        auto index = torch::where(target>0,8+magnitude,7-magnitude);
        auto logp = torch::log_softmax(logits,1);
        auto hard = -logp.gather(1,index.unsqueeze(1)).squeeze(1);
        auto draw = -.5*(logp.select(1,7)+logp.select(1,8));
        return torch::where(target==0,draw,hard).mean();
    }
};
TORCH_MODULE(MarginDistribution);
