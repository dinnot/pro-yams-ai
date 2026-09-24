// Read-only CPU export from the actual trained C++ model implementation.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <torch/torch.h>
#include "model/trainer.h"

int main(int argc,char** argv) try {
    if(argc!=4)throw std::runtime_error("usage: CHECKPOINT V4_STATES_F32 OUTPUT_F32");
    const std::string checkpoint=argv[1],states=argv[2],out=argv[3];
    if(std::filesystem::exists(out))throw std::runtime_error("refusing overwrite");
    torch::set_num_threads(2);torch::set_num_interop_threads(1);
    auto cfg=ModelTrainer::config_from_checkpoint(checkpoint);
    if(cfg.architecture!="margin_distribution" || cfg.input_size!=1340 || cfg.game_variant!=1)
        throw std::runtime_error("need a 1v1 V4 distributional model");
    ModelTrainer model(cfg,torch::kCPU);model.load_weights(checkpoint);
    auto bytes=std::filesystem::file_size(states);
    if(!bytes || bytes%(1340*sizeof(float)))throw std::runtime_error("invalid rows");
    auto x=torch::empty({static_cast<int64_t>(bytes/(1340*sizeof(float))),1340});
    std::ifstream input(states,std::ios::binary);input.read(reinterpret_cast<char*>(x.data_ptr<float>()),bytes);
    if(!input || !torch::isfinite(x).all().item<bool>())throw std::runtime_error("invalid inputs");
    auto output=torch::empty({x.size(0),17});double max_error=0;
    torch::NoGradGuard guard;
    for(int64_t start=0;start<x.size(0);start+=512) {
        auto batch=x.narrow(0,start,std::min<int64_t>(512,x.size(0)-start));
        auto p=model.model_mut().forward(batch);
        auto logp=model.model_mut().forward_margin_logits(batch).log_softmax(1);
        max_error=std::max(max_error,(p-logp.narrow(1,8,8).exp().sum(1,true)).abs().max().item<double>());
        output.narrow(0,start,batch.size(0)).copy_(torch::cat({p,logp},1));
    }
    if(!torch::isfinite(output).all().item<bool>() || max_error>2e-6)
        throw std::runtime_error("invalid native probabilities or sign-mass disagreement");
    std::ofstream dest(out,std::ios::binary);dest.write(reinterpret_cast<char*>(output.data_ptr<float>()),output.numel()*sizeof(float));
    if(!dest)throw std::runtime_error("write failed");
    std::cout<<"Exported "<<x.size(0)<<" rows: playing probability and 16 log class probabilities. "
        <<"Maximum sign-mass disagreement: "<<max_error<<". CPU diagnostic, not games.\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
