// Read-only diagnostic against the actual C++ model implementation.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <torch/torch.h>
#include "model/trainer.h"

int main(int argc,char** argv) try {
    if(argc!=5)throw std::runtime_error("usage: CHECKPOINT INITIAL STATES_F32 OUTPUT_F32");
    const std::string checkpoint=argv[1],initial=argv[2],states=argv[3],out=argv[4];
    if(std::filesystem::exists(out))throw std::runtime_error("refusing to overwrite diagnostic");
    torch::set_num_threads(2);torch::set_num_interop_threads(1);
    auto cfg=ModelTrainer::config_from_checkpoint(checkpoint);
    auto icfg=ModelTrainer::config_from_checkpoint(initial);
    if(cfg.architecture!="column_residual"||icfg.architecture!="column_residual"||cfg.input_size!=1340||icfg.input_size!=1340)
        throw std::runtime_error("need initial and trained 1v1 V4 column_residual models");
    ModelTrainer current(cfg,torch::kCPU),parent(icfg,torch::kCPU);
    current.load_weights(checkpoint);parent.load_weights(initial);
    auto bytes=std::filesystem::file_size(states);
    if(!bytes||bytes%(1340*sizeof(float)))throw std::runtime_error("invalid input rows");
    auto x=torch::empty({static_cast<int64_t>(bytes/(1340*sizeof(float))),1340});
    std::ifstream f(states,std::ios::binary);f.read(reinterpret_cast<char*>(x.data_ptr<float>()),bytes);
    if(!f||!torch::isfinite(x).all().item<bool>())throw std::runtime_error("invalid inputs");
    auto output=torch::empty({x.size(0),3});
    torch::NoGradGuard guard;
    for(int64_t start=0;start<x.size(0);start+=512) {
        auto batch=x.narrow(0,start,std::min<int64_t>(512,x.size(0)-start));
        auto original=parent.model_mut().forward_logits(batch);
        auto flat=current.model_mut().logits_from_features(current.model_mut().forward_features(batch));
        auto full=current.model_mut().forward_logits(batch);
        output.narrow(0,start,batch.size(0)).copy_(torch::cat({original,flat,full},1));
    }
    if(!torch::isfinite(output).all().item<bool>())throw std::runtime_error("nonfinite predictions");
    std::ofstream dest(out,std::ios::binary);dest.write(reinterpret_cast<char*>(output.data_ptr<float>()),output.numel()*sizeof(float));
    if(!dest)throw std::runtime_error("write failed");
    std::cout<<"Exported "<<x.size(0)<<" rows: initial logit, trained flat logit, trained full logit. CPU diagnostic only.\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
