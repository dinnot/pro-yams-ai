// Offline function-preserving architecture migration; training uses the standard loop.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <torch/torch.h>
#include <nlohmann/json.hpp>
#include "model/trainer.h"

int main(int argc,char** argv) try {
    std::string parent,out,states;uint64_t seed=3350000000ULL;
    for(int i=1;i<argc;++i) {
        std::string arg=argv[i];
        if(i+1>=argc)throw std::runtime_error("missing argument value");
        std::string value=argv[++i];
        if(arg=="--parent")parent=value;
        else if(arg=="--out")out=value;
        else if(arg=="--states")states=value;
        else if(arg=="--seed")seed=std::stoull(value);
        else throw std::runtime_error("unknown argument: "+arg);
    }
    if(parent.empty()||out.empty()||states.empty())throw std::runtime_error("need --parent --out --states");
    for(const auto& suffix:{".model",".optimizer",".migration.json"})
        if(std::filesystem::exists(out+suffix))throw std::runtime_error("refusing overwrite");
    torch::set_num_threads(2);torch::set_num_interop_threads(1);torch::manual_seed(seed);
    auto source_cfg=ModelTrainer::config_from_checkpoint(parent);
    if(source_cfg.architecture!="mlp" || source_cfg.tensor_version!=4 || source_cfg.input_size!=1340 ||
        source_cfg.game_variant!=1 || source_cfg.output_activation!="sigmoid")
        throw std::runtime_error("requires 1v1 V4 sigmoid MLP parent");
    auto cfg=source_cfg;cfg.architecture="margin_distribution";cfg.loss_function="margin_ce";
    cfg.learning_rate=1e-5;cfg.auxiliary_duel_weight=0;
    ModelTrainer source(source_cfg,torch::kCPU),dest(cfg,torch::kCPU);source.load_weights(parent);
    int64_t parent_parameters=0,added_parameters=0;
    {
        torch::NoGradGuard guard;auto to=dest.model_mut().named_parameters();
        for(auto& p:source.model().named_parameters()) {to[p.key()].copy_(p.value());parent_parameters+=p.value().numel();}
        for(auto& p:to)if(p.key().find("margin_distribution.")==0)added_parameters+=p.value().numel();
        for(auto& p:source.model().named_parameters())
            if(!torch::equal(p.value(),to[p.key()]))throw std::runtime_error("parent parameter mismatch");
        if(to["margin_distribution.correction.weight"].count_nonzero().item<int64_t>() ||
           to["margin_distribution.correction.bias"].count_nonzero().item<int64_t>())throw std::runtime_error("nonzero correction");
    }
    const auto bytes=std::filesystem::file_size(states);
    if(!bytes || bytes%(1340*sizeof(float)))throw std::runtime_error("invalid state rows");
    auto x=torch::empty({static_cast<int64_t>(bytes/(1340*sizeof(float))),1340});
    std::ifstream file(states,std::ios::binary);file.read(reinterpret_cast<char*>(x.data_ptr<float>()),bytes);
    if(!file || !torch::isfinite(x).all().item<bool>())throw std::runtime_error("invalid state data");
    double max_delta=0;
    {
        torch::NoGradGuard guard;
        for(int64_t start=0;start<x.size(0);start+=512) {
            auto batch=x.narrow(0,start,std::min<int64_t>(512,x.size(0)-start));
            max_delta=std::max(max_delta,(source.model_mut().forward(batch)-dest.model_mut().forward(batch)).abs().max().item<double>());
        }
    }
    if(max_delta!=0)throw std::runtime_error("initial predictions changed");
    std::filesystem::create_directories(std::filesystem::path(out).parent_path());
    dest.save_checkpoint(out,0,.001,0);
    ModelTrainer reloaded(cfg,torch::kCPU);reloaded.load_weights(out);
    {
        torch::NoGradGuard guard;
        if(!torch::equal(reloaded.model_mut().forward(x.narrow(0,0,32)),dest.model_mut().forward(x.narrow(0,0,32))))
            throw std::runtime_error("checkpoint reload differs");
    }
    nlohmann::json report={{"parent",parent},{"output",out},{"seed",seed},{"states",states},
        {"verified_rows",x.size(0)},{"maximum_probability_delta",max_delta},{"parent_parameters",parent_parameters},
        {"added_parameters",added_parameters},{"copied_parent_exactly",true},{"initial_correction_zero",true},
        {"architecture","margin_distribution"},{"scope","Function-preserving migration and held-state identity, not strength evidence."}};
    std::ofstream(out+".migration.json")<<report.dump(2)<<"\n";std::cout<<report.dump(2)<<"\n";
    return 0;
} catch(const std::exception& error) {std::cerr<<error.what()<<"\n";return 1;}
