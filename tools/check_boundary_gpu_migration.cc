// Compare original and zero-padded MLPs using the same native libtorch as play.
#include <fstream>
#include <iostream>
#include <vector>
#include <nlohmann/json.hpp>
#include "model/trainer.h"
int main(int argc,char**argv)try{
    if(argc!=5)throw std::runtime_error("usage: check_boundary_gpu_migration ORIGINAL EXPANDED STATES1082 OUT_JSON");
    if(!torch::cuda::is_available())throw std::runtime_error("CUDA unavailable");
    torch::set_num_threads(2);torch::NoGradGuard guard;
    auto a=ModelTrainer::config_from_checkpoint(argv[1]),b=ModelTrainer::config_from_checkpoint(argv[2]);
    if(a.input_size!=986||b.input_size!=1082||a.hidden_width!=256||b.hidden_width!=256||a.architecture!="mlp"||b.architecture!="mlp")throw std::runtime_error("unexpected graph");
    ModelTrainer original(a,torch::kCUDA),expanded(b,torch::kCUDA);original.load_weights(argv[1]);expanded.load_weights(argv[2]);
    original.model_mut().eval();expanded.model_mut().eval();
    if(expanded.model_mut().named_parameters()["hidden_blocks.0.weight"].slice(1,986).count_nonzero().item<int64_t>())throw std::runtime_error("nonzero added input weight");
    std::ifstream file(argv[3],std::ios::binary|std::ios::ate);size_t bytes=file.tellg();file.seekg(0);
    if(bytes!=4096*1082*sizeof(float))throw std::runtime_error("wrong input size");
    std::vector<float> rows(bytes/sizeof(float));file.read(reinterpret_cast<char*>(rows.data()),bytes);if(!file)throw std::runtime_error("input read failed");
    auto x=torch::from_blob(rows.data(),{4096,1082},torch::kFloat32).clone().to(torch::kCUDA);
    if(!torch::isfinite(x).all().item<bool>())throw std::runtime_error("invalid input");
    nlohmann::json results=nlohmann::json::array();
    for(int batch:{1,16,64,256,1024}){
        double delta=0,tail_delta=0;
        for(int start=0;start<4096;start+=batch){
            auto chunk=x.slice(0,start,std::min(4096,start+batch));
            auto p=original.model_mut().forward(chunk.slice(1,0,986).contiguous());
            auto q=expanded.model_mut().forward(chunk);
            auto zero=chunk.clone();zero.slice(1,986).zero_();auto z=expanded.model_mut().forward(zero);
            delta=std::max(delta,(p-q).abs().max().item<double>());
            tail_delta=std::max(tail_delta,(q-z).abs().max().item<double>());
        }
        if(delta>1e-5||tail_delta!=0)throw std::runtime_error("unexpected migration discrepancy");
        results.push_back({{"batch",batch},{"max_probability_difference",delta},{"zero_tail_difference",tail_delta}});
    }
    original.model_mut().to(torch::kFloat64);expanded.model_mut().to(torch::kFloat64);double error64=0;
    for(int start=0;start<4096;start+=256){
        auto chunk=x.slice(0,start,start+256).to(torch::kFloat64);
        auto p=original.model_mut().forward(chunk.slice(1,0,986).contiguous());auto q=expanded.model_mut().forward(chunk);
        error64=std::max(error64,(p-q).abs().max().item<double>());
    }
    if(error64>1e-10)throw std::runtime_error("GPU FP64 identity failed");
    nlohmann::json result={{"device","cuda"},{"rows",4096},{"fp32",results},{"fp64_max_probability_difference",error64},
        {"scope","Native libtorch: identical original weights, zero input extension, same real states. Full versus zero feature tail is exactly invariant; wider versus original matrix FP32 comparison across five batch sizes. Numerical diagnostic, not strength."}};
    std::ofstream out(argv[4]);out<<result.dump(2)<<'\n';if(!out)throw std::runtime_error("output failed");std::cout<<result.dump(2)<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
