#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <torch/torch.h>
#include "engine/game_traits.h"
#include "model/trainer.h"
#include "tools/endgame_manifest.h"
#include "tools/pooled_inference.h"
int main(int argc,char**argv){
  std::string ck; for(int i=1;i<argc;++i){std::string a=argv[i]; if(a=="--checkpoint") ck=endgame_tool::normalize_checkpoint_stem(argv[++i]);}
  using G=Yams2v2;
  ModelConfig cfg=ModelTrainer::config_from_checkpoint(ck);
  auto dev=torch::cuda::is_available()?torch::Device(torch::kCUDA):torch::Device(torch::kCPU);
  ModelTrainer h(cfg,dev); h.load_weights(ck); h.model_mut().eval();
  const int N=4096;
  std::mt19937_64 rng(7); std::uniform_real_distribution<float> d(0.f,1.f);
  std::vector<float> rows((size_t)N*G::kTensorSize); for(auto&v:rows) v=d(rng);
  std::vector<float> big; endgame_tool::pooled_forward<G>(h.model_mut(),dev,rows.data(),N,cfg.input_size,big);
  for (int bs : {1, 4, 32, 256}) {
    double worst=0; long diff=0; std::vector<float> acc(N);
    for(int off=0;off<N;off+=bs){ int take=std::min(bs,N-off); std::vector<float> o;
      endgame_tool::pooled_forward<G>(h.model_mut(),dev,rows.data()+(size_t)off*G::kTensorSize,take,cfg.input_size,o);
      for(int i=0;i<take;++i) acc[off+i]=o[i]; }
    for(int i=0;i<N;++i){ double e=std::fabs((double)acc[i]-big[i]); if(e>0) ++diff; worst=std::max(worst,e); }
    std::printf("  batch %-4d vs batch %d : nonzero diffs %5ld/%d, worst |delta| = %.3e\n",bs,N,diff,N,worst);
  }
  std::printf("\ndevice: %s\n", dev.is_cuda()?"CUDA":"CPU");
}
