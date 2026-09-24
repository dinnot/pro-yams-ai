// Export isolated V5 tensors and check the V4 prefix, batch path and seat swap.
#include <fstream>
#include <filesystem>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include "engine/turn_flexibility.h"
#include "engine/placement.h"
#include "tools/dp_risk_from_tensor_1v1.h"
int main(int argc,char** argv) try {
    if(argc!=3)throw std::runtime_error("usage: export_turn_flexibility_1v1 INPUT_V4 OUTPUT_STEM");
    static_assert(Yams1v1::kTensorSize==1356);
    const std::string stem=argv[2];
    if(std::filesystem::exists(stem+".f32") || std::filesystem::exists(stem+".json"))throw std::runtime_error("output exists");
    auto tables=std::make_unique<PrecomputedTables>();init_precomputed_tables(*tables);
    std::ifstream input(argv[1],std::ios::binary);std::ofstream output(stem+".f32",std::ios::binary);
    std::array<float,1340> x;std::array<float,1356> y,other,direct;
    size_t rows=0;double prefix=0,batch_error=0,swap_error=0;
    while(input.read(reinterpret_cast<char*>(x.data()),sizeof(x))) {
        const auto board=dp_risk::board_from_v1(x.data());GameContextT<Yams1v1> ctx{};
        rebuild_context_from_board<Yams1v1>(board,ctx);
        generate_tensor<Yams1v1>(board,ctx,0,*tables,y.data());
        generate_tensor<Yams1v1>(board,ctx,1,*tables,other.data());
        for(int i=0;i<1340;++i)prefix=std::max(prefix,std::abs(double(x[i])-y[i]));
        for(float value:y)if(!std::isfinite(value))throw std::runtime_error("nonfinite tensor");
        for(int side=0;side<2;++side)for(int i=0;i<8;++i)
            swap_error=std::max(swap_error,std::abs(double(y[1340+side*8+i])-other[1340+(1-side)*8+i]));
        if(rows<64) {
            std::vector<AfterstateRequest> requests;
            for(int i=0;i<std::min<int>(5,ctx.legal_all[0].count);++i)requests.push_back({ctx.legal_all[0].placements[i],0});
            std::vector<float> batch(requests.size()*1356);
            generate_tensor_batch<Yams1v1>(board,ctx,0,requests.data(),requests.size(),*tables,batch.data());
            for(size_t i=0;i<requests.size();++i) {
                auto clone=board;auto context=ctx;const auto& r=requests[i];
                apply_placement<Yams1v1>(0,r.placement.column,r.placement.row,r.score,clone,context);
                generate_tensor<Yams1v1>(clone,context,0,*tables,direct.data());
                for(int j=0;j<1356;++j)batch_error=std::max(batch_error,std::abs(double(direct[j])-batch[i*1356+j]));
            }
        }
        output.write(reinterpret_cast<const char*>(y.data()),sizeof(y));++rows;
    }
    if(!input.eof() || input.gcount() || !rows || !output)throw std::runtime_error("invalid file IO");
    if(prefix!=0 || batch_error!=0 || swap_error!=0)throw std::runtime_error("tensor equivalence failed");
    nlohmann::json result={{"rows",rows},{"input_size",1340},{"output_size",1356},{"prefix_error",prefix},{"batch_error",batch_error},{"swap_error",swap_error}};
    std::ofstream meta(stem+".json");meta<<result.dump(2)<<'\n';if(!meta)throw std::runtime_error("metadata write failed");
    std::cout<<result.dump(2)<<'\n';
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
