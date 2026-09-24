// Read-only baseline V2 tensor export for experimental-prefix comparisons.
#include <array>
#include <fstream>
#include <memory>
#include <stdexcept>
#include "engine/tensor.h"
#include "solver/precomputed_tables.h"
#include "tools/dp_risk_from_tensor_1v1.h"
int main(int argc,char**argv){
    if(argc!=3)throw std::runtime_error("usage: export_original_v2_prefix INPUT986 OUTPUT1010");
    static_assert(Yams1v1::kTensorSize==1010);
    auto t=std::make_unique<PrecomputedTables>();init_precomputed_tables(*t);
    std::ifstream in(argv[1],std::ios::binary);std::ofstream out(argv[2],std::ios::binary);
    std::array<float,986>x;std::array<float,1010>y;size_t rows=0;
    while(in.read(reinterpret_cast<char*>(x.data()),sizeof(x))){
        auto b=dp_risk::board_from_v1(x.data());GameContextT<Yams1v1>c{};rebuild_context_from_board<Yams1v1>(b,c);
        generate_tensor<Yams1v1>(b,c,0,*t,y.data());out.write(reinterpret_cast<char*>(y.data()),sizeof(y));++rows;
    }
    if(!in.eof()||in.gcount()||!rows||!out)throw std::runtime_error("invalid IO");
}
