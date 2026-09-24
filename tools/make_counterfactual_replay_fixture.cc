// Exercise the actual native ring-buffer serializer on audited smoke rows.
#include <fstream>
#include <iostream>
#include <vector>
#include "training/replay_buffer.h"

int main(int argc,char** argv) try {
    if(argc!=4)throw std::runtime_error("usage: fixture INPUT_BUFFER OUTPUT_BUFFER CAPACITY");
    static_assert(sizeof(TrainingSample)==5368);
    std::ifstream in(argv[1],std::ios::binary);uint32_t header[6]{};
    in.read(reinterpret_cast<char*>(header),sizeof(header));
    if(!in || header[0]!=0x52504c42 || header[1]!=1 || header[3]>16384)
        throw std::runtime_error("unexpected smoke replay");
    std::vector<TrainingSample> samples(header[3]);
    in.read(reinterpret_cast<char*>(samples.data()),samples.size()*sizeof(TrainingSample));
    if(!in)throw std::runtime_error("truncated smoke replay");
    ReplayBuffer replay(std::stoi(argv[3]));
    replay.add_batch(samples.data(),static_cast<int>(samples.size()));replay.save(argv[2]);
    std::cout<<"Saved "<<replay.size()<<" retained rows from "<<samples.size()<<" native inserts.\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
