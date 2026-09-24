#pragma once
#include <cstdint>

namespace training_random {
enum class Stream : uint64_t { Game=0x47414d45ULL, Replay=0x5245504cULL, Opponent=0x4f50504fULL };
// SplitMix64 finalizer. For a fixed root/domain, distinct indices map to
// distinct 64-bit seeds. Domains separate the uses of the experiment seed.
inline uint64_t mix(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}
inline uint64_t derive(uint64_t root,Stream stream,uint64_t index=0) {
    return mix(mix(root ^ static_cast<uint64_t>(stream)) + index);
}
} // namespace training_random
