#pragma once

#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace endgame_tool {

using Json = nlohmann::ordered_json;

inline constexpr int kManifestSchemaVersion = 1;

// Raw pool batches written by endgame_exact_gen --pool-out and merged by
// endgame_corpus_prep. Separate from the corpus schema because a pool is a
// different artifact: unfiltered, unbalanced, both splits in one shard.
inline constexpr int kPoolSchemaVersion = 1;

inline std::string normalize_checkpoint_stem(std::string path) {
    constexpr const char* suffix = ".model";
    if (path.size() >= 6 && path.compare(path.size() - 6, 6, suffix) == 0) {
        path.resize(path.size() - 6);
    }
    return path;
}

inline std::string hex_u64(uint64_t value) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << value;
    return out.str();
}

inline uint64_t fnv1a_bytes(const char* data, size_t size) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        hash ^= static_cast<uint8_t>(data[i]);
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

inline std::string file_hash(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot hash file: " + path.string());
    uint64_t hash = UINT64_C(14695981039346656037);
    std::array<char, 1 << 16> buffer{};
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = in.gcount();
        for (std::streamsize i = 0; i < got; ++i) {
            hash ^= static_cast<uint8_t>(buffer[static_cast<size_t>(i)]);
            hash *= UINT64_C(1099511628211);
        }
    }
    if (!in.eof()) throw std::runtime_error("failed while hashing file: " + path.string());
    return hex_u64(hash);
}

inline Json load_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open JSON file: " + path.string());
    Json value;
    in >> value;
    return value;
}

inline void write_json_atomic(const std::filesystem::path& path, const Json& value) {
    if (!path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::filesystem::path temp = path.string() + ".tmp";
    {
        std::ofstream out(temp, std::ios::trunc);
        if (!out) throw std::runtime_error("cannot create JSON file: " + temp.string());
        out << value.dump(2) << '\n';
        out.flush();
        if (!out) throw std::runtime_error("failed writing JSON file: " + temp.string());
    }
    std::filesystem::rename(temp, path);
}

inline std::optional<std::string> capture_command(const char* command) {
    std::array<char, 512> buffer{};
    std::string output;
    FILE* pipe = ::popen(command, "r");
    if (pipe == nullptr) return std::nullopt;
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) {
        output.append(buffer.data());
    }
    const int status = ::pclose(pipe);
    if (status != 0) return std::nullopt;
    while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) {
        output.pop_back();
    }
    return output;
}

inline Json git_identity() {
    Json result;
    const auto commit = capture_command("git rev-parse HEAD 2>/dev/null");
    const auto status = capture_command("git status --porcelain --untracked-files=normal 2>/dev/null");
    result["commit"] = commit.value_or("unknown");
    result["dirty"] = !status.has_value() || !status->empty();
    return result;
}

inline uint64_t stable_split_hash(uint64_t split_seed, uint64_t game_id) {
    uint64_t x = split_seed ^ (game_id + UINT64_C(0x9e3779b97f4a7c15) +
                               (split_seed << 6) + (split_seed >> 2));
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    return x;
}

inline void require_manifest_base(const Json& manifest) {
    if (manifest.value("schema_version", 0) != kManifestSchemaVersion) {
        throw std::runtime_error("unsupported endgame manifest schema");
    }
    if (manifest.value("game_variant", 0) != 1) {
        throw std::runtime_error("endgame pilot supports only Yams1v1");
    }
    if (!manifest.contains("baseline") || !manifest.contains("corpus")) {
        throw std::runtime_error("endgame manifest is missing baseline/corpus identity");
    }
}

}  // namespace endgame_tool
