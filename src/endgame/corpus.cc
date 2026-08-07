#include "endgame/corpus.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <map>
#include <set>
#include <unordered_map>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "endgame/decided_bound.h"
#include "engine/constants.h"
#include "engine/game_traits.h"

namespace endgame {
namespace {

constexpr std::array<uint8_t, 8> kMagic = {'E', 'Y', 'D', 'B', '1', 'V', '1', 0};
constexpr uint64_t kEncodedHeaderBytes = 31;
constexpr uint64_t kEncodedRecordBytes = 199;
constexpr uint64_t kFnvOffset = UINT64_C(14695981039346656037);
constexpr uint64_t kFnvPrime = UINT64_C(1099511628211);

class HashWriter {
public:
    void byte(uint8_t v) {
        hash_ ^= v;
        hash_ *= kFnvPrime;
    }

    template <typename T>
    void little(T value) {
        static_assert(std::is_integral_v<T> || std::is_enum_v<T>);
        using Raw = typename std::conditional_t<
            std::is_enum_v<T>, std::underlying_type<T>, std::type_identity<T>>::type;
        using U = std::make_unsigned_t<Raw>;
        U u = static_cast<U>(value);
        for (size_t i = 0; i < sizeof(U); ++i) {
            byte(static_cast<uint8_t>((u >> (8 * i)) & 0xffu));
        }
    }

    uint64_t value() const { return hash_; }

private:
    uint64_t hash_ = kFnvOffset;
};

class BinaryWriter {
public:
    explicit BinaryWriter(const std::filesystem::path& path)
        : out_(path, std::ios::binary | std::ios::trunc) {
        if (!out_) throw std::runtime_error("cannot create corpus shard: " + path.string());
    }

    void byte(uint8_t v) { out_.put(static_cast<char>(v)); }

    void bytes(const uint8_t* data, size_t n) {
        out_.write(reinterpret_cast<const char*>(data),
                   static_cast<std::streamsize>(n));
    }

    template <typename T>
    void little(T value) {
        static_assert(std::is_integral_v<T> || std::is_enum_v<T>);
        using Raw = typename std::conditional_t<
            std::is_enum_v<T>, std::underlying_type<T>, std::type_identity<T>>::type;
        using U = std::make_unsigned_t<Raw>;
        U u = static_cast<U>(value);
        for (size_t i = 0; i < sizeof(U); ++i) {
            byte(static_cast<uint8_t>((u >> (8 * i)) & 0xffu));
        }
    }

    void floating(double value) { little(std::bit_cast<uint64_t>(value)); }

    void finish() {
        out_.flush();
        if (!out_) throw std::runtime_error("failed writing corpus shard");
    }

private:
    std::ofstream out_;
};

class BinaryReader {
public:
    explicit BinaryReader(const std::string& path)
        : path_(path), in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("cannot open corpus shard: " + path);
    }

    uint8_t byte() {
        const int c = in_.get();
        if (c == std::char_traits<char>::eof()) truncated();
        return static_cast<uint8_t>(c);
    }

    template <typename T>
    T little() {
        static_assert(std::is_integral_v<T> || std::is_enum_v<T>);
        using Raw = typename std::conditional_t<
            std::is_enum_v<T>, std::underlying_type<T>, std::type_identity<T>>::type;
        using U = std::make_unsigned_t<Raw>;
        U u = 0;
        for (size_t i = 0; i < sizeof(U); ++i) {
            u |= static_cast<U>(byte()) << (8 * i);
        }
        return static_cast<T>(static_cast<Raw>(u));
    }

    double floating() { return std::bit_cast<double>(little<uint64_t>()); }

    bool at_eof() { return in_.peek() == std::char_traits<char>::eof(); }

private:
    [[noreturn]] void truncated() const {
        throw std::runtime_error("truncated corpus shard: " + path_);
    }

    std::string path_;
    std::ifstream in_;
};

template <typename Sink>
void encode_board(Sink& sink, const BoardState& board) {
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) {
                sink.template little<int8_t>(board.cells[p][c][r]);
            }
        }
    }
    for (int c = 0; c < kNumColumns; ++c) {
        sink.template little<int8_t>(board.coefficients[c]);
    }
    sink.template little<int8_t>(board.current_player);
    sink.template little<uint16_t>(board.cells_filled);
}

BoardState decode_board(BinaryReader& reader) {
    BoardState board{};
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) {
                board.cells[p][c][r] = reader.little<int8_t>();
            }
        }
    }
    for (int c = 0; c < kNumColumns; ++c) {
        board.coefficients[c] = reader.little<int8_t>();
    }
    board.current_player = reader.little<int8_t>();
    board.cells_filled = reader.little<uint16_t>();
    return board;
}

template <typename Sink>
void encode_record(Sink& sink, const CorpusRecord& record,
                   bool include_provenance) {
    encode_board(sink, record.board);
    sink.template little<int8_t>(record.perspective_player);
    sink.template little<uint16_t>(record.horizon);
    if constexpr (std::is_same_v<Sink, BinaryWriter>) {
        if (include_provenance) sink.floating(record.target);
    } else {
        if (include_provenance) sink.template little<uint64_t>(
            std::bit_cast<uint64_t>(record.target));
    }
    if (!include_provenance) return;
    sink.template little<TargetKind>(record.target_kind);
    sink.template little<uint64_t>(record.origin_game_id);
    sink.template little<uint64_t>(record.root_id);
    sink.template little<OriginKind>(record.origin_kind);
    sink.template little<uint8_t>(record.has_request ? 1 : 0);
    sink.template little<int8_t>(record.request_column);
    sink.template little<int8_t>(record.request_row);
    sink.template little<int8_t>(record.request_score);
    sink.template little<CorpusSplit>(record.split);
}

CorpusRecord decode_record(BinaryReader& reader) {
    CorpusRecord record;
    record.board = decode_board(reader);
    record.perspective_player = reader.little<int8_t>();
    record.horizon = reader.little<uint16_t>();
    record.target = reader.floating();
    record.target_kind = reader.little<TargetKind>();
    record.origin_game_id = reader.little<uint64_t>();
    record.root_id = reader.little<uint64_t>();
    record.origin_kind = reader.little<OriginKind>();
    const uint8_t has_request = reader.little<uint8_t>();
    if (has_request > 1) {
        throw std::runtime_error("invalid corpus request-present flag");
    }
    record.has_request = has_request != 0;
    record.request_column = reader.little<int8_t>();
    record.request_row = reader.little<int8_t>();
    record.request_score = reader.little<int8_t>();
    record.split = reader.little<CorpusSplit>();
    return record;
}

void check_board(const BoardState& board) {
    if (board.current_player < 0 || board.current_player >= Yams1v1::kNumPlayers) {
        throw std::runtime_error("corpus board has invalid current_player");
    }
    if (board.cells_filled > Yams1v1::kTotalCells) {
        throw std::runtime_error("corpus board has invalid cells_filled");
    }
    uint16_t filled = 0;
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) {
                const int v = board.cells[p][c][r];
                if (v < kCellEmpty || v > 100) {
                    throw std::runtime_error("corpus board has invalid cell value");
                }
                if (v != kCellEmpty) ++filled;
            }
        }
    }
    if (filled != board.cells_filled) {
        throw std::runtime_error("corpus board cells_filled does not match cells");
    }
    std::array<int8_t, kNumColumns> coefficients{};
    for (int c = 0; c < kNumColumns; ++c) coefficients[c] = board.coefficients[c];
    std::sort(coefficients.begin(), coefficients.end());
    constexpr std::array<int8_t, kNumColumns> expected = {8, 10, 12, 14, 16, 18};
    if (coefficients != expected) {
        throw std::runtime_error("corpus board coefficients are not a valid permutation");
    }
}

bool valid_enum(TargetKind kind) {
    return kind == TargetKind::kExact || kind == TargetKind::kPreserveBaseline ||
           kind == TargetKind::kBackedUp;
}
bool valid_enum(OriginKind kind) {
    return kind == OriginKind::kOnPolicyRoot ||
           kind == OriginKind::kImmediateCounterfactual ||
           kind == OriginKind::kPreservation;
}
bool valid_enum(CorpusSplit split) {
    return split == CorpusSplit::kTrain || split == CorpusSplit::kValidation;
}

}  // namespace

void validate_corpus_record(const CorpusRecord& record,
                            const CorpusShardMetadata& metadata) {
    check_board(record.board);
    if (record.perspective_player < 0 ||
        record.perspective_player >= Yams1v1::kNumPlayers) {
        throw std::runtime_error("corpus record has invalid perspective_player");
    }
    const uint16_t expected_horizon = static_cast<uint16_t>(
        Yams1v1::kTotalCells - record.board.cells_filled);
    if (record.horizon != expected_horizon) {
        throw std::runtime_error("corpus record horizon does not match board");
    }
    if (record.horizon == 0) {
        if (record.board.current_player != record.perspective_player) {
            throw std::runtime_error(
                "terminal afterstate must retain the placing-player perspective");
        }
    } else if (record.board.current_player == record.perspective_player) {
        throw std::runtime_error(
            "non-terminal afterstate perspective must be the previous player");
    }
    if (!std::isfinite(record.target) || record.target < 0.0 || record.target > 1.0) {
        throw std::runtime_error("corpus record target is outside [0,1]");
    }
    if (!valid_enum(record.target_kind) || !valid_enum(record.origin_kind) ||
        !valid_enum(record.split)) {
        throw std::runtime_error("corpus record has invalid enum value");
    }
    if (is_shell_target(record.target_kind)) {
        if (record.horizon > metadata.max_exact_horizon) {
            throw std::runtime_error("exact corpus record exceeds max horizon");
        }
        if (record.origin_kind == OriginKind::kPreservation) {
            throw std::runtime_error("exact record cannot have preservation origin");
        }
        if (record.origin_kind == OriginKind::kOnPolicyRoot &&
            record.horizon == 0) {
            throw std::runtime_error("on-policy exact roots must be live positions");
        }
        if (record.origin_kind == OriginKind::kImmediateCounterfactual &&
            record.horizon >= metadata.max_exact_horizon) {
            throw std::runtime_error(
                "counterfactual record must be one shell below an exact root");
        }
    } else {
        if (record.horizon <= metadata.max_exact_horizon) {
            throw std::runtime_error("preservation record is inside exact horizon");
        }
        if (record.origin_kind != OriginKind::kPreservation) {
            throw std::runtime_error("baseline target must have preservation origin");
        }
    }
    if (record.horizon == 0 && record.board.cells_filled != Yams1v1::kTotalCells) {
        throw std::runtime_error("D_0 record is not terminal");
    }
    if (record.origin_kind == OriginKind::kImmediateCounterfactual) {
        if (!record.has_request) {
            throw std::runtime_error("counterfactual record is missing request metadata");
        }
    } else if (record.has_request) {
        throw std::runtime_error("non-counterfactual record unexpectedly has a request");
    }
    if (record.has_request) {
        if (record.request_column < 0 || record.request_column >= kNumColumns ||
            record.request_row < 0 || record.request_row >= kNumRows ||
            record.request_score < 0 || record.request_score > 100) {
            throw std::runtime_error("corpus record has invalid request metadata");
        }
    }
}

void write_corpus_shard(const std::string& path,
                        const CorpusShardMetadata& metadata,
                        const std::vector<CorpusRecord>& records) {
    if (metadata.schema_version != kCorpusSchemaVersion ||
        metadata.game_variant != kCorpusGameVariant1v1 ||
        metadata.scoring_format_version != kScoringFormatVersion ||
        metadata.max_exact_horizon >= Yams1v1::kTotalCells) {
        throw std::runtime_error("unsupported corpus metadata for write");
    }
    for (const CorpusRecord& record : records) {
        validate_corpus_record(record, metadata);
    }

    const std::filesystem::path final_path(path);
    if (!final_path.parent_path().empty()) {
        std::filesystem::create_directories(final_path.parent_path());
    }
    const std::filesystem::path temp_path = final_path.string() + ".tmp";
    BinaryWriter writer(temp_path);
    writer.bytes(kMagic.data(), kMagic.size());
    writer.little<uint32_t>(metadata.schema_version);
    writer.little<uint32_t>(metadata.game_variant);
    writer.little<uint32_t>(metadata.scoring_format_version);
    writer.little<uint8_t>(metadata.lucky_yams ? 1 : 0);
    writer.little<uint16_t>(metadata.max_exact_horizon);
    writer.little<uint64_t>(records.size());
    for (const CorpusRecord& record : records) {
        encode_record(writer, record, true);
    }
    writer.finish();
    std::filesystem::rename(temp_path, final_path);
}

CorpusShard read_corpus_shard(const std::string& path,
                              const CorpusReadRequirements& requirements) {
    BinaryReader reader(path);
    for (const uint8_t expected : kMagic) {
        if (reader.byte() != expected) {
            throw std::runtime_error("invalid corpus magic: " + path);
        }
    }

    CorpusShard shard;
    shard.metadata.schema_version = reader.little<uint32_t>();
    shard.metadata.game_variant = reader.little<uint32_t>();
    shard.metadata.scoring_format_version = reader.little<uint32_t>();
    const uint8_t lucky = reader.little<uint8_t>();
    if (lucky > 1) throw std::runtime_error("invalid Lucky Yams corpus flag");
    shard.metadata.lucky_yams = lucky != 0;
    shard.metadata.max_exact_horizon = reader.little<uint16_t>();
    const uint64_t count = reader.little<uint64_t>();

    if (shard.metadata.schema_version != kCorpusSchemaVersion) {
        throw std::runtime_error("unsupported corpus schema version");
    }
    if (shard.metadata.game_variant != kCorpusGameVariant1v1) {
        throw std::runtime_error("unsupported corpus game variant");
    }
    if (shard.metadata.scoring_format_version != kScoringFormatVersion) {
        throw std::runtime_error("unsupported corpus scoring format version");
    }
    if (shard.metadata.max_exact_horizon >= Yams1v1::kTotalCells) {
        throw std::runtime_error("invalid corpus maximum exact horizon");
    }
    if (requirements.game_variant &&
        shard.metadata.game_variant != *requirements.game_variant) {
        throw std::runtime_error("corpus game variant does not match manifest");
    }
    if (requirements.scoring_format_version &&
        shard.metadata.scoring_format_version != *requirements.scoring_format_version) {
        throw std::runtime_error("corpus scoring version does not match manifest");
    }
    if (requirements.lucky_yams &&
        shard.metadata.lucky_yams != *requirements.lucky_yams) {
        throw std::runtime_error("corpus Lucky Yams rule does not match manifest");
    }
    if (requirements.max_exact_horizon &&
        shard.metadata.max_exact_horizon != *requirements.max_exact_horizon) {
        throw std::runtime_error("corpus max horizon does not match manifest");
    }
    if (count > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        count > (std::numeric_limits<uint64_t>::max() - kEncodedHeaderBytes) /
                    kEncodedRecordBytes) {
        throw std::runtime_error("corpus record count is unreasonable");
    }
    std::error_code size_error;
    const uint64_t file_bytes = std::filesystem::file_size(path, size_error);
    if (size_error || file_bytes !=
                          kEncodedHeaderBytes + count * kEncodedRecordBytes) {
        throw std::runtime_error(
            "corpus shard size does not match encoded record count: " + path);
    }

    shard.records.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        CorpusRecord record = decode_record(reader);
        validate_corpus_record(record, shard.metadata);
        shard.records.push_back(std::move(record));
    }
    if (!reader.at_eof()) {
        throw std::runtime_error("corpus shard has trailing bytes: " + path);
    }
    return shard;
}

bool corpus_record_is_decided(const CorpusRecord& record) {
    return endgame_decided_bound<Yams1v1>(record.board) !=
           EndgameDecision::kUndecided;
}

size_t corpus_deduplicate(std::vector<CorpusRecord>& records,
                          const CorpusShardMetadata& metadata) {
    std::unordered_map<uint64_t, size_t> keeper;
    keeper.reserve(records.size() * 2);
    for (size_t i = 0; i < records.size(); ++i) {
        const uint64_t key = canonical_afterstate_hash(records[i], metadata);
        const auto [it, inserted] = keeper.emplace(key, i);
        if (inserted) continue;
        const bool have_counterfactual =
            records[it->second].origin_kind ==
            OriginKind::kImmediateCounterfactual;
        const bool candidate_counterfactual =
            records[i].origin_kind == OriginKind::kImmediateCounterfactual;
        if (!have_counterfactual && candidate_counterfactual) it->second = i;
    }
    if (keeper.size() == records.size()) return 0;

    std::vector<bool> keep(records.size(), false);
    for (const auto& [key, index] : keeper) {
        (void)key;
        keep[index] = true;
    }
    const size_t removed = records.size() - keeper.size();
    size_t out = 0;
    for (size_t i = 0; i < records.size(); ++i) {
        if (!keep[i]) continue;
        if (out != i) records[out] = std::move(records[i]);
        ++out;
    }
    records.resize(out);
    return removed;
}

std::vector<ShellBalance> corpus_balance_decidedness(
    std::vector<CorpusRecord>& records, double target_undecided_fraction) {
    std::vector<ShellBalance> report;
    if (!(target_undecided_fraction > 0.0)) return report;
    if (target_undecided_fraction >= 1.0) {
        throw std::runtime_error(
            "target undecided fraction must be below 1: some decided records "
            "must remain as anchors");
    }

    // Index positions per shell in the caller's order so the stride is stable.
    std::map<uint16_t, std::vector<size_t>> decided_by_shell;
    std::map<uint16_t, size_t> undecided_by_shell;
    for (size_t i = 0; i < records.size(); ++i) {
        const CorpusRecord& record = records[i];
        // Backed-up records sit in the shells and are balanced with them.
        if (!is_shell_target(record.target_kind)) continue;
        if (corpus_record_is_decided(record)) {
            decided_by_shell[record.horizon].push_back(i);
        } else {
            ++undecided_by_shell[record.horizon];
        }
    }

    std::vector<bool> drop(records.size(), false);
    std::set<uint16_t> shells;
    for (const auto& [horizon, unused] : decided_by_shell) {
        (void)unused;
        shells.insert(horizon);
    }
    for (const auto& [horizon, unused] : undecided_by_shell) {
        (void)unused;
        shells.insert(horizon);
    }

    for (const uint16_t horizon : shells) {
        ShellBalance balance;
        balance.horizon = horizon;
        const auto undecided_it = undecided_by_shell.find(horizon);
        balance.undecided =
            undecided_it == undecided_by_shell.end() ? 0 : undecided_it->second;
        const auto decided_it = decided_by_shell.find(horizon);
        const std::vector<size_t> empty;
        const std::vector<size_t>& decided =
            decided_it == decided_by_shell.end() ? empty : decided_it->second;
        balance.decided_before = decided.size();

        // undecided / (undecided + decided) == target  =>
        // decided == undecided * (1 - target) / target
        const double allowance = static_cast<double>(balance.undecided) *
                                 (1.0 - target_undecided_fraction) /
                                 target_undecided_fraction;
        const size_t keep = std::min<size_t>(
            decided.size(), static_cast<size_t>(std::floor(allowance)));
        balance.decided_kept = keep;
        report.push_back(balance);
        if (keep == decided.size()) continue;

        std::vector<bool> keep_flag(decided.size(), false);
        for (size_t k = 0; k < keep; ++k) {
            keep_flag[(k * decided.size()) / keep] = true;
        }
        for (size_t k = 0; k < decided.size(); ++k) {
            if (!keep_flag[k]) drop[decided[k]] = true;
        }
    }

    size_t out = 0;
    for (size_t i = 0; i < records.size(); ++i) {
        if (drop[i]) continue;
        if (out != i) records[out] = std::move(records[i]);
        ++out;
    }
    records.resize(out);
    return report;
}

uint64_t canonical_afterstate_hash(const CorpusRecord& record,
                                   const CorpusShardMetadata& metadata) {
    HashWriter hash;
    hash.little<uint32_t>(metadata.game_variant);
    hash.little<uint32_t>(metadata.scoring_format_version);
    hash.little<uint8_t>(metadata.lucky_yams ? 1 : 0);
    encode_record(hash, record, false);
    return hash.value();
}

uint64_t corpus_record_hash(const CorpusRecord& record,
                            const CorpusShardMetadata& metadata) {
    HashWriter hash;
    hash.little<uint32_t>(metadata.schema_version);
    hash.little<uint32_t>(metadata.game_variant);
    hash.little<uint32_t>(metadata.scoring_format_version);
    hash.little<uint8_t>(metadata.lucky_yams ? 1 : 0);
    hash.little<uint16_t>(metadata.max_exact_horizon);
    encode_record(hash, record, true);
    return hash.value();
}

uint64_t corpus_records_hash(const std::vector<CorpusRecord>& records,
                             const CorpusShardMetadata& metadata) {
    HashWriter hash;
    hash.little<uint64_t>(records.size());
    for (const CorpusRecord& record : records) {
        hash.little<uint64_t>(corpus_record_hash(record, metadata));
    }
    return hash.value();
}

const char* to_string(TargetKind kind) {
    switch (kind) {
    case TargetKind::kExact: return "exact";
    case TargetKind::kPreserveBaseline: return "preserve_baseline";
    case TargetKind::kBackedUp: return "backed_up";
    }
    return "unknown";
}

const char* to_string(OriginKind kind) {
    switch (kind) {
    case OriginKind::kOnPolicyRoot: return "on_policy_root";
    case OriginKind::kImmediateCounterfactual: return "immediate_counterfactual";
    case OriginKind::kPreservation: return "preservation";
    }
    return "unknown";
}

const char* to_string(CorpusSplit split) {
    switch (split) {
    case CorpusSplit::kTrain: return "train";
    case CorpusSplit::kValidation: return "validation";
    }
    return "unknown";
}

}  // namespace endgame
