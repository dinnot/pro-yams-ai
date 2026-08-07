#include <gtest/gtest.h>

#include <bit>
#include <cstdint>
#include <filesystem>
#include <algorithm>
#include <map>
#include <fstream>
#include <string>
#include <vector>

#include "endgame/corpus.h"
#include "engine/constants.h"
#include "engine/game_traits.h"

namespace {

class TempShard {
public:
    TempShard() {
        static uint64_t serial = 0;
        path = std::filesystem::temp_directory_path() /
               ("pro_yams_exactdb_test_" + std::to_string(++serial) + ".exactdb");
    }
    ~TempShard() {
        std::error_code error;
        std::filesystem::remove(path, error);
        std::filesystem::remove(path.string() + ".tmp", error);
    }
    std::filesystem::path path;
};

BoardState board_with_horizon(int horizon) {
    BoardState board{};
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) board.cells[p][c][r] = 0;
        }
    }
    for (int c = 0; c < kNumColumns; ++c) board.coefficients[c] = kCoefficients[c];
    board.current_player = 1;
    board.cells_filled = Yams1v1::kTotalCells;
    for (int i = 0; i < horizon; ++i) {
        const int p = i % Yams1v1::kNumPlayers;
        const int cell = i / Yams1v1::kNumPlayers;
        board.cells[p][cell / kNumRows][cell % kNumRows] = kCellEmpty;
        --board.cells_filled;
    }
    return board;
}

endgame::CorpusRecord exact_record(int horizon, double target) {
    endgame::CorpusRecord record;
    record.board = board_with_horizon(horizon);
    record.perspective_player = 0;
    record.horizon = static_cast<uint16_t>(horizon);
    record.target = target;
    record.target_kind = endgame::TargetKind::kExact;
    record.origin_game_id = 7;
    record.root_id = 700 + static_cast<uint64_t>(horizon);
    record.origin_kind = endgame::OriginKind::kOnPolicyRoot;
    record.split = endgame::CorpusSplit::kTrain;
    return record;
}

void expect_record_equal(const endgame::CorpusRecord& actual,
                         const endgame::CorpusRecord& expected) {
    for (int p = 0; p < Yams1v1::kNumPlayers; ++p) {
        for (int c = 0; c < kNumColumns; ++c) {
            for (int r = 0; r < kNumRows; ++r) {
                EXPECT_EQ(actual.board.cells[p][c][r],
                          expected.board.cells[p][c][r]);
            }
        }
    }
    for (int c = 0; c < kNumColumns; ++c) {
        EXPECT_EQ(actual.board.coefficients[c], expected.board.coefficients[c]);
    }
    EXPECT_EQ(actual.board.current_player, expected.board.current_player);
    EXPECT_EQ(actual.board.cells_filled, expected.board.cells_filled);
    EXPECT_EQ(actual.perspective_player, expected.perspective_player);
    EXPECT_EQ(actual.horizon, expected.horizon);
    EXPECT_EQ(std::bit_cast<uint64_t>(actual.target),
              std::bit_cast<uint64_t>(expected.target));
    EXPECT_EQ(actual.target_kind, expected.target_kind);
    EXPECT_EQ(actual.origin_game_id, expected.origin_game_id);
    EXPECT_EQ(actual.root_id, expected.root_id);
    EXPECT_EQ(actual.origin_kind, expected.origin_kind);
    EXPECT_EQ(actual.has_request, expected.has_request);
    EXPECT_EQ(actual.request_column, expected.request_column);
    EXPECT_EQ(actual.request_row, expected.request_row);
    EXPECT_EQ(actual.request_score, expected.request_score);
    EXPECT_EQ(actual.split, expected.split);
}

TEST(EndgameCorpusTest, RoundTripPreservesFieldsAndTargetBits) {
    endgame::CorpusShardMetadata metadata;
    metadata.lucky_yams = true;
    metadata.max_exact_horizon = 2;
    auto root = exact_record(2, 0.1234567890123456);
    auto sibling = exact_record(1, 0.75);
    sibling.root_id = root.root_id;
    sibling.origin_kind = endgame::OriginKind::kImmediateCounterfactual;
    sibling.has_request = true;
    sibling.request_column = kColFree;
    sibling.request_row = kRowY;
    sibling.request_score = 100;
    std::vector<endgame::CorpusRecord> records{root, sibling};

    TempShard shard;
    endgame::write_corpus_shard(shard.path.string(), metadata, records);
    const endgame::CorpusShard loaded = endgame::read_corpus_shard(
        shard.path.string(), {.game_variant = endgame::kCorpusGameVariant1v1,
                              .scoring_format_version = endgame::kScoringFormatVersion,
                              .lucky_yams = true,
                              .max_exact_horizon = 2});

    ASSERT_EQ(loaded.records.size(), 2u);
    expect_record_equal(loaded.records[0], root);
    expect_record_equal(loaded.records[1], sibling);
    EXPECT_EQ(endgame::corpus_records_hash(loaded.records, loaded.metadata),
              endgame::corpus_records_hash(records, metadata));
}

TEST(EndgameCorpusTest, RejectsBadMagicAndRulesMismatch) {
    endgame::CorpusShardMetadata metadata;
    metadata.max_exact_horizon = 1;
    TempShard shard;
    endgame::write_corpus_shard(shard.path.string(), metadata,
                                {exact_record(1, 0.5)});

    EXPECT_THROW(endgame::read_corpus_shard(
                     shard.path.string(), {.lucky_yams = false}),
                 std::runtime_error);

    std::fstream file(shard.path, std::ios::binary | std::ios::in | std::ios::out);
    ASSERT_TRUE(file.good());
    const char bad = 'X';
    file.write(&bad, 1);
    file.close();
    EXPECT_THROW(endgame::read_corpus_shard(shard.path.string()),
                 std::runtime_error);
}

TEST(EndgameCorpusTest, EnforcesHorizonKindOriginAndCoefficientInvariants) {
    endgame::CorpusShardMetadata metadata;
    metadata.max_exact_horizon = 2;

    auto wrong_horizon = exact_record(1, 0.5);
    wrong_horizon.horizon = 2;
    EXPECT_THROW(endgame::validate_corpus_record(wrong_horizon, metadata),
                 std::runtime_error);

    auto preservation = exact_record(3, 0.4);
    preservation.target_kind = endgame::TargetKind::kPreserveBaseline;
    preservation.origin_kind = endgame::OriginKind::kPreservation;
    EXPECT_NO_THROW(endgame::validate_corpus_record(preservation, metadata));
    preservation.origin_kind = endgame::OriginKind::kOnPolicyRoot;
    EXPECT_THROW(endgame::validate_corpus_record(preservation, metadata),
                 std::runtime_error);

    auto bad_coefficients = exact_record(1, 0.5);
    bad_coefficients.board.coefficients[0] = bad_coefficients.board.coefficients[1];
    EXPECT_THROW(endgame::validate_corpus_record(bad_coefficients, metadata),
                 std::runtime_error);
}

TEST(EndgameCorpusTest, EnforcesAfterstatePerspectiveAndShellTopology) {
    endgame::CorpusShardMetadata metadata;
    metadata.max_exact_horizon = 2;

    auto nonterminal = exact_record(2, 0.5);
    nonterminal.perspective_player = nonterminal.board.current_player;
    EXPECT_THROW(endgame::validate_corpus_record(nonterminal, metadata),
                 std::runtime_error);

    auto terminal = exact_record(0, 1.0);
    terminal.origin_kind = endgame::OriginKind::kImmediateCounterfactual;
    terminal.has_request = true;
    terminal.request_column = kColFree;
    terminal.request_row = kRowY;
    terminal.request_score = 50;
    terminal.perspective_player = terminal.board.current_player;
    EXPECT_NO_THROW(endgame::validate_corpus_record(terminal, metadata));
    terminal.perspective_player = 1 - terminal.board.current_player;
    EXPECT_THROW(endgame::validate_corpus_record(terminal, metadata),
                 std::runtime_error);

    auto counter_at_frontier = exact_record(2, 0.5);
    counter_at_frontier.origin_kind =
        endgame::OriginKind::kImmediateCounterfactual;
    counter_at_frontier.has_request = true;
    counter_at_frontier.request_column = kColFree;
    counter_at_frontier.request_row = kRowY;
    counter_at_frontier.request_score = 50;
    EXPECT_THROW(endgame::validate_corpus_record(counter_at_frontier, metadata),
                 std::runtime_error);
}

TEST(EndgameCorpusTest, RejectsCorruptSchemaBooleanLengthAndTrailingBytes) {
    endgame::CorpusShardMetadata metadata;
    metadata.max_exact_horizon = 1;

    const auto write_valid = [&](TempShard& shard) {
        endgame::write_corpus_shard(shard.path.string(), metadata,
                                    {exact_record(1, 0.5)});
    };
    const auto overwrite = [](const std::filesystem::path& path,
                              std::streamoff offset, char value) {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        ASSERT_TRUE(file.good());
        file.seekp(offset);
        file.write(&value, 1);
    };

    TempShard schema;
    write_valid(schema);
    overwrite(schema.path, 8, 2);
    EXPECT_THROW(endgame::read_corpus_shard(schema.path.string()),
                 std::runtime_error);

    TempShard boolean;
    write_valid(boolean);
    overwrite(boolean.path, 31 + 194, 2);
    EXPECT_THROW(endgame::read_corpus_shard(boolean.path.string()),
                 std::runtime_error);

    TempShard scoring;
    write_valid(scoring);
    overwrite(scoring.path, 16, 2);
    EXPECT_THROW(endgame::read_corpus_shard(scoring.path.string()),
                 std::runtime_error);

    TempShard truncated;
    write_valid(truncated);
    std::filesystem::resize_file(
        truncated.path, std::filesystem::file_size(truncated.path) - 1);
    EXPECT_THROW(endgame::read_corpus_shard(truncated.path.string()),
                 std::runtime_error);

    TempShard trailing;
    write_valid(trailing);
    {
        std::ofstream file(trailing.path, std::ios::binary | std::ios::app);
        file.put('x');
    }
    EXPECT_THROW(endgame::read_corpus_shard(trailing.path.string()),
                 std::runtime_error);
}

// Build a record whose winner is or is not already forced, by parking a large
// score for one player in the richest column and leaving `horizon` cells open.
endgame::CorpusRecord shaped_record(int horizon, bool decided, uint64_t game) {
    endgame::CorpusRecord record = exact_record(horizon, decided ? 1.0 : 0.5);
    record.origin_game_id = game;
    record.root_id = game * 1000 + horizon;
    if (decided) {
        // A Yams in the top-coefficient column no remaining cell can answer.
        record.board.cells[record.board.current_player == 0 ? 1 : 0]
                          [kColFree][kRowY] = 100;
        record.target = record.perspective_player ==
                                (record.board.current_player == 0 ? 1 : 0)
                            ? 1.0 : 0.0;
    }
    return record;
}

TEST(EndgameCorpusTest, BalancingHitsTheUndecidedTargetPerShell) {
    std::vector<endgame::CorpusRecord> records;
    // Shell D_2: 10 undecided, 90 decided. Target 0.8 keeps 10/0.8*0.2 = 2.
    for (int i = 0; i < 10; ++i) records.push_back(shaped_record(2, false, 100 + i));
    for (int i = 0; i < 90; ++i) records.push_back(shaped_record(2, true, 200 + i));
    // Shell D_1: 20 undecided, 3 decided — already above target, untouched.
    for (int i = 0; i < 20; ++i) records.push_back(shaped_record(1, false, 300 + i));
    for (int i = 0; i < 3; ++i) records.push_back(shaped_record(1, true, 400 + i));

    ASSERT_EQ(records.size(), 123u);
    const std::vector<endgame::ShellBalance> report =
        endgame::corpus_balance_decidedness(records, 0.8);

    std::map<uint16_t, endgame::ShellBalance> by_shell;
    for (const auto& shell : report) by_shell[shell.horizon] = shell;
    ASSERT_TRUE(by_shell.count(1) && by_shell.count(2));
    EXPECT_EQ(by_shell[2].undecided, 10u);
    EXPECT_EQ(by_shell[2].decided_before, 90u);
    EXPECT_EQ(by_shell[2].decided_kept, 2u);
    // Already richer than the target: nothing is removed to reach it.
    EXPECT_EQ(by_shell[1].undecided, 20u);
    EXPECT_EQ(by_shell[1].decided_kept, 3u);
    EXPECT_EQ(records.size(), 10u + 2u + 20u + 3u);

    for (const auto& record : records) {
        EXPECT_EQ(record.target_kind, endgame::TargetKind::kExact);
    }
}

TEST(EndgameCorpusTest, BalancingIsDeterministicAndSparesPreservation) {
    const auto build = [] {
        std::vector<endgame::CorpusRecord> records;
        for (int i = 0; i < 6; ++i) records.push_back(shaped_record(2, false, 10 + i));
        for (int i = 0; i < 40; ++i) records.push_back(shaped_record(2, true, 50 + i));
        // Preservation records sit outside the exact frontier and must survive.
        for (int i = 0; i < 5; ++i) {
            endgame::CorpusRecord keep = shaped_record(9, true, 900 + i);
            keep.target_kind = endgame::TargetKind::kPreserveBaseline;
            keep.origin_kind = endgame::OriginKind::kPreservation;
            keep.target = 0.42;
            records.push_back(keep);
        }
        return records;
    };
    std::vector<endgame::CorpusRecord> first = build();
    std::vector<endgame::CorpusRecord> second = build();
    endgame::corpus_balance_decidedness(first, 0.85);
    endgame::corpus_balance_decidedness(second, 0.85);

    ASSERT_EQ(first.size(), second.size());
    endgame::CorpusShardMetadata metadata;
    metadata.max_exact_horizon = 2;
    EXPECT_EQ(endgame::corpus_records_hash(first, metadata),
              endgame::corpus_records_hash(second, metadata));

    size_t preserved = 0;
    for (const auto& record : first) {
        if (record.target_kind == endgame::TargetKind::kPreserveBaseline) ++preserved;
    }
    EXPECT_EQ(preserved, 5u);

    // A fraction of 0 disables trimming entirely.
    std::vector<endgame::CorpusRecord> untouched = build();
    EXPECT_TRUE(endgame::corpus_balance_decidedness(untouched, 0.0).empty());
    EXPECT_EQ(untouched.size(), 51u);
    // 1.0 would demand zero anchors, which is rejected rather than silently applied.
    std::vector<endgame::CorpusRecord> invalid = build();
    EXPECT_THROW(endgame::corpus_balance_decidedness(invalid, 1.0), std::runtime_error);
}

TEST(EndgameCorpusTest, DeduplicationKeepsTheCounterfactualCopy) {
    endgame::CorpusShardMetadata metadata;
    metadata.max_exact_horizon = 3;

    // The systematic duplicate: the same afterstate emitted once as the
    // on-policy root of shell h and once as a child of the shell h+1 root.
    endgame::CorpusRecord root = exact_record(2, 0.75);
    root.root_id = 502;
    endgame::CorpusRecord sibling = root;
    sibling.root_id = 503;  // belongs to the parent root's group
    sibling.origin_kind = endgame::OriginKind::kImmediateCounterfactual;
    sibling.has_request = true;
    sibling.request_column = kColFree;
    sibling.request_row = kRowY;
    sibling.request_score = 100;
    // A genuinely different position must survive untouched.
    endgame::CorpusRecord other = exact_record(3, 0.25);
    other.root_id = 601;

    ASSERT_EQ(endgame::canonical_afterstate_hash(root, metadata),
              endgame::canonical_afterstate_hash(sibling, metadata));
    ASSERT_NE(endgame::canonical_afterstate_hash(root, metadata),
              endgame::canonical_afterstate_hash(other, metadata));

    // Order must not matter: the counterfactual is kept either way.
    for (const bool root_first : {true, false}) {
        std::vector<endgame::CorpusRecord> records;
        if (root_first) { records = {root, sibling, other}; }
        else            { records = {sibling, root, other}; }
        EXPECT_EQ(endgame::corpus_deduplicate(records, metadata), 1u);
        ASSERT_EQ(records.size(), 2u);
        const auto kept = std::find_if(
            records.begin(), records.end(),
            [](const endgame::CorpusRecord& r) { return r.horizon == 2; });
        ASSERT_NE(kept, records.end());
        EXPECT_EQ(kept->origin_kind, endgame::OriginKind::kImmediateCounterfactual);
        EXPECT_EQ(kept->root_id, 503u);
    }

    // Nothing to do when every position is distinct.
    std::vector<endgame::CorpusRecord> distinct{root, other};
    EXPECT_EQ(endgame::corpus_deduplicate(distinct, metadata), 0u);
    EXPECT_EQ(distinct.size(), 2u);
}

TEST(EndgameCorpusTest, StableHashesSeparateProvenanceFromCanonicalState) {
    endgame::CorpusShardMetadata metadata;
    metadata.max_exact_horizon = 1;
    auto first = exact_record(1, 0.25);
    auto second = first;
    second.target = 0.75;
    second.origin_game_id = 999;

    EXPECT_EQ(endgame::canonical_afterstate_hash(first, metadata),
              endgame::canonical_afterstate_hash(second, metadata));
    EXPECT_NE(endgame::corpus_record_hash(first, metadata),
              endgame::corpus_record_hash(second, metadata));
}

}  // namespace
