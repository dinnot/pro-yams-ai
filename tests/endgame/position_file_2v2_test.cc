#include <array>
#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>

#include "tools/endgame_position_file_2v2.h"

TEST(PositionFile2v2Test, ProvenanceHeaderIsVersionedAndPod) {
    static_assert(std::is_trivially_copyable_v<endgame2v2::PositionFileHeader>);
    static_assert(std::is_trivially_copyable_v<endgame2v2::PositionRecord>);
    endgame2v2::PositionFileHeader header;
    header.header_size = sizeof(header);
    EXPECT_EQ(header.magic, endgame2v2::kPositionFileMagic);
    EXPECT_EQ(header.schema_version, 4u);
    EXPECT_EQ(header.header_size, sizeof(header));
    EXPECT_NE(header.magic, endgame2v2::kPositionFileMagicV3);
}

TEST(PositionFile2v2Test, PayloadDigestIsStreamingAndDetectsMutation) {
    std::array<uint8_t, 257> payload{};
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 37u) & 0xffu);
    }
    const uint64_t whole = endgame2v2::digest_bytes(
        endgame2v2::kFnv1aOffset, payload.data(), payload.size());
    uint64_t streamed = endgame2v2::digest_bytes(
        endgame2v2::kFnv1aOffset, payload.data(), 91);
    streamed = endgame2v2::digest_bytes(
        streamed, payload.data() + 91, payload.size() - 91);
    EXPECT_EQ(streamed, whole);

    payload[128] ^= 1;
    EXPECT_NE(endgame2v2::digest_bytes(
                  endgame2v2::kFnv1aOffset, payload.data(), payload.size()),
              whole);
}

TEST(PositionFile2v2Test, CorpusDigestCommitsToHeaderProvenance) {
    endgame2v2::PositionFileHeader header;
    header.header_size = sizeof(header);
    header.seed = 123;
    header.payload_digest = 456;
    header.corpus_digest = endgame2v2::compute_corpus_digest(header);
    EXPECT_EQ(endgame2v2::compute_corpus_digest(header), header.corpus_digest);

    ++header.seed;
    EXPECT_NE(endgame2v2::compute_corpus_digest(header), header.corpus_digest);
}
