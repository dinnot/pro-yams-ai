#include <gtest/gtest.h>
#include "training/replay_buffer.h"
#include "engine/rng.h"
#include "engine/tensor.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static TrainingSample make_sample(float fill, double target) {
    TrainingSample s{};
    for (int i = 0; i < kTensorSize; ++i) s.state[i] = fill;
    s.target = target;
    return s;
}

static TrainingSample2v2 make_sample_2v2(float fill, double target) {
    TrainingSample2v2 s{};
    for (int i = 0; i < Yams2v2::kTensorSize; ++i) s.state[i] = fill;
    s.target = target;
    return s;
}

static std::string make_temp_buffer_path(const std::string& tag) {
    return (std::filesystem::temp_directory_path() /
            ("replay_buffer_" + tag + "_" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             ".bin"))
        .string();
}

static void patch_int32(const std::string& path, std::streamoff offset, int32_t value) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(f.is_open());
    f.seekp(offset, std::ios::beg);
    f.write(reinterpret_cast<const char*>(&value), sizeof(value));
    ASSERT_TRUE(f.good());
}

static std::vector<TrainingSample> read_raw_samples_1v1(const std::string& path, int count) {
    std::ifstream f(path, std::ios::binary);
    EXPECT_TRUE(f.is_open());
    f.seekg(24, std::ios::beg);
    std::vector<TrainingSample> out(static_cast<size_t>(count));
    f.read(reinterpret_cast<char*>(out.data()),
           static_cast<std::streamsize>(count) * static_cast<std::streamsize>(sizeof(TrainingSample)));
    EXPECT_TRUE(f.good());
    return out;
}

// ---------------------------------------------------------------------------
// Basic add / size / capacity
// ---------------------------------------------------------------------------

TEST(ReplayBufferTest, InitiallyEmpty) {
    ReplayBuffer buf(100);
    EXPECT_EQ(buf.size(), 0);
    EXPECT_EQ(buf.capacity(), 100);
}

TEST(ReplayBufferTest, AddIncreasesSize) {
    ReplayBuffer buf(10);
    buf.add(make_sample(1.0f, 0.5));
    EXPECT_EQ(buf.size(), 1);
    buf.add(make_sample(2.0f, 0.3));
    EXPECT_EQ(buf.size(), 2);
}

TEST(ReplayBufferTest, SizeCappsAtCapacity) {
    ReplayBuffer buf(5);
    for (int i = 0; i < 20; ++i)
        buf.add(make_sample(static_cast<float>(i), 0.0));
    EXPECT_EQ(buf.size(), 5);
}

TEST(ReplayBufferTest, AddBatch) {
    ReplayBuffer buf(100);
    TrainingSample samples[10];
    for (int i = 0; i < 10; ++i) samples[i] = make_sample(static_cast<float>(i), 0.5);
    buf.add_batch(samples, 10);
    EXPECT_EQ(buf.size(), 10);
}

// ---------------------------------------------------------------------------
// Ring-buffer overwrite behaviour
// ---------------------------------------------------------------------------

TEST(ReplayBufferTest, RingOverwrite) {
    // After writing 3 into a buffer of capacity 3, size == 3.
    // After writing 1 more, old sample is overwritten, size still 3.
    ReplayBuffer buf(3);
    buf.add(make_sample(1.0f, 0.1));
    buf.add(make_sample(2.0f, 0.2));
    buf.add(make_sample(3.0f, 0.3));
    EXPECT_EQ(buf.size(), 3);
    buf.add(make_sample(4.0f, 0.4));  // overwrites oldest
    EXPECT_EQ(buf.size(), 3);
}

// ---------------------------------------------------------------------------
// sample_batch
// ---------------------------------------------------------------------------

TEST(ReplayBufferTest, SampleBatch_EmptyReturnsZero) {
    ReplayBuffer buf(100);
    RNG rng(42);
    TrainingSample out[10];
    EXPECT_EQ(buf.sample_batch(out, 10, rng), 0);
}

TEST(ReplayBufferTest, SampleBatch_ReturnsCorrectCount) {
    ReplayBuffer buf(100);
    for (int i = 0; i < 50; ++i)
        buf.add(make_sample(static_cast<float>(i), static_cast<double>(i) / 100.0));

    RNG rng(1234);
    TrainingSample out[30];
    int n = buf.sample_batch(out, 30, rng);
    EXPECT_EQ(n, 30);
}

TEST(ReplayBufferTest, SampleBatch_SmallBuffer_Capped) {
    ReplayBuffer buf(100);
    buf.add(make_sample(1.0f, 0.5));
    buf.add(make_sample(2.0f, 0.6));

    RNG rng(99);
    TrainingSample out[10];
    int n = buf.sample_batch(out, 10, rng);
    EXPECT_EQ(n, 2);  // only 2 samples available
}

TEST(ReplayBufferTest, SampleBatch_TargetsInRange) {
    ReplayBuffer buf(100);
    for (int i = 0; i < 50; ++i)
        buf.add(make_sample(0.0f, static_cast<double>(i) / 50.0));

    RNG rng(7);
    TrainingSample out[50];
    buf.sample_batch(out, 50, rng);
    for (int i = 0; i < 50; ++i) {
        EXPECT_GE(out[i].target, 0.0);
        EXPECT_LE(out[i].target, 1.0);
    }
}

// ---------------------------------------------------------------------------
// Save / load round-trip
// ---------------------------------------------------------------------------

TEST(ReplayBufferTest, SaveLoad_RoundTrip) {
    const std::string path = "/tmp/replay_buffer_test.bin";
    std::filesystem::remove(path);

    ReplayBuffer buf(50);
    for (int i = 0; i < 30; ++i)
        buf.add(make_sample(static_cast<float>(i), static_cast<double>(i) / 30.0));

    buf.save(path);

    ReplayBuffer buf2(50);
    bool loaded = buf2.load(path);
    ASSERT_TRUE(loaded);
    EXPECT_EQ(buf2.size(), 30);

    // Sample from both and verify targets span the same range.
    RNG rng(42);
    TrainingSample out1[30], out2[30];
    buf.sample_batch(out1, 30, rng);
    RNG rng2(42);
    buf2.sample_batch(out2, 30, rng2);
    for (int i = 0; i < 30; ++i) {
        EXPECT_NEAR(out1[i].target, out2[i].target, 1e-9);
        for (int j = 0; j < kTensorSize; ++j)
            EXPECT_FLOAT_EQ(out1[i].state[j], out2[i].state[j]);
    }

    std::filesystem::remove(path);
}

TEST(ReplayBufferTest, SaveLoad_FullBuffer) {
    const std::string path = "/tmp/replay_buffer_full_test.bin";
    std::filesystem::remove(path);

    ReplayBuffer buf(10);
    for (int i = 0; i < 25; ++i)  // wraps several times
        buf.add(make_sample(static_cast<float>(i), 0.5));

    EXPECT_EQ(buf.size(), 10);
    buf.save(path);

    ReplayBuffer buf2(10);
    ASSERT_TRUE(buf2.load(path));
    EXPECT_EQ(buf2.size(), 10);

    std::filesystem::remove(path);
}

TEST(ReplayBufferTest, Load_MissingFile_ReturnsFalse) {
    ReplayBuffer buf(100);
    EXPECT_FALSE(buf.load("/tmp/nonexistent_replay_buffer_xyz.bin"));
}

TEST(ReplayBufferTest, SaveLoad_ShrinkPreservesNewestSamples) {
    const std::string path = make_temp_buffer_path("shrink_src");
    const std::string resaved_path = make_temp_buffer_path("shrink_resaved");
    std::filesystem::remove(path);
    std::filesystem::remove(resaved_path);

    ReplayBuffer buf(20);
    for (int i = 0; i < 20; ++i)
        buf.add(make_sample(static_cast<float>(i), static_cast<double>(i)));
    buf.save(path);

    ReplayBuffer shrunk(8);
    ASSERT_TRUE(shrunk.load(path));
    EXPECT_EQ(shrunk.size(), 8);

    // Sampling must only ever return the newest 8 samples (12..19), never 0..11.
    RNG rng(2026);
    std::vector<TrainingSample> drawn(256);
    ASSERT_EQ(shrunk.sample_batch(drawn.data(), static_cast<int>(drawn.size()), rng), 8);
    // Draw repeatedly to confirm all 8 samples are within [12, 19] and all appear.
    std::set<int> seen;
    for (int iter = 0; iter < 50; ++iter) {
        int n = shrunk.sample_batch(drawn.data(), 8, rng);
        ASSERT_EQ(n, 8);
        for (int i = 0; i < n; ++i) {
            int id = static_cast<int>(drawn[static_cast<size_t>(i)].state[0]);
            EXPECT_GE(id, 12);
            EXPECT_LE(id, 19);
            EXPECT_DOUBLE_EQ(drawn[static_cast<size_t>(i)].target, static_cast<double>(id));
            seen.insert(id);
        }
    }
    EXPECT_EQ(seen, (std::set<int>{12, 13, 14, 15, 16, 17, 18, 19}));

    // Verify exact chronological order (12..19 oldest-first) by re-saving and reading payload.
    shrunk.save(resaved_path);
    auto ordered = read_raw_samples_1v1(resaved_path, 8);
    for (int k = 0; k < 8; ++k) {
        EXPECT_FLOAT_EQ(ordered[static_cast<size_t>(k)].state[0], static_cast<float>(12 + k));
        EXPECT_DOUBLE_EQ(ordered[static_cast<size_t>(k)].target, static_cast<double>(12 + k));
    }

    // Adding one more sample must evict 12 (oldest retained) and keep 13..20 in order.
    shrunk.add(make_sample(20.0f, 20.0));
    shrunk.save(resaved_path);
    auto after_add = read_raw_samples_1v1(resaved_path, 8);
    for (int k = 0; k < 8; ++k) {
        EXPECT_FLOAT_EQ(after_add[static_cast<size_t>(k)].state[0], static_cast<float>(13 + k));
        EXPECT_DOUBLE_EQ(after_add[static_cast<size_t>(k)].target, static_cast<double>(13 + k));
    }

    std::filesystem::remove(path);
    std::filesystem::remove(resaved_path);
}

TEST(ReplayBufferTest, SaveLoad_CrossTraitsMismatchThrows) {
    const std::string path_2v2 = make_temp_buffer_path("cross_2v2");
    const std::string path_1v1 = make_temp_buffer_path("cross_1v1");
    std::filesystem::remove(path_2v2);
    std::filesystem::remove(path_1v1);

    ReplayBuffer2v2 buf_2v2(10);
    for (int i = 0; i < 6; ++i)
        buf_2v2.add(make_sample_2v2(static_cast<float>(i), static_cast<double>(i) / 10.0));
    buf_2v2.save(path_2v2);

    // Loading a wider 2v2 buffer into a narrower 1v1 buffer (same or smaller capacity) must throw.
    ReplayBuffer buf_1v1_same(10);
    try {
        buf_1v1_same.load(path_2v2);
        FAIL() << "Expected std::runtime_error when loading 2v2 buffer into 1v1 buffer";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(std::to_string(sizeof(TrainingSample))), std::string::npos) << msg;
        EXPECT_NE(msg.find(std::to_string(sizeof(TrainingSample2v2))), std::string::npos) << msg;
    }

    ReplayBuffer buf_1v1_smaller(3);
    EXPECT_THROW(buf_1v1_smaller.load(path_2v2), std::runtime_error);

    // Vice versa: loading a 1v1 buffer into a 2v2 buffer must throw.
    ReplayBuffer buf_1v1(10);
    for (int i = 0; i < 6; ++i)
        buf_1v1.add(make_sample(static_cast<float>(i), static_cast<double>(i) / 10.0));
    buf_1v1.save(path_1v1);

    ReplayBuffer2v2 buf_2v2_target(10);
    try {
        buf_2v2_target.load(path_1v1);
        FAIL() << "Expected std::runtime_error when loading 1v1 buffer into 2v2 buffer";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(std::to_string(sizeof(TrainingSample2v2))), std::string::npos) << msg;
        EXPECT_NE(msg.find(std::to_string(sizeof(TrainingSample))), std::string::npos) << msg;
    }

    std::filesystem::remove(path_2v2);
    std::filesystem::remove(path_1v1);
}

TEST(ReplayBufferTest, Load_LegacyZeroPad_MatchingLengthSucceeds) {
    const std::string path = make_temp_buffer_path("legacy_ok");
    const std::string resaved_path = make_temp_buffer_path("legacy_resaved");
    std::filesystem::remove(path);
    std::filesystem::remove(resaved_path);

    ReplayBuffer buf(10);
    for (int i = 0; i < 6; ++i)
        buf.add(make_sample(static_cast<float>(i), static_cast<double>(i)));
    buf.save(path);

    // Simulate legacy file with pad == 0 at header offset [20].
    patch_int32(path, 20, 0);

    ReplayBuffer restored(10);
    ASSERT_TRUE(restored.load(path));
    EXPECT_EQ(restored.size(), 6);

    restored.save(resaved_path);
    auto samples = read_raw_samples_1v1(resaved_path, 6);
    for (int i = 0; i < 6; ++i) {
        EXPECT_FLOAT_EQ(samples[static_cast<size_t>(i)].state[0], static_cast<float>(i));
        EXPECT_DOUBLE_EQ(samples[static_cast<size_t>(i)].target, static_cast<double>(i));
    }

    // Legacy file also supports shrinking while preserving the newest samples.
    ReplayBuffer shrunk(3);
    ASSERT_TRUE(shrunk.load(path));
    EXPECT_EQ(shrunk.size(), 3);
    shrunk.save(resaved_path);
    auto newest = read_raw_samples_1v1(resaved_path, 3);
    for (int k = 0; k < 3; ++k) {
        EXPECT_FLOAT_EQ(newest[static_cast<size_t>(k)].state[0], static_cast<float>(3 + k));
        EXPECT_DOUBLE_EQ(newest[static_cast<size_t>(k)].target, static_cast<double>(3 + k));
    }

    std::filesystem::remove(path);
    std::filesystem::remove(resaved_path);
}

TEST(ReplayBufferTest, Load_LegacyZeroPad_MismatchedLengthOrInvalidBoundsThrows) {
    const std::string path_2v2 = make_temp_buffer_path("legacy_2v2");
    const std::string path_1v1 = make_temp_buffer_path("legacy_1v1");
    std::filesystem::remove(path_2v2);
    std::filesystem::remove(path_1v1);

    // 1. Legacy pad==0 file written by ReplayBuffer2v2 loaded into ReplayBuffer (1v1) must fail.
    ReplayBuffer2v2 buf_2v2(10);
    for (int i = 0; i < 4; ++i)
        buf_2v2.add(make_sample_2v2(static_cast<float>(i), 0.5));
    buf_2v2.save(path_2v2);
    patch_int32(path_2v2, 20, 0);

    ReplayBuffer target_1v1(10);
    EXPECT_THROW(target_1v1.load(path_2v2), std::runtime_error);

    // 2. Legacy pad==0 file with trailing garbage bytes (mismatched length) must fail.
    ReplayBuffer buf_1v1(10);
    for (int i = 0; i < 4; ++i)
        buf_1v1.add(make_sample(static_cast<float>(i), 0.5));
    buf_1v1.save(path_1v1);
    patch_int32(path_1v1, 20, 0);
    {
        std::ofstream append(path_1v1, std::ios::binary | std::ios::app);
        const char extra[4] = {1, 2, 3, 4};
        append.write(extra, sizeof(extra));
    }
    EXPECT_THROW(target_1v1.load(path_1v1), std::runtime_error);

    // 3. Truncated legacy pad==0 file must fail.
    buf_1v1.save(path_1v1);
    patch_int32(path_1v1, 20, 0);
    std::filesystem::resize_file(path_1v1, std::filesystem::file_size(path_1v1) - 8);
    EXPECT_THROW(target_1v1.load(path_1v1), std::runtime_error);

    // 4. Negative size_v with pad == 0 must fail.
    buf_1v1.save(path_1v1);
    patch_int32(path_1v1, 20, 0);
    patch_int32(path_1v1, 12, -1);
    EXPECT_THROW(target_1v1.load(path_1v1), std::runtime_error);

    // 5. Negative size_v with non-zero sample_bytes must also fail.
    buf_1v1.save(path_1v1);
    patch_int32(path_1v1, 12, -5);
    EXPECT_THROW(target_1v1.load(path_1v1), std::runtime_error);

    // 6. Non-positive capacity (0 and negative) must fail.
    buf_1v1.save(path_1v1);
    patch_int32(path_1v1, 8, 0);
    EXPECT_THROW(target_1v1.load(path_1v1), std::runtime_error);

    patch_int32(path_1v1, 8, -4);
    EXPECT_THROW(target_1v1.load(path_1v1), std::runtime_error);

    std::filesystem::remove(path_2v2);
    std::filesystem::remove(path_1v1);
}

#ifdef PRO_YAMS_AUX_DUEL_EXPERIMENT
#include <chrono>
TEST(ReplayBufferTest, AuxiliaryPayloadStaysAlignedAndRejectsLegacyFormat) {
    ReplayBuffer buffer(4);
    for(int i=0;i<4;++i) {
        auto sample=make_sample(i,i/4.0);
        for(int c=0;c<6;++c)sample.auxiliary_duel[c]=(i*6+c)/24.0f;
        buffer.add(sample);
    }
    const auto path=(std::filesystem::temp_directory_path()/("aux_replay_"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    buffer.save(path);
    ReplayBuffer restored(4);ASSERT_TRUE(restored.load(path));
    std::vector<float> states(4*kTensorSize),auxiliary(4*6);
    double targets[4];RNG rng(123);
    ASSERT_EQ(restored.sample_batch_arrays(states.data(),targets,4,rng,auxiliary.data()),4);
    for(int i=0;i<4;++i) {
        const int id=states[i*kTensorSize];
        EXPECT_DOUBLE_EQ(targets[i],id/4.0);
        for(int c=0;c<6;++c)EXPECT_FLOAT_EQ(auxiliary[i*6+c],(id*6+c)/24.0f);
    }
    {
        std::fstream f(path,std::ios::in|std::ios::out|std::ios::binary);
        uint32_t legacy=1;f.seekp(4);f.write(reinterpret_cast<const char*>(&legacy),4);
    }
    EXPECT_THROW(restored.load(path),std::runtime_error);
    std::filesystem::remove(path);
}
#endif

#include "training/compact_rows.h"

TEST(CompactRowsTest, KeepsLeadingColumnsOfEveryRow) {
    const int n = 4, wide = 7, narrow = 5;
    std::vector<float> rows(n * wide);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < wide; ++j) rows[i * wide + j] = 100.0f * i + j;
    compact_rows(rows.data(), n, wide, narrow);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < narrow; ++j)
            EXPECT_EQ(rows[i * narrow + j], 100.0f * i + j) << i << "," << j;
}
