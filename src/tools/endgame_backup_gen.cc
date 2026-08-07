// ---------------------------------------------------------------------------
// endgame_backup_gen — replace a shell's targets with one-turn Bellman backups.
//
// Doc 21 §3, phase 2. Reads a pool, and for every record in the chosen shell
// rewrites its target to
//
//     1 - PreRollExpectimax(V_teacher, next turn)
//
// by enumerating the shell's D_{h-1} children, valuing them with the teacher
// network, and running the real dice DP over them. Writes a new pool; prep and
// the trainer then work unchanged.
//
// Two deliberate asymmetries.
//
// Only the TRAIN split is rewritten. Validation keeps its exact V*, so the
// trainer's own validation columns measure the student against perfect play
// rather than against its teacher. Fitting the teacher well is not the claim
// being tested.
//
// Targets are written as TargetKind::kBackedUp, never kExact. A backed-up value
// is one teacher's opinion on one child set; an exact one is true for the
// ruleset forever. Doc 19 asks for these to be distinguishable, and a pool that
// silently mixed them would be indistinguishable from a correct one.
// ---------------------------------------------------------------------------
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "endgame/corpus.h"
#include "endgame/exact_solver.h"
#include "engine/context_rebuild.h"
#include "engine/game_rules.h"
#include "engine/game_traits.h"
#include "engine/tensor.h"
#include "model/trainer.h"
#include "solver/precomputed_tables.h"
#include "solver/solver.h"
#include "tools/endgame_baseline_contract.h"
#include "tools/endgame_manifest.h"

namespace {

using endgame::CorpusRecord;
using endgame::CorpusShard;
using endgame::CorpusShardMetadata;
using endgame::CorpusSplit;
using endgame::TargetKind;
using endgame_tool::Json;

struct Options {
    std::string teacher;
    std::string baseline_config;
    std::string pool;
    std::string out;
    int horizon = 7;
    int chunk = 512;
    bool rewrite_validation = false;
};

void usage() {
    std::cout
        << "endgame_backup_gen — rewrite a shell's targets as Bellman backups\n\n"
        << "Required:\n"
        << "  --teacher STEM        checkpoint supplying the child values\n"
        << "  --pool DIR            source pool\n"
        << "  --pool-out DIR        new pool directory\n\n"
        << "Options:\n"
        << "  --baseline-config PATH  default teacher-dir/config.yaml\n"
        << "  --horizon N           shell to back up, default 7\n"
        << "  --chunk N             positions per forward batch, default 512\n"
        << "  --rewrite-validation  also rewrite the held-out split; OFF by default\n"
        << "                        so validation keeps exact V* and measures the\n"
        << "                        student against truth rather than its teacher\n";
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--teacher") opt.teacher = next("--teacher");
        else if (arg == "--baseline-config") opt.baseline_config = next("--baseline-config");
        else if (arg == "--pool") opt.pool = next("--pool");
        else if (arg == "--pool-out") opt.out = next("--pool-out");
        else if (arg == "--horizon") opt.horizon = std::stoi(next("--horizon"));
        else if (arg == "--chunk") opt.chunk = std::stoi(next("--chunk"));
        else if (arg == "--rewrite-validation") opt.rewrite_validation = true;
        else if (arg == "-h" || arg == "--help") { usage(); std::exit(0); }
        else throw std::runtime_error("unknown argument: " + arg);
    }
    opt.teacher = endgame_tool::normalize_checkpoint_stem(opt.teacher);
    if (opt.teacher.empty() || opt.pool.empty() || opt.out.empty()) {
        throw std::runtime_error("--teacher, --pool and --pool-out are required");
    }
    if (opt.horizon < 1 || opt.chunk < 1) throw std::runtime_error("invalid counts");
    if (opt.baseline_config.empty()) {
        opt.baseline_config =
            (std::filesystem::path(opt.teacher).parent_path() / "config.yaml").string();
    }
    return opt;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);
        if (const char* no_dp = std::getenv("PRO_YAMS_NO_DP");
            no_dp != nullptr && no_dp[0] != '\0' && no_dp[0] != '0') {
            throw std::runtime_error("PRO_YAMS_NO_DP must be unset: it changes tensor features");
        }
        const std::filesystem::path out(opt.out);
        if (std::filesystem::exists(out) &&
            std::filesystem::directory_iterator(out) != std::filesystem::directory_iterator{}) {
            throw std::runtime_error("--pool-out must be a new or empty directory");
        }
        std::filesystem::create_directories(out);

        const std::filesystem::path pool_dir(opt.pool);
        Json manifest = endgame_tool::load_json(pool_dir / "pool_manifest.json");
        GameRules rules;
        rules.yams_first_roll_bonus = manifest.at("rules").at("lucky_yams").get<bool>();
        set_game_rules(rules);

        ModelConfig cfg = ModelTrainer::config_from_checkpoint(opt.teacher);
        if (!ModelTrainer::checkpoint_has_output_activation(opt.teacher)) {
            cfg.output_activation =
                endgame_tool::load_baseline_contract(opt.baseline_config).output_activation;
        }
        const torch::Device device =
            torch::cuda::is_available() ? torch::Device(torch::kCUDA) : torch::Device(torch::kCPU);
        ModelTrainer loader(cfg, device);
        loader.load_weights(opt.teacher);
        ProYamsNet& model = loader.model_mut();
        model.eval();
        const std::string teacher_hash = endgame_tool::file_hash(opt.teacher + ".model");

        std::cout << "Building precomputed tables ...\n" << std::flush;
        PrecomputedTables tables;
        init_precomputed_tables(tables);

        std::vector<CorpusRecord> records;
        CorpusShardMetadata metadata;
        for (const Json& shard : manifest.at("pool").at("shards")) {
            CorpusShard loaded = endgame::read_corpus_shard(
                (pool_dir / shard.at("path").get<std::string>()).string(), {});
            metadata = loaded.metadata;
            records.insert(records.end(),
                           std::make_move_iterator(loaded.records.begin()),
                           std::make_move_iterator(loaded.records.end()));
        }
        if (records.empty()) throw std::runtime_error("pool is empty");

        std::vector<size_t> targets;
        for (size_t i = 0; i < records.size(); ++i) {
            const CorpusRecord& record = records[i];
            if (!endgame::is_shell_target(record.target_kind)) continue;
            if (record.horizon != opt.horizon) continue;
            if (!opt.rewrite_validation && record.split != CorpusSplit::kTrain) continue;
            targets.push_back(i);
        }
        if (targets.empty()) throw std::runtime_error("no records to back up at that horizon");
        std::cout << "Backing up " << targets.size() << " D_" << opt.horizon
                  << " records from " << opt.teacher << "\n" << std::flush;

        const auto started = std::chrono::steady_clock::now();
        std::vector<float> pooled;
        SolverBuffers buffers{};
        torch::NoGradGuard no_grad;
        double moved_sum = 0.0;
        double moved_max = 0.0;

        for (size_t begin = 0; begin < targets.size(); begin += opt.chunk) {
            const size_t end = std::min(targets.size(), begin + static_cast<size_t>(opt.chunk));
            std::vector<int> offset(end - begin);
            std::vector<int> count(end - begin);
            int rows = 0;
            for (size_t i = begin; i < end; ++i) {
                const CorpusRecord& record = records[targets[i]];
                GameContext ctx;
                rebuild_context_from_board<Yams1v1>(record.board, ctx);
                GameState live{};
                live.board = record.board;
                live.rolls_left = 2;
                solver_get_requests<Yams1v1>(live, ctx, tables, buffers);
                pooled.resize(static_cast<size_t>(rows + kMaxAfterstateRequests) *
                              Yams1v1::kTensorSize);
                offset[i - begin] = rows;
                count[i - begin] = buffers.request_count;
                for (int c = 0; c < buffers.request_count; ++c) {
                    const auto child = exact_make_canonical_afterstate<Yams1v1>(
                        record.board, ctx, buffers.requests[c]);
                    GameContext child_ctx;
                    rebuild_context_from_board<Yams1v1>(child.board, child_ctx);
                    generate_tensor<Yams1v1>(
                        child.board, child_ctx, child.perspective_player, tables,
                        pooled.data() + static_cast<size_t>(rows) * Yams1v1::kTensorSize);
                    ++rows;
                }
            }

            auto input =
                torch::from_blob(pooled.data(), {rows, Yams1v1::kTensorSize}, torch::kFloat32);
            if (cfg.input_size < Yams1v1::kTensorSize) {
                input = input.slice(1, 0, cfg.input_size).contiguous();
            }
            auto out_t = model.forward(input.to(device)).to(torch::kCPU).contiguous().view({-1});
            const float* ptr = out_t.data_ptr<float>();

            for (size_t i = begin; i < end; ++i) {
                CorpusRecord& record = records[targets[i]];
                GameContext ctx;
                rebuild_context_from_board<Yams1v1>(record.board, ctx);
                GameState live{};
                live.board = record.board;
                live.rolls_left = 2;
                solver_get_requests<Yams1v1>(live, ctx, tables, buffers);
                for (int c = 0; c < count[i - begin]; ++c) {
                    buffers.evs[c] = ptr[offset[i - begin] + c];
                }
                const double pre_roll =
                    solver_compute_pre_roll_ev<Yams1v1>(record.board, ctx, tables, buffers);
                // The afterstate's perspective is the player who just placed;
                // the pre-roll value belongs to the player to move.
                const double backed = std::clamp(1.0 - pre_roll, 0.0, 1.0);
                const double moved = std::abs(backed - record.target);
                moved_sum += moved;
                moved_max = std::max(moved_max, moved);
                record.target = backed;
                record.target_kind = TargetKind::kBackedUp;
            }
            std::cout << "  " << end << "/" << targets.size() << "\r" << std::flush;
        }
        std::cout << "\n";

        const std::filesystem::path shard_path = out / "pool_000.exactdb";
        endgame::write_corpus_shard(shard_path.string(), metadata, records);

        std::map<std::string, size_t> kinds;
        for (const CorpusRecord& record : records) {
            kinds[endgame::to_string(record.target_kind)] += 1;
        }
        Json kinds_json = Json::object();
        for (const auto& [name, n] : kinds) kinds_json[name] = n;

        manifest["tool"] = "endgame_backup_gen";
        manifest["git"] = endgame_tool::git_identity();
        manifest["backup"] = Json{
            {"teacher_checkpoint", std::filesystem::absolute(opt.teacher).string()},
            {"teacher_hash", Json{{"algorithm", "fnv1a64"}, {"value", teacher_hash}}},
            {"source_pool", std::filesystem::absolute(pool_dir).string()},
            {"source_record_hash", manifest.at("pool").at("record_hash")},
            {"horizon", opt.horizon},
            {"records_rewritten", targets.size()},
            {"rewrote_validation", opt.rewrite_validation},
            {"mean_abs_target_change", moved_sum / static_cast<double>(targets.size())},
            {"max_abs_target_change", moved_max},
            {"wall_seconds",
             std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()}};
        manifest["pool"]["shards"] = Json::array({Json{
            {"path", shard_path.filename().string()},
            {"records", records.size()},
            {"bytes", std::filesystem::file_size(shard_path)},
            {"hash", endgame_tool::file_hash(shard_path)}}});
        manifest["pool"]["record_hash"] =
            endgame_tool::hex_u64(endgame::corpus_records_hash(records, metadata));
        manifest["pool"]["target_kinds"] = std::move(kinds_json);
        endgame_tool::write_json_atomic(out / "pool_manifest.json", manifest);

        std::cout << "Rewrote " << targets.size() << " D_" << opt.horizon
                  << " targets (mean move "
                  << moved_sum / static_cast<double>(targets.size()) << ", max " << moved_max
                  << ")\nWrote " << out << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "endgame_backup_gen: " << error.what() << "\n";
        return 1;
    }
}
