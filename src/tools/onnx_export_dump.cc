// ===========================================================================
// onnx_export_dump — C++ side of the LibTorch-checkpoint → ONNX export
// bridge (T59, pro-yams Phase 8C).
//
// LibTorch's C++ API has no torch.onnx.export equivalent (that exporter is
// Python-only), and these checkpoints are torch::serialize archives (not
// Python-pickle-loadable), so a direct `torch.load()` in Python can't read
// them either. This tool loads a checkpoint the normal C++ way (same code
// path as ModelTrainer::load_weights) and dumps everything a Python script
// needs to reconstruct an equivalent nn.Module and export it:
//   - manifest.json: architecture config + one {name, shape, offset, numel}
//     entry per parameter tensor (named exactly as ProYamsNet registers
//     them, e.g. "hidden_blocks.0.weight", "output.bias")
//   - weights.bin: all parameter tensors, float32, concatenated in manifest
//     order
//   - validation.jsonl: {input, output} pairs — this C++ model's own
//     forward() on real tensors sampled from a pro-yams tensor-fixture file,
//     so the Python reconstruction (and the final ONNX model) can be
//     verified against a ground-truth forward pass, not just shape parity.
// ===========================================================================

#include <torch/torch.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "model/pro_yams_net.h"
#include "model/trainer.h"

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

static void usage(const char* prog) {
    std::cout <<
        "Usage: " << prog << " --checkpoint PATH [options]\n"
        "  --checkpoint PATH     checkpoint path stem (PATH.model must exist)\n"
        "  --out DIR             output directory (default ./onnx-export-out)\n"
        "  --fixture PATH        pro-yams tensor-fixture JSONL for validation vectors\n"
        "  --num-validation N    validation pairs to emit (default 20)\n";
}

int main(int argc, char** argv) {
    std::string checkpoint, fixture;
    fs::path out = "onnx-export-out";
    int num_validation = 20;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--checkpoint") checkpoint = next();
        else if (a == "--out") out = next();
        else if (a == "--fixture") fixture = next();
        else if (a == "--num-validation") num_validation = std::stoi(next());
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::cerr << "unknown arg: " << a << "\n"; usage(argv[0]); return 1; }
    }
    if (checkpoint.empty()) { usage(argv[0]); return 1; }

    ModelConfig cfg = ModelTrainer::config_from_checkpoint(checkpoint);
    std::cout << "Loaded config: variant=" << cfg.game_variant
              << " tensor_version=" << cfg.tensor_version
              << " input_size=" << cfg.input_size
              << " hidden_layers=" << cfg.hidden_layers
              << " hidden_width=" << cfg.hidden_width
              << " architecture=" << cfg.architecture
              << " output_activation=" << cfg.output_activation << "\n";

    auto model = std::make_shared<ProYamsNet>(cfg);
    torch::serialize::InputArchive archive;
    archive.load_from(checkpoint + ".model");
    model->load(archive);
    model->to(torch::kCPU);
    model->eval();
    torch::NoGradGuard no_grad;

    fs::create_directories(out);

    // --- Dump manifest + weights ---
    json manifest;
    manifest["game_variant"] = cfg.game_variant;
    manifest["tensor_version"] = cfg.tensor_version;
    manifest["input_size"] = cfg.input_size;
    manifest["hidden_layers"] = cfg.hidden_layers;
    manifest["hidden_width"] = cfg.hidden_width;
    manifest["architecture"] = cfg.architecture;
    manifest["output_activation"] = cfg.output_activation;
    manifest["weights_file"] = "weights.bin";
    manifest["weights_dtype"] = "float32";

    json params_meta = json::array();
    std::ofstream weights_bin((out / "weights.bin").string(), std::ios::binary);
    int64_t offset = 0;
    for (const auto& p : model->named_parameters()) {
        torch::Tensor t = p.value().detach().contiguous().to(torch::kFloat32).cpu();
        int64_t numel = t.numel();
        weights_bin.write(reinterpret_cast<const char*>(t.data_ptr<float>()),
                          static_cast<std::streamsize>(numel * sizeof(float)));
        json pm;
        pm["name"] = p.key();
        pm["shape"] = t.sizes().vec();
        pm["offset"] = offset;
        pm["numel"] = numel;
        params_meta.push_back(pm);
        offset += numel;
    }
    weights_bin.close();
    manifest["parameters"] = params_meta;
    manifest["total_floats"] = offset;

    std::ofstream mf((out / "manifest.json").string());
    mf << manifest.dump(2);
    mf.close();
    std::cout << "Dumped " << params_meta.size() << " parameter tensors ("
              << offset << " floats) -> " << out / "manifest.json" << " + weights.bin\n";

    // --- Validation vectors ---
    if (!fixture.empty()) {
        std::ifstream fin(fixture);
        if (!fin) {
            std::cerr << "FATAL: cannot open fixture " << fixture << "\n";
            return 2;
        }
        std::ofstream vout((out / "validation.jsonl").string());
        std::string line;
        int count = 0;
        bool warned_truncate = false;
        while (count < num_validation && std::getline(fin, line)) {
            json j = json::parse(line);
            std::vector<float> input_f;
            for (auto& v : j.at("tensor")) input_f.push_back(v.get<float>());
            if (static_cast<int>(input_f.size()) < cfg.input_size) {
                std::cerr << "skip: fixture tensor size " << input_f.size()
                          << " < model input_size " << cfg.input_size << "\n";
                continue;
            }
            // Fixture tensors may be the latest layout (V1 prefix + Group G);
            // tensor.h guarantees the V1 prefix is byte-exact, so a model
            // trained on an older tensor_version can validate against a
            // truncation of the same board's latest-layout tensor.
            if (static_cast<int>(input_f.size()) > cfg.input_size) {
                if (!warned_truncate) {
                    std::cout << "Note: fixture tensor size " << input_f.size()
                              << " > model input_size " << cfg.input_size
                              << " (model predates tensor_version=" << cfg.tensor_version
                              << "'s later groups) — truncating to the V1-prefix-exact"
                                 " first " << cfg.input_size << " floats.\n";
                    warned_truncate = true;
                }
                input_f.resize(cfg.input_size);
            }
            torch::Tensor x = torch::from_blob(input_f.data(),
                                               {1, static_cast<long>(input_f.size())},
                                               torch::kFloat32).clone();
            torch::Tensor y = model->forward(x);
            json vj;
            vj["input"] = input_f;
            vj["output"] = y.item<float>();
            vout << vj.dump() << "\n";
            ++count;
        }
        std::cout << "Wrote " << count << " validation pairs -> " << out / "validation.jsonl" << "\n";
        if (count == 0) {
            std::cerr << "FATAL: zero validation pairs written (fixture/model input_size mismatch?)\n";
            return 3;
        }
    }

    return 0;
}
