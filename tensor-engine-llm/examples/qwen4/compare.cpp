// Fixed-token CPU reference. Only this comparison tool links llama.cpp.
#include <llama.h>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) try {
    if (argc < 4) throw std::runtime_error("expected GGUF, Tensor Engine logits and token IDs");
    const bool reference_only = std::string(argv[2]) == "-";
    std::ifstream input;
    if (!reference_only) input.open(argv[2], std::ios::binary);
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    const bool gpu = std::getenv("TE_LLAMA_GPU") != nullptr;
    if (!gpu) mp.devices = devices;
    mp.n_gpu_layers = gpu ? 999 : 0;
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(256, argc - 3);
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = cp.op_offload = gpu;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation failed");
    auto *batch = llama_batch_ext_init(ctx);
    std::vector<float> scores(vocab);
    std::cout.precision(9);
    int matches = 0;
    float worst = 0;
    for (int pos = 0; pos < argc-3; ++pos) {
        int id = std::stoi(argv[pos+3]);
        if (id < 0 || id >= vocab) throw std::runtime_error("token out of range");
        llama_batch_ext_clear(batch);
        int i = llama_batch_ext_add_token(batch, 0, id);
        if (i < 0 || !llama_batch_ext_set_pos(batch, i, &pos) ||
            !llama_batch_ext_set_output_logits(batch, i, true) ||
            llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
            throw std::runtime_error("decode failed");
        auto *ref = llama_get_logits_ith(ctx, -1);
        if (!ref) throw std::runtime_error("missing reference logits");
        if (reference_only) {
            std::cout << pos << " llama.cpp " << std::max_element(ref, ref+vocab) - ref << '\n';
            continue;
        }
        if (!input.read(reinterpret_cast<char *>(scores.data()), vocab*sizeof(float)))
            throw std::runtime_error("missing Tensor Engine logits");
        if (std::getenv("TE_PRINT_REFERENCE")) {
            for (int j=0; j<vocab; ++j) std::cout << ref[j] << '\n';
        }
        float err = 0;
        for (int j=0; j<vocab; ++j) {
            float diff = std::abs(scores[j]-ref[j]);
            if (!std::isfinite(diff)) throw std::runtime_error("nonfinite difference");
            err = std::max(err, diff);
        }
        auto a = std::max_element(scores.begin(), scores.end()) - scores.begin();
        auto b = std::max_element(ref, ref+vocab) - ref;
        matches += a==b;
        worst = std::max(worst, err);
        std::cout << pos << " TE " << a << " llama.cpp " << b << " max_abs " << err << '\n';
    }
    if (!reference_only && input.peek()!=EOF) throw std::runtime_error("extra Tensor Engine logits");
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (reference_only) return 0;
    std::cout << "top-1 " << matches << "/" << argc-3 << " max_abs " << worst << '\n';
    return matches == argc-3 && worst < 1e-3f ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
