// CPU, CUDA and Metal reference for the Granite example. Requires libllama and ggml.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <gguf.h>
#include <iostream>
#include <llama.h>
#include <stdexcept>
#include <vector>

// Materialize an F32 GGUF in memory to match export.py without a multi-GB file.
static llama_model *expanded(const char *path, llama_model_params params) {
    auto *src = gguf_init_from_file(path, {true, nullptr});
    auto *dst = gguf_init_from_file(path, {true, nullptr});
    if (!src || !dst) throw std::runtime_error("invalid GGUF");
    const auto n = gguf_get_n_tensors(src);
    if (n == 0) throw std::runtime_error("empty GGUF");
    for (int64_t i = 0; i < n; ++i) {
        gguf_set_tensor_type(dst, gguf_get_tensor_name(src, i), GGML_TYPE_F32);
    }
    gguf_set_val_u32(dst, "general.file_type", LLAMA_FTYPE_ALL_F32);
    const size_t header = gguf_get_meta_size(dst);
    const size_t end = gguf_get_tensor_offset(dst, n - 1) + gguf_get_tensor_size(dst, n - 1);
    const size_t alignment = gguf_get_alignment(dst);
    const size_t size = header + ((end + alignment - 1) / alignment) * alignment;
    std::vector<char> data(size);
    gguf_get_meta_data(dst, data.data());
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    for (int64_t i = 0; i < n; ++i) {
        auto type = gguf_get_tensor_type(src, i);
        auto *out = data.data() + header + gguf_get_tensor_offset(dst, i);
        file.seekg(gguf_get_data_offset(src) + gguf_get_tensor_offset(src, i));
        const size_t bytes = gguf_get_tensor_size(src, i);
        if (type == GGML_TYPE_F32) {
            file.read(out, bytes);
        } else if (type == GGML_TYPE_Q8_0) {
            std::vector<char> buf(bytes);
            file.read(buf.data(), bytes);
            ggml_get_type_traits(type)->to_float(buf.data(), reinterpret_cast<float *>(out),
                                                 gguf_get_tensor_size(dst, i) / sizeof(float));
        } else {
            throw std::runtime_error("expected F32 or Q8_0");
        }
    }
    gguf_free(src);
    gguf_free(dst);
    FILE *stream = fmemopen(data.data(), data.size(), "rb");
    if (!stream) throw std::runtime_error("fmemopen failed");
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    auto *model = llama_model_load_from_file_ptr(stream, params);
    fclose(stream);
    return model;
}

int main(int argc, char **argv) try {
    if (argc < 7)
        throw std::runtime_error("expected GGUF, format, repeats, prompt length and tokens");
    const std::string format = argv[2];
    const bool metal = format == "metal-native" || format == "metal-native-flash";
    if (metal) ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    const bool cuda = format.rfind("cuda-", 0) == 0;
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (cuda || metal) {
        const char *name = metal ? "MTL0" : "CUDA0";
        devices[0] = ggml_backend_dev_by_name(name);
        if (!devices[0]) throw std::runtime_error(std::string(name) + " unavailable");
    }
    mp.n_gpu_layers = (cuda || metal) ? 999 : 0;
    mp.devices = devices;
    auto *model = std::strcmp(argv[2] + (cuda ? 5 : 0), "f32") == 0 ? expanded(argv[1], mp)
                                                   : llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int repeats = std::stoi(argv[3]), prompt = std::stoi(argv[4]);
    std::vector<llama_token> tokens;
    for (int i = 5; i < argc; ++i) {
        int id = std::stoi(argv[i]);
        if (id < 0 || id >= vocab) throw std::runtime_error("bad token");
        tokens.push_back(id);
    }
    if (prompt < 1 || prompt >= int(tokens.size()) || repeats < 1)
        throw std::runtime_error("invalid sizes");
    auto cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = 1;
    cp.n_ctx = tokens.size();
    cp.n_batch = cp.n_ubatch = prompt;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.offload_kqv = cp.op_offload = cuda || metal;
    const bool flash = format == "cuda-native-flash" || format == "metal-native-flash";
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation failed");
    auto *batch = llama_batch_ext_init(ctx);
    using Clock = std::chrono::steady_clock;
    // Match the cold first call of the #188 Metal benchmark. Retain the
    // unreported warm-up for historical CPU and CUDA sweeps.
    for (int run = metal ? 1 : 0; run <= repeats; ++run) {
        if (!metal || run > 1) llama_memory_clear(llama_get_memory(ctx), true);
        for (int pos = 0; pos < int(tokens.size());) {
            const auto start = Clock::now();
            llama_batch_ext_clear(batch);
            int count = pos == 0 ? prompt : 1;
            for (int i = 0; i < count; ++i, ++pos) {
                int index = llama_batch_ext_add_token(batch, 0, tokens[pos]);
                if (index < 0 || !llama_batch_ext_set_pos(batch, index, &pos) ||
                    !llama_batch_ext_set_output_logits(batch, index, i == count - 1))
                    throw std::runtime_error("batch construction failed");
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
                throw std::runtime_error("decode failed");
            const float *logits = llama_get_logits_ith(ctx, -1);
            if (!logits) throw std::runtime_error("missing logits");
            auto id = std::max_element(logits, logits + vocab) - logits;
            auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            if (run) std::cout << ns << ' ' << id << '\n';
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
