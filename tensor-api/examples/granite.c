/*
 * Runs a Granite MoE language model through the C ABI.
 *
 * The directory is the one that tensor-runtime/examples/granite/export.py
 * wrote and to which the Rust example of the same name added `graph.txt`:
 *
 *   cargo build --release
 *   cc -O2 -I tensor-api/include tensor-api/examples/granite.c \
 *      target/release/libtensor_engine.a -lpthread -ldl -lm -o granite
 *   ./granite model 40 1318 18926 432 971
 *
 * The graph computes (next token, new cache) = step(tokens, cache). Its
 * inputs are described in the Rust example.
 */
#define _POSIX_C_SOURCE 200809L

#include "tensor_engine.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { FIXED_INPUTS = 5 };

static void fail(const char *what, const char *why) {
    fprintf(stderr, "%s: %s\n", what, why);
    exit(1);
}

static void *allocate(size_t size) {
    void *memory = malloc(size ? size : 1);
    if (!memory)
        fail("malloc", "out of memory");
    return memory;
}

/* The file must not be empty. */
static const void *map_file(const char *directory, const char *name, size_t *size) {
    char path[4096];
    struct stat info;
    void *data;
    int file;
    snprintf(path, sizeof path, "%s/%s", directory, name);
    file = open(path, O_RDONLY);
    if (file < 0 || fstat(file, &info) != 0)
        fail(path, "cannot open");
    *size = (size_t)info.st_size;
    data = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, file, 0);
    if (data == MAP_FAILED)
        fail(path, "cannot map");
    close(file);
    return data;
}

typedef struct {
    uint64_t layers, embedding, heads, kv_heads;
    double rope_base;
    te_weight *weights;
    uint64_t weight_count;
} model_info;

static model_info read_info(const char *directory) {
    model_info info = {0};
    char path[4096], line[512], name[256];
    double value;
    size_t size;
    const float *data = (const float *)map_file(directory, "weights.bin", &size);
    FILE *file;
    snprintf(path, sizeof path, "%s/model.txt", directory);
    file = fopen(path, "r");
    if (!file)
        fail(path, "cannot open");
    while (fgets(line, sizeof line, file)) {
        unsigned long long position, dims[3];
        int rank;
        if (sscanf(line, "parameter %255s %lf", name, &value) == 2) {
            if (!strcmp(name, "layers")) info.layers = (uint64_t)value;
            if (!strcmp(name, "embedding")) info.embedding = (uint64_t)value;
            if (!strcmp(name, "heads")) info.heads = (uint64_t)value;
            if (!strcmp(name, "kv_heads")) info.kv_heads = (uint64_t)value;
            if (!strcmp(name, "rope_base")) info.rope_base = value;
            continue;
        }
        rank = sscanf(line, "tensor %255s %llu %llu %llu %llu", name, &position,
                      &dims[0], &dims[1], &dims[2]) - 2;
        if (rank < 1)
            fail(path, line);
        {
            uint64_t *shape = (uint64_t *)allocate((size_t)rank * sizeof *shape);
            uint64_t count = 1;
            te_weight *weight;
            int i;
            for (i = 0; i < rank; i++)
                count *= shape[i] = dims[i];
            if ((position + count) * sizeof *data > size)
                fail(name, "is outside of weights.bin");
            info.weights = (te_weight *)realloc(
                info.weights, (info.weight_count + 1) * sizeof *info.weights);
            if (!info.weights)
                fail("realloc", "out of memory");
            weight = &info.weights[info.weight_count++];
            weight->descriptor.dtype = TE_FLOAT32;
            weight->descriptor.rank = (uint32_t)rank;
            weight->descriptor.shape = shape;
            weight->data = data + position;
            weight->byte_len = count * sizeof *data;
        }
    }
    fclose(file);
    return info;
}

static te_batch input(uint32_t dtype, uint32_t rank, const uint64_t *shape, const void *data) {
    te_batch batch;
    uint32_t i;
    batch.descriptor.dtype = dtype;
    batch.descriptor.rank = rank;
    batch.descriptor.shape = shape;
    batch.data = data;
    batch.byte_len = 4;
    for (i = 0; i < rank; i++)
        batch.byte_len *= shape[i];
    batch.rows = 1;
    batch.is_constant = 0;
    return batch;
}

/* Replaces the `cache` of `old` tokens by one that includes the new tokens. */
static uint32_t step(const te_model *model, const model_info *info,
                     const uint32_t *tokens, uint64_t n, uint64_t old, void **cache) {
    const uint64_t head = info->embedding / info->heads, all = old + n;
    const uint64_t tensors = 2 * info->layers;
    const uint64_t input_count = FIXED_INPUTS + tensors, output_count = 1 + tensors;
    const uint64_t token_shape[] = {n}, angle_shape[] = {n, head / 2, 1};
    const uint64_t mask_shape[] = {n, all}, last_shape[] = {1};
    const uint64_t cache_shape[] = {info->kv_heads, old, head};
    float *cosines = (float *)allocate(n * (head / 2) * sizeof(float));
    float *sines = (float *)allocate(n * (head / 2) * sizeof(float));
    float *mask = (float *)allocate(n * all * sizeof(float));
    te_batch *inputs = (te_batch *)allocate(input_count * sizeof *inputs);
    te_descriptor *types = (te_descriptor *)allocate(input_count * sizeof *types);
    te_model_result *results = (te_model_result *)allocate(output_count * sizeof *results);
    te_batch_output *outputs = (te_batch_output *)allocate(output_count * sizeof *outputs);
    const uint32_t last = (uint32_t)(n - 1);
    uint32_t next;
    uint64_t i, j;
    te_error error;

    for (i = 0; i < n; i++) {
        for (j = 0; j < head / 2; j++) {
            double angle = (double)(old + i) * pow(info->rope_base, -2.0 * (double)j / (double)head);
            cosines[i * (head / 2) + j] = (float)cos(angle);
            sines[i * (head / 2) + j] = (float)sin(angle);
        }
        for (j = 0; j < all; j++)
            mask[i * all + j] = j <= old + i ? 0.0f : -INFINITY;
    }
    inputs[0] = input(TE_UINT32, 1, token_shape, tokens);
    inputs[1] = input(TE_FLOAT32, 3, angle_shape, cosines);
    inputs[2] = input(TE_FLOAT32, 3, angle_shape, sines);
    inputs[3] = input(TE_FLOAT32, 2, mask_shape, mask);
    inputs[4] = input(TE_UINT32, 1, last_shape, &last);
    for (i = 0; i < tensors; i++)
        inputs[FIXED_INPUTS + i] = input(TE_FLOAT32, 3, cache_shape, cache[i]);
    for (i = 0; i < input_count; i++)
        types[i] = inputs[i].descriptor;

    if (te_model_resolve(model, types, input_count, 1, results, output_count, &error) != TE_OK)
        fail("te_model_resolve", error.message);
    if (results[0].dtype != TE_UINT32 || results[0].byte_len != sizeof next)
        fail("te_model_resolve", "the first output is not one token");
    for (i = 0; i < output_count; i++) {
        outputs[i].descriptor.dtype = results[i].dtype;
        outputs[i].descriptor.rank = results[i].rank;
        outputs[i].descriptor.shape = results[i].shape;
        outputs[i].data = i == 0 ? (void *)&next : allocate(results[i].byte_len);
        outputs[i].byte_len = results[i].byte_len;
        outputs[i].rows = 1;
    }
    if (te_model_execute(model, inputs, input_count, outputs, output_count, &error) != TE_OK)
        fail("te_model_execute", error.message);

    for (i = 0; i < tensors; i++) {
        free(cache[i]);
        cache[i] = outputs[1 + i].data;
    }
    free(outputs);
    free(results);
    free(types);
    free(inputs);
    free(mask);
    free(sines);
    free(cosines);
    return next;
}

static double seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    model_info info;
    const char *graph;
    size_t graph_size;
    te_model *model;
    te_error error;
    uint32_t *tokens;
    void **cache;
    uint64_t n, old = 0, i;
    long count, k;
    double start, prompt = 0;

    if (argc < 4 || (count = atol(argv[2])) < 1)
        fail("usage", "granite <directory> <count> <token>...");
    if (te_abi_version() != TE_ABI_VERSION)
        fail("te_abi_version", "header and library differ");

    info = read_info(argv[1]);
    graph = (const char *)map_file(argv[1], "graph.txt", &graph_size);
    if (te_model_load(graph, graph_size, info.weights, info.weight_count, &model, &error) != TE_OK)
        fail("te_model_load", error.message);
    if (te_model_input_count(model) != FIXED_INPUTS + 2 * info.layers ||
        te_model_output_count(model) != 1 + 2 * info.layers)
        fail("graph.txt", "does not fit model.txt");

    n = (uint64_t)argc - 3;
    tokens = (uint32_t *)allocate(n * sizeof *tokens);
    for (i = 0; i < n; i++)
        tokens[i] = (uint32_t)strtoul(argv[3 + i], NULL, 10);
    cache = (void **)allocate(2 * info.layers * sizeof *cache);
    for (i = 0; i < 2 * info.layers; i++)
        cache[i] = NULL;

    start = seconds();
    for (k = 0; k < count; k++) {
        uint32_t next = step(model, &info, tokens, n, old, cache);
        printf(k == 0 ? "[%u" : ", %u", next);
        old += n;
        n = 1;
        tokens[0] = next;
        if (k == 0) {
            prompt = seconds() - start;
            start = seconds();
        }
    }
    printf("]\n");
    fprintf(stderr, "prompt: %.3f s", prompt);
    if (count > 1)
        fprintf(stderr, "; then %.4f s per token", (seconds() - start) / (double)(count - 1));
    fprintf(stderr, "\n");

    te_model_release(model);
    for (i = 0; i < 2 * info.layers; i++)
        free(cache[i]);
    for (i = 0; i < info.weight_count; i++)
        free((void *)info.weights[i].descriptor.shape);
    free(info.weights);
    free(cache);
    free(tokens);
    return 0;
}
