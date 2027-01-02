#define _POSIX_C_SOURCE 200809L
#include "tensor_engine_llm.h"

#include <assert.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { REQUESTS = 16, MAX_PROMPT = 128, MAX_NEW = 32, CHUNK = 64 };
static const size_t budget = (size_t)3 << 30;
static te_llm_error error;

typedef struct {
    uint32_t prompt[MAX_PROMPT], tokens[MAX_NEW];
    size_t len, limit, count;
    uint64_t started, ended;
} request;

typedef struct { void *data; size_t len; } mapping;

static mapping map_file(const char *name) {
    int fd = open(name, O_RDONLY);
    struct stat info;
    assert(fd >= 0 && fstat(fd, &info) == 0 && info.st_size > 0);
    mapping file = {mmap(NULL, (size_t)info.st_size, PROT_READ, MAP_PRIVATE, fd, 0),
                    (size_t)info.st_size};
    assert(file.data != MAP_FAILED && close(fd) == 0);
    return file;
}

static uint64_t now(void) {
    struct timespec time;
    assert(clock_gettime(CLOCK_MONOTONIC, &time) == 0);
    return (uint64_t)time.tv_sec * UINT64_C(1000000000) + (uint64_t)time.tv_nsec;
}

static void check(uint32_t status) {
    if (status) {
        fprintf(stderr, "status %" PRIu32 ": %s\n", status, error.message);
        exit(1);
    }
}

static void benchmark(const te_llm_granite *model, const request *work) {
    const size_t counts[] = {1, 2, 4, 8};
    for (size_t j = 0; j < sizeof(counts) / sizeof(counts[0]); ++j) {
        const size_t slots = counts[j];
        te_llm_batch *batch;
        check(te_llm_batch_create(model, 0, budget, slots, CHUNK, slots * 12, &batch, &error));
        uint64_t warm;
        size_t n;
        te_llm_token events[8];
        check(te_llm_batch_submit(batch, work[0].prompt, work[0].len, 1,
                                  TE_LLM_NO_EOS, &warm, &error));
        check(te_llm_batch_step(batch, events, slots, &n, &error));
        assert(n == 1 && events[0].id == warm && events[0].finished);

        for (size_t round = 0; round < 5; ++round) {
            request req[REQUESTS];
            for (size_t i = 0; i < REQUESTS; ++i)
                req[i] = work[i];
            size_t submitted = 0, finished = 0, steps = 0;
            const uint64_t base = warm + 1 + round * REQUESTS;
            const uint64_t start = now();
            while (finished < REQUESTS) {
                while (submitted < REQUESTS && submitted - finished < slots) {
                    request *r = &req[submitted];
                    uint64_t id;
                    r->started = now();
                    check(te_llm_batch_submit(batch, r->prompt, r->len, r->limit,
                                              TE_LLM_NO_EOS, &id, &error));
                    assert(id == base + submitted++);
                }
                check(te_llm_batch_step(batch, events, slots, &n, &error));
                const uint64_t tick = now();
                ++steps;
                for (size_t i = 0; i < n; ++i) {
                    const te_llm_token *e = &events[i];
                    assert(i == 0 || events[i - 1].id < e->id);
                    assert(e->id >= base && e->id - base < submitted);
                    request *r = &req[e->id - base];
                    assert(r->count < r->limit);
                    r->tokens[r->count++] = e->token;
                    assert(e->finished == (r->count == r->limit));
                    if (e->finished) {
                        r->ended = tick;
                        ++finished;
                    }
                }
            }
            const uint64_t elapsed = now() - start;
            te_llm_batch_stats stats;
            check(te_llm_batch_get_stats(batch, &stats, &error));
            assert(stats.active_requests == 0 && stats.active_pages == 0);
            printf("round,%zu,%zu,%" PRIu64 ",%zu,%zu,%zu\n", slots, round, elapsed,
                   steps, stats.peak_active_pages, stats.reused_pages);
            for (size_t i = 0; i < REQUESTS; ++i) {
                printf("request,%zu,%zu,%zu,%" PRIu64, slots, round, i,
                       req[i].ended - req[i].started);
                for (size_t k = 0; k < req[i].count; ++k)
                    printf(",%" PRIu32, req[i].tokens[k]);
                puts("");
            }
        }
        te_llm_batch_release(batch);
    }
}

/* Takes ownership of the model handle and releases it before GPU calls. */
static void validate(te_llm_granite *model, const request *work) {
    te_llm_batch *batch = NULL;
    assert(te_llm_batch_create(model, 0, 1, 1, 16, 4, &batch, &error) ==
           TE_LLM_RESOURCE_EXHAUSTED && batch == NULL);
    check(te_llm_batch_create(model, 0, budget, 1, 16, 4, &batch, &error));
    te_llm_granite_release(model);
    uint64_t id = UINT64_MAX;
    assert(te_llm_batch_submit(batch, NULL, 1, 1, TE_LLM_NO_EOS, &id, &error) ==
           TE_LLM_INVALID_BUFFER && id == UINT64_MAX);
    const uint32_t bad = UINT32_MAX;
    assert(te_llm_batch_submit(batch, &bad, 1, 1, TE_LLM_NO_EOS, &id, &error) ==
           TE_LLM_INVALID_BUFFER && id == UINT64_MAX);
    size_t n = 42;
    check(te_llm_batch_step(batch, NULL, 0, &n, &error));
    assert(n == 0);
    check(te_llm_batch_submit(batch, work[2].prompt, 33, 4, TE_LLM_NO_EOS, &id, &error));
    assert(id == 0);
    assert(te_llm_batch_step(batch, NULL, 0, &n, &error) == TE_LLM_INVALID_BUFFER && n == 0);
    te_llm_batch_stats stats;
    check(te_llm_batch_get_stats(batch, &stats, &error));
    assert(stats.active_requests == 1 && stats.active_pages == 0);
    uint64_t retry;
    assert(te_llm_batch_submit(batch, work[0].prompt, 17, 1, TE_LLM_NO_EOS,
                               &retry, &error) == TE_LLM_RESOURCE_EXHAUSTED);
    te_llm_token event;
    check(te_llm_batch_step(batch, &event, 1, &n, &error));
    assert(n == 0);
    check(te_llm_batch_get_stats(batch, &stats, &error));
    assert(stats.active_pages == 1);
    uint8_t removed;
    check(te_llm_batch_cancel(batch, id, &removed, &error));
    assert(removed == 1);
    check(te_llm_batch_cancel(batch, id, &removed, &error));
    assert(removed == 0);
    check(te_llm_batch_get_stats(batch, &stats, &error));
    assert(stats.active_requests == 0 && stats.active_pages == 0 && stats.idle_pages == 1);
    uint32_t eos = TE_LLM_NO_EOS;
    for (uint64_t pass = 0; pass < 2; ++pass) {
        check(te_llm_batch_submit(batch, work[0].prompt, 17, pass ? 4 : 1, eos,
                                  &retry, &error));
        assert(retry == id + pass + 1);
        check(te_llm_batch_step(batch, &event, 1, &n, &error));
        assert(n == 0);
        check(te_llm_batch_step(batch, &event, 1, &n, &error));
        assert(n == 1 && event.id == retry && event.finished);
        if (pass)
            assert(event.token == eos);
        eos = event.token;
    }
    check(te_llm_batch_get_stats(batch, &stats, &error));
    assert(stats.active_pages == 0 && stats.reused_pages >= 3);
    te_llm_batch_release(batch);
    te_llm_batch_release(NULL);
    te_llm_granite_release(NULL);
    fprintf(stderr, "C ABI ordering, short buffer, budget, cancellation, reuse, EOS and lifetime passed\n");
}

int main(int argc, char **argv) {
    assert(argc == 4 && te_llm_abi_version() == TE_LLM_ABI_VERSION);
    FILE *file = fopen(argv[3], "r");
    assert(file);
    request work[REQUESTS] = {0};
    for (size_t i = 0; i < REQUESTS; ++i) {
        request *r = &work[i];
        assert(fscanf(file, "%zu %zu", &r->len, &r->limit) == 2);
        assert(r->len > 0 && r->len <= MAX_PROMPT && r->limit > 0 && r->limit <= MAX_NEW);
        for (size_t k = 0; k < r->len; ++k)
            assert(fscanf(file, "%" SCNu32, &r->prompt[k]) == 1);
    }
    fclose(file);
    const mapping meta = map_file(argv[1]), weights = map_file(argv[2]);
    te_llm_granite *model = NULL;
    assert(te_llm_granite_load("invalid", 7, NULL, 0, &model, &error) ==
           TE_LLM_INVALID_MODEL && model == NULL && error.message[0]);
    check(te_llm_granite_load(meta.data, meta.len, weights.data, weights.len, &model, &error));
    assert(munmap(meta.data, meta.len) == 0 && munmap(weights.data, weights.len) == 0);
    benchmark(model, work);
    validate(model, work);
}
