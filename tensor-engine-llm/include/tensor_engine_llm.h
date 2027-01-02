#ifndef TENSOR_ENGINE_LLM_H
#define TENSOR_ENGINE_LLM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Linux CUDA, built with the c-api Cargo feature. */
#define TE_LLM_ABI_VERSION 1u
#define TE_LLM_NO_EOS UINT32_MAX

enum {
    TE_LLM_OK = 0,
    TE_LLM_INVALID_BUFFER = 8,
    TE_LLM_RESOURCE_EXHAUSTED = 9,
    TE_LLM_INTERNAL = 10,
    TE_LLM_INVALID_MODEL = 11
};

/* Other nonzero Tensor Engine status codes may be returned. */
typedef struct { char message[256]; } te_llm_error;
typedef struct te_llm_granite te_llm_granite;
typedef struct te_llm_batch te_llm_batch;

typedef struct {
    uint64_t id;
    uint32_t token;
    uint8_t finished;
    uint8_t reserved[3];
} te_llm_token;

typedef struct {
    size_t active_requests;
    size_t active_pages;
    size_t idle_pages;
    size_t peak_active_pages;
    size_t reused_pages;
    size_t page_bytes;
} te_llm_batch_stats;

uint32_t te_llm_abi_version(void);

/*
 * Status-returning calls accept NULL for error. On failure the optional
 * error receives a NUL-terminated diagnostic. Other outputs are written only
 * on success. Pointers must be aligned and valid for the given lengths.
 * Output memory must be disjoint from inputs, handles and other outputs.
 */

/* Copy a Granite Q8_0 export. The source buffers can be freed on return. */
uint32_t te_llm_granite_load(const char *metadata, size_t metadata_len,
                            const uint8_t *weights, size_t weights_len,
                            te_llm_granite **out, te_llm_error *error);
void te_llm_granite_release(te_llm_granite *model);

/*
 * Select a CUDA ordinal and upload one copy of the weights. The budget
 * includes workspace and the KV page pool. Each batch keeps its model alive.
 * Call all operations on a handle serially from its creating thread.
 * Release accepts NULL; release each non-null handle exactly once.
 */
uint32_t te_llm_batch_create(const te_llm_granite *model, uint32_t ordinal,
                             size_t budget, size_t slots, size_t chunk,
                             size_t max_pages, te_llm_batch **out,
                             te_llm_error *error);
void te_llm_batch_release(te_llm_batch *batch);

/* Copy a prompt and return its monotonically increasing request ID. */
uint32_t te_llm_batch_submit(te_llm_batch *batch, const uint32_t *prompt,
                             size_t prompt_len, size_t max_new_tokens,
                             uint32_t eos, uint64_t *id, te_llm_error *error);

/*
 * Run one synchronous iteration and return events in submission order.
 * A partial prompt produces no event. Supply capacity for all active
 * requests (or simply the original slot limit). Insufficient capacity
 * returns TE_LLM_INVALID_BUFFER before advancing any request.
 * events can be NULL when capacity is zero.
 */
uint32_t te_llm_batch_step(te_llm_batch *batch, te_llm_token *events,
                           size_t capacity, size_t *count, te_llm_error *error);

/* Cancel a request between steps. A missing or finished ID reports removed=0. */
uint32_t te_llm_batch_cancel(te_llm_batch *batch, uint64_t id,
                             uint8_t *removed, te_llm_error *error);

uint32_t te_llm_batch_get_stats(const te_llm_batch *batch,
                                te_llm_batch_stats *out, te_llm_error *error);

#ifdef __cplusplus
}
#endif
#endif
