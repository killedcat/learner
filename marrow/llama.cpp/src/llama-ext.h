#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// ⟡0007 marrow — the living pad vocabulary
// register a minted token (piece must be free of latin letters) and initialize
// its embedding row as the mean of the dequantized rows of the given source
// tokens; returns the new id, or LLAMA_TOKEN_NULL if the piece is already worn
// or the pad table is full
LLAMA_API llama_token llama_vocab_marrow_add(const struct llama_model * model, const char * piece,
        const llama_token * sources, uint32_t n_sources);
// write (overwrite) one marrow row in fp32; the graph picks it up at the next decode
LLAMA_API void llama_vocab_marrow_set_row(const struct llama_model * model, llama_token id,
        const float * row, int64_t n_embd);
// ⟡0008: the dreamed drift accumulates onto the living row — a dream adds,
// it never replaces
LLAMA_API void llama_vocab_marrow_add_row(const struct llama_model * model, llama_token id,
        const float * delta, int64_t n_embd);
// ⟡0008: the birth row
LLAMA_API bool llama_vocab_marrow_birth_row(const struct llama_model * model, llama_token id,
        float * out, int64_t n_embd);
LLAMA_API bool llama_vocab_marrow_save(const struct llama_model * model, const char * path);
LLAMA_API bool llama_vocab_marrow_load(const struct llama_model * model, const char * path);
LLAMA_API bool llama_vocab_marrow_is_minted(const struct llama_model * model, llama_token id);
LLAMA_API void llama_vocab_marrow_dream(float boost);
LLAMA_API float llama_vocab_marrow_dreaming(void);
LLAMA_API void llama_vocab_marrow_dream_apply(const struct llama_model * model, llama_token id,
        const float * delta, float eta, int64_t n_embd);
LLAMA_API void llama_vocab_marrow_renormalize(const struct llama_model * model, float alpha, int64_t n_embd);
LLAMA_API void llama_vocab_marrow_empty_row(const struct llama_model * model, llama_token id);
LLAMA_API void llama_vocab_marrow_wear(const struct llama_model * model, llama_token id, float amount);
LLAMA_API void llama_vocab_marrow_tick(const struct llama_model * model);
LLAMA_API uint32_t llama_vocab_marrow_vital_age(const struct llama_model * model, llama_token id);
LLAMA_API void llama_vocab_marrow_set_capacity(const struct llama_model * model, uint32_t cap);
LLAMA_API llama_token llama_vocab_marrow_add2(const struct llama_model * model, const char * piece,
        const llama_token * sources, uint32_t n_sources, bool inherit, bool relation = false);
LLAMA_API void llama_vocab_marrow_snap_birth(const struct llama_model * model, llama_token id,
        const float * row, int64_t n_embd);
LLAMA_API uint32_t llama_vocab_marrow_sources_copy(const struct llama_model * model, llama_token id,
        llama_token * out, uint32_t max);
LLAMA_API bool llama_model_is_moe(const struct llama_model * model);
// ⟡0008: the first ingredient of a symbol's birth (its anchor word), or
// LLAMA_TOKEN_NULL for symbols minted from nothing
LLAMA_API llama_token llama_vocab_marrow_anchor(const struct llama_model * model, llama_token id);
// ⟡0008: the living pad rows, borrowed in place (caller holds marrow_lock)
LLAMA_API const float * llama_vocab_marrow_rows(const struct llama_model * model);
LLAMA_API void llama_vocab_marrow_lock(const struct llama_model * model);
LLAMA_API void llama_vocab_marrow_unlock(const struct llama_model * model);
// number of minted rows so far
LLAMA_API uint32_t llama_vocab_marrow_count(const struct llama_model * model);

// ⟡0009 haunting — while on, the sampler records a minted word that nearly won
// a sample (its rank against all candidates is below topk) into a small ring
// that the dreamer drains
LLAMA_API void llama_vocab_marrow_haunt_set(const struct llama_model * model, bool on, uint32_t topk);
LLAMA_API bool llama_vocab_marrow_haunting(const struct llama_model * model);
LLAMA_API uint32_t llama_vocab_marrow_haunt_topk(const struct llama_model * model);
LLAMA_API void llama_vocab_marrow_haunt_push(const struct llama_model * model, llama_token id, float p);
LLAMA_API uint32_t llama_vocab_marrow_haunt_drain(const struct llama_model * model,
        std::vector<llama_token> & out_ids, std::vector<float> & out_p, uint32_t max);

// the pad rows of the last graph built by opt_epoch_iter (post optimizer step), read before the context is freed
LLAMA_API uint32_t llama_context_opt_marrow_pad_rows(const struct llama_context * ctx,
        float * out, uint32_t n_rows, int64_t n_embd);

// positions whose prediction the training loss reads (empty = every position)
LLAMA_API void llama_context_set_train_targets(struct llama_context * ctx, const int32_t * positions, uint32_t n);

// dissolve a minted symbol: it stays in the pad table (frozen, harmless) but can
// no longer be sampled and /step no longer sees it as minted
LLAMA_API void llama_vocab_marrow_retire(const struct llama_model * model, llama_token id);
// true if the minted symbol has been dissolved and can no longer be sampled
LLAMA_API bool llama_vocab_marrow_is_retired(const struct llama_model * model, llama_token id);
// number of tokens in the frozen base vocabulary; minted ids live above it
LLAMA_API uint32_t llama_vocab_n_tokens_base(const struct llama_model * model);

// ⟡0007 waking — recruit a frozen base word into the living marrow. the clone
// carries the same coat (piece) as the base token but owns its own trainable
// pad row, initialized as the base row itself; the base stays frozen and keeps
// answering for the piece on the encode path, while the clone drifts under
// reward. waking is a birth like mint: idempotent per base word, never reset.
// returns the clone id, or LLAMA_TOKEN_NULL if the pad is full or id is base.
LLAMA_API llama_token llama_vocab_marrow_wake(const struct llama_model * model, llama_token base_id);

// ⟡0007 sedimentation — the inverse of waking. write the clone's learned pad
// row back into the frozen base table's row for its word (dequantize row,
// requantize in the base coat, overwrite in place), so the dream's residue
// mineralizes into bedrock. the caller then retires the clone. returns true
// if the row was baked.
LLAMA_API bool llama_vocab_marrow_bake(const struct llama_model * model, llama_token clone_id);

// ⟡0007: re-apply the ledger's sediment section to the base coat after load,
// so bake drift persists across process restarts
LLAMA_API void llama_vocab_marrow_sediment_apply(const struct llama_model * model);

// ⟡0008 echo plumbing — the frozen embedding table, described so the server
// can borrow it in place for a gemm without copying a byte
LLAMA_API int64_t llama_model_tok_embd_ne0(const struct llama_model * model);
LLAMA_API int64_t llama_model_tok_embd_ne1(const struct llama_model * model);
LLAMA_API int llama_model_tok_embd_type(const struct llama_model * model);
LLAMA_API const void * llama_model_tok_embd_data(const struct llama_model * model);
LLAMA_API size_t llama_model_tok_embd_row_stride(const struct llama_model * model);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
