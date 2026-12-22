#pragma once

#include "llama.h"

#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "common/json.h"

struct marrow_engine_config {
    float    cycle_secs      = 300.0f;
    uint32_t survival_rounds = 16;
    float    rem_eta_mult    = 10.0f;
    float    noise           = 0.02f;
    uint32_t meta_mint_every = 8;
    uint32_t haunt_topk      = 8;
    bool     enabled         = false;
};

struct marrow_entry {
    std::vector<llama_token> tail;
    std::vector<llama_token> seq;
    llama_token word = LLAMA_TOKEN_NULL;
    float p          = 1.0f;
    float tag        = 1.0f;
    float surprise   = 1.0f;
    bool  near_miss  = false;
    bool  pinned     = false;
    uint64_t no      = 0;
};

using marrow_step_fn = std::function<bool(const std::vector<llama_token> & toks,
        float reward, float eta, bool exact, float noise, float & surprise)>;

struct marrow_engine {
    marrow_engine(const llama_model * model, const llama_vocab * vocab);
    ~marrow_engine();

    marrow_engine_config config;
    marrow_step_fn dream_step;

    void observe(const std::vector<llama_token> & tail, const std::vector<llama_token> & gen);
    void pin(llama_token word);

    common_json cycle_report() const;
    common_json buffer_report() const;

private:
    const llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;

    mutable std::mutex buf_mu;
    std::vector<marrow_entry> buf;
    uint64_t next_no = 1;

    mutable std::mutex cyc_mu;
    common_json last_cycle = common_json::object();

    std::thread worker;
    std::atomic<bool> stop{false};
    std::atomic<bool> busy{false};
    int  idle_secs = 0;
    int  fires     = 0;
    uint32_t nrem_count = 0;

    void run();
    void cycle();
    common_json nrem();
    common_json rem();
    void survival(const std::set<llama_token> & recruited, int & emptied);
    void meta_mint(bool & minted);
    void drift_gate(int & gated, int & baked);
    void replay(marrow_entry & e, float eta, float noise);
    void add_entry(const std::vector<llama_token> & tail, const std::vector<llama_token> & seq,
            llama_token word, float p, bool near_miss);

    // per-word unrecruited NREM cycles; the pushdown branch of a replay of
    // another word's dream resets vital age, so survival also counts cycles
    // since the word was last an entry of its own
    std::map<llama_token, int> missed;
    std::set<llama_token> emptied_set;

    // per-word drift from the last NREM; the velocity gate compares the
    // current drift to this to decide whether a word is still moving
    std::map<llama_token, float> prev_drift;
};
