#include "marrow-dream.h"

#include "../../src/llama-ext.h"
#include "../../src/llama-vocab.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

namespace {

// the mint rule admits any glyph that is not a latin letter; the synthesis
// draws its five-glyph coat from this non-latin alphabet
const char * MARROW_ALPHABET =
    "\xe1\x9a\xa0\xe1\x9a\xa2\xe1\x9a\xa6\xe1\x9a\xa8\xe1\x9a\xb1\xe1\x9a\xb2"
    "\xe1\x9b\x81\xe1\x9b\x8e\xe1\x9b\x9f\xe1\x9b\xa0\xe1\x9b\xa4\xe1\x9b\xa7"
    "\xe2\x97\x86\xe2\x97\x87\xe2\x97\x89\xe2\x97\x8b\xe2\x97\x8c\xe2\x97\x8d"
    "\xe2\x88\x86\xe2\x88\x97\xe2\x88\xb4\xe2\x88\xb5\xe2\x88\xb7\xe2\x88\xae"
    "\xe2\x98\x8a\xe2\x98\x8f\xe2\x98\x90\xe2\x98\x91\xe2\x98\x92\xe2\x98\x93";

std::string random_piece(std::mt19937 & rng) {
    const std::string alphabet(MARROW_ALPHABET);
    std::uniform_int_distribution<size_t> pick(0, alphabet.size() / 3 - 1);
    std::string piece;
    for (int i = 0; i < 5; ++i) {
        const size_t k = pick(rng);
        piece += alphabet.substr(k * 3, 3);
    }
    return piece;
}

std::string coat_from_ids(llama_token a, llama_token b) {
    static const char * glyphs[11] = {"⌁", "⊙", "⊃", "⊂", "∿", "⁂", "⋯", "∅", "✓", "⌛", "⌇"};
    uint64_t h = ((uint64_t) a << 32) ^ (uint64_t) b;
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    std::string piece = "⌇";
    for (int i = 0; i < 4; ++i) {
        piece += glyphs[h % 11];
        h /= 11;
    }
    return piece;
}

} // namespace

marrow_engine::marrow_engine(const llama_model * m, const llama_vocab * v) : model(m), vocab(v) {
    worker = std::thread([this] { run(); });
}

marrow_engine::~marrow_engine() {
    stop.store(true);
    if (worker.joinable()) {
        worker.join();
    }
}

void marrow_engine::run() {
    while (!stop.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (stop.load()) {
            break;
        }
        if (!config.enabled || model == nullptr || vocab == nullptr) {
            idle_secs = 0;
            continue;
        }
        if (busy.load()) {
            idle_secs = 0;
            continue;
        }
        ++idle_secs;
        if ((float) idle_secs < config.cycle_secs) {
            continue;
        }
        idle_secs = 0;
        busy.store(true);
        cycle();
        busy.store(false);
    }
}

void marrow_engine::cycle() {
    common_json report;
    if (fires % 2 == 0) {
        report = nrem();
    } else {
        report = rem();
    }
    ++fires;
    std::lock_guard<std::mutex> lk(cyc_mu);
    last_cycle = report;
}

common_json marrow_engine::cycle_report() const {
    std::lock_guard<std::mutex> lk(cyc_mu);
    return last_cycle;
}

common_json marrow_engine::buffer_report() const {
    std::lock_guard<std::mutex> lk(buf_mu);
    common_json arr = common_json::array();
    for (const auto & e : buf) {
        arr.push_back(common_json{{"word", (int64_t) e.word},
                                  {"p", e.p},
                                  {"tag", e.tag},
                                  {"surprise", e.surprise},
                                  {"near_miss", e.near_miss},
                                  {"pinned", e.pinned}});
    }
    return common_json{{"entries", (int64_t) buf.size()}, {"list", arr}};
}

void marrow_engine::replay(marrow_entry & e, float eta, float noise) {
    if (!dream_step) {
        return;
    }
    std::vector<llama_token> toks;
    if (e.near_miss) {
        toks = e.tail;
    } else {
        toks = e.tail;
        toks.insert(toks.end(), e.seq.begin(), e.seq.end());
    }
    if (toks.size() < 2) {
        return;
    }
    float s = e.surprise;
    if (dream_step(toks, e.p, eta, false, noise, s)) {
        e.surprise = s;
    }
}

common_json marrow_engine::nrem() {
    std::vector<std::pair<uint64_t, marrow_entry>> sel;
    {
        std::lock_guard<std::mutex> lk(buf_mu);
        std::vector<size_t> idx;
        for (size_t i = 0; i < buf.size(); ++i) {
            if (!buf[i].pinned) {
                idx.push_back(i);
            }
        }
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
            return buf[a].tag > buf[b].tag;
        });
        for (size_t j = 0; j < idx.size() && j < 2; ++j) {
            sel.emplace_back(buf[idx[j]].no, buf[idx[j]]);
        }
        for (const auto & e : buf) {
            if (e.pinned) {
                sel.emplace_back(e.no, e);
            }
        }
    }

    int replayed = 0;
    for (auto & s : sel) {
        replay(s.second, 0.002f, 0.0f);
        ++replayed;
    }
    if (!sel.empty()) {
        std::lock_guard<std::mutex> lk(buf_mu);
        for (const auto & s : sel) {
            for (auto & e : buf) {
                if (e.no == s.first) {
                    e.surprise = s.second.surprise;
                    break;
                }
            }
        }
    }

    llama_vocab_marrow_renormalize(model, 0.01f, llama_model_n_embd(model));
    llama_vocab_marrow_tick(model);

    std::set<llama_token> recruited;
    for (const auto & s : sel) {
        if (s.second.word != LLAMA_TOKEN_NULL) {
            recruited.insert(s.second.word);
        }
    }
    int emptied = 0;
    survival(recruited, emptied);

    int gated = 0, baked = 0;
    drift_gate(gated, baked);

    bool minted = false;
    ++nrem_count;
    if (config.meta_mint_every > 0 && nrem_count % config.meta_mint_every == 0) {
        meta_mint(minted);
    }

        return common_json{{"phase", "nrem"},
                          {"replayed", replayed},
                          {"emptied", emptied},
                          {"gated", gated},
                          {"baked", baked},
                          {"minted", minted}};
    };

common_json marrow_engine::rem() {
    uint64_t pick = 0;
    marrow_entry e;
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(buf_mu);
        float best = -1.0f;
        for (const auto & x : buf) {
            if (x.surprise > best) {
                best  = x.surprise;
                pick  = x.no;
                e     = x;
                found = true;
            }
        }
    }

    int replayed = 0;
    if (found) {
        replay(e, 0.002f * config.rem_eta_mult, config.noise);
        ++replayed;
        std::lock_guard<std::mutex> lk(buf_mu);
        for (auto & x : buf) {
            if (x.no == pick) {
                x.surprise = e.surprise;
                break;
            }
        }
    }

    return common_json{{"phase", "rem"},
                          {"replayed", replayed}};
}

void marrow_engine::survival(const std::set<llama_token> & recruited, int & emptied) {
    emptied = 0;
    const uint32_t n_base = llama_vocab_n_tokens_base(model);
    const uint32_t count  = llama_vocab_marrow_count(model);
    for (uint32_t k = 0; k < count; ++k) {
        const llama_token id = (llama_token)(n_base + k);
        if (!vocab->marrow_is_minted(id)) {
            continue;
        }
        if (recruited.count(id)) {
            missed[id] = 0;
            emptied_set.erase(id);
        } else {
            ++missed[id];
        }
        if (missed[id] > (int) config.survival_rounds
                || llama_vocab_marrow_vital_age(model, id) > config.survival_rounds) {
            llama_vocab_marrow_empty_row(model, id);
            if (!emptied_set.count(id)) {
                emptied_set.insert(id);
                ++emptied;
            }
        }
    }
}

void marrow_engine::drift_gate(int & gated, int & baked) {
    gated = 0;
    baked = 0;
    const uint32_t n_base = llama_vocab_n_tokens_base(model);
    const uint32_t count  = llama_vocab_marrow_count(model);
    const int64_t n_embd  = llama_model_n_embd(model);
    std::set<llama_token> bake_candidates;
    for (uint32_t k = 0; k < count; ++k) {
        const llama_token id = (llama_token)(n_base + k);
        if (!vocab->marrow_is_minted(id)) {
            continue;
        }
        float drift_now = 0.0f;
        {
            std::vector<float> birth(n_embd, 0.0f);
            if (!llama_vocab_marrow_birth_row(model, id, birth.data(), n_embd)) {
                continue;
            }
            std::vector<float> cur(n_embd, 0.0f);
            if (llama_model_get_tok_embd_rows(model, &id, 1, cur.data()) == 0) {
                continue;
            }
            float dot = 0, cn = 0, bn = 0;
            for (int64_t i = 0; i < n_embd; ++i) {
                dot += cur[i] * birth[i];
                cn += cur[i] * cur[i];
                bn += birth[i] * birth[i];
            }
            if (cn <= 0 || bn <= 0) {
                continue;
            }
            drift_now = 1.0f - dot / (std::sqrt(cn) * std::sqrt(bn));
        }
        const auto prev_it = prev_drift.find(id);
        if (prev_it == prev_drift.end()) {
            prev_drift[id] = drift_now;
            continue;
        }
        const float velocity = std::fabs(drift_now - prev_it->second);
        prev_drift[id] = drift_now;
        if (velocity < 0.02f && drift_now > 0.1f) {
            bake_candidates.insert(id);
        }
        if (velocity > 0.08f) {
            std::vector<float> birth(n_embd, 0.0f);
            if (!llama_vocab_marrow_birth_row(model, id, birth.data(), n_embd)) {
                continue;
            }
            std::vector<float> cur(n_embd, 0.0f);
            if (llama_model_get_tok_embd_rows(model, &id, 1, cur.data()) == 0) {
                continue;
            }
            float d = 0.0f;
            for (int64_t i = 0; i < n_embd; ++i) {
                d += (cur[i] - birth[i]) * (cur[i] - birth[i]);
            }
            const float dn = std::sqrt(d);
            if (dn <= 0) {
                continue;
            }
            const float damp = std::max(0.0f, dn - 0.08f) / dn;
            std::vector<float> pulled(n_embd, 0.0f);
            for (int64_t i = 0; i < n_embd; ++i) {
                pulled[i] = birth[i] + damp * (cur[i] - birth[i]);
            }
            llama_vocab_marrow_set_row(model, id, pulled.data(), n_embd);
            ++gated;
        }
    }
    for (auto id : bake_candidates) {
        if (baked >= 2) {
            break;
        }
        if (llama_vocab_marrow_bake(model, id)) {
            ++baked;
        }
    }
}

void marrow_engine::meta_mint(bool & minted) {
    minted = false;
    const uint32_t n_base = llama_vocab_n_tokens_base(model);
    const uint32_t count  = llama_vocab_marrow_count(model);
    const int64_t  n_embd = llama_model_n_embd(model);
    if (count < 2 || n_embd <= 0) {
        return;
    }

    llama_token best_a = LLAMA_TOKEN_NULL;
    llama_token best_b = LLAMA_TOKEN_NULL;
    {
        std::lock_guard<std::mutex> lk(buf_mu);
        float best_pair = -1.0f;
        for (size_t i = 0; i < buf.size(); ++i) {
            for (size_t j = i + 1; j < buf.size(); ++j) {
                if (buf[i].word == buf[j].word || buf[i].seq != buf[j].seq) {
                    continue;
                }
                if (!vocab->marrow_is_minted(buf[i].word) || !vocab->marrow_is_minted(buf[j].word)) {
                    continue;
                }
                const float score = buf[i].surprise + buf[j].surprise;
                if (score > best_pair) {
                    best_pair = score;
                    best_a    = buf[i].word;
                    best_b    = buf[j].word;
                }
            }
        }
    }
    if (best_a == LLAMA_TOKEN_NULL || best_b == LLAMA_TOKEN_NULL) {
        float best_cos = 0.0f;
        llama_vocab_marrow_lock(model);
        const float * rows = llama_vocab_marrow_rows(model);
        if (rows != nullptr) {
            const uint32_t lim = std::min<uint32_t>(count, 32);
            std::vector<uint32_t> living;
            for (uint32_t k = 0; k < lim; ++k) {
                if (!vocab->marrow_is_minted((llama_token)(n_base + k))) {
                    continue;
                }
                const float * r = rows + (size_t) k * n_embd;
                float n2 = 0.0f;
                for (int64_t i = 0; i < n_embd; ++i) {
                    n2 += r[i] * r[i];
                }
                if (n2 > 0.0f) {
                    living.push_back(k);
                }
            }
            for (size_t i = 0; i < living.size(); ++i) {
                for (size_t j = i + 1; j < living.size(); ++j) {
                    const float * ra = rows + (size_t) living[i] * n_embd;
                    const float * rb = rows + (size_t) living[j] * n_embd;
                    float dot = 0.0f, na = 0.0f, nb = 0.0f;
                    for (int64_t t = 0; t < n_embd; ++t) {
                        dot += ra[t] * rb[t];
                        na  += ra[t] * ra[t];
                        nb  += rb[t] * rb[t];
                    }
                    na = std::sqrt(na);
                    nb = std::sqrt(nb);
                    if (na <= 0.0f || nb <= 0.0f) {
                        continue;
                    }
                    const float c = dot / (na * nb);
                    if (c > best_cos) {
                        best_cos = c;
                        best_a   = (llama_token)(n_base + living[i]);
                        best_b   = (llama_token)(n_base + living[j]);
                    }
                }
            }
        }
        llama_vocab_marrow_unlock(model);
    }
    if (best_a == LLAMA_TOKEN_NULL || best_b == LLAMA_TOKEN_NULL) {
        return;
    }
    if (best_a > best_b) {
        std::swap(best_a, best_b);
    }

    const llama_token sources[2] = {best_a, best_b};
    std::vector<llama_token> ing_a(32), ing_b(32);
    const uint32_t nsa = llama_vocab_marrow_sources_copy(model, best_a, ing_a.data(), 32);
    const uint32_t nsb = llama_vocab_marrow_sources_copy(model, best_b, ing_b.data(), 32);
    for (uint32_t x = 0; x < nsa; ++x) {
        for (uint32_t y = 0; y < nsb; ++y) {
            if (ing_a[x] == ing_b[y]) {
                return;
            }
        }
    }

    const std::string piece = coat_from_ids(best_a, best_b);
    if (vocab->marrow_living(piece) == LLAMA_TOKEN_NULL
            && llama_vocab_marrow_add2(model, piece.c_str(), sources, 2, false) != LLAMA_TOKEN_NULL) {
        minted = true;
    }
}

void marrow_engine::observe(const std::vector<llama_token> & tail,
        const std::vector<llama_token> & gen) {
    if (model == nullptr || vocab == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(buf_mu);
    for (llama_token t : gen) {
        if (vocab->marrow_is_minted(t)) {
            add_entry(tail, gen, t, 1.0f, false);
        }
    }
    std::vector<llama_token> hids;
    std::vector<float> hps;
    if (llama_vocab_marrow_haunt_drain(model, hids, hps, 32) > 0) {
        for (size_t i = 0; i < hids.size(); ++i) {
            add_entry(tail, tail, hids[i], hps[i], true);
        }
    }
}

void marrow_engine::pin(llama_token word) {
    std::lock_guard<std::mutex> lk(buf_mu);
    for (auto it = buf.rbegin(); it != buf.rend(); ++it) {
        if (it->word == word) {
            it->pinned = true;
            break;
        }
    }
    for (auto & e : buf) {
        if (e.pinned && e.word != word) {
            e.pinned = false;
        }
    }
}

void marrow_engine::add_entry(const std::vector<llama_token> & tail,
        const std::vector<llama_token> & seq, llama_token word, float p, bool near_miss) {
    for (auto & e : buf) {
        if (!e.pinned && e.word == word) {
            e.tail      = tail;
            e.seq       = seq;
            e.p         = p;
            e.tag      += p;
            e.near_miss = near_miss;
            return;
        }
    }
    marrow_entry e;
    e.tail      = tail;
    e.seq       = seq;
    e.word      = word;
    e.p         = p;
    e.tag       = p;
    e.near_miss = near_miss;
    e.no        = next_no++;
    buf.push_back(e);
    if (buf.size() > 64) {
        size_t victim = buf.size();
        float lowest = 0.0f;
        for (size_t i = 0; i < buf.size(); ++i) {
            if (!buf[i].pinned && (victim == buf.size() || buf[i].tag < lowest)) {
                lowest  = buf[i].tag;
                victim  = i;
            }
        }
        if (victim < buf.size()) {
            buf.erase(buf.begin() + (long) victim);
        }
    }
}
