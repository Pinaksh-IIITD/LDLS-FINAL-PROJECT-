// CPU sampler (PLAN.md I1, I2): shared-prefix batched sampling (a1), the A2 grammar option (a1+a2), the naive baseline,
// and C1 teacher-forced rescoring.
#include "llama.h"
#include "llama-grammar.h"
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static const char * hf_repo = "meta-llama/Llama-3.2-1B-Instruct";
static const char * hf_revision = "9213176726f574b556790deb65791e0c5aa438b6";
static const char * llama_cpp_tag = "b12286";
static const int max_tokens = 384;

struct Prompt {
    std::string task_id, split, variant, text;
    std::vector<llama_token> ids;
};

struct Comp {
    std::vector<llama_token> tokens;
    std::vector<double> lps;
    std::string finish;
};

struct Dist {
    std::vector<double> e;
    double m = 0, s = 0;
};

struct Rng {
    std::mt19937_64 g;
    double uniform() { return (g() >> 11) * 0x1.0p-53; }
};

struct Stats {
    long prefill = 0, decoded = 0;
    double prefill_s = 0, decode_s = 0;
};

static void fail(const std::string & msg) {
    fprintf(stderr, "error: %s\n", msg.c_str());
    exit(1);
}

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static std::string shell(const std::string & cmd) {
    std::string out;
    FILE * p = popen(cmd.c_str(), "r");
    if (!p) return out;
    char buf[256];
    while (fgets(buf, sizeof(buf), p)) out += buf;
    pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

static std::string quote(const std::string & s) {
    std::string q = "'";
    for (char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

static std::string sha256_of(const std::string & path) {
    std::string h = shell("sha256sum " + quote(path) + " 2>/dev/null");
    if (h.size() < 64) fail("cannot hash " + path);
    return h.substr(0, 64);
}

static std::string base_name(const std::string & path) {
    size_t k = path.find_last_of('/');
    return k == std::string::npos ? path : path.substr(k + 1);
}

static uint64_t fnv1a(const std::string & s) {
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

static Rng rng_for(long seed, int round, const std::string & task_id, int i) {
    Rng r;
    r.g.seed(fnv1a(std::to_string(seed) + ":" + std::to_string(round) + ":" + task_id + ":" + std::to_string(i)));
    return r;
}

static void prep(const float * lg, int n, Dist & d) {
    d.e.resize(n);
    d.m = *std::max_element(lg, lg + n);
    d.s = 0;
    for (int i = 0; i < n; ++i) {
        d.e[i] = std::exp((double) lg[i] - d.m);
        d.s += d.e[i];
    }
}

static double logprob(const float * lg, const Dist & d, llama_token y) {
    return ((double) lg[y] - d.m) - std::log(d.s);
}

static llama_token pick(const Dist & d, Rng & rng) {
    const double u = rng.uniform() * d.s;
    double c = 0;
    int last = 0;
    for (int i = 0; i < (int) d.e.size(); ++i) {
        if (d.e[i] == 0) continue;
        c += d.e[i];
        last = i;
        if (u < c) return i;
    }
    return last;
}

struct Grammar {
    std::string tag;
    llama_grammar * base = nullptr;
    std::vector<char> control;
    std::map<std::string, std::vector<char>> masks;
    bool check = false;
    double mask_s = 0;
    long masked = 0;
};

// llama_grammar_apply_impl reads only the grammar's stacks and its partial UTF-8 character, so the mask is a function
// of these and is computed once per state. Stack elements are written as rule and element indices, because every
// copy of the grammar has its own copy of the rules.
static std::string grammar_state(const llama_grammar * g) {
    std::string k = std::to_string(g->partial_utf8.value) + "/" + std::to_string(g->partial_utf8.n_remain);
    for (auto & stack : g->stacks) {
        k += "|";
        for (auto * e : stack) {
            for (size_t r = 0; r < g->rules.size(); ++r) {
                const auto & rule = g->rules[r];
                if (e >= rule.data() && e < rule.data() + rule.size()) {
                    k += std::to_string(r) + "." + std::to_string(e - rule.data()) + " ";
                }
            }
        }
    }
    return k;
}

// llama.cpp's grammar reads control tokens as their text, so control tokens other than end-of-generation are masked here.
static std::vector<char> grammar_mask(const Grammar & gr, const llama_grammar * g) {
    const int n = gr.control.size();
    std::vector<llama_token_data> cand(n);
    for (int i = 0; i < n; ++i) cand[i] = {i, 0.0f, 0.0f};
    llama_token_data_array arr = {cand.data(), cand.size(), -1, false};
    llama_grammar_apply_impl(*g, &arr);
    std::vector<char> ok(n);
    for (int i = 0; i < n; ++i) ok[i] = std::isfinite(cand[i].logit) && !gr.control[i];
    return ok;
}

// A copy of the logits with every token the grammar does not allow at -inf: prep, pick and logprob then give the
// masked, renormalised distribution, and the stored logprob is the masked one.
static const float * apply_grammar(Grammar & gr, const llama_grammar * g, const float * lg, std::vector<float> & out) {
    const double t0 = now_s();
    const std::string key = grammar_state(g);
    auto it = gr.masks.find(key);
    if (it == gr.masks.end()) {
        it = gr.masks.emplace(key, grammar_mask(gr, g)).first;
        if (std::find(it->second.begin(), it->second.end(), 1) == it->second.end()) fail("the grammar allows no token");
    } else if (gr.check && grammar_mask(gr, g) != it->second) {
        fail("a stored grammar mask differs from the grammar engine");
    }
    const int n = gr.control.size();
    out.assign(lg, lg + n);
    for (int i = 0; i < n; ++i) {
        if (!it->second[i]) out[i] = -INFINITY;
    }
    gr.mask_s += now_s() - t0;
    gr.masked += 1;
    return out.data();
}

static void grammar_accept(llama_grammar * g, llama_token y, double lp, const std::string & task_id) {
    if (!std::isfinite(lp)) fail(task_id + ": token " + std::to_string(y) + " is not allowed by the grammar");
    llama_grammar_accept_impl(*g, y);
}

static void batch_add(llama_batch & b, llama_token t, llama_pos p, llama_seq_id s, bool out) {
    const int i = b.n_tokens++;
    b.token[i] = t;
    b.pos[i] = p;
    b.n_seq_id[i] = 1;
    b.seq_id[i][0] = s;
    b.logits[i] = out;
}

static void decode(llama_context * ctx, llama_batch & b) {
    const int ret = llama_decode(ctx, b);
    if (ret != 0) fail("llama_decode failed: " + std::to_string(ret));
}

static void prefill(llama_context * ctx, const std::vector<llama_token> & ids, int from, int to, llama_seq_id s,
                    Stats & st) {
    if (to <= from) return;
    const double t0 = now_s();
    llama_batch b = llama_batch_init(to - from, 0, 1);
    for (int k = from; k < to; ++k) batch_add(b, ids[k], k, s, k + 1 == to);
    decode(ctx, b);
    llama_batch_free(b);
    st.prefill += to - from;
    st.prefill_s += now_s() - t0;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    const int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, false, true);
    std::vector<llama_token> out(std::max(n, 0));
    if (n > 0) llama_tokenize(vocab, text.c_str(), text.size(), out.data(), n, false, true);
    return out;
}

// The exact text of the tokens: their pieces joined, special tokens written out, no clean-up of spaces
// (llama_detokenize would apply the GGUF's clean_spaces rule and change the text, e.g. " ," -> ",").
static std::string detok(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
    std::string s;
    std::vector<char> buf(256);
    for (llama_token t : tokens) {
        int n = llama_token_to_piece(vocab, t, buf.data(), buf.size(), 0, true);
        if (n < 0) {
            buf.resize(-n);
            n = llama_token_to_piece(vocab, t, buf.data(), buf.size(), 0, true);
        }
        s.append(buf.data(), std::max(n, 0));
    }
    return s;
}

static void clear_seqs(llama_context * ctx, int G) {
    llama_memory_t mem = llama_get_memory(ctx);
    for (int j = 1; j <= G; ++j) llama_memory_seq_rm(mem, j, -1, -1);
}

// One task in A1 layout: the resident prefix (seq 0) is copied to seq 1, the suffix is prefilled once,
// seq 1 is copied to seqs 2..G, then all live sequences decode together, one token each per step.
// With forced == nullptr the tokens are drawn; otherwise the stored tokens are fed (C1 teacher forcing).
// With a grammar (A2), each sequence has its own grammar state and every distribution is masked by it.
static std::vector<Comp> run_a1(llama_context * ctx, const llama_vocab * vocab, const Prompt & p, int P, int G,
                                std::vector<Rng> & rngs, const std::vector<std::vector<llama_token>> * forced,
                                Stats & st, Grammar * gr) {
    const int nv = llama_vocab_n_tokens(vocab);
    const int L = p.ids.size();
    llama_memory_t mem = llama_get_memory(ctx);
    clear_seqs(ctx, G);
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    prefill(ctx, p.ids, P, L, 1, st);
    for (int j = 2; j <= G; ++j) llama_memory_seq_cp(mem, 1, j, -1, -1);

    std::vector<Comp> comps(G);
    std::vector<int> live;
    std::vector<llama_grammar *> gs;
    for (int i = 0; gr && i < G; ++i) gs.push_back(llama_grammar_clone_impl(*gr->base));
    std::vector<float> masked;
    Dist d;
    auto take = [&](int i, const float * lg, const Dist & dist) {
        Comp & c = comps[i];
        const llama_token y = forced ? (*forced)[i][c.tokens.size()] : pick(dist, rngs[i]);
        c.tokens.push_back(y);
        c.lps.push_back(logprob(lg, dist, y));
        if (gr) grammar_accept(gs[i], y, c.lps.back(), p.task_id);
        const int n = c.tokens.size();
        if (forced ? n == (int) (*forced)[i].size() : llama_vocab_is_eog(vocab, y) || n == max_tokens) {
            c.finish = llama_vocab_is_eog(vocab, y) ? "stop" : "length";
        } else {
            live.push_back(i);
        }
    };
    const float * first = llama_get_logits_ith(ctx, -1);
    if (gr) first = apply_grammar(*gr, gs[0], first, masked);
    prep(first, nv, d);
    for (int i = 0; i < G; ++i) take(i, first, d);

    llama_batch b = llama_batch_init(G, 0, 1);
    const double t0 = now_s();
    while (!live.empty()) {
        std::vector<int> step = live;
        live.clear();
        b.n_tokens = 0;
        for (int i : step) batch_add(b, comps[i].tokens.back(), L + comps[i].tokens.size() - 1, i + 1, true);
        decode(ctx, b);
        st.decoded += step.size();
        for (size_t k = 0; k < step.size(); ++k) {
            const float * lg = llama_get_logits_ith(ctx, k);
            if (gr) lg = apply_grammar(*gr, gs[step[k]], lg, masked);
            prep(lg, nv, d);
            take(step[k], lg, d);
        }
    }
    st.decode_s += now_s() - t0;
    llama_batch_free(b);
    for (auto * g : gs) llama_grammar_free_impl(g);
    clear_seqs(ctx, G);
    return comps;
}

// One task in the naive layout: G separate runs, each prefilling the full prompt on seq 1 and decoding alone.
static std::vector<Comp> run_naive(llama_context * ctx, const llama_vocab * vocab, const Prompt & p, int G,
                                   std::vector<Rng> & rngs, const std::vector<std::vector<llama_token>> * forced,
                                   Stats & st) {
    const int nv = llama_vocab_n_tokens(vocab);
    const int L = p.ids.size();
    std::vector<Comp> comps(G);
    llama_batch b = llama_batch_init(1, 0, 1);
    Dist d;
    for (int i = 0; i < G; ++i) {
        clear_seqs(ctx, 1);
        prefill(ctx, p.ids, 0, L, 1, st);
        Comp & c = comps[i];
        const float * lg = llama_get_logits_ith(ctx, -1);
        const double t0 = now_s();
        while (true) {
            prep(lg, nv, d);
            const llama_token y = forced ? (*forced)[i][c.tokens.size()] : pick(d, rngs[i]);
            c.tokens.push_back(y);
            c.lps.push_back(logprob(lg, d, y));
            const int n = c.tokens.size();
            if (forced ? n == (int) (*forced)[i].size() : llama_vocab_is_eog(vocab, y) || n == max_tokens) {
                c.finish = llama_vocab_is_eog(vocab, y) ? "stop" : "length";
                break;
            }
            b.n_tokens = 0;
            batch_add(b, y, L + n - 1, 1, true);
            decode(ctx, b);
            st.decoded += 1;
            lg = llama_get_logits_ith(ctx, 0);
        }
        st.decode_s += now_s() - t0;
    }
    llama_batch_free(b);
    clear_seqs(ctx, 1);
    return comps;
}

// C1 with a different layout, for comparison only: each completion alone, prompt suffix and all its tokens in one batch.
static std::vector<double> run_full(llama_context * ctx, const llama_vocab * vocab, const Prompt & p, int P,
                                    const std::vector<llama_token> & toks, Stats & st, Grammar * gr) {
    const int nv = llama_vocab_n_tokens(vocab);
    llama_memory_t mem = llama_get_memory(ctx);
    clear_seqs(ctx, 1);
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    std::vector<llama_token> all = p.ids;
    all.insert(all.end(), toks.begin(), toks.end() - 1);
    const int L = p.ids.size();
    llama_batch b = llama_batch_init(all.size() - P, 0, 1);
    for (int k = P; k < (int) all.size(); ++k) batch_add(b, all[k], k, 1, k >= L - 1);
    decode(ctx, b);
    st.prefill += all.size() - P;
    std::vector<double> lps;
    Dist d;
    llama_grammar * g = gr ? llama_grammar_clone_impl(*gr->base) : nullptr;
    std::vector<float> masked;
    for (size_t t = 0; t < toks.size(); ++t) {
        const float * lg = llama_get_logits_ith(ctx, L - 1 - P + t);
        if (g) lg = apply_grammar(*gr, g, lg, masked);
        prep(lg, nv, d);
        lps.push_back(logprob(lg, d, toks[t]));
        if (g) grammar_accept(g, toks[t], lps.back(), p.task_id);
    }
    if (g) llama_grammar_free_impl(g);
    llama_batch_free(b);
    clear_seqs(ctx, 1);
    return lps;
}

static std::vector<Prompt> load_prompts(const std::string & path, const llama_vocab * vocab) {
    std::ifstream f(path);
    if (!f) fail("cannot open " + path);
    std::vector<Prompt> out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        json j = json::parse(line);
        Prompt p;
        p.task_id = j["task_id"];
        p.split = j["split"];
        p.variant = j.value("prompt_variant", "base");
        if (!out.empty() && p.variant != out[0].variant) fail(path + ": mixed prompt_variant values");
        p.text = j["text"].get<std::string>();
        p.ids = tokenize(vocab, p.text);
        if (j.contains("hf_ids") && j["hf_ids"].get<std::vector<llama_token>>() != p.ids) {
            fail(p.task_id + ": GGUF token IDs differ from the HF token IDs (PLAN.md I1)");
        }
        out.push_back(p);
    }
    return out;
}

static void check_tasks(const std::vector<Prompt> & prompts, const std::string & path) {
    std::ifstream f(path);
    if (!f) fail("cannot open " + path);
    std::map<std::string, std::vector<std::string>> order, seen;
    std::map<std::string, std::string> question;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        json j = json::parse(line);
        order[j["split"].get<std::string>()].push_back(j["task_id"]);
        question[j["task_id"]] = j["question"];
    }
    for (auto & p : prompts) {
        seen[p.split].push_back(p.task_id);
        auto q = question.find(p.task_id);
        if (q == question.end() || p.text.find(q->second) == std::string::npos) {
            fail(p.task_id + ": the prompt does not hold the question of " + path + "; render the prompts again");
        }
    }
    if (seen != order) fail("the prompts and " + path + " differ in their task IDs or order; render the prompts again");
}

static int shared_prefix(const std::vector<Prompt> & prompts) {
    size_t P = prompts[0].ids.size();
    for (auto & p : prompts) {
        size_t k = 0;
        while (k < P && k < p.ids.size() && p.ids[k] == prompts[0].ids[k]) ++k;
        P = k;
    }
    for (auto & p : prompts) {
        if (P >= p.ids.size()) fail(p.task_id + ": prompt has no suffix after the shared prefix");
        std::vector<llama_token> joined(prompts[0].ids.begin(), prompts[0].ids.begin() + P);
        joined.insert(joined.end(), p.ids.begin() + P, p.ids.end());
        if (joined != p.ids) fail(p.task_id + ": prefix + suffix differs from the full prompt");
    }
    return P;
}

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static const char * usage =
    "usage: sampler --split train|heldout --out FILE [--shard k/N] [--round R] [--n G] [--mode a1|naive]\n"
    "               [--a2 grammar [--grammar FILE.gbnf] [--a2-check]]\n"
    "               [--lora FILE.gguf] [--adapter NAME] [--model FILE.gguf] [--prompts FILE] [--tasks FILE] [--seed S]\n"
    "               [--threads T] [--host NAME] [--stats FILE] [--resume]\n"
    "       sampler --rescore ROLLOUTS --out FILE.csv [--layout same|full] [--limit N] [--model ...] [--lora ...]\n";

int main(int argc, char ** argv) {
    std::string model_path = "models/llama-3.2-1b-instruct-Q4_K_M.gguf", prompts_path = "sampler/prompts.jsonl",
                tasks_path = "env/lab/data/tasks.jsonl";
    std::string split, out_path, lora_path, adapter_name, mode = "a1", rescore_path, layout = "same", stats_path, host;
    std::string a2, grammar_path = "sampler/grammars/sql-block.gbnf";
    bool a2_check = false;
    int shard_k = 1, shard_n = 1, round = 0, G = 0, threads = 4, limit = 20;
    long seed = 12345;
    bool resume = false;
    int flash_attn = -1;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--prompts") prompts_path = next();
        else if (a == "--tasks") tasks_path = next();
        else if (a == "--split") split = next();
        else if (a == "--shard") {
            std::string s = next();
            if (sscanf(s.c_str(), "%d/%d", &shard_k, &shard_n) != 2) fail("--shard takes k/N");
        }
        else if (a == "--round") round = std::stoi(next());
        else if (a == "--n") G = std::stoi(next());
        else if (a == "--mode") mode = next();
        else if (a == "--a2") a2 = next();
        else if (a == "--grammar") grammar_path = next();
        else if (a == "--a2-check") a2_check = true;
        else if (a == "--lora") lora_path = next();
        else if (a == "--adapter") adapter_name = next();
        else if (a == "--seed") seed = std::stol(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--host") host = next();
        else if (a == "--out") out_path = next();
        else if (a == "--stats") stats_path = next();
        else if (a == "--resume") resume = true;
        else if (a == "--flash-attn") flash_attn = std::stoi(next());
        else if (a == "--rescore") rescore_path = next();
        else if (a == "--layout") layout = next();
        else if (a == "--limit") limit = std::stoi(next());
        else fail(std::string("unknown option ") + a + "\n" + usage);
    }
    const bool rescore = !rescore_path.empty();
    if (out_path.empty()) fail(usage);
    if (!rescore && split != "train" && split != "heldout") fail(usage);
    if (mode != "a1" && mode != "naive") fail("--mode must be a1 or naive");
    if (!a2.empty()) {
        if (a2 != "grammar") fail("--a2 takes grammar");
        if (mode != "a1") fail("--a2 grammar works only with --mode a1");
        mode = "a1+a2";
    }
    if (layout != "same" && layout != "full") fail("--layout must be same or full");
    if (shard_k < 1 || shard_k > shard_n) fail("--shard k/N needs 1 <= k <= N");
    const std::string model_file = base_name(model_path);
    const std::string merged = "-merged-Q4_K_M.gguf";
    const bool is_merged = model_file.size() > merged.size() &&
                           model_file.compare(model_file.size() - merged.size(), merged.size(), merged) == 0;
    std::string policy_name;
    if (!lora_path.empty()) {
        if (is_merged) fail("--lora goes on the base model, not on the merged model " + model_file);
        policy_name = base_name(lora_path);
        if (policy_name.size() > 5 && policy_name.substr(policy_name.size() - 5) == ".gguf") policy_name.resize(policy_name.size() - 5);
    } else if (is_merged) {
        policy_name = model_file.substr(0, model_file.size() - merged.size());
    }
    if (!adapter_name.empty() && adapter_name != policy_name) {
        fail("--adapter " + adapter_name + " does not match the weights: load adapters/" + adapter_name +
             ".gguf with --lora, or the merged model " + adapter_name + merged + " with --model");
    }
    adapter_name = policy_name;
    if (host.empty()) {
        char buf[256] = {0};
        gethostname(buf, sizeof(buf) - 1);
        host = buf;
    }

    std::vector<json> rows;
    if (rescore) {
        std::ifstream f(rescore_path);
        if (!f) fail("cannot open " + rescore_path);
        std::string line;
        int n = 0;
        while (std::getline(f, line) && n < limit) {
            if (line.empty()) continue;
            rows.push_back(json::parse(line));
            n += rows.back()["token_ids"].size();
        }
        if (rows.empty()) fail("no rows in " + rescore_path);
        G = rows[0]["sampler"]["G"];
        mode = rows[0]["sampler"]["mode"];
        if (mode != "a1" && mode != "naive" && mode != "a1+a2") fail("cannot rescore mode " + mode);
        if (mode == "a1+a2") {
            const std::string tag = rows[0]["sampler"]["a2"];
            const size_t c1 = tag.find(':'), c2 = tag.rfind(':');
            if (tag.compare(0, 8, "grammar:") != 0 || c2 <= c1) fail("cannot rescore the a2 setting " + tag);
            grammar_path = "sampler/grammars/" + tag.substr(c1 + 1, c2 - c1 - 1);
        }
    }
    std::string grammar_tag;
    if (mode == "a1+a2") {
        grammar_tag = "grammar:" + base_name(grammar_path) + ":" + sha256_of(grammar_path).substr(0, 12);
        if (rescore && grammar_tag != rows[0]["sampler"]["a2"].get<std::string>()) {
            fail(grammar_path + " is not the grammar of " + rescore_path + " (" + grammar_tag + ")");
        }
    }
    if (G == 0) G = split == "heldout" ? 16 : 8;
    if (G < 1 || G > 64) fail("--n must be in 1..64");

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) fail("cannot load " + model_path);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    char ftype[32] = {0};
    llama_model_meta_val_str(model, "general.file_type", ftype, sizeof(ftype));
    if (std::string(ftype) != "15") fail(model_path + " is not Q4_K_M (general.file_type " + ftype + ")");

    Grammar grammar;
    Grammar * gr = nullptr;
    if (mode == "a1+a2") {
        std::ifstream gf(grammar_path);
        if (!gf) fail("cannot open " + grammar_path);
        const std::string text((std::istreambuf_iterator<char>(gf)), std::istreambuf_iterator<char>());
        grammar.base = llama_grammar_init_impl(vocab, text.c_str(), "root", false, nullptr, 0, nullptr, 0);
        if (!grammar.base) fail("cannot parse " + grammar_path);
        grammar.tag = grammar_tag;
        grammar.check = a2_check;
        const int nv = llama_vocab_n_tokens(vocab);
        grammar.control.resize(nv);
        for (int i = 0; i < nv; ++i) {
            grammar.control[i] = (llama_vocab_get_attr(vocab, i) & LLAMA_TOKEN_ATTR_CONTROL) && !llama_vocab_is_eog(vocab, i);
        }
        gr = &grammar;
    }

    std::vector<Prompt> prompts = load_prompts(prompts_path, vocab);
    check_tasks(prompts, tasks_path);
    const int P = shared_prefix(prompts);
    std::map<std::string, const Prompt *> by_id;
    size_t longest = 0;
    for (auto & p : prompts) {
        by_id[p.task_id] = &p;
        longest = std::max(longest, p.ids.size());
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = longest + (size_t) G * max_tokens + 256;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_seq_max = G + 1;
    cp.kv_unified = true;
    cp.flash_attn_type = (llama_flash_attn_type) flash_attn;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("cannot create context");

    llama_adapter_lora * lora = nullptr;
    std::string adapter_sha;
    if (!lora_path.empty()) {
        lora = llama_adapter_lora_init(model, lora_path.c_str());
        if (!lora) fail("cannot load adapter " + lora_path);
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &lora, 1, &scale) != 0) fail("cannot apply adapter " + lora_path);
        adapter_sha = sha256_of(lora_path);
    }

    Stats st;
    const bool use_prefix = mode != "naive" || layout == "full";
    const double t_prefix = now_s();
    if (use_prefix) prefill(ctx, prompts[0].ids, 0, P, 0, st);
    const double prefix_s = now_s() - t_prefix;

    if (rescore) {
        FILE * out = fopen(out_path.c_str(), "w");
        if (!out) fail("cannot write " + out_path);
        fprintf(out, "task_id,i,t,token,stored,rescored,abs_diff\n");
        double worst = 0, total = 0;
        long n = 0;
        int comps = 0;
        for (auto & r : rows) {
            const std::string tid = r["task_id"];
            if (!by_id.count(tid)) fail(tid + " is not in " + prompts_path);
            const Prompt & p = *by_id[tid];
            if (r["prompt_ids"].get<std::vector<llama_token>>() != p.ids) fail(tid + ": stored prompt_ids differ");
            auto toks = r["token_ids"].get<std::vector<std::vector<llama_token>>>();
            auto stored = r["behavior_logprobs"].get<std::vector<std::vector<double>>>();
            if ((int) toks.size() != G) fail(tid + ": number of completions differs from sampler.G");
            std::vector<std::vector<double>> got(G);
            if (layout == "full") {
                for (int i = 0; i < G; ++i) got[i] = run_full(ctx, vocab, p, P, toks[i], st, gr);
            } else {
                std::vector<Rng> rngs(G);
                auto comps_out = mode != "naive" ? run_a1(ctx, vocab, p, P, G, rngs, &toks, st, gr)
                                                 : run_naive(ctx, vocab, p, G, rngs, &toks, st);
                for (int i = 0; i < G; ++i) got[i] = comps_out[i].lps;
            }
            for (int i = 0; i < G; ++i) {
                for (size_t t = 0; t < toks[i].size(); ++t) {
                    const double diff = std::fabs(got[i][t] - stored[i][t]);
                    worst = std::max(worst, diff);
                    total += diff;
                    ++n;
                    fprintf(out, "%s,%d,%zu,%d,%.9f,%.9f,%.3e\n", tid.c_str(), i, t, toks[i][t], stored[i][t],
                            got[i][t], diff);
                }
            }
            comps += G;
        }
        fclose(out);
        printf("{\"layout\": \"%s\", \"mode\": \"%s\", \"completions\": %d, \"tokens\": %ld, \"max_abs_diff\": %.3e, "
               "\"mean_abs_diff\": %.3e, \"pass_1e-3\": %s}\n",
               layout.c_str(), mode.c_str(), comps, n, worst, total / std::max(n, 1L), worst <= 1e-3 ? "true" : "false");
    } else {
        std::vector<const Prompt *> todo;
        int pos = 0;
        for (auto & p : prompts) {
            if (p.split != split) continue;
            if (pos % shard_n == shard_k - 1) todo.push_back(&p);
            ++pos;
        }
        std::set<std::string> done;
        std::ifstream old(out_path);
        if (old) {
            if (!resume) fail(out_path + " exists (use --resume to continue it)");
            std::string line;
            int k = 0;
            while (std::getline(old, line)) {
                ++k;
                if (line.empty()) continue;
                json j = json::parse(line, nullptr, false);
                if (j.is_discarded() || !j.contains("task_id")) {
                    fail(out_path + " line " + std::to_string(k) + " is incomplete: delete that line, then resume");
                }
                done.insert(j["task_id"].get<std::string>());
            }
        }
        FILE * out = fopen(out_path.c_str(), "a");
        if (!out) fail("cannot write " + out_path);

        const std::string model_sha = sha256_of(model_path);
        std::string commit = shell("git rev-parse HEAD 2>/dev/null");
        if (!commit.empty() && !shell("git status --porcelain -- sampler 2>/dev/null").empty()) commit += "-dirty";
        json sampler = {
            {"model_file", base_name(model_path)}, {"model_sha256", model_sha},
            {"hf_repo", hf_repo}, {"hf_revision", hf_revision}, {"quant", "Q4_K_M"}, {"llama_cpp", llama_cpp_tag},
            {"temperature", 1.0}, {"top_k", 0}, {"top_p", 1.0}, {"min_p", 0.0}, {"repeat_penalty", 1.0},
            {"G", G}, {"max_tokens", max_tokens}, {"round", round}, {"seed", seed},
            {"adapter", adapter_name.empty() ? json(nullptr) : json(adapter_name)},
            {"adapter_sha256", adapter_sha.empty() ? json(nullptr) : json(adapter_sha)},
            {"prompt_variant", prompts[0].variant}, {"mode", mode}, {"a2", gr ? json(grammar.tag) : json(nullptr)}, {"threads", threads}, {"host", host},
            {"git_commit", commit.empty() ? json(nullptr) : json(commit)},
        };
        const double t0 = now_s();
        int n = 0, made = 0;
        for (auto * p : todo) {
            ++n;
            if (done.count(p->task_id)) continue;
            std::vector<Rng> rngs;
            for (int i = 0; i < G; ++i) rngs.push_back(rng_for(seed, round, p->task_id, i));
            const double t1 = now_s();
            auto comps = mode != "naive" ? run_a1(ctx, vocab, *p, P, G, rngs, nullptr, st, gr)
                                         : run_naive(ctx, vocab, *p, G, rngs, nullptr, st);
            json row;
            row["task_id"] = p->task_id;
            row["model"] = base_name(model_path);
            row["temperature"] = 1.0;
            row["max_tokens"] = max_tokens;
            row["prompt_ids"] = p->ids;
            json texts = json::array(), toks = json::array(), lps = json::array(), fin = json::array();
            long gen = 0;
            for (auto & c : comps) {
                std::vector<llama_token> body = c.tokens;
                if (c.finish == "stop") body.pop_back();
                texts.push_back(detok(vocab, body));
                toks.push_back(c.tokens);
                lps.push_back(c.lps);
                fin.push_back(c.finish);
                gen += c.tokens.size();
            }
            row["completions"] = texts;
            row["token_ids"] = toks;
            row["behavior_logprobs"] = lps;
            row["finish"] = fin;
            row["sampler"] = sampler;
            fprintf(out, "%s\n", row.dump(-1, ' ', false, json::error_handler_t::replace).c_str());
            fflush(out);
            ++made;
            fprintf(stderr, "[%d/%zu] %s  %ld tokens  %.1f s\n", n, todo.size(), p->task_id.c_str(), gen,
                    now_s() - t1);
        }
        fclose(out);
        const double wall = now_s() - t0 + prefix_s;
        json stats = {
            {"mode", mode}, {"tasks", made}, {"rollouts", made * G}, {"wall_s", wall},
            {"rollouts_per_hour", wall > 0 ? made * G * 3600.0 / wall : 0.0},
            {"prefill_tokens_per_task", made ? (double) st.prefill / made : 0.0},
            {"decode_tok_s", st.decode_s > 0 ? st.decoded / st.decode_s : 0.0},
            {"threads", threads}, {"host", host}, {"shared_prefix", use_prefix ? P : 0},
        };
        if (gr) {
            stats["a2"] = grammar.tag;
            stats["a2_mask_s"] = grammar.mask_s;
            stats["a2_masks"] = grammar.masked;
            stats["a2_states"] = grammar.masks.size();
        }
        fprintf(stderr, "%s\n", stats.dump().c_str());
        if (!stats_path.empty()) {
            std::ofstream sf(stats_path);
            sf << stats.dump() << "\n";
        }
    }

    if (grammar.base) llama_grammar_free_impl(grammar.base);
    if (lora) llama_adapter_lora_free(lora);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
