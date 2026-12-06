// Check C5, GGUF side: greedy decoding and teacher-forced logprobs with llama.cpp (one sequence at a time).
// Input rows: {"id", "prompt_ids", "score_ids"}. Output rows: {"id", "greedy_ids", "score_lps", "score_top1"}.
// Usage: c5_greedy --in FILE --out FILE [--model FILE.gguf] [--lora FILE.gguf] [--threads T] [--max N]
#include "llama.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

static void fail(const std::string & msg) {
    fprintf(stderr, "c5_greedy: %s\n", msg.c_str());
    exit(1);
}

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static void run(llama_context * ctx, const std::vector<llama_token> & ids, int first_out) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch b = llama_batch_init(ids.size(), 0, 1);
    for (int k = 0; k < (int) ids.size(); ++k) {
        b.token[k] = ids[k];
        b.pos[k] = k;
        b.n_seq_id[k] = 1;
        b.seq_id[k][0] = 0;
        b.logits[k] = k >= first_out;
    }
    b.n_tokens = ids.size();
    if (llama_decode(ctx, b) != 0) fail("llama_decode failed");
    llama_batch_free(b);
}

static double logprob(const float * lg, int n, llama_token y) {
    const double m = *std::max_element(lg, lg + n);
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp((double) lg[i] - m);
    return ((double) lg[y] - m) - std::log(s);
}

int main(int argc, char ** argv) {
    std::string in_path, out_path, lora_path, model_path = "models/llama-3.2-1b-instruct-Q4_K_M.gguf";
    int threads = 4, max_new = 384;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (i + 1 >= argc) fail("missing value for " + a);
        const std::string v = argv[++i];
        if (a == "--in") in_path = v;
        else if (a == "--out") out_path = v;
        else if (a == "--model") model_path = v;
        else if (a == "--lora") lora_path = v;
        else if (a == "--threads") threads = std::stoi(v);
        else if (a == "--max") max_new = std::stoi(v);
        else fail("unknown option " + a);
    }
    if (in_path.empty() || out_path.empty()) fail("--in and --out are required");

    std::vector<json> rows;
    std::ifstream f(in_path);
    if (!f) fail("cannot open " + in_path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty()) rows.push_back(json::parse(line));
    }

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) fail("cannot load " + model_path);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 4096;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("cannot create context");

    llama_adapter_lora * lora = nullptr;
    if (!lora_path.empty()) {
        lora = llama_adapter_lora_init(model, lora_path.c_str());
        if (!lora) fail("cannot load adapter " + lora_path);
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &lora, 1, &scale) != 0) fail("cannot apply adapter " + lora_path);
    }

    FILE * out = fopen(out_path.c_str(), "w");
    if (!out) fail("cannot write " + out_path);
    int n = 0;
    for (auto & r : rows) {
        const std::vector<llama_token> prompt = r["prompt_ids"].get<std::vector<llama_token>>();
        const std::vector<llama_token> score = r["score_ids"].get<std::vector<llama_token>>();
        if (prompt.size() + std::max<size_t>(max_new, score.size()) + 1 > cp.n_ctx) fail("row too long");

        std::vector<llama_token> seq = prompt;
        std::vector<llama_token> greedy;
        run(ctx, prompt, prompt.size() - 1);
        int idx = prompt.size() - 1;
        while ((int) greedy.size() < max_new) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            const llama_token y = std::max_element(lg, lg + nv) - lg;
            greedy.push_back(y);
            if (llama_vocab_is_eog(vocab, y)) break;
            llama_batch b = llama_batch_init(1, 0, 1);
            b.token[0] = y;
            b.pos[0] = ++idx;
            b.n_seq_id[0] = 1;
            b.seq_id[0][0] = 0;
            b.logits[0] = true;
            b.n_tokens = 1;
            if (llama_decode(ctx, b) != 0) fail("llama_decode failed");
            llama_batch_free(b);
        }

        std::vector<double> lps;
        std::vector<llama_token> top1;
        if (!score.empty()) {
            std::vector<llama_token> all = prompt;
            all.insert(all.end(), score.begin(), score.end() - 1);
            run(ctx, all, prompt.size() - 1);
            for (size_t t = 0; t < score.size(); ++t) {
                const float * lg = llama_get_logits_ith(ctx, prompt.size() - 1 + t);
                lps.push_back(logprob(lg, nv, score[t]));
                top1.push_back(std::max_element(lg, lg + nv) - lg);
            }
        }
        json o = {{"id", r["id"]}, {"greedy_ids", greedy}, {"score_lps", lps}, {"score_top1", top1}};
        fprintf(out, "%s\n", o.dump().c_str());
        fflush(out);
        fprintf(stderr, "[%d/%zu] %s  %zu greedy tokens\n", ++n, rows.size(), r["id"].get<std::string>().c_str(),
                greedy.size());
    }
    fclose(out);
    if (lora) llama_adapter_lora_free(lora);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
