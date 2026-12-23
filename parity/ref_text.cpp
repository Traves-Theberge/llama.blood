// Prints what llama.cpp makes of schemas and numbers, for `bllama_parity.py text-suite` to compare with
// tools/text. Reads one case per line, and writes one line for each: a word and the result in hexadecimal.
//
//   ref_text schema < schemas.jsonl     the grammar for a JSON schema, or the error
//   ref_text json   < values.jsonl      a JSON value, parsed and printed again
//   ref_text grammar MODEL < cases.jsonl   the tokens that a grammar allows, along a pseudo-random text
#include "json-schema-to-grammar.h"
#include "json.h"
#include "llama.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static void answer(const char * word, const std::string & text) {
    std::string line = word;
    line += ' ';
    for (unsigned char c : text) {
        line += "0123456789abcdef"[c >> 4];
        line += "0123456789abcdef"[c & 15];
    }
    puts(line.c_str());
}

// For up to 12 tokens: how many the grammar allows, a hash of their IDs, and the one picked by `seed`.
static std::string walk(const llama_vocab * vocab, const std::string & grammar, uint32_t seed) {
    llama_sampler * sampler = llama_sampler_init_grammar(vocab, grammar.c_str(), "root");
    if (!sampler) return "refused";
    std::string out;
    std::vector<llama_token_data> all(llama_vocab_n_tokens(vocab));
    for (int step = 0; step < 12; step++) {
        for (size_t i = 0; i < all.size(); i++) all[i] = {(llama_token) i, 0.0f, 0.0f};
        llama_token_data_array list = {all.data(), all.size(), -1, false};
        llama_sampler_apply(sampler, &list);
        std::vector<llama_token> allowed;
        uint32_t hash = 2166136261u;
        for (const auto & t : all) {
            if (std::isinf(t.logit)) continue;
            allowed.push_back(t.id);
            hash = (hash ^ (uint32_t) t.id) * 16777619u;
        }
        out += std::to_string(allowed.size()) + ":" + std::to_string(hash);
        if (allowed.empty()) break;
        seed = seed * 1664525u + 1013904223u;
        const llama_token id = allowed[(seed >> 8) % allowed.size()];
        out += ":" + std::to_string(id) + " ";
        if (llama_vocab_is_eog(vocab, id)) break;
        llama_sampler_accept(sampler, id);
    }
    llama_sampler_free(sampler);
    return out;
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    const llama_vocab * vocab = nullptr;
    if (mode == "grammar") {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        auto params = llama_model_default_params();
        params.vocab_only = true;
        const llama_model * model = argc > 2 ? llama_model_load_from_file(argv[2], params) : nullptr;
        if (!model) return 1;
        vocab = llama_model_get_vocab(model);
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        try {
            const auto value = common_json::parse(line);
            if (vocab) {
                // Some grammars take exponential time or memory, so each has a process and a few seconds.
                fflush(stdout);
                if (fork() == 0) {
                    alarm(5);
                    answer("ok", walk(vocab, value.at("grammar").get<std::string>(), value.at("seed").get<uint32_t>()));
                    fflush(stdout);
                    _exit(0);
                }
                int status = 0;
                wait(&status);
                if (status != 0) answer("endless", "");
                continue;
            }
            answer("ok", mode == "schema" ? json_schema_to_grammar(value) : value.dump());
        } catch (const common_json_error &) {
            answer("bad", "");
        } catch (const std::exception & e) {
            answer("error", e.what());
        }
    }
}
