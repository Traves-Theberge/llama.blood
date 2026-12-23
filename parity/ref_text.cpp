// Prints what llama.cpp makes of schemas and numbers, for `bllama_parity.py text-suite` to compare with
// tools/text. Reads one case per line, and writes one line for each: a word and the result in hexadecimal.
//
//   ref_text schema < schemas.jsonl     the grammar for a JSON schema, or the error
//   ref_text json   < values.jsonl      a JSON value, parsed and printed again
//   ref_text grammar MODEL < cases.jsonl   the tokens that a grammar allows, along a pseudo-random text
//   ref_text jinja  < cases.jsonl       what a chat template writes, in parts: from the template (T) or the variables (I)
//   ref_text caps   < cases.jsonl       what a chat template supports
#include "jinja/caps.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "llama.h"

#include <sys/resource.h>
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

static jinja::program parse(const std::string & source) {
    jinja::lexer lexer;
    return jinja::parse_from_tokens(lexer.tokenize(source));
}

static std::string render(const common_json & c) {
    const auto source = c.at("source").get<std::string>();
    jinja::lexer lexer;
    const auto tokens = lexer.tokenize(source);
    const auto program = jinja::parse_from_tokens(tokens);
    jinja::context ctx(tokens.source);
    ctx.current_time = c.at("time").get<int64_t>();
    jinja::global_from_json(ctx, c.at("vars"), true);
    jinja::runtime runtime(ctx);
    std::string out;
    for (const auto & part : jinja::runtime::gather_string_parts(runtime.execute(program))->as_string().parts) {
        out += (part.is_input ? "I" : "T") + std::to_string(part.val.size()) + ":" + part.val;
    }
    return out;
}

static std::string describe(const common_json & c) {
    auto program = parse(c.at("source").get<std::string>());
    const auto caps = jinja::caps_get(program);
    std::string out;
    for (const auto & [name, on] : caps.to_map()) out += name + (on ? "=1 " : "=0 ");
    for (const auto & level : caps.reasoning_effort_levels) out += "+" + level;
    for (const auto & level : caps.reasoning_effort_rejected) out += "-" + level;
    return out;
}

// Runs `make` in a process of its own, because some cases take exponential time or memory.
template <typename F> static void isolated(F make) {
    fflush(stdout);
    if (fork() == 0) {
        alarm(5);
        const rlimit most = {(rlim_t) 6 << 30, (rlim_t) 6 << 30};
        setrlimit(RLIMIT_AS, &most);
        try {
            answer("ok", make());
        } catch (const std::bad_alloc &) {
            _exit(1);
        } catch (const std::exception & e) {
            if (std::string(e.what()).find("std::bad_alloc") != std::string::npos) _exit(1);
            answer("error", e.what());
        }
        fflush(stdout);
        _exit(0);
    }
    int status = 0;
    wait(&status);
    if (status != 0) answer("endless", "");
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
                isolated([&] { return walk(vocab, value.at("grammar").get<std::string>(), value.at("seed").get<uint32_t>()); });
            } else if (mode == "jinja") {
                isolated([&] { return render(value); });
            } else if (mode == "caps") {
                isolated([&] { return describe(value); });
            } else {
                answer("ok", mode == "schema" ? json_schema_to_grammar(value) : value.dump());
            }
        } catch (const common_json_error &) {
            answer("bad", "");
        } catch (const std::exception & e) {
            answer("error", e.what());
        }
    }
}
