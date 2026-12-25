// Prints what llama.cpp makes of schemas and numbers, for `llama_blood_parity.py text-suite` to compare with
// tools/text. Reads one case per line, and writes one line for each: a word and the result in hexadecimal.
//
//   ref_text schema < schemas.jsonl     the grammar for a JSON schema, or the error
//   ref_text json   < values.jsonl      a JSON value, parsed and printed again
//   ref_text grammar MODEL < cases.jsonl   the tokens that a grammar allows, along a pseudo-random text
//   ref_text jinja  < cases.jsonl       what a chat template writes, in parts: from the template (T) or the variables (I)
//   ref_text caps   < cases.jsonl       what a chat template supports
//   ref_text chat   < cases.jsonl       prompts, grammars and parsed replies for chat requests
//   ref_text why    < texts.jsonl       the error for texts (given as JSON strings) that may not be JSON
//   ref_text split  < cases.jsonl       the length of each word that the regular expressions of a vocabulary make
//   ref_text tokens MODEL < texts.jsonl    the tokens of texts (given as JSON strings), without and with special ones
#include "chat.h"
#include "jinja/caps.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "llama.h"
#include "log.h"
#include "../src/unicode.h"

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

// Each byte as a character, so that any bytes can go into JSON.
static std::string wide(const std::string & text) {
    std::string out;
    for (unsigned char c : text) {
        if (c < 128) {
            out += (char) c;
        } else {
            out += (char) (0xC0 | c >> 6);
            out += (char) (0x80 | (c & 63));
        }
    }
    return out;
}

static common_json wide(const std::vector<std::string> & texts) {
    auto out = common_json::array();
    for (const auto & t : texts) out.push_back(wide(t));
    return out;
}

// Splits off special tokens. All other bytes are tokens of their own.
static common_chat_input split(const std::string & text, const common_peg_tokens & specials) {
    common_chat_input out;
    for (size_t i = 0; i < text.size();) {
        llama_token id = 1000 + (unsigned char) text[i];
        size_t len = 1;
        for (const auto & [special, token] : specials.ids) {
            if (special.size() > len && text.compare(i, special.size(), special) == 0) {
                len = special.size();
                id = token;
            }
        }
        out.append(text.substr(i, len), id);
        i += len;
    }
    return out;
}

static common_json show(const common_chat_msg & m) {
    auto calls = common_json::array();
    for (const auto & c : m.tool_calls) calls.push_back(common_json::array({wide(c.name), wide(c.arguments), wide(c.id)}));
    return common_json::array({wide(m.content), wide(m.reasoning_content), calls});
}

struct picker {
    uint32_t seed;
    size_t operator()(size_t n) {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 8) % n;
    }
};

// Deletes, repeats or inserts a piece, or cuts off the end.
static std::string damage(const std::string & text, const std::vector<std::string> & pieces, picker & pick) {
    const size_t op = pick(4), a = pick(text.size() + 1), b = std::min(text.size(), a + pick(12));
    const std::string head = text.substr(0, a), span = text.substr(a, b - a), tail = text.substr(b);
    if (op == 0) return head + tail;
    if (op == 1) return head + span + span + tail;
    if (op == 2) return head + pieces[pick(pieces.size())] + span + tail;
    return head;
}

// What the parser makes of a text at every `step` bytes, and of all of it. Shows only changes.
static common_json read_all(const std::string & text, size_t step, const common_chat_parser_params & params, const common_peg_tokens & specials) {
    auto out = common_json::array();
    std::string last;
    for (size_t n = 0; n <= text.size() + step; n += step) {
        const bool partial = n <= text.size();
        common_json now;
        try {
            now = show(common_chat_parse(split(text.substr(0, n), specials), partial, params));
        } catch (const std::exception & e) {
            now = common_json(wide(e.what()));
        }
        const auto shown = now.dump();
        if (partial && shown == last) continue;
        last = shown;
        out.push_back(common_json::array({partial ? (int64_t) n : -1, now}));
        if (!partial) break;
    }
    return out;
}

static std::vector<std::string> texts(const common_json & list) {
    std::vector<std::string> out;
    for (const auto & t : list) out.push_back(t.get<std::string>());
    return out;
}

static common_json chat_one(common_chat_templates * tmpls, const common_json & r, const common_peg_tokens & specials) {
    common_chat_templates_inputs in;
    in.messages               = common_chat_msgs_parse_oaicompat(r.at("messages"));
    in.tools                  = common_chat_tools_parse_oaicompat(r.at("tools"));
    in.tool_choice            = common_chat_tool_choice_parse_oaicompat(r.at("tool_choice").get<std::string>());
    in.continue_final_message = common_chat_continuation_parse(r.at("continue"));
    in.grammar                = r.at("grammar").get<std::string>();
    if (!r.at("schema").is_null()) in.json_schema = r.at("schema").dump();
    in.parallel_tool_calls   = r.at("parallel").get<bool>();
    in.reasoning_format      = r.at("reasoning").get<bool>() ? COMMON_REASONING_FORMAT_DEEPSEEK : COMMON_REASONING_FORMAT_NONE;
    in.enable_thinking       = r.at("thinking").get<bool>();
    in.add_generation_prompt = r.at("add_prompt").get<bool>();
    in.force_pure_content    = r.at("pure").get<bool>();
    for (const auto & item : r.at("kwargs").items()) in.chat_template_kwargs[item.key()] = item.value().dump();
    const auto made = common_chat_templates_apply(tmpls, in);

    auto out = common_json::object();
    out["format"] = common_chat_format_name(made.format);
    auto parts = common_json::array();
    for (const auto & part : made.prompt.parts) parts.push_back(common_json::array({part.is_input, wide(part.text)}));
    out["prompt"]      = parts;
    out["opening"]     = wide(made.generation_prompt);
    out["grammar"]     = wide(made.grammar);
    out["lazy"]        = made.grammar_lazy;
    out["thinks"]      = made.supports_thinking;
    out["think_start"] = wide(made.thinking_start_tag);
    out["think_ends"]  = wide(made.thinking_end_tags);
    out["preserved"]   = wide(made.preserved_tokens);
    out["stops"]       = wide(made.additional_stops);
    auto triggers = common_json::array();
    for (const auto & t : made.grammar_triggers) triggers.push_back(common_json::array({t.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD, wide(t.value)}));
    out["triggers"] = triggers;
    auto marks = common_json::array();
    for (const auto & d : made.message_delimiters.delimiters) marks.push_back(common_json::array({(int64_t) d.role, wide(d.delimiter)}));
    out["marks"] = marks;

    common_chat_parser_params params(made);
    params.parser            = made.parser;
    params.generation_prompt = split(made.generation_prompt, specials);

    // The replies are how the template itself writes some messages.
    const auto pieces = texts(r.at("pieces")), ends = texts(r.at("ends"));
    std::vector<std::string> replies = texts(r.at("replies"));
    const std::string base = made.prompt.str();
    for (const auto & answer_ : r.at("answers")) {
        auto more = in;
        more.add_generation_prompt = false;
        if (more.continue_final_message != COMMON_CHAT_CONTINUATION_NONE) more.messages.pop_back();
        more.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
        auto list = common_json::array();
        list.push_back(answer_);
        more.messages.push_back(common_chat_msgs_parse_oaicompat(list)[0]);
        std::string text;
        try {
            text = common_chat_templates_apply(tmpls, more).prompt.str();
        } catch (const std::exception &) {
            continue;
        }
        size_t same = 0;
        while (same < base.size() && same < text.size() && base[same] == text[same]) same++;
        text = text.substr(same);
        replies.push_back(text);
        size_t cut = text.size();
        for (const auto & end : ends) {
            const size_t at = text.rfind(end);
            if (at != std::string::npos) cut = std::min(cut, at);
        }
        if (cut < text.size()) replies.push_back(text.substr(0, cut));
    }
    picker pick{r.at("seed").get<uint32_t>()};
    auto read = common_json::array();
    const size_t given = replies.size();
    for (size_t i = 0; i < given; i++) {
        read.push_back(common_json::array({wide(replies[i]), read_all(replies[i], 1 + replies[i].size() / 200, params, specials)}));
        for (int k = 0; k < 4; k++) {
            auto text = damage(replies[i], pieces, pick);
            if (k > 1) text = damage(text, pieces, pick);
            read.push_back(common_json::array({wide(text), read_all(text, 1 + text.size() / 12, params, specials)}));
        }
    }
    out["replies"] = read;
    return out;
}

static std::string chat(const common_json & c) {
    auto tmpls = common_chat_templates_init(nullptr, c.at("source").get<std::string>(), c.at("bos").get<std::string>(), c.at("eos").get<std::string>());
    common_peg_tokens specials;
    for (const auto & item : c.at("specials").items()) {
        const auto id = item.value().get<int32_t>();
        specials.ids[item.key()] = id;
        specials.tokens[id] = {item.key(), LLAMA_TOKEN_ATTR_CONTROL};
    }
    common_chat_templates_set_specials(tmpls.get(), specials);
    auto out = common_json::array();
    for (const auto & r : c.at("requests")) {
        try {
            out.push_back(chat_one(tmpls.get(), r, specials));
        } catch (const std::exception & e) {
            out.push_back(wide(e.what()));
        }
    }
    return out.dump();
}

static std::string why(const std::string & text) {
    try {
        common_json::parse(text);
    } catch (const std::exception & e) {
        return e.what();
    }
    return "";
}

// Counted in bytes. Empty words make no tokens, so they are left out.
static std::string split(const common_json & c) {
    std::string out;
    for (const auto & word : unicode_regex_split(c.at("text").get<std::string>(), texts(c.at("patterns")), false)) {
        if (!word.empty()) out += std::to_string(word.size()) + " ";
    }
    return out;
}

static std::string tokens(const llama_vocab * vocab, const std::string & text) {
    std::string out;
    for (const bool special : {false, true}) {
        std::vector<llama_token> ids(text.size() + 8);
        const int n = llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, special);
        for (int i = 0; i < n; i++) out += std::to_string(ids[i]) + " ";
        out += n < 0 ? "too many" : "/ ";
    }
    return out;
}

// Runs `make` in a process of its own, because some cases take exponential time or memory.
template <typename F> static void isolated(F make, unsigned seconds = 5) {
    fflush(stdout);
    if (fork() == 0) {
        alarm(seconds);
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
    if (mode == "chat") common_log_set_verbosity_thold(-10);
    if (mode == "grammar" || mode == "tokens") {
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
            if (mode == "tokens") {
                answer("ok", tokens(vocab, value.get<std::string>()));
            } else if (vocab) {
                isolated([&] { return walk(vocab, value.at("grammar").get<std::string>(), value.at("seed").get<uint32_t>()); });
            } else if (mode == "jinja") {
                isolated([&] { return render(value); });
            } else if (mode == "chat") {
                isolated([&] { return chat(value); }, 60);
            } else if (mode == "why") {
                answer("error", why(value.get<std::string>()));
            } else if (mode == "split") {
                isolated([&] { return split(value); });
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
