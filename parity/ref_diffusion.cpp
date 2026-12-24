// Writes what llama.cpp's own diffusion loop makes of tiny models, for tests/diffusion_tests.blood.
//
//   L=/path/to/llama.cpp, with its shared libraries built in $L/build/bin
//   g++ -O2 -std=c++17 -I$L/examples/diffusion -I$L/include -I$L/ggml/include -I$L/common parity/ref_diffusion.cpp \
//       $L/examples/diffusion/diffusion.cpp -L$L/build/bin -lllama-common -lllama -lggml -lggml-base -o ref_diffusion
//   ./ref_diffusion models/arch dream dream-f16 dream-q8 llada llada-moe rnd1 > parity/fixtures/golden/ref_diffusion.json
#include "diffusion.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <string>
#include <vector>

static void quiet(ggml_log_level, const char *, void *) {}

static void print_ids(const char * name, const std::vector<llama_token> & ids, size_t count) {
    printf("\"%s\":[", name);
    for (size_t i = 0; i < count; i++) { printf("%s%d", i ? "," : "", ids[i]); }
    printf("]");
}

int main(int argc, char ** argv) {
    llama_log_set(quiet, nullptr);
    llama_backend_init();
    const std::string prompt = "Once upon a time";
    printf("{\"cases\":[");
    for (int a = 2; a < argc; a++) {
        const std::string path = std::string(argv[1]) + "/" + argv[a] + ".gguf";
        llama_model * model = llama_model_load_from_file(path.c_str(), llama_model_default_params());
        if (!model) { fprintf(stderr, "cannot load %s\n", path.c_str()); return 1; }
        const llama_vocab * vocab = llama_model_get_vocab(model);
        std::vector<llama_token> in(64);
        in.resize(llama_tokenize(vocab, prompt.data(), prompt.size(), in.data(), in.size(), true, true));
        for (int i = 0; i < 10; i++) {
            const int length = 32;
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = cp.n_batch = cp.n_ubatch = length;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            cp.type_k = cp.type_v = GGML_TYPE_F32;
            llama_context * ctx = llama_init_from_model(model, cp);
            if (!ctx) { return 1; }
            llama_set_n_threads(ctx, 4, 4);
            diffusion_params p;
            const bool in_blocks = i >= 5;
            p.schedule = in_blocks ? DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED : DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED;
            p.block_length = in_blocks ? 16 : 0;
            p.eps = in_blocks ? 0.0f : 0.001f;
            p.algorithm = (diffusion_algorithm) (i % 5);
            p.shift_logits = true;
            p.mask_token_id = llama_vocab_mask(vocab);
            p.seed = 7 + i;
            p.steps = 6;
            p.temperature = i % 4 == 3 ? 0.0f : 0.8f;
            p.top_k = 40;
            p.top_p = 0.95f;
            p.add_gumbel_noise = i % 3 == 1;
            p.max_length = length;
            std::vector<llama_token> out(length);
            int32_t made = 0;
            diffusion_generate(ctx, in.data(), out.data(), in.size(), p, made);
            if (made != length) { fprintf(stderr, "no text from %s\n", argv[a]); return 1; }
            printf("%s\n{\"model\":\"%s\",\"steps\":%d,\"block\":%d,\"eps\":%g,\"choice\":%d,\"seed\":%d,\"temp\":%g,\"noisy\":%s,", a == 2 && i == 0 ? "" : ",",
                argv[a], p.steps, p.block_length, p.eps, (int) p.algorithm, p.seed, p.temperature, p.add_gumbel_noise ? "true" : "false");
            print_ids("prompt", in, in.size());
            printf(",");
            print_ids("text", out, out.size());
            printf("}");
            llama_free(ctx);
        }
        llama_model_free(model);
    }
    printf("\n]}\n");
}
