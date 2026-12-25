// What llama.cpp makes of an image: the decoded pixels, how the prompt is split up, and the
// embeddings each piece turns into. llama.blood's own are compared with these files, bit for bit.
//
// L=/path/to/llama.cpp
// g++ -O2 -std=c++17 parity/ref_vision.cpp -o ref_vision -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//     -L$L/build-server/bin -Wl,-rpath,$L/build-server/bin -lmtmd -lllama -lggml -lggml-base
// ./ref_vision model.gguf mmproj.gguf picture.png "Describe <__media__>" out/ [threads] [tensor,tensor,...]
//
// Files written: pixels.rgb, chunks.txt (one line per piece: "text ID ID ..." or "image COUNT"),
// embeddings.f32 (every image's rows in order), and NAME.f32 for each inner tensor asked for. A
// tensor that is computed for several images is appended to its file each time.
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

struct Watch {
    std::string folder;
    std::set<std::string> names;
};

static bool append(const std::string & path, const void * data, size_t size, const char * mode) {
    FILE * file = fopen(path.c_str(), mode);
    if (!file) {
        fprintf(stderr, "can't write %s\n", path.c_str());
        return false;
    }
    const bool good = fwrite(data, 1, size, file) == size;
    return fclose(file) == 0 && good;
}

static bool on_tensor(ggml_tensor * tensor, bool ask, void * user) {
    const auto * watch = static_cast<const Watch *>(user);
    if (watch->names.count(tensor->name) == 0) {
        return !ask;
    }
    if (ask) {
        return true;
    }
    std::vector<char> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    printf("%s %s %lld %lld %lld\n", tensor->name, ggml_type_name(tensor->type),
           (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2]);
    return append(watch->folder + "/" + tensor->name + ".f32", bytes.data(), bytes.size(), "ab");
}

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static int fail(const char * why) {
    fprintf(stderr, "%s\n", why);
    return 1;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        return fail("usage: ref_vision MODEL MMPROJ IMAGE PROMPT FOLDER [THREADS] [TENSORS]");
    }
    Watch watch;
    watch.folder = argv[5];
    if (argc > 7) {
        for (char * name = strtok(argv[7], ","); name; name = strtok(nullptr, ",")) {
            watch.names.insert(name);
            remove((watch.folder + "/" + name + ".f32").c_str());
        }
    }

    llama_log_set(quiet, nullptr);
    mtmd_helper_log_set(quiet, nullptr);
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        return fail("can't load the model");
    }

    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.print_timings = false;
    params.warmup = false;
    params.n_threads = argc > 6 ? atoi(argv[6]) : 4;
    if (!watch.names.empty()) {
        params.cb_eval = on_tensor;
        params.cb_eval_user_data = &watch;
    }
    mtmd_context * context = mtmd_init_from_file(argv[2], model, params);
    if (!context) {
        return fail("can't load the mmproj");
    }

    mtmd_bitmap * bitmap =
        mtmd_helper_bitmap_init_from_file(context, argv[3], false, mtmd_helper_init_opt_default()).bitmap;
    if (!bitmap) {
        return fail("can't read the image");
    }
    printf("pixels %u %u\n", mtmd_bitmap_get_nx(bitmap), mtmd_bitmap_get_ny(bitmap));
    if (!append(watch.folder + "/pixels.rgb", mtmd_bitmap_get_data(bitmap), mtmd_bitmap_get_n_bytes(bitmap), "wb")) {
        return 1;
    }

    mtmd_input_text text = {};
    text.text = argv[4];
    text.text_len = strlen(argv[4]);
    text.add_special = true;
    text.parse_special = true;
    const mtmd_bitmap * bitmaps[] = { bitmap };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (mtmd_tokenize(context, chunks, &text, bitmaps, 1) != 0) {
        return fail("can't split the prompt up");
    }

    const size_t width = llama_model_n_embd_inp(model);
    std::string lines;
    std::vector<float> rows;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t count = 0;
            const llama_token * tokens = mtmd_input_chunk_get_tokens_text(chunk, &count);
            lines += "text";
            for (size_t t = 0; t < count; t++) {
                lines += " " + std::to_string(tokens[t]);
            }
            lines += "\n";
            continue;
        }
        const size_t count = mtmd_input_chunk_get_n_tokens(chunk);
        lines += "image " + std::to_string(count) + "\n";
        if (mtmd_encode_chunk(context, chunk) != 0) {
            return fail("can't encode the image");
        }
        const float * embeddings = mtmd_get_output_embd(context);
        rows.insert(rows.end(), embeddings, embeddings + count * width);
    }
    const bool good = append(watch.folder + "/chunks.txt", lines.data(), lines.size(), "wb") &&
                      append(watch.folder + "/embeddings.f32", rows.data(), rows.size() * sizeof(float), "wb");
    printf("rows %zu of %zu\n", rows.size() / width, width);

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    mtmd_free(context);
    llama_model_free(model);
    return good ? 0 : 1;
}
