// The samples that llama.cpp reads from sound files, for `sound_suite.py` to compare with llama.blood's.
//
// g++ -O2 -I/path/to/llama.cpp/vendor/miniaudio parity/ref_sound.cpp -o ref_sound
// ./ref_sound list-of-paths.txt out.bin
//
// Writes how many samples each file has as U32 and then the samples as F32, or a zero if it can't be read.
// `decode` follows `decode_audio_from_buf` in llama.cpp's tools/mtmd/mtmd-helper.cpp.
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_ENCODING
#define MA_NO_DEVICE_IO
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MA_NO_GENERATION
#include "miniaudio.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

// Whether llama.cpp takes the file for sound, from `is_audio_file`.
static bool is_sound(const std::vector<char> & d) {
    if (d.size() < 12) {
        return false;
    }
    const auto * b = (const unsigned char *) d.data();
    return (memcmp(b, "RIFF", 4) == 0 && memcmp(b + 8, "WAVE", 4) == 0) || memcmp(b, "ID3", 3) == 0 ||
           (b[0] == 0xFF && (b[1] & 0xE0) == 0xE0) || memcmp(b, "fLaC", 4) == 0;
}

static bool decode(const std::vector<char> & file, std::vector<float> & out) {
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, 1, 16000);
    ma_decoder decoder;
    if (ma_decoder_init_memory(file.data(), file.size(), &config, &decoder) != MA_SUCCESS) {
        return false;
    }
    ma_uint64 count = 0, read = 0;
    bool good = ma_decoder_get_length_in_pcm_frames(&decoder, &count) == MA_SUCCESS;
    // More than llama.blood takes. llama.cpp would try to get the memory.
    good = good && count <= 345600000;
    if (good) {
        out.resize(count);
        good = ma_decoder_read_pcm_frames(&decoder, out.data(), count, &read) == MA_SUCCESS;
    }
    ma_decoder_uninit(&decoder);
    return good;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: ref_sound LIST OUT\n");
        return 1;
    }
    std::ifstream list(argv[1]);
    std::ofstream out(argv[2], std::ios::binary);
    std::string path;
    while (std::getline(list, path)) {
        std::ifstream file(path, std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        std::vector<float> samples;
        if (!is_sound(bytes) || !decode(bytes, samples)) {
            samples.clear();
        }
        const uint32_t count = (uint32_t) samples.size();
        out.write((const char *) &count, sizeof(count));
        out.write((const char *) samples.data(), (std::streamsize) (samples.size() * sizeof(float)));
    }
    return out ? 0 : 1;
}
