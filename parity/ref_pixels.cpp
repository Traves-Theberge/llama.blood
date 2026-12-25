// The pixels that llama.cpp reads from picture files, for `vision_suite.py` to compare with llama.blood's.
//
// g++ -O2 -I/path/to/llama.cpp/vendor/stb parity/ref_pixels.cpp -o ref_pixels
// ./ref_pixels list-of-paths.txt out.bin
//
// Writes each picture's width and height as U32 and then its pixels, or two zeros if it can't be read.
#include <cstdlib>
// stb_image shows whatever was in memory where a damaged file has no pixels. Here, as in llama.blood, that is black.
#define STBI_MALLOC(size) calloc(1, size)
#define STBI_REALLOC(data, size) realloc(data, size)
#define STBI_FREE(data) free(data)
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: ref_pixels LIST OUT\n");
        return 1;
    }
    std::ifstream list(argv[1]);
    std::ofstream out(argv[2], std::ios::binary);
    std::string path;
    while (std::getline(list, path)) {
        std::ifstream file(path, std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        int size[2] = { 0, 0 }, count = 0;
        stbi_uc * pixels = stbi_load_from_memory((const stbi_uc *) bytes.data(), (int) bytes.size(), &size[0], &size[1], &count, 3);
        if (!pixels) {
            size[0] = size[1] = 0;
        }
        const uint32_t header[2] = { (uint32_t) size[0], (uint32_t) size[1] };
        out.write((const char *) header, sizeof(header));
        if (pixels) {
            out.write((const char *) pixels, (std::streamsize) size[0] * size[1] * 3);
            stbi_image_free(pixels);
        }
    }
    return out ? 0 : 1;
}
