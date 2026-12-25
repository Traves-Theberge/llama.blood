// Writes what llama.cpp guesses from repeats, for texts that tests/ngrams_tests.blood makes again. To write the expected results anew,
// build this with llama.cpp's libraries and run it with an empty directory for its files:
//   ngram_guesses DIR > parity/fixtures/ngram_guesses.json
#include "common.h"
#include "speculative.h"
#include <cstdio>
#include <random>
#include <vector>
#include <string>
using V = std::vector<llama_token>;
static void grow(std::mt19937 & r, V & t, size_t n, uint32_t vocab) {
    while (t.size() < n) {
        if (t.size() > 10 && r() % 4 != 0) {
            size_t at = r() % t.size(), c = 1 + r() % 60;
            for (size_t k = 0; k < c && t.size() < n; k++) t.push_back(t[at + k]);
        } else t.push_back(r() % vocab);
    }
}
int main(int argc, char ** argv) {
    const char * kinds[] = {"ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache", "ngram-map-k4v,ngram-mod,ngram-cache"};
    const uint32_t vocabs[] = {3, 40, 100000};
    std::string dir = argv[1];
    printf("[\n");
    bool first = true;
    for (int k = 0; k < 6; k++) for (int v = 0; v < 3; v++) for (int seed = 1; seed <= 6; seed++) {
        std::mt19937 r(1000 * k + 100 * v + seed);
        common_params_speculative p;
        std::vector<std::string> names; std::string s = kinds[k]; size_t a = 0, b;
        while ((b = s.find(',', a)) != std::string::npos) { names.push_back(s.substr(a, b - a)); a = b + 1; }
        names.push_back(s.substr(a));
        p.types = common_speculative_types_from_names(names);
        uint32_t n = 1 + r() % 6, m = 1 + r() % 20, hits = 1 + r() % 3, least = r() % 4;
        for (auto * q : {&p.ngram_simple, &p.ngram_map_k, &p.ngram_map_k4v}) { q->size_n = n; q->size_m = m; q->min_hits = hits; }
        p.ngram_mod.n_match = n; p.ngram_mod.n_max = m; p.ngram_mod.n_min = least;
        uint64_t hash = 1469598103934665603ull; long drafts = 0, tried = 0, right = 0;
        // The second round starts with what the first one learned.
        std::string f = dir + "/counts.bin"; remove(f.c_str());
        for (int round = 0; round < 2; round++) {
            p.ngram_cache.lookup_cache_dynamic = f;
            p.ngram_cache.lookup_cache_static = round ? dir + "/fixed.bin" : "";
            common_speculative * sp = common_speculative_init(p, 1);
            V t;
            for (int q = 0; q < 4; q++) {
                if (!t.empty()) t.resize(r() % t.size());
                size_t len = t.size() + 20 + r() % 400; grow(r, t, len, vocabs[v]);
                size_t pos = 1 + r() % (len - 1);
                common_speculative_begin(sp, 0, V(t.begin(), t.begin() + pos));
                while (pos + 2 < len) {
                    V prompt(t.begin(), t.begin() + pos), out;
                    auto & d = common_speculative_get_draft_params(sp, 0);
                    d.drafting = true; d.n_max = len - pos - 2; d.id_last = t[pos]; d.prompt = &prompt; d.result = &out; d.result_q = nullptr;
                    common_speculative_draft(sp);
                    size_t h = 0; while (h < out.size() && out[h] == t[pos + 1 + h]) h++;
                    if (!out.empty()) { common_speculative_accept(sp, 0, h); drafts++; }
                    tried += out.size(); right += h;
                    for (auto id : out) hash = (hash ^ (uint32_t) id) * 1099511628211ull;
                    hash = (hash ^ 0xFFFFFFFFu) * 1099511628211ull;
                    pos += 1 + h;
                }
            }
            common_speculative_free(sp);
            if (!round && s.find("cache") != std::string::npos) { FILE * i = fopen(f.c_str(), "rb"), * o = fopen((dir + "/fixed.bin").c_str(), "wb"); int c; while ((c = fgetc(i)) != EOF) fputc(c, o); fclose(i); fclose(o); }
            if (!round && s.find("cache") == std::string::npos) { FILE * o = fopen((dir + "/fixed.bin").c_str(), "wb"); fclose(o); }
        }
        printf("%s{\"types\": \"%s\", \"seed\": %d, \"vocab\": %u, \"drafts\": %ld, \"tried\": %ld, \"right\": %ld, \"hash\": \"%016llx\"}", first ? "" : ",\n", kinds[k], 1000 * k + 100 * v + seed, vocabs[v], drafts, tried, right, (unsigned long long) hash);
        first = false;
    }
    printf("\n]\n");
}
