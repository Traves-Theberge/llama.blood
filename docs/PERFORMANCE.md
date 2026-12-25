# Making llama.blood faster without changing a bit

The aim is more speed in pure Blood, with logits that stay **bit-identical** to llama.cpp. There is no "fast mode" with slightly different results. A step that changes one bit is dropped, however fast it is.

## Benchmarks

Tokens per second on an 8-core laptop CPU (AMD Ryzen AI 7 350, under WSL), with an empty context: reading a 512-token prompt, and generating 128 tokens. **Bold** is the faster one.

| Model | Threads | Prompt: llama.blood | Prompt: llama.cpp | Generation: llama.blood | Generation: llama.cpp |
| :--- | ---: | ---: | ---: | ---: | ---: |
| stories15M F32 | 1 | 3,850 | **4,559** | **570** | 559 |
| stories15M F32 | 8 | 12,101 | **16,080** | 605 | **607** |
| stories15M Q8_0 | 1 | **4,880** | 4,787 | **1,500** | 1,379 |
| stories15M Q8_0 | 8 | 15,123 | **16,192** | 2,343 | **2,658** |
| stories110M Q8_0 | 1 | 503 | **575** | **252** | 209 |
| stories110M Q8_0 | 8 | 1,637 | **1,733** | 235 | **254** |
| stories110M Q4_K_M | 1 | 572 | **636** | 196 | **202** |
| stories110M Q4_K_M | 8 | 1,767 | **2,217** | 312 | **346** |

- **Generation** is about level: 97% to 120% of llama.cpp's speed on 1 thread, and 88% to 100% on 8.
- **Prompts** are usually slower: 84% to 102% on 1 thread, and 75% to 94% on 8. llama.cpp has special kernels for reading many tokens at once, whose results differ slightly from its own one-token results. `llama.blood` keeps the exact bits.

**How it was measured:** by `bench-suite` at commit `8763b36`, with llama.cpp's own `llama-bench`. The two programs took turns, and each number is the median of 18 runs. `llama-bench` used its default `F16` KV cache. Laptop timings are noisy, so treat differences of a few percent as a tie. Larger models haven't been measured. Every measurement, also with 512 tokens already in the context, is in [`parity/bench_history.jsonl`](../parity/bench_history.jsonl).

[Measure your own computer](DEVELOPMENT.md#measuring-speed).

## Where we are

Share of llama.cpp's speed, from the `bench-suite` record for `8763b36` (stories15M and stories110M, AMD Ryzen AI 7 350):

| Work | 1 thread | 8 threads |
| :--- | :--- | :--- |
| Generation, empty context | 97–120% | 88–100% |
| Generation, 512 tokens of context | 98–107% | 79–112% |
| Prompt, empty context | 84–102% | 75–94% |
| Prompt, 512 tokens of context | 91–113% | 90–116% |

Generation is about level, so this plan is about **prompts**. At `a66a9cc`, their time on 1 thread went to:

| stories110M Q4_K_M | Share | stories15M F32 | Share |
| :--- | :--- | :--- | :--- |
| `dot_q4_k_interleaved` | 53.6% | `dots_f32` | 39.5% |
| `dot_q6_k` | 10.8% | `attend_cells` | 18.5% |
| `mix` | 5.9% | `softmax` | 5.7% |
| `attend_cells` | 5.4% | `exp8` | 3.2% |
| `softmax` | 2.7% | `mix` | 2.8% |
| `round_scaled` | 2.0% | | |

A part that takes share `s` can speed up the whole by at most `1 / (1 - s)`: 2.2 times for `dot_q4_k_interleaved`, but only 1.02 times for `round_scaled`.

## What experiments ruled out

Measured on 2026-12-23 with Blood 0.0.19 on 4,096 products. All variants gave equal sums.

| Idea | Result |
| :--- | :--- |
| Today's `i16x16.madd` | about 70–120 ns |
| `i8x32.sdot`, `i8x16.sdot` | 560–850 ns and 315–410 ns: they don't become a dot-product instruction |
| 8-bit products written as a loop, hoping for `vpmaddubsw` | 101–353 ns: the compiler doesn't find the instruction |
| Building for `native`, `znver4` or `znver5` | the simple loop uses `vpdpwssd`, but took 158–207 ns |
| Building for `x86-64-v4` | 67–69 ns, but the program no longer runs on CPUs without AVX-512 |

ggml multiplies 32 weights per instruction with `vpmaddubsw`; Blood offers no such operation, so we multiply 16. **Quantized prompts may therefore stay slower than llama.cpp's until Blood adds one.** The default build stays `x86-64-v3`.

## What may change, and what may not

- **Whole-number sums** inside a quantized block are exact. They may be reordered, regrouped and shared freely, as long as no lane can overflow. Each kernel's comment states its largest possible sum.
- **F32 sums** round at every step. Their lanes, order and fused operations must stay as in ggml. Only how many rows or vectors are worked on together may change.
- **WebAssembly** must keep giving the same bits, through `src/fma.blood`.
- No `unsafe`, no FFI, and no bounds check removed by assumption. A check goes only when the compiler proves it.

## Steps

One step per commit, in this order. Shares are re-measured after each step, and the order follows them.

| # | Step | Why |
| :--- | :--- | :--- |
| 0 | Tests first: the checks under "Exactness" that don't exist yet | Nothing below is safe without them |
| 1 | Quantized kernels: 8 vectors per unpacked row instead of 4, then two rows at once | Unpacks weights half as often; largest share |
| 2 | `dots_f32` and `dots_f16`: other groupings of rows and vectors in the 16 registers | Largest share for F32 |
| 3 | `attend_cells` and `mix`: several queries per pass over the keys and values | Grows with the context |
| 4 | `softmax`, `exp8`, `round_scaled`: whole vectors instead of single lanes | Small shares, simple changes |
| 5 | Threads: how a batch is split, and time spent waiting | After the kernels, because they change the balance |
| 6 | Ask Blood's authors for an 8-bit multiply-add, with the experiment above | The only way past the 16-weight limit |

## Checks for every step

**Exactness.** All must pass, with no tolerance:

1. The new kernel gives the same bits as a plain scalar version kept in the tests, which adds in ggml's order. Inputs: random rows, plus rows with the largest and smallest weights, scales and activations, zeros, and every length the kernel treats differently. `tests/scalar_tests.blood` covers F32, F16, BF16, Q8_0, Q4_0, Q5_0, Q4_K and Q6_K, alone and together. The rarer formats in `src/blocks.blood` have ggml's own results in `ref_kernels.json`, and get a plain version before their kernels change.
2. A deliberately broken kernel (one sign, one lane order, one missed tail) makes that test fail. A test that can't fail proves nothing.
3. `./blood.sh test`, including `quant_vectors.json`, batches against single tokens, and crews against one thread.
4. `parity-suite --tier exact` on every model: `max_abs_diff 0.0`.
5. The WebAssembly build gives the same tokens.

**Speed.** Timings here are noisy: one program, run six times, ranged from 241 to 417 tokens per second. So a single run decides nothing:

1. `blood profile --save` before and `--compare` after: instructions, allocations and copies.
2. The old and new programs run in turns, at least 10 pairs, and the medians are compared.
3. `bench-suite --record`, with the new lines of `parity/bench_history.jsonl` committed.

**What `bench-suite` gets wrong.** Two things to know when reading its ratios:

- With context already filled, llama.cpp's first repeat is slower than its later ones and ours isn't: 10,480 then 11,476 tokens per second for prompts of stories15M F32 on 8 threads, against 10,246 and 10,166 for llama.blood (medians of 6 runs). The suite takes 2 repeats per run, so for that work it reports llama.cpp about 5% too slow. Against the later repeats, llama.blood is at about 0.9 times its speed, not level.
- A single record can be an outlier. The one for `8763b36` has 1.155 for that same work, where the five before it have 0.92 to 0.99. So the check failed for `4889f82` at 0.962, and that commit has no record. Both programs in turns, 20 rounds, 8 threads: `4889f82` at 0.991 times the speed of `8763b36` (6 wins of 20), so any slowdown is about 1%, not the 17% that the check saw.

**Keep or drop.** A step stays only if every exactness check passes, the new program wins at least 8 of 10 pairs on the work it targets, and no other format, thread count or generation speed falls by more than the noise between two runs of the same program. Otherwise it is reverted and listed below with its numbers.

## Results

| Step | Commit | Exactness | Speed |
| :--- | :--- | :--- | :--- |
| 0: plain versions of the kernels in the tests | `Check every row kernel…` | 8 of 8 formats match; 7 of 7 deliberately broken kernels are caught | no kernel changed |
| 1a: 8 vectors per unpacked row instead of 4 | reverted | all row tests passed | Slower, 10 pairs on 1 thread: Q4_K_M 0.86 times the old speed (0 wins), Q8_0 0.87 (1 win), F32 0.99 (3 wins); only Q4_0 gained, 1.10 (9 wins) |
| 3: attention for 8 queries at once (`src/attention.blood`) | `Attend with 8 queries at once` | 5 new tests against a plain version; 8 of 8 deliberately broken kernels are caught; `max_abs_diff 0.0` on 64 of 64 models; WebAssembly logits have the same bits | Prompts, 10 or 12 pairs: F32 1.28 times the old speed on 1 thread (10 wins of 10) and 1.10 on 8 (8 of 10); Q4_K_M 1.02 (7 of 12) and 1.07 (8 of 10) |
| 1b, 5: a few rows at a time, so that they and a tile stay in the first cache; Q4_K and Q6_K rows unpacked once for all tiles (`src/unpacked.blood`); no thread pool with 1 thread | `Read prompts a few rows at a time` | plain versions match; 8 of 8 deliberately broken kernels are caught; `max_abs_diff 0.0` on 64 of 64 models; WebAssembly logits have the same bits | Prompts, 10 pairs. 1 thread: F32 1.20 times the old speed, Q8_0 1.08, Q4_K_M 1.21, Q6_K 1.23 (10 wins each). 8 threads: Q4_K_M 1.15 (10 wins), Q6_K 1.14 (8), F32 and Q8_0 unchanged (5 each). Unpacking once without the small groups of rows had gained nothing: 0.90 (2 wins) |
| 2: three F32 or F16 rows with four vectors at once, one of ggml's four running totals after the other (`src/rows.blood`): 7 loads for 12 multiplications instead of 12 for 8 | `Multiply three rows at once` | plain versions match; 7 of 7 deliberately broken kernels are caught; `max_abs_diff 0.0` on 65 of 65 models; WebAssembly gives the same text | Prompts, 10 pairs. 1 thread: F32 1.16 times the old speed (9 wins), F16 1.19 (7 wins, on a busy computer). 8 threads: F16 1.22 (8), F32 1.13 (7) |
| 2: Q8_0 values stored so that sums of four products need no `vphaddd` | same commit | plain versions match; 2 of 2 deliberately broken kernels are caught; same 65 models | Prompts. 1 thread, 14 pairs: 1.13 for stories110M and 1.10 for stories15M (14 wins each). 8 threads, 10 pairs: 1.12 (8 wins) and 1.04 (5) |
| 5: groups of 16 or 8 tokens instead of 32 | reverted | not needed | 8 threads, 10 pairs: F32 0.96 and 0.90, Q8_0 1.07 (6 wins) and 0.95, Q4_K_M 1.01 (5 wins) and 0.90 |
| 5: the end of a layer and the start of the next as one job, for half as many waits | reverted | batch and crew tests passed | 8 threads, 12 pairs: F32 1.01 (7 wins), Q8_0 1.00 and 1.04 (6 and 7), Q4_K_M 0.99 (3) |
| 6: an 8-bit multiply-add in Blood (`sat_madd`, `vpmaddubsw`) | waiting for a Blood release | With a patched compiler and new Q4_K and Q6_K kernels, `max_abs_diff 0.0` on 64 of 64 models | Prompts, 10 pairs against Blood 0.0.21: Q4_K_M 1.30 times the old speed on 1 thread (10 wins) and 1.34 on 8 (9 wins); Q6_K 1.36 and 1.30 (10 wins each) |
