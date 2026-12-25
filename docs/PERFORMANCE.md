# Making llama.blood faster without changing a bit

The aim is more speed in pure Blood, with logits that stay **bit-identical** to llama.cpp. There is no "fast mode" with slightly different results. A step that changes one bit is dropped, however fast it is.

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

**What `bench-suite` gets wrong.** Three things to know when reading its ratios:

- It runs `llama-bench` with `-fa off`, because the reference logits are made without flash attention. That isn't llama.cpp's default. Default against `-fa off`, 4 rounds in turns on 2026-12-25, stories15M F32 and stories110M Q4_K_M, 1 and 8 threads, with and without 512 tokens of context: prompts 1.23 to 1.55 times as fast, generation 0.96 to 1.23 times. Against the default, prompts of 512 tokens at `dca47ce` have 0.56 to 0.82 times llama.cpp's speed (10 rounds, 4 models, 1 and 8 threads).
- With context already filled, llama.cpp's first repeat is slower than its later ones and ours isn't: 10,480 then 11,476 tokens per second for prompts of stories15M F32 on 8 threads, against 10,246 and 10,166 for llama.blood (medians of 6 runs). The suite takes 2 repeats per run, so for that work it reports llama.cpp about 5% too slow. Against the later repeats, llama.blood is at about 0.9 times its speed, not level.
- A single record can be an outlier. The one for `8763b36` has 1.155 for that same work, where the five before it have 0.92 to 0.99. So the check failed for `4889f82` at 0.962, and that commit has no record. Both programs in turns, 20 rounds, 8 threads: `4889f82` at 0.991 times the speed of `8763b36` (6 wins of 20), so any slowdown is about 1%, not the 17% that the check saw. Measured again on 2026-12-25 in turns with llama.cpp, 10 rounds: `8763b36` at 0.72 times llama.cpp's speed and `871ddbb` at 0.67, so the older program doesn't reach 1.155 either. `871ddbb` has no record for the same reason.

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
| 5: a single group of up to 32 tokens has its matrices and attention shared among all threads, not on one (`src/crew.blood`); a batch has a group for every thread, unless that makes them smaller than 8 tokens | `Guess ahead, and read short prompts on all threads` | crew and batch tests; `max_abs_diff 0.0` on 373 of 373 models, with and without guesses | Prompts, 10 pairs, 8 threads. Llama 3.2 1B Q4_K_M: 1.78 times the old speed for 5 tokens, 2.32 for 33, 1.52 for 65, 1.24 for 129 (10 wins each), 0.99 for 225. stories110M Q8_0: 1.21, 1.60, 1.78, 1.27 (10 wins each) and 1.02. stories15M Q8_0: 1.05, 1.00, 1.39, 1.17 and 1.00. 1 thread: 0.98 to 1.01 |
| 5: the same for 2 to 7 groups, one group after another | reverted | not needed | 8 threads, 10 pairs: stories15M Q8_0 0.32 times the old speed for 225 tokens, stories110M Q8_0 0.52, Llama 3.2 1B Q4_K_M 0.80 for 161 |
| 5: groups of 8 for batches of 33 to 128 tokens whatever the threads | reverted | not needed | 1 thread: Llama 3.2 1B Q4_K_M 0.83 times the old speed for 65 tokens (0 wins) |
| 5: threads round a vector once for all matrices in a row that need it, such as those of queries, keys and values, and small matrices are cut into fewer pieces (`src/crew.blood`) | `Round each vector once per thread` | crew tests; `max_abs_diff 0.0` on 373 of 373 models, with and without guesses | Generation, 10 pairs. 8 threads: stories15M Q8_0 1.16 times the old speed (10 wins), stories110M Q8_0 1.03 (10) and Q4_K_M 1.05 (9), Llama 3.2 1B Q4_K_M 1.03 (6). 3 threads: 1.15 (10), 1.01 (5), 1.00 (7) and 1.02 (7). Without the fewer pieces, stories15M gained only 1.09 |
| 5: smaller groups at the end of a batch, so that no thread waits long for a slower core | reverted | crew and batch tests passed | 8 threads, 10 pairs, 512 tokens: 0.95 to 1.01 times the old speed in all 5 models; 128 tokens: 0.90 to 0.98 |

**Where the time goes on 8 threads** (2026-12-25). Generation: 82% to 88% is spent on matrices. stories110M Q8_0 makes 237 tokens per second on 1 thread, 260 on 3 and 252 on 8, because the memory can't deliver weights faster; llama.cpp makes 255. Prompts of 512 tokens: threads wait for others 16% to 25% of the time, and 6% to 12% of the time only one thread works.
