# Benchmarks

Tokens per second on an 8-core laptop CPU (AMD Ryzen AI 7 350, under WSL), with an empty context: reading a 512-token prompt, and generating 128 tokens. **Bold** is the faster one. llama.cpp ran without flash attention here, which isn't its default: see [below](#against-llamacpps-default).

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
- **Prompts** are usually slower: 84% to 102% on 1 thread, and 75% to 94% on 8.

## Against llama.cpp's default

By default, llama.cpp uses flash attention, which is faster. With it, llama.cpp reads prompts 1.2 to 1.8 times as fast as `llama.blood`:

| Model | Threads | llama.blood | llama.cpp, default | llama.cpp is faster by |
| :--- | ---: | ---: | ---: | ---: |
| stories15M F32 | 1 | 4,410 | **7,394** | 1.68× |
| stories15M F32 | 8 | 12,888 | **22,974** | 1.78× |
| stories15M Q8_0 | 1 | 4,943 | **7,509** | 1.52× |
| stories15M Q8_0 | 8 | 14,628 | **21,254** | 1.45× |
| stories110M Q8_0 | 1 | 488 | **684** | 1.40× |
| stories110M Q8_0 | 8 | 1,677 | **2,050** | 1.22× |
| stories110M Q4_K_M | 1 | 545 | **796** | 1.46× |
| stories110M Q4_K_M | 8 | 1,809 | **2,658** | 1.47× |

Prompts of 512 tokens, medians of 10 rounds in turns, at commit `dca47ce`. Generation gains less: with flash attention, llama.cpp was 0.96 to 1.23 times as fast as without, for stories15M F32 and stories110M Q4_K_M.

## How it was measured

The first table is from `bench-suite` at commit `8763b36`, with llama.cpp's own `llama-bench`. The two programs took turns, and each number is the median of 18 runs. `llama-bench` ran with `-fa off` and its default `F16` KV cache. Laptop timings are noisy, so treat differences of a few percent as a tie. Larger models haven't been measured. Every measurement, also with 512 tokens already in the context, is in [`parity/bench_history.jsonl`](../parity/bench_history.jsonl).

[How to run the benchmark](DEVELOPMENT.md#measuring-speed).

What has been tried, and what is next: [speed plan](SPEED_PLAN.md).
