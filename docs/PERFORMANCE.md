# Benchmarks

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
- **Prompts** are usually slower: 84% to 102% on 1 thread, and 75% to 94% on 8.

**How it was measured:** by `bench-suite` at commit `8763b36`, with llama.cpp's own `llama-bench`. The two programs took turns, and each number is the median of 18 runs. `llama-bench` used its default `F16` KV cache. Laptop timings are noisy, so treat differences of a few percent as a tie. Larger models haven't been measured. Every measurement, also with 512 tokens already in the context, is in [`parity/bench_history.jsonl`](../parity/bench_history.jsonl).

[How to run the benchmark](DEVELOPMENT.md#measuring-speed).

What has been tried, and what is next: [speed plan](SPEED_PLAN.md).
