# Supported models

`llama.blood` runs all 178 architectures that llama.cpp can run.

| Kind | Examples |
| :--- | :--- |
| Language models | Llama 1 to 4, Mistral, Qwen 1 to 3.5, Gemma 1 to 4, Phi 2 and 3, SmolLM, OLMo, Granite, Falcon, GLM 4, Command R |
| Mixtures of experts | Mixtral, DeepSeek 1 to 4.1 and R1, gpt-oss, Qwen MoE, Kimi K3, MiniMax, Grok, DBRX |
| Recurrent and hybrid | Mamba 1 and 2, RWKV 6 and 7, Jamba, Falcon-H1, Nemotron-H, LFM2, Qwen3-Next, Kimi Linear |
| Embeddings and reranking | BERT, Nomic Embed, Jina 2 and 3, ModernBERT, NeoBERT, EuroBERT, EmbeddingGemma |
| Encoder and decoder | T5 |
| Text diffusion | Dream, LLaDA, RND1 |
| Draft models | EAGLE-3, Gemma 4 Assistant, DFlash and DSpark |
| Images | SmolVLM, and others with the Idefics 3 projector |
| Audio | Ultravox |

- **Weights:** `F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `Q2_K` to `Q6_K`, `IQ1_S` to `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, `Q2_0` and `F8_E4M3`, mixed freely within a file. Matrices may have a scale (`.scale`), and they may have been turned before they were rounded (`prism.hadamard`).
- **Tokenizers:** SentencePiece, WordPiece, RWKV, PLaMo, and BPE with all 100 of llama.cpp's pre-tokenizers.
- **Chat templates:** the model's own Jinja template, or one of llama.cpp's 55 built-in formats with `--no-jinja`.
- **Context extension:** linear, YaRN, LongRoPE and Llama 3 RoPE scaling.

Other architectures and weight formats are refused with an error.

<details>
<summary>All 178 architectures, by their names in GGUF files</summary>

`afmoe`, `apertus`, `arcee`, `arctic`, `arwkv7`, `baichuan`, `bailingmoe`, `bailingmoe2`, `bailingmoe3`, `beam`, `bert`, `bitnet`, `bloom`, `chameleon`, `chatglm`, `clef`, `clover_moe`, `codeshell`, `cogvlm`, `cohere2`, `cohere2moe`, `command-r`, `dbrx`, `deci`, `deepseek`, `deepseek2`, `deepseek2-ocr`, `deepseek32`, `deepseek4`, `deepseek41`, `dflash`, `domynedge`, `dots1`, `dots3note`, `dream`, `eagle3`, `ernie4_5`, `ernie4_5-moe`, `eurobert`, `exaone`, `exaone-moe`, `exaone4`, `falcon`, `falcon-h1`, `flint`, `gemma`, `gemma-embedding`, `gemma-embedding2`, `gemma2`, `gemma3`, `gemma3n`, `gemma4`, `gemma4-assistant`, `glm-dsa`, `glm4`, `glm4moe`, `glm5-next`, `gpt-oss`, `gpt2`, `gptneox`, `granite`, `granite_swa`, `granitehybrid`, `granitemoe`, `graniteswitch`, `grok`, `grovemoe`, `hrm_text`, `hunyuan-dense`, `hunyuan-moe`, `hunyuan_vl`, `hy_v3`, `hy_v4`, `inkling2`, `inkling2_loop`, `internlm2`, `jais`, `jais2`, `jamba`, `jina-bert-v2`, `jina-bert-v3`, `k2-horizon`, `kimi-k3`, `kimi-k31`, `kimi-linear`, `kokoro`, `kolibri1`, `laguna`, `lfm2`, `lfm2moe`, `lfm3`, `limite`, `llada`, `llada-moe`, `llama`, `llama-embed`, `llama4`, `maincoder`, `maion-coder`, `mamba`, `mamba2`, `maple`, `mellum`, `metis16`, `mimo2`, `minicpm`, `minicpm3`, `minimax-01`, `minimax-m2`, `minimax-m3`, `mistral-large4`, `mistral3`, `mistral4`, `modern-bert`, `moshi`, `mpt`, `muse-glimmer`, `muse-spark`, `nanbeige`, `nemotron`, `nemotron_h`, `nemotron_h_moe`, `neo-bert`, `nomic-bert`, `nomic-bert-moe`, `olmo`, `olmo2`, `olmoe`, `openelm`, `orion`, `paddleocr`, `pangu-embedded`, `phi2`, `phi3`, `phimoe`, `plamo`, `plamo2`, `plamo3`, `plm`, `pockettts`, `qwen`, `qwen2`, `qwen2moe`, `qwen2vl`, `qwen3`, `qwen35`, `qwen35moe`, `qwen3moe`, `qwen3next`, `qwen3tts`, `qwen3vl`, `qwen3vlmoe`, `qwen4exp`, `refact`, `ricursive`, `rnd1`, `rwkv6`, `rwkv6qwen2`, `rwkv7`, `seed_oss`, `sensenova_u1`, `smallthinker`, `smollm3`, `spark2_5`, `stablelm`, `starcoder`, `starcoder2`, `step35`, `t5`, `t5encoder`, `talkie`, `tiny-voca`, `vllm-decision2`, `wavtokenizer-dec`, `xing4_0`, `xverse`, `zaya1`, `zonos3`

</details>

## Limits

- Most architectures were checked with tiny random models, which run the same code as the real ones. The full-size models that were checked are in the [table below](#checked-against-llamacpp).
- Of most models that read pictures, only the language part works. Video isn't supported.
- Models that speak give the same numbers as llama.cpp, but nothing here turns them into sound files yet.
- EAGLE-3, Gemma 4 Assistant and DFlash models work with `--model-draft`, on the command line and in the server. The main model then runs on the CPU. So it does when a model guesses with its own last layers (multi-token prediction, `--spec-type draft-mtp`). That works for `bailingmoe3`, `cohere2moe`, `deepseek2`, `deepseek32`, `deepseek4`, `glm-dsa`, `glm4moe`, `glm5-next`, `hy_v3`, `mellum`, `mimo2`, `nemotron_h_moe`, `qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp`, `step35` and `xing4_0`, all those that llama.cpp can do it for. It was checked with tiny random models only.

## On a GPU

Add `--gpu-layers 99` to the command line or the server. It runs as many layers as fit in the GPU's memory, and gives the same bits as the CPU. You only need NVIDIA's driver, on 64-bit Linux or WSL: `llama.blood` writes the GPU programs itself.

It helps with long prompts and larger models. On a laptop RTX 5070 limited to 30 W, Llama 3.2 1B (`Q4_K_M`) read prompts about 7 times as fast as on 8 CPU threads, and generated about twice as fast. SmolLM2 135M generated faster on the CPU.

Every weight format works except `NVFP4`, `Q1_0`, `Q2_0` and `F8_E4M3`. Layers with those, or whose matrices have a scale or were turned, run on the CPU. Most ordinary transformers do too, as do the layers of image and audio models. Models with recurrent layers, encoders, text diffusion and many of the newest architectures run on the CPU only.

## Checked against llama.cpp

Each model gets up to 8 prompts and 48 greedy steps per prompt. Both engines get the same tokens, and every logit is compared at every step.

| Models | Weights | Largest difference |
| :--- | :--- | ---: |
| stories15M | F32, Q8_0, Q4_0 | 0.0 |
| stories110M | F16, Q8_0, Q6_K, Q4_K_M | 0.0 |
| SmolLM2 135M Instruct | F16, Q4_K_M and 9 others from Q2_K to Q5_K_M | 0.0 |
| Llama 3.2 1B Instruct | Q4_K_M | 0.0 |
| Qwen2.5 0.5B Instruct | Q4_K_M | 0.0 |
| Qwen3 0.6B | Q8_0 | 0.0 |
| Gemma 3 270M | Q8_0 | 0.0 |
| 344 tiny random models, for 175 architectures and every RoPE scaling | F32, and a few others | 0.0 |
| 34 tiny random draft models, for the other 3 architectures | F32, F16, BF16, Q8_0 | 0.0 |
| 28 tiny random models, one for each tensor type | all but F32 | 0.0 |

Tokenizers, chat templates, samplers, image pixels and sound features are compared with llama.cpp too.

### What "the same" means

- The reference is llama.cpp's CPU backend on x86-64 with AVX2, from `llama-cpp-python` 0.3.38, with an `F32` KV cache and full-size sliding windows (`--swa-full`).
- It reads one token at a time. llama.cpp's own results change when it reads several at once, by up to 0.49 for one `Q4_K_M` logit. Those of `llama.blood` don't, however it splits a prompt.
- Embedding and diffusion models read a whole text at once. For them, `Q4_K_M` and similar formats may differ in the last digits.
- Seeded sampling has two exceptions: llama.cpp leaves the order of exactly equal logits to the C++ library, and its typical sampler gives NaN scores after top-n-sigma.

[How to check it yourself](DEVELOPMENT.md#checking-parity).
