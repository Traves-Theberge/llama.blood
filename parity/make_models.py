#!/usr/bin/env python3
"""Writes tiny models with random weights, one or more per architecture, that use every feature the
loader supports. Needs numpy and llama.cpp's gguf-py (put it on PYTHONPATH).

    python3 parity/make_models.py models/stories15M.gguf models/arch

With a third argument, writes one Llama model per tensor type there. This also needs llama-cpp-python,
whose ggml quantizes the weights.
"""
from __future__ import annotations

import ctypes
import random
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

VOCAB = 512
SPECIAL = [b"<|endoftext|>", b"<|im_start|>", b"<|im_end|>"]

BASE = {"dim": 48, "heads": 4, "kv": 2, "head_dim": 12, "hidden": 80, "layers": 3, "floats": {}, "ints": {}, "strs": {}, "bools": {}}
SWA = {"attention.sliding_window": 7}
SEES_BOTH = {"attention.causal": False}
SUMS = {"kv": 4, "centers": True, "norm_bias": True, "embedding_norm": True, "kinds": 2, "pre": [], "post": ["attn_output_norm", "layer_output_norm"], "norms": False,
        "bools": SEES_BOTH}
MODELS: dict[str, dict] = {
    "llama-bias": {"arch": "llama", "bias": "qkvogud"},
    "llama-headdim": {"arch": "llama", "head_dim": 16, "hidden": 77, "own_output": True},
    "llama-freqs": {"arch": "llama", "factors": {"rope_freqs": (1.0, 9.0)}, "floats": {"rope.freq_base": 500000.0}},
    "llama-linear": {"arch": "llama", "floats": {"rope.scaling.factor": 4.0}, "strs": {"rope.scaling.type": "linear"}},
    "llama-yarn": {"arch": "llama", "floats": {"rope.scaling.factor": 4.0}, "strs": {"rope.scaling.type": "yarn"},
                   "ints": {"rope.scaling.original_context_length": 64}},
    "qwen2": {"arch": "qwen2", "bias": "qkv", "floats": {"rope.freq_base": 1000000.0}},
    "qwen2-yarn": {"arch": "qwen2", "bias": "qkv", "floats": {"rope.freq_base": 1000000.0, "rope.scaling.factor": 8.0},
                   "strs": {"rope.scaling.type": "yarn"}, "ints": {"rope.scaling.original_context_length": 32}},
    "qwen3": {"arch": "qwen3", "head_dim": 16, "qk_norm": True, "own_output": True},
    # A reranking model, with a row for "yes" and one for "no".
    "qwen3-rank": {"arch": "qwen3", "head_dim": 16, "qk_norm": True, "own_output": True, "answers": ["yes", "no"], "ints": {"pooling_type": 4}},
    "llama-moe": {"arch": "llama", "experts": (8, 2)},
    "qwen2moe": {"arch": "qwen2moe", "bias": "qkv", "experts": (12, 4), "own_output": True, "shared": 70,
                 "ints": {"expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 70}},
    "qwen3moe": {"arch": "qwen3moe", "head_dim": 16, "qk_norm": True, "experts": (19, 3),
                 "ints": {"expert_feed_forward_length": 40}},
    "gemma": {"arch": "gemma", "head_dim": 16, "kv": 1},
    "gemma2": {"arch": "gemma2", "head_dim": 16, "post": True, "layers": 4, "ints": SWA,
               "floats": {"attn_logit_softcapping": 5.0, "final_logit_softcapping": 3.0}},
    "gemma3": {"arch": "gemma3", "head_dim": 16, "kv": 1, "post": True, "qk_norm": True, "layers": 7, "ints": SWA,
               "floats": {"rope.freq_base": 1000000.0, "rope.scaling.factor": 8.0}, "strs": {"rope.scaling.type": "linear"}},
    "gemma3-plain": {"arch": "gemma3", "head_dim": 16, "kv": 1, "post": True, "qk_norm": True},
    "phi3": {"arch": "phi3", "kv": 4, "fused": True, "own_output": True},
    "phi3-short": {"arch": "phi3", "kv": 4, "fused": True, "own_output": True,
                  "factors": {"rope_factors_long": (1.0, 40.0), "rope_factors_short": (1.0, 2.0)},
                  "floats": {"rope.scaling.attn_factor": 1.19}, "strs": {"rope.scaling.type": "longrope"},
                  "ints": {"rope.scaling.original_context_length": 4096}},
    "phi3-long": {"arch": "phi3", "fused": True, "own_output": True,
                  "factors": {"rope_factors_long": (1.0, 40.0), "rope_factors_short": (1.0, 2.0)},
                  "strs": {"rope.scaling.type": "longrope"}, "ints": {"rope.scaling.original_context_length": 128}},
    "internlm2": {"arch": "internlm2", "own_output": True, "floats": {"rope.freq_base": 1000000.0}},
    "xverse": {"arch": "xverse", "own_output": True},
    # Only a Baichuan with 32 layers rotates anything.
    "baichuan": {"arch": "baichuan", "own_output": True, "layers": 32},
    "baichuan-still": {"arch": "baichuan", "own_output": True},
    "qwen": {"arch": "qwen", "own_output": True, "kv": 4, "fused": True, "bias": "a"},
    "maincoder": {"arch": "maincoder", "head_dim": 16, "qk_norm": True},
    "exaone": {"arch": "exaone", "factors": {"rope_freqs": (1.0, 9.0)}},
    "exaone4": {"arch": "exaone4", "pre": [], "post": True, "qk_norm": True},
    # EXAONE 4 has a sliding window if it has 64 layers.
    "exaone4-window": {"arch": "exaone4", "pre": [], "post": True, "qk_norm": True, "layers": 64, "ints": SWA},
    "seed-oss": {"arch": "seed_oss", "head_dim": 16, "pre": ["attn_norm", "post_attention_norm"], "bias": "qkv", "own_output": True},
    "smollm3": {"arch": "smollm3", "layers": 9, "floats": {"rope.freq_base": 5000000.0}},
    "mistral3": {"arch": "mistral3", "head_dim": 16, "strs": {"rope.scaling.type": "yarn"}, "ints": {"rope.scaling.original_context_length": 16},
                 "floats": {"rope.scaling.factor": 16.0, "rope.scaling.yarn_beta_fast": 24.0, "rope.scaling.yarn_beta_slow": 2.0,
                            "rope.scaling.yarn_log_multiplier": 1.0, "attention.temperature_scale": 0.1, "rope.freq_base": 1000000.0}},
    "mistral3-uneven": {"arch": "mistral3", "strs": {"rope.scaling.type": "yarn"}, "ints": {"rope.scaling.original_context_length": 64},
                        "floats": {"rope.scaling.factor": 4.0, "rope.scaling.yarn_log_multiplier": 0.7}},
    "granite": {"arch": "granite", "bias": "ogud", "floats": {"logit_scale": 8.0, "residual_scale": 0.22, "embedding_scale": 12.0, "attention.scale": 0.0625}},
    "granite-still": {"arch": "granite", "floats": {"logit_scale": 3.0}, "bools": {"rope.scaling.finetuned": False}},
    "granitemoe": {"arch": "granitemoe", "experts": (8, 3), "shared": 70, "ints": {"expert_shared_feed_forward_length": 70},
                   "floats": {"logit_scale": 6.0, "residual_scale": 0.22, "embedding_scale": 12.0, "attention.scale": 0.015625}},
    "minicpm": {"arch": "minicpm"},
    "arcee": {"arch": "arcee", "gate": False, "own_output": True},
    "ernie": {"arch": "ernie4_5", "bias": "qkv", "head_dim": 16},
    "olmo2": {"arch": "olmo2", "pre": [], "post": True, "qk_norm": True, "whole": True, "own_output": True, "floats": {"rope.freq_base": 500000.0}},
    "olmo2-window": {"arch": "olmo2", "pre": [], "post": True, "qk_norm": True, "whole": True, "own_output": True, "layers": 5,
                     "strs": {"rope.scaling.type": "yarn"}, "floats": {"rope.scaling.factor": 8.0},
                     "ints": {**SWA, "rope.scaling.original_context_length": 32}, "windows": [True, False, True, True, False]},
    "olmoe": {"arch": "olmoe", "kv": 4, "qk_norm": True, "whole": True, "own_output": True, "experts": (8, 3)},
    "hunyuan-dense": {"arch": "hunyuan-dense", "head_dim": 16, "qk_norm": True, "floats": {"rope.scaling.alpha": 50.0}},
    "hunyuan-moe": {"arch": "hunyuan-moe", "qk_norm": True, "experts": (8, 3), "shared": 70,
                    "ints": {"expert_feed_forward_length": 80, "expert_shared_feed_forward_length": 70}},
    "pangu": {"arch": "pangu-embedded", "bias": "qkvo", "own_output": True},
    # From here on, most move the mean of what they normalize to 0 ("centers"), and many have no gate.
    "orion": {"arch": "orion", "centers": True, "norm_bias": True, "own_output": True},
    "starcoder2": {"arch": "starcoder2", "centers": True, "norm_bias": True, "bias": "qkvoud", "gate": False},
    "stablelm": {"arch": "stablelm", "centers": True, "norm_bias": True, "bias": "qkv", "own_output": True, "turned": 4},
    "stablelm-parallel": {"arch": "stablelm", "dim": 64, "head_dim": 16, "centers": True, "norm_bias": True, "own_output": True, "pre": ["attn_norm"], "qk_norm": True, "apart": True},
    "olmo": {"arch": "olmo", "centers": True, "pre": [], "norms": False, "own_output": True, "floats": {"attention.clamp_kqv": 1.0}},
    "nemotron": {"arch": "nemotron", "centers": True, "norm_bias": True, "bias": "ou", "own_output": True, "gate": False, "head_dim": 16, "turned": 8},
    "phi2": {"arch": "phi2", "centers": True, "norm_bias": True, "bias": "qkvoud", "own_output": True, "output_bias": True, "gate": False, "kv": 4,
             "pre": ["attn_norm"], "turned": 4},
    "falcon": {"arch": "falcon", "centers": True, "norm_bias": True, "gate": False, "kv": 1, "fused": True, "pre": ["attn_norm"]},
    "falcon-large": {"arch": "falcon", "centers": True, "norm_bias": True, "gate": False, "fused": True, "own_output": True, "pre": ["attn_norm", "attn_norm_2"]},
    "gptneox": {"arch": "gptneox", "centers": True, "norm_bias": True, "bias": "aoud", "gate": False, "kv": 4, "fused": True, "own_output": True, "turned": 4,
                "bools": {"use_parallel_residual": True}},
    "gptneox-turns": {"arch": "gptneox", "centers": True, "norm_bias": True, "bias": "aoud", "gate": False, "kv": 4, "fused": True, "own_output": True,
                      "bools": {"use_parallel_residual": False}},
    "command-r": {"arch": "command-r", "centers": True, "pre": ["attn_norm"], "floats": {"logit_scale": 0.0625}},
    # It normalizes queries and keys if it has 64 layers.
    "command-r-large": {"arch": "command-r", "dim": 64, "head_dim": 16, "centers": True, "pre": ["attn_norm"], "layers": 64, "qk_norm": True, "apart": True},
    "cohere2": {"arch": "cohere2", "centers": True, "pre": ["attn_norm"], "layers": 5, "ints": SWA, "floats": {"logit_scale": 0.25}},
    "plamo": {"arch": "plamo", "pre": ["attn_norm"], "own_output": True},
    "gpt2": {"arch": "gpt2", "centers": True, "norm_bias": True, "bias": "aoud", "gate": False, "kv": 4, "fused": True, "positions": True},
    "starcoder": {"arch": "starcoder", "centers": True, "norm_bias": True, "bias": "aoud", "gate": False, "kv": 1, "fused": True, "positions": True},
    "codeshell": {"arch": "codeshell", "centers": True, "norm_bias": True, "bias": "qkvoud", "gate": False, "own_output": True, "embedding": False},
    "chatglm": {"arch": "chatglm", "merged": True, "bias": "qkv", "own_output": True, "turned": 6},
    "glm4": {"arch": "glm4", "merged": True, "post": True, "head_dim": 16, "own_output": True, "turned": 8},
    "bitnet": {"arch": "bitnet", "late": True},
    "dbrx": {"arch": "dbrx", "centers": True, "fused": True, "own_output": True, "experts": (6, 2), "pre": ["attn_norm", "attn_output_norm"],
             "floats": {"attention.clamp_kqv": 1.5}},
    # ALiBi's slopes follow another rule if the number of heads isn't a power of 2.
    "bloom": {"arch": "bloom", "centers": True, "norm_bias": True, "bias": "aoud", "gate": False, "heads": 6, "kv": 6, "head_dim": 8, "fused": True,
              "embedding_norm": True},
    "mpt": {"arch": "mpt", "centers": True, "gate": False, "dim": 60, "heads": 5, "kv": 5, "fused": True,
            "floats": {"attention.max_alibi_bias": 8.0, "attention.clamp_kqv": 1.5}},
    "mpt-positions": {"arch": "mpt", "centers": True, "norm_bias": True, "bias": "aoud", "gate": False, "kv": 4, "fused": True, "positions": True},
    "refact": {"arch": "refact", "kv": 1},
    "jais": {"arch": "jais", "centers": True, "norm_bias": True, "bias": "aogud", "kv": 4, "fused": True, "own_output": True,
             "floats": {"attention.max_alibi_bias": 8.0}},
    "baichuan-tilted": {"arch": "baichuan", "own_output": True, "layers": 40},
    # Some of these have ordinary layers before those with experts.
    "deepseek": {"arch": "deepseek", "experts": (8, 3), "shared": 72, "lead": 1, "layers": 4, "floats": {"expert_weights_scale": 1.5},
                 "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 2}},
    "dots1": {"arch": "dots1", "kv": 4, "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 72, "lead": 1, "leaning": ".bias",
              "floats": {"expert_weights_scale": 2.5}, "bools": {"expert_weights_norm": True},
              "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 2, "expert_gating_func": 2}},
    # Its last layer is for guessing further tokens.
    "glm4moe": {"arch": "glm4moe", "head_dim": 16, "turned": 8, "bias": "qkv", "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 36,
                "lead": 1, "extra": 1, "leaning": ".bias", "pre": ["attn_norm", "post_attention_norm"], "bools": {"expert_weights_norm": True},
                "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1}},
    "glm4moe-plain": {"arch": "glm4moe", "experts": (8, 3), "shared": 36, "leaning": ".bias", "pre": ["attn_norm", "post_attention_norm"],
                      "floats": {"expert_weights_scale": 0.75}, "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 1}},
    "bailingmoe": {"arch": "bailingmoe", "own_output": True, "experts": (8, 3), "shared": 72, "bools": {"expert_weights_norm": True},
                   "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 2}},
    "bailingmoe2": {"arch": "bailingmoe2", "fused": True, "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 80, "lead": 1,
                    "leaning": ".bias", "floats": {"expert_weights_scale": 2.5}, "bools": {"expert_weights_norm": True},
                    "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 40,
                             "expert_shared_count": 2, "expert_gating_func": 2}},
    "ernie4_5-moe": {"arch": "ernie4_5-moe", "experts": (8, 3), "shared": 72, "lead": 1, "leaning": ".bias",
                     "ints": {"leading_dense_block_count": 1, "interleave_moe_layer_step": 1, "expert_feed_forward_length": 36,
                              "expert_shared_feed_forward_length": 72}},
    "exaone-moe": {"arch": "exaone-moe", "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 36, "lead": 1, "layers": 5, "leaning": ".bias",
                   "floats": {"expert_weights_scale": 2.5}, "bools": {"expert_weights_norm": True},
                   "ints": {**SWA, "leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 2}},
    "minimax-m2": {"arch": "minimax-m2", "head_dim": 16, "own_output": True, "qk_norm": True, "whole": True, "experts": (8, 3), "leaning": ".bias",
                   "ints": {"expert_feed_forward_length": 80, "expert_gating_func": 2}},
    "hy_v3": {"arch": "hy_v3", "head_dim": 16, "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 36, "lead": 1, "extra": 1,
              "leaning": "", "bools": {"expert_weights_norm": True}, "ints": {"expert_feed_forward_length": 36}},
    "hy_v3-joined": {"arch": "hy_v3", "head_dim": 16, "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 36, "joined": True,
                     "bools": {"expert_weights_norm": True}, "ints": {"expert_feed_forward_length": 36}},
    "arctic": {"arch": "arctic", "own_output": True, "experts": (8, 3), "beside": True},
    "phimoe": {"arch": "phimoe", "norm_bias": True, "bias": "qkvo", "own_output": True, "output_bias": True, "experts": (8, 2),
               "factors": {"rope_factors_short": (1.0, 1.5), "rope_factors_long": (1.0, 40.0)},
               "strs": {"rope.scaling.type": "longrope"}, "ints": {"rope.scaling.original_context_length": 128}, "floats": {"rope.scaling.attn_factor": 1.19}},
    "gpt-oss": {"arch": "gpt-oss", "head_dim": 16, "bias": "qkvo", "own_output": True, "experts": (8, 3), "layers": 4, "sinks": True,
                "pre": ["attn_norm", "post_attention_norm"], "ints": {**SWA, "expert_feed_forward_length": 36, "rope.scaling.original_context_length": 64},
                "strs": {"rope.scaling.type": "yarn"}, "floats": {"rope.scaling.factor": 4.0}},
    "jais2": {"arch": "jais2", "centers": True, "norm_bias": True, "bias": "qkvoud", "gate": False, "head_dim": 16},
    "plamo3": {"arch": "plamo3", "fused": True, "merged": True, "qk_norm": True, "post": True, "post_end": "", "layers": 9, "ints": SWA},
    "plamo3-plain": {"arch": "plamo3", "fused": True, "merged": True, "qk_norm": True, "post": True, "post_end": "", "own_output": True},
    "afmoe": {"arch": "afmoe", "head_dim": 16, "qk_norm": True, "post": True, "doors": True, "own_output": True, "experts": (8, 3), "shared": 72, "lead": 1,
              "layers": 5, "leaning": ".bias", "floats": {"expert_weights_scale": 2.826}, "bools": {"expert_weights_norm": True},
              "ints": {**SWA, "leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 2}},
    "afmoe-plain": {"arch": "afmoe", "head_dim": 16, "qk_norm": True, "post": True, "doors": True, "experts": (8, 3), "leaning": ".bias", "layers": 4,
                    "ints": {"attention.sliding_window": 4096, "expert_feed_forward_length": 36, "expert_shared_count": 0, "expert_gating_func": 1}},
    # The first Grok has only experts, the second a network beside them.
    "grok": {"arch": "grok", "post": ["attn_output_norm", "layer_output_norm"], "experts": (8, 2)},
    "grok-2": {"arch": "grok", "post": ["attn_output_norm", "post_ffw_norm"], "own_output": True, "experts": (8, 2), "keeps": True,
               "floats": {"embedding_scale": 9.0, "logit_scale": 0.5, "attention.output_scale": 0.3, "attn_logit_softcapping": 4.0,
                          "final_logit_softcapping": 5.0, "router_logit_softcapping": 30.0, "rope.scaling.factor": 4.0,
                          "rope.scaling.yarn_ext_factor": 1.0, "rope.scaling.yarn_attn_factor": 1.0, "rope.scaling.yarn_beta_slow": 2.0},
               "strs": {"rope.scaling.type": "yarn"}, "ints": {"expert_feed_forward_length": 36, "rope.scaling.original_context_length": 64}},
    "cohere2moe": {"arch": "cohere2moe", "centers": True, "pre": ["attn_norm"], "experts": (8, 3), "shared": 40, "lead": 1, "extra": 1, "layers": 6,
                   "floats": {"logit_scale": 0.25}, "bools": {"expert_weights_norm": True},
                   "ints": {**SWA, "leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1,
                            "expert_shared_feed_forward_length": 40}},
    "cohere2moe-joined": {"arch": "cohere2moe", "pre": ["attn_norm"], "head_dim": 16, "own_output": True, "experts": (8, 3), "joined": True,
                          "floats": {"logit_scale": 0.25, "expert_weights_scale": 1.5},
                          "ints": {**SWA, "leading_dense_block_count": 0, "expert_feed_forward_length": 36, "expert_gating_func": 1}},
    "smallthinker": {"arch": "smallthinker", "head_dim": 16, "experts": (8, 3), "layers": 6,
                     "ints": {"attention.sliding_window": 4096, "expert_feed_forward_length": 36, "expert_gating_func": 2}},
    # These keep keys and values in a shorter vector ("squeeze": sizes for queries, for the rest, and of the values).
    "plm": {"arch": "plm", "kv": 4, "turned": 6, "gate": False, "squeeze": (0, 20, 12)},
    "minicpm3": {"arch": "minicpm3", "kv": 4, "head_dim": 16, "turned": 8, "squeeze": (28, 20, 16), "own_output": True,
                 "factors": {"rope_factors_short": (1.0, 1.5), "rope_factors_long": (1.0, 40.0)}, "strs": {"rope.scaling.type": "longrope"},
                 "ints": {"rope.scaling.original_context_length": 128}},
    "deepseek2-old": {"arch": "deepseek2", "kv": 4, "head_dim": 24, "turned": 8, "squeeze": (0, 20, 16), "own_output": True, "experts": (8, 3), "shared": 72,
                      "lead": 1, "floats": {"expert_weights_scale": 1.5, "rope.scaling.factor": 40.0, "rope.scaling.yarn_log_multiplier": 0.0707},
                      "strs": {"rope.scaling.type": "yarn"},
                      "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 2, "rope.scaling.original_context_length": 32}},
    "deepseek2": {"arch": "deepseek2", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "own_output": True, "experts": (8, 3),
                  "shared": 36, "lead": 1, "extra": 1, "leaning": ".bias", "bools": {"expert_weights_norm": True},
                  "floats": {"expert_weights_scale": 2.5, "rope.scaling.factor": 40.0, "rope.scaling.yarn_log_multiplier": 0.1, "attention.temperature_scale": 0.1},
                  "strs": {"rope.scaling.type": "yarn"},
                  "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 2,
                           "rope.scaling.original_context_length": 32, "attention.temperature_length": 16}},
    "deepseek2-joined": {"arch": "deepseek2", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "experts": (8, 3), "joined": True,
                         "shared": 36, "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 1}},
    # Layers of different sizes ("sizes": heads, those for keys, and the network). Some of Deci's do less, and those without a network nothing.
    "openelm": {"arch": "openelm", "head_dim": 16, "qk_norm": True, "fused": True, "sizes": [(2, 1, 64), (4, 2, 96), (6, 3, 160), (3, 3, 128)]},
    "deci": {"arch": "deci", "own_output": True, "bias": "o",
             "sizes": [(4, 2, 96), (4, 4, 160), (0, 0, 64), (4, 0, 96), (4, 1, 0), (0, 0, 0), (2, 1, 128)], "factors": {"rope_freqs": (1.0, 8.0)}},
    "deci-tied": {"arch": "deci", "bias": "guqkvod"},
    "apertus": {"arch": "apertus", "gate": False, "qk_norm": True, "own_output": True, "curves": True, "factors": {"rope_freqs": (1.0, 8.0)}},
    # DeepSeek's layers with another name. "strong" experts bring forth numbers so large that llama.cpp scales them.
    "mistral4": {"arch": "mistral4", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "own_output": True, "experts": (8, 3),
                 "shared": 36, "lead": 1, "strong": True, "bools": {"expert_weights_norm": True}, "strs": {"rope.scaling.type": "yarn"},
                 "floats": {"rope.scaling.factor": 40.0, "rope.scaling.yarn_log_multiplier": 1.0, "attention.temperature_scale": 0.1},
                 "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1,
                          "rope.scaling.original_context_length": 32, "attention.temperature_length": 16}},
    "granite-swa": {"arch": "granite_swa", "sinks": "only", "experts": (8, 3), "shared": 70, "shared_joined": True, "layers": 4,
                    "lists": {"attention.sliding_window_pattern": [True, False, True, True], "attention.rope_pattern": [True, False, False, True]},
                    "ints": {**SWA, "expert_shared_feed_forward_length": 70},
                    "floats": {"logit_scale": 6.0, "residual_scale": 0.22, "embedding_scale": 12.0, "attention.scale": 0.0625}},
    "granite-swa-joined": {"arch": "granite_swa", "sinks": "only", "own_output": True, "experts": (8, 3), "joined": True, "ints": SWA,
                           "lists": {"attention.sliding_window_pattern": [False, True, True]}, "floats": {"logit_scale": 3.0}},
    "granite-swa-plain": {"arch": "granite_swa", "sinks": "only", "bias": "ogud", "ints": SWA, "floats": {"logit_scale": 3.0},
                          "lists": {"attention.sliding_window_pattern": [False, True, False]}},
    # It runs its layers more than once.
    "nanbeige": {"arch": "nanbeige", "head_dim": 16, "own_output": True, "factors": {"rope_freqs": (1.0, 8.0)}, "ints": {"num_loops": 2}},
    "nanbeige-skips": {"arch": "nanbeige", "layers": 2, "ints": {"num_loops": 3}, "bools": {"skip_loop_final_norm": True}},
    "nanbeige-once": {"arch": "nanbeige"},
    "mellum": {"arch": "mellum", "head_dim": 16, "own_output": True, "qk_norm": True, "experts": (8, 3), "layers": 6, "extra": 1, "strong": True,
               "strs": {"rope.scaling.type": "yarn"}, "ints": {**SWA, "expert_feed_forward_length": 36, "rope.scaling.original_context_length": 32},
               "floats": {"rope.scaling.factor": 8.0, "rope.freq_base": 500000.0, "rope.freq_base_swa": 20000.0}},
    "mellum-plain": {"arch": "mellum", "own_output": True, "qk_norm": True, "experts": (8, 3),
                     "ints": {"expert_feed_forward_length": 36, "expert_gating_func": 2}, "bools": {"expert_weights_norm": False}},
    # Its gates for attention are for each head or for each value.
    "laguna": {"arch": "laguna", "head_dim": 16, "qk_norm": True, "doors": "heads", "own_output": True, "experts": (8, 3), "shared": 36, "lead": 1,
               "leaning": ".bias", "strong": True, "turned": 8, "sizes": [(4, 2, 80), (6, 2, 80), (3, 1, 80), (4, 4, 80), (2, 2, 80)],
               "strs": {"rope.scaling.type": "yarn"}, "bools": {"expert_weights_norm": True},
               "floats": {"rope.scaling.factor": 8.0, "rope.freq_base": 500000.0, "rope.freq_base_swa": 10000.0, "expert_weights_scale": 2.5},
               "ints": {**SWA, "leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 36,
                        "rope.scaling.original_context_length": 32, "rope.dimension_count_swa": 16}},
    "laguna-values": {"arch": "laguna", "qk_norm": True, "doors": True, "experts": (8, 3), "shared": 72, "leaning": ".bias",
                      "ints": {"leading_dense_block_count": 0, "expert_feed_forward_length": 36, "expert_shared_count": 2}},
    "flint": {"arch": "flint", "head_dim": 16, "own_output": True, "qk_norm": True, "sinks": "only", "experts": (8, 3), "shared": 44, "lead": 1,
              "layers": 5, "leaning": ".bias", "strong": True, "floats": {"expert_weights_scale": 1.7}, "bools": {"expert_weights_norm": True},
              "lists": {"attention.sliding_window_pattern": [True, False, True, False, True], "attention.rope_pattern": [True, False, False, True, True]},
              "ints": {**SWA, "leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 2,
                       "expert_shared_feed_forward_length": 44}},
    # Its experts read shorter vectors.
    "maion-coder": {"arch": "maion-coder", "head_dim": 16, "own_output": True, "qk_norm": True, "post": True, "experts": (8, 3), "every": 2,
                    "narrow": 28, "layers": 5, "lists": {"attention.sliding_window_pattern": [True, True, False, True, False]},
                    "ints": {**SWA, "expert_feed_forward_length": 36, "interleave_moe_layer_step": 2, "moe_latent_size": 28}},
    "spark2_5": {"arch": "spark2_5", "head_dim": 16, "doors": "heads", "sizes": [(4, 2, 80), (6, 2, 80), (3, 1, 80), (4, 4, 80)],
                 "lists": {"attention.sliding_window_pattern": [True, False, True, True]}, "ints": SWA, "floats": {"rope.freq_base_swa": 3000.0}},
    "step35": {"arch": "step35", "head_dim": 16, "qk_norm": True, "doors": "heads", "own_output": True, "experts": (8, 3), "shared": 36, "lead": 1,
               "extra": 1, "leaning": ".bias", "strong": True, "factors": {"rope_freqs": (1.0, 8.0)},
               "sizes": [(4, 2, 80), (6, 2, 80), (3, 1, 80), (4, 4, 80), (2, 2, 80)],
               "floats": {"expert_weights_scale": 1.5, "rope.freq_base": 500000.0, "rope.freq_base_swa": 10000.0}, "bools": {"expert_weights_norm": True},
               "lists": {"attention.sliding_window_pattern": [True, False, True, False, True, True], "swiglu_clamp_exp": [0.0, 0.0, 7.0, 90.0, 0.0, 0.0],
                         "swiglu_clamp_shexp": [0.0, 0.7, 0.0, 0.3, 0.0, 0.0]},
               "ints": {**SWA, "expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 36}},
    "step35-plain": {"arch": "step35", "own_output": True, "ints": {**SWA, "expert_feed_forward_length": 36}, "lists": {"attention.sliding_window_pattern": [False, True, False]}},
    "talkie": {"arch": "talkie", "own_output": True, "pre": [], "norms": False, "starts": True, "floats": {"logit_scale": 0.3}},
    # These read a whole text at once. llama.cpp then uses other kernels, except for matrices whose rows aren't a multiple of 4.
    "dream": {"arch": "dream", "own_output": True, "output_bias": True, "bias": "qkv", "strs": {"rope.scaling.type": "linear"}, "floats": {"rope.scaling.factor": 2.0}},
    "dream-odd": {"arch": "dream", "dim": 56, "head_dim": 14, "hidden": 77},
    "dream-one": {"arch": "dream", "heads": 1, "kv": 1, "head_dim": 48, "bias": "qkv"},
    "dream-f16": {"arch": "dream", "bias": "qkv", "kind": GGMLQuantizationType.F16},
    "dream-bf16": {"arch": "dream", "bias": "qkv", "kind": GGMLQuantizationType.BF16},
    "dream-q8": {"arch": "dream", "dim": 64, "head_dim": 16, "hidden": 96, "bias": "qkv", "kind": GGMLQuantizationType.Q8_0},
    "llada": {"arch": "llada", "head_dim": 16, "own_output": True, "bias": "ogud", "factors": {"rope_freqs": (1.0, 8.0)}},
    "llada-moe": {"arch": "llada-moe", "own_output": True, "qk_norm": True, "experts": (8, 3), "ints": {"expert_feed_forward_length": 36}},
    "rnd1": {"arch": "rnd1", "head_dim": 16, "qk_norm": True, "experts": (8, 3), "ints": {"expert_feed_forward_length": 36}},
    # These have no logits, only a vector for each token. The first ones normalize sums instead of what a layer's parts read.
    "bert": {"arch": "bert", **SUMS, "gate": False, "bias": "qkvoud", "positions": True},
    "bert-rank": {"arch": "bert", **SUMS, "gate": False, "bias": "qkvoud", "positions": True, "judge": ("cls.weight", "cls.bias", "cls.output.weight", "cls.output.bias"),
                  "ints": {"pooling_type": 4}},
    "nomic-bert": {"arch": "nomic-bert", **SUMS, "ints": {"pooling_type": 1}},
    "nomic-bert-moe": {"arch": "nomic-bert-moe", **SUMS, "gate": False, "bias": "qkvo", "layers": 4, "experts": (8, 3), "every": 2, "ints": {"moe_every_n_layers": 2, "pooling_type": 1}},
    "jina-bert-v2": {"arch": "jina-bert-v2", **SUMS, "bias": "qkvoud", "heads": 6, "kv": 6, "head_dim": 8, "ints": {"pooling_type": 1}},
    "jina-bert-v2-joined": {"arch": "jina-bert-v2", **SUMS, "post": ["attn_output_norm", "attn_norm_2", "layer_output_norm"], "merged": True, "bias": "qkvoud", "qk_norm": True,
                            "whole": True, "judge": ("cls.weight", "cls.bias"), "ints": {"pooling_type": 4}},
    "jina-bert-v2-plain": {"arch": "jina-bert-v2", **SUMS, "gate": False, "bias": "qkvoud"},
    "jina-bert-v3": {"arch": "jina-bert-v3", **SUMS, "gate": False, "bias": "qkvoud", "ints": {"pooling_type": 1}},
    "neo-bert": {"arch": "neo-bert", "fused": True, "kv": 4, "merged": True, "last_norm": "enc.output_norm", "bools": SEES_BOTH, "ints": {"pooling_type": 2}},
    "modern-bert": {"arch": "modern-bert", "centers": True, "fused": True, "kv": 4, "merged": True, "embedding_norm": True, "starts_plain": True, "bools": SEES_BOTH,
                    "layers": 7, "ints": {"attention.sliding_window": 9, "pooling_type": 1}, "floats": {"rope.freq_base": 160000.0}},
    "modern-bert-f16": {"arch": "modern-bert", "centers": True, "fused": True, "kv": 4, "merged": True, "embedding_norm": True, "bools": SEES_BOTH, "strs": {"hidden_activation": "gelu_new"},
                        "kind": GGMLQuantizationType.F16},
    "modern-bert-rank": {"arch": "modern-bert", "centers": True, "fused": True, "kv": 4, "merged": True, "embedding_norm": True, "bools": SEES_BOTH, "strs": {"hidden_activation": "silu"},
                         "judge": ("cls.weight", "cls.norm.weight", "cls.output.weight", "cls.output.bias"), "ints": {"pooling_type": 4}},
    "eurobert": {"arch": "eurobert", "bools": SEES_BOTH, "ints": {"pooling_type": 3}},
    "gemma-embedding": {"arch": "gemma-embedding", "head_dim": 16, "kv": 1, "post": True, "qk_norm": True, "layers": 7, "ints": {"attention.sliding_window": 8, "pooling_type": 1},
                        "floats": {"rope.freq_base": 1000000.0}, "refines": 72},
    # Models that read pictures too. "lists" say which parts of a head turn by a token's place in one.
    "qwen2vl": {"arch": "qwen2vl", "bias": "qkv", "lists": {"rope.dimension_sections": [2, 2, 2, 0]}, "floats": {"rope.freq_base": 1000000.0}},
    "qwen2vl-still": {"arch": "qwen2vl", "bias": "qkv", "lists": {"rope.dimension_sections": [1, 1, 1, 1]}},
    "qwen3vl": {"arch": "qwen3vl", "head_dim": 16, "qk_norm": True, "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"n_deepstack_layers": 0},
                "floats": {"rope.freq_base": 5000000.0}},
    "qwen3vl-yarn": {"arch": "qwen3vl", "head_dim": 16, "qk_norm": True, "own_output": True, "lists": {"rope.dimension_sections": [3, 2, 2, 0]},
                     "floats": {"rope.scaling.factor": 4.0}, "strs": {"rope.scaling.type": "yarn"}, "ints": {"rope.scaling.original_context_length": 32}},
    "qwen3vlmoe": {"arch": "qwen3vlmoe", "head_dim": 16, "qk_norm": True, "experts": (8, 3), "lists": {"rope.dimension_sections": [4, 2, 2, 0]},
                   "ints": {"expert_feed_forward_length": 40}},
    "qwen3next": {"arch": "qwen3next", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 16, 4, 2), "own_output": True,
                  "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48, "full_attention_interval": 2}},
    "qwen3next-older": {"arch": "qwen3next", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 32, 4, 2), "older": True, "extra": 1, "layers": 5,
                        "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48}},
    "qwen35": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (4, 40, 2, 2), "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"full_attention_interval": 3},
               "floats": {"rope.freq_base": 5000000.0}},
    "qwen35-listed": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (6, 12, 8, 2), "own_output": True, "layers": 4, "joint": True,
                      "lists": {"rope.dimension_sections": [4, 2, 2, 0], "attention.recurrent_layers": [False, True, True, False]}},
    "qwen35moe": {"arch": "qwen35moe", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 16, 8, 8), "lists": {"rope.dimension_sections": [3, 2, 2, 0]},
                  "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48, "full_attention_interval": 2}},
    "qwen35-q8": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "dim": 64, "hidden": 96, "deltas": (4, 32, 4, 2), "lists": {"rope.dimension_sections": [3, 2, 2, 0]},
                  "ints": {"full_attention_interval": 2}, "kind": GGMLQuantizationType.Q8_0},
    "kimi-linear": {"arch": "kimi-linear", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (0, 32, 16), "kda": (4, 16), "own_output": True, "shared": 40,
                    "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 0, 80)], "floats": {"expert_weights_scale": 2.446},
                    "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}},
    "kimi-linear-fused": {"arch": "kimi-linear", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (0, 32, 16), "kda": (3, 40), "own_output": True, "shared": 80, "fused": True,
                          "sizes": [(4, 1, 80), (4, 0, 80), (4, 1, 80)],
                          "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 2, "leading_dense_block_count": 1, "expert_gating_func": 1}},
    "bailingmoe3": {"arch": "bailingmoe3", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (28, 32, 16), "kda": (4, 16), "shared": 56, "doors": "heads",
                    "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 1, 80)], "floats": {"expert_weights_scale": 2.5, "kda.gate_lower_bound": -8.0},
                    "bools": {"expert_weights_norm": True},
                    "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 56, "expert_shared_count": 1, "leading_dense_block_count": 1,
                             "expert_gating_func": 2}},
    "bailingmoe3-parts": {"arch": "bailingmoe3", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (0, 32, 16), "kda": (4, 12), "own_output": True, "shared": 40, "doors": "heads",
                          "sizes": [(4, 1, 80), (4, 0, 80), (4, 1, 80)], "floats": {"kda.gate_lower_bound": -3.0},
                          "lists": {"rope.dimension_sections": [2, 1, 1, 0], "swiglu_clamp_exp": [0.0, 0.7, 0.0], "swiglu_clamp_shexp": [0.0, 0.0, 0.6]},
                          "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}},
    "maple": {"arch": "maple", "head_dim": 16, "qk_norm": True, "own_output": True, "experts": (8, 3), "layers": 5, "strong": True,
              "floats": {"rope.freq_base": 500000.0, "rope.freq_base_swa": 10000.0},
              "lists": {"attention.sliding_window_pattern": [True, False, True, False, True], "swiglu_clamp_exp": [0.0, 0.0, 7.0, 0.5, 0.0]},
              "ints": {**SWA, "expert_feed_forward_length": 36}},
    "sensenova-u1": {"arch": "sensenova_u1", "head_dim": 16, "qk_norm": True, "floats": {"rope.freq_base": 5000000.0, "rope.freq_base_spatial": 10000.0}},
    "lfm3": {"arch": "lfm3", "short": 3, "sizes": [(4, 0, 80), (4, 2, 80), (4, 0, 80), (4, 2, 80), (4, 2, 80)], "qk_norm": True, "doors": "heads", "factors": {"rope_freqs": (1.0, 9.0)},
             "floats": {"rope.freq_base": 1000000.0, "rope.freq_base_swa": 10000.0}, "ints": SWA,
             "lists": {"attention.sliding_window_pattern": [False, True, False, False, True]}},
    "lfm3-post": {"arch": "lfm3", "short": 6, "head_dim": 16, "sizes": [(4, 1, 80), (4, 0, 80), (4, 4, 80)], "qk_norm": True, "doors": "heads", "post": True, "own_output": True,
                  "factors": {"rope_freqs": (1.0, 4.0)}, "floats": {"rope.freq_base_swa": 20000.0}, "ints": SWA,
                  "lists": {"attention.sliding_window_pattern": [False, False, True]}},
    "paddleocr": {"arch": "paddleocr", "head_dim": 16, "bias": "o", "lists": {"rope.dimension_sections": [2, 3, 3, 0]}},
    "hunyuan-vl": {"arch": "hunyuan_vl", "head_dim": 16, "qk_norm": True, "lists": {"rope.dimension_sections": [2, 2, 2, 2]}, "floats": {"rope.scaling.alpha": 50.0}},
    "hunyuan-vl-plain": {"arch": "hunyuan_vl", "head_dim": 16, "qk_norm": True},
    "glm4-vision": {"arch": "glm4", "post": True, "merged": True, "turned": 6, "own_output": True, "lists": {"rope.dimension_sections": [1, 1, 1, 0]}},
    "cogvlm": {"arch": "cogvlm", "kv": 4, "fused": True, "own_output": True, "sees_pictures": True},
    "deepseek2-ocr": {"arch": "deepseek2-ocr", "kv": 4, "own_output": True, "experts": (8, 3), "shared": 72, "lead": 1,
                      "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 2}},
    "llama4": {"arch": "llama4", "head_dim": 16, "own_output": True, "layers": 5, "experts": (8, 3), "every": 2, "shared": 36,
               "ints": {"interleave_moe_layer_step": 2, "expert_feed_forward_length": 36}, "floats": {"rope.freq_base": 500000.0}},
    "llama4-large": {"arch": "llama4", "layers": 4, "experts": (128, 2), "shared": 36, "factors": {"rope_freqs": (1.0, 9.0)},
                     "ints": {"interleave_moe_layer_step": 1, "expert_feed_forward_length": 36}},
    # Its tokens 4 to 8195 stand for parts of pictures.
    "chameleon": {"arch": "chameleon", "vocab": 8256, "qk_norm": True, "apart": True, "apart_bias": True, "own_output": True},
    "chameleon-swin": {"arch": "chameleon", "vocab": 8256, "qk_norm": True, "apart": True, "bools": {"swin_norm": True}},
    # `scan`: the kernel's size, values that go through the scan, numbers in the state of each, the size of what makes the steps or the
    # number of heads, and the number of groups, or 0 for the first Mamba. `only` means that there are no other layers.
    "mamba": {"arch": "mamba", "only": True, "scan": (4, 96, 16, 5, 0)},
    "mamba-levels": {"arch": "mamba", "only": True, "scan": (3, 96, 7, 4, 0), "own_output": True, "bools": {"ssm.dt_b_c_rms": True}},
    "mamba-q8": {"arch": "mamba", "only": True, "dim": 64, "scan": (4, 128, 16, 32, 0), "own_output": True, "kind": GGMLQuantizationType.Q8_0},
    "mamba2": {"arch": "mamba2", "only": True, "scan": (4, 96, 40, 8, 1)},
    "mamba2-groups": {"arch": "mamba2", "only": True, "scan": (5, 72, 16, 6, 3), "own_output": True},
    "jamba": {"arch": "jamba", "scan": (4, 96, 16, 5, 0), "sizes": [(4, 0, 80), (4, 2, 80), (4, 0, 80), (4, 2, 80)]},
    "jamba-moe": {"arch": "jamba", "scan": (4, 96, 6, 3, 0), "sizes": [(4, 2, 80), (4, 0, 80), (4, 0, 80), (4, 2, 80)], "experts": (8, 2), "every": 2},
    "falcon-h1": {"arch": "falcon-h1", "head_dim": 16, "scan": (4, 72, 33, 6, 1), "pre": ["attn_norm"], "bare_norm": True, "scan_norm": False, "own_output": True},
    "falcon-h1-norm": {"arch": "falcon-h1", "scan": (4, 80, 16, 4, 2), "pre": ["attn_norm"], "bare_norm": True, "bias": "gud"},
    "granite-hybrid": {"arch": "granitehybrid", "scan": (4, 96, 64, 8, 1), "sizes": [(4, 0, 80), (4, 2, 80), (4, 0, 80)], "experts": (8, 3), "shared": 70,
                       "ints": {"expert_shared_feed_forward_length": 70},
                       "floats": {"logit_scale": 3.0, "residual_scale": 0.22, "embedding_scale": 12.0, "attention.scale": 0.0625}, "bools": {"rope.scaling.finetuned": False}},
    # Every layer has one part: a scan, attention or a network.
    "nemotron-h": {"arch": "nemotron_h", "scan": (4, 72, 16, 6, 2), "sizes": [(4, 0, 0), (4, 0, 80), (4, 2, 0), (4, 0, 96), (4, 0, 0), (4, 0, 80)], "pre": ["attn_norm"], "gate": False,
                   "bias": "", "own_output": True, "floats": {"attention.layer_norm_epsilon": 1e-5}},
    "nemotron-h-moe": {"arch": "nemotron_h_moe", "scan": (4, 96, 40, 8, 1), "sizes": [(4, 0, 0), (4, 0, 80), (4, 2, 0), (4, 0, 80), (4, 2, 0)], "pre": ["attn_norm"], "gate": False,
                       "experts": (8, 3), "shared": 70, "leaning": ".bias", "extra": 1, "head_dim": 16,
                       "ints": {"expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 70, "expert_shared_count": 1},
                       "floats": {"attention.layer_norm_epsilon": 1e-5, "expert_weights_scale": 2.5}, "bools": {"expert_weights_norm": True}},
    "nemotron-h-narrow": {"arch": "nemotron_h_moe", "scan": (4, 96, 16, 8, 1), "sizes": [(4, 2, 0), (4, 0, 80), (4, 0, 0), (4, 0, 80)], "pre": ["attn_norm"], "gate": False,
                          "experts": (8, 3), "shared": 70, "leaning": ".bias", "narrow": 24,
                          "ints": {"expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 70, "moe_latent_size": 24}, "floats": {"attention.layer_norm_epsilon": 1e-5}},
    "plamo2": {"arch": "plamo2", "scan": (4, 96, 16, 6, 0), "sizes": [(4, 0, 80), (4, 2, 80), (4, 0, 80), (4, 1, 80)], "fused": True, "merged": True, "post": True, "post_end": "",
               "qk_norm": True, "apart": True},
    "plamo2-wide": {"arch": "plamo2", "scan": (4, 80, 40, 4, 0), "sizes": [(4, 2, 80), (4, 0, 80), (4, 0, 80)], "head_dim": 16, "own_output": True, "fused": True, "merged": True,
                    "post": True, "post_end": "", "qk_norm": True, "apart": True},
    "lfm2": {"arch": "lfm2", "short": 3, "sizes": [(4, 0, 80), (4, 0, 80), (4, 2, 80), (4, 0, 80)], "qk_norm": True, "last_norm": "token_embd_norm", "floats": {"rope.freq_base": 1000000.0}},
    "lfm2-window": {"arch": "lfm2", "short": 6, "sizes": [(4, 2, 80), (4, 0, 80), (4, 4, 80)], "qk_norm": True, "last_norm": "token_embd_norm", "own_output": True,
                    "ints": {"attention.sliding_window": 7}},
    "lfm2moe": {"arch": "lfm2moe", "short": 3, "sizes": [(4, 0, 80), (4, 2, 80), (4, 0, 80), (4, 2, 80)], "qk_norm": True, "last_norm": "token_embd_norm", "experts": (8, 3), "lead": 1,
                "leaning": ".bias", "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_gating_func": 2}},
    # These have small vocabularies of other kinds.
    "rwkv6": {"arch": "rwkv6", "dim": 64, "layers": 3, "echo": (16, (12, 7)), "centers": True, "norm_bias": True, "embedding_norm": True, "own_output": True, "ints": {"wkv.head_size": 16, "time_mix_extra_dim": 12, "time_decay_extra_dim": 7}},
    "rwkv6-halves": {"arch": "rwkv6", "dim": 72, "layers": 4, "echo": (24, (8, 16)), "apart": True, "centers": True, "norm_bias": True, "embedding_norm": True, "own_output": True, "ints": {"wkv.head_size": 24, "time_mix_extra_dim": 8, "time_decay_extra_dim": 16, "rescale_every_n_layers": 2}},
    "rwkv6-q8": {"arch": "rwkv6", "dim": 64, "hidden": 96, "layers": 2, "echo": (32, (32, 32)), "kind": GGMLQuantizationType.Q8_0, "centers": True, "norm_bias": True, "embedding_norm": True, "own_output": True, "ints": {"wkv.head_size": 32, "time_mix_extra_dim": 32, "time_decay_extra_dim": 32, "token_shift_count": 2}},
    "rwkv6qwen2": {"arch": "rwkv6qwen2", "dim": 64, "layers": 3, "echo": (16, (12, 7)), "kv": 2, "leans": True, "own_output": True, "ints": {"wkv.head_size": 16, "time_mix_extra_dim": 12, "time_decay_extra_dim": 7, "token_shift_count": 1}},
    "rwkv6qwen2-plain": {"arch": "rwkv6qwen2", "dim": 48, "layers": 2, "echo": (8, (9, 5)), "own_output": True, "ints": {"wkv.head_size": 8, "time_mix_extra_dim": 9, "time_decay_extra_dim": 5, "token_shift_count": 1}},
    "rwkv7": {"arch": "rwkv7", "dim": 64, "layers": 3, "echo": (32, (12, 9, 7, 10)), "centers": True, "norm_bias": True, "embedding_norm": True, "own_output": True, "ints": {"wkv.head_size": 32, "attention.decay_lora_rank": 12, "attention.iclr_lora_rank": 9, "attention.value_residual_mix_lora_rank": 7, "attention.gate_lora_rank": 10}},
    "rwkv7-wide": {"arch": "rwkv7", "dim": 192, "layers": 2, "echo": (64, (8, 8, 8, 8)), "centers": True, "norm_bias": True, "embedding_norm": True, "own_output": True, "ints": {"wkv.head_size": 64, "attention.decay_lora_rank": 8, "attention.iclr_lora_rank": 8, "attention.value_residual_mix_lora_rank": 8, "attention.gate_lora_rank": 8}},
    "arwkv7": {"arch": "arwkv7", "dim": 64, "layers": 3, "echo": (32, (12, 9, 7, 10)), "unleveled": True, "own_output": True, "ints": {"wkv.head_size": 32, "attention.decay_lora_rank": 12, "attention.iclr_lora_rank": 9, "attention.value_residual_mix_lora_rank": 7, "attention.gate_lora_rank": 10, "token_shift_count": 1}},
    "arwkv7-open": {"arch": "arwkv7", "dim": 96, "layers": 2, "echo": (32, (12, 9, 7, 0)), "own_output": True, "ints": {"wkv.head_size": 32, "attention.decay_lora_rank": 12, "attention.iclr_lora_rank": 9, "attention.value_residual_mix_lora_rank": 7, "token_shift_count": 1}},
    "words-plamo2": {"arch": "plamo2", "scan": (4, 96, 16, 6, 0), "sizes": [(4, 0, 80), (4, 2, 80)], "fused": True, "merged": True, "post": True, "post_end": "",
                     "qk_norm": True, "apart": True, "vocab": 1500, "words": "plamo2"},
    "words-plamo3": {"arch": "plamo3", "fused": True, "merged": True, "post": True, "post_end": "", "qk_norm": True, "vocab": 1500, "words": "plamo3"},
    "words-rwkv": {"arch": "llama", "vocab": 1500, "words": "rwkv"},
    "granite-hybrid-plain": {"arch": "granitehybrid", "scan": (4, 96, 16, 8, 2), "sizes": [(4, 2, 80), (4, 0, 80), (4, 0, 80)]},
    "grovemoe": {"arch": "grovemoe", "head_dim": 16, "qk_norm": True, "experts": (12, 3), "helpers": (4, 24),
                 "ints": {"expert_feed_forward_length": 36, "expert_chunk_feed_forward_length": 24, "experts_per_group": 3}, "floats": {"expert_group_scale": 0.05}},
    "mimo2": {"arch": "mimo2", "head_dim": 16, "value_dim": 12, "own_output": True, "layers": 5, "extra": 1, "experts": (8, 3), "lead": 1, "leaning": ".bias", "sinks": "only",
              "windows": [False, True, True, False, True, False], "ints": {"attention.sliding_window": 7, "expert_feed_forward_length": 36},
              "floats": {"attention.value_scale": 0.612, "rope.freq_base": 5000000.0}},
    "mimo2-plain": {"arch": "mimo2", "own_output": True, "fused": True, "windows": [True, False, True], "ints": {"attention.sliding_window": 7, "expert_feed_forward_length": 36},
                    "floats": {"rope.freq_base_swa": 20000.0}},
    "kolibri1": {"arch": "kolibri1", "head_dim": 16, "own_output": True, "post": True, "qk_norm": True, "layers": 4, "experts": (8, 3), "leaning": ".bias", "shared": 40,
                 "windows": [True, True, True, False], "bools": {"expert_weights_norm": False},
                 "ints": {"attention.sliding_window": 7, "expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_shared_feed_forward_length": 40, "expert_gating_func": 2}},
    "llama-embed": {"arch": "llama-embed", "bools": SEES_BOTH, "ints": {"pooling_type": 1}},
    "smallthinker-plain": {"arch": "smallthinker", "own_output": True, "experts": (8, 3), "ints": {"expert_feed_forward_length": 36, "expert_gating_func": 1}},
}

KINDS = "Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ2_S IQ4_XS " \
    "IQ1_M F16 BF16 TQ1_0 TQ2_0 MXFP4".split()


def quantize(kind: GGMLQuantizationType, values: np.ndarray) -> np.ndarray:
    import llama_cpp  # type: ignore

    ggml = ctypes.CDLL(str(Path(llama_cpp.__file__).parent / "lib" / "libggml-base.so"))
    ggml.ggml_row_size.restype = ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
    ggml.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    ggml.ggml_quantize_chunk.argtypes = [ctypes.c_int, *[ctypes.c_void_p] * 2, *[ctypes.c_int64] * 3, ctypes.c_void_p]
    rows, cols = values.shape
    out = np.zeros((rows, ggml.ggml_row_size(kind, cols)), dtype=np.uint8)
    matter = np.ones(cols, dtype=np.float32)
    ggml.ggml_quantize_chunk(kind, values.ctypes.data, out.ctypes.data, 0, rows, cols, matter.ctypes.data)
    return out


def make_words(kind: str, count: int) -> tuple[list[bytes], list[float], list[int]]:
    """A random vocabulary of PLaMo's or RWKV's kind: texts, scores and types."""
    rng = random.Random(count + len(kind))
    parts = ["a", "b", "e", "t", "th", "he", " ", " the", "in", "\n", "  ", "    ", "0", "1", "12", ".", ",", "\u00e9", "\u3042", "\u65e5", "\u65e5\u672c", "\U0001f600", "'s",
             "\u2581", "<", "|", ">", "plamo:", "\ufeff", "==", "====", "A", "B", "Once", " upon", "\r", "\t", "\\"]
    special = [f"<|{'plamo:' if kind != 'rwkv' else ''}{name}|>" for name in ("unk", "bos", "eos", "pad", "op")]
    texts, types = list(special), [2, 3, 3, 3, 3]
    if kind == "rwkv":
        # Every byte is a token. Files write tokens like Python does, and some have parts of characters.
        texts, types = ["<s>"], [3]
        spelled = {bytes([b]) for b in range(256)}
        while len(spelled) < count - 2:
            text = "".join(rng.choice(parts) for _ in range(rng.randint(1, 5))).encode()
            spelled.add(text[rng.randint(0, 1):][: rng.randint(1, 12)] or b"a")
        escapes = {9: "\\t", 10: "\\n", 13: "\\r", 92: "\\\\"}
        for text in sorted(spelled, key=lambda t: (len(t), t)):
            texts.append("".join(escapes.get(b) or (chr(b) if 32 <= b < 127 else f"\\x{b:02x}") for b in text))
            types.append(1)
        texts.append("<|im_end|>")
        types.append(3)
        return [t.encode() for t in texts], [0.0] * count, types
    texts += [f"<0x{b:02X}>" for b in range(256)]
    types += [6] * 256
    known = set(texts)
    while len(texts) < count:
        text = "".join(rng.choice(parts) for _ in range(rng.randint(1, 5)))
        if text not in known:
            known.add(text)
            texts.append(text)
            types.append(4 if rng.random() < 0.01 else 1)
    # Many have the same score, so that it matters which of two equal ways wins.
    scores = [0.0 if t == 6 else -rng.randint(1, 40) / 4 if rng.random() < 0.7 else -rng.random() * 12 for t in types]
    return [t.encode() for t in texts], scores, types


def add_echo(m: dict, i: int, b: str, tensor, norm, plain, rng) -> None:
    """Writes a layer of RWKV 6 or 7. `echo` is the size of a head and the ranks of the short vectors."""
    dim, hidden, s = m["dim"], m["hidden"], m["dim"] ** -0.5
    size, ranks = m["echo"]
    qwen = m["arch"] in ("rwkv6qwen2", "arwkv7")
    norm(f"{b}attn_norm", dim)
    t = f"{b}time_mix_"
    kv_dim = m["kv"] * size or dim
    for key, rows in (("receptance", dim), ("key", kv_dim), ("value", kv_dim), ("output", dim)):
        tensor(f"{t}{key}.weight", rows, dim, scale=s)
        if m.get("leans") and key != "output":
            tensor(f"{t}{key}.bias", rows, scale=0.1)
    lerps = lambda count: (rng.random((count, 1, 1, dim)) - 0.1)
    if m["arch"].startswith("rwkv6"):
        rank, slow = ranks
        tensor(f"{t}w1.weight", rank * 5, dim, scale=s)
        plain(f"{t}w2.weight", rng.standard_normal((5, dim, rank)) * 0.3 * rank**-0.5)
        plain(f"{t}lerp_x.weight", rng.random((1, 1, dim)))
        if m.get("apart"):
            for key in "wkvrg":
                plain(f"{t}lerp_{key}.weight", rng.random((1, 1, dim)))
        else:
            plain(f"{t}lerp_fused.weight", lerps(5))
        if not qwen:
            plain(f"{t}first.weight", rng.standard_normal((dim // size, size)) * 0.7)
            norm(f"{t}ln", dim)
        tensor(f"{t}decay.weight", dim, scale=1.5, offset=-2.0)
        tensor(f"{t}decay_w1.weight", slow, dim, scale=s)
        tensor(f"{t}decay_w2.weight", dim, slow, scale=slow**-0.5)
        tensor(f"{t}gate.weight", dim, dim, scale=s)
    else:
        for key, rank in zip("wavg", ranks):
            if not rank:
                continue
            # The first layer's are never used, but llama.cpp wants them with another size.
            rank = ranks[1] if key == "v" and i == 0 else rank
            tensor(f"{t}{key}1.weight", rank, dim, scale=s)
            tensor(f"{t}{key}2.weight", dim, rank, scale=rank**-0.5)
            if key != "g":
                tensor(f"{t}{key}0.weight", dim, scale=1.0)
        plain(f"{t}lerp_fused.weight", lerps(6 if ranks[3] else 5))
        for key in ("k_k", "k_a", "r_k"):
            tensor(f"{t}{key}.weight", dim, scale=0.3, offset=0.8)
        if not m.get("unleveled"):
            norm(f"{t}ln", dim)
            if not m.get("norm_bias"):
                tensor(f"{t}ln.bias", dim, scale=0.1)
    if qwen:
        norm(f"{b}ffn_norm", dim)
        for key, shape in (("gate", (hidden, dim)), ("up", (hidden, dim)), ("down", (dim, hidden))):
            tensor(f"{b}ffn_{key}.weight", *shape, scale=shape[1] ** -0.5)
        return
    norm(f"{b}attn_norm_2", dim)
    c = f"{b}channel_mix_"
    plain(f"{c}lerp_k.weight", rng.random((1, 1, dim)))
    tensor(f"{c}key.weight", hidden, dim, scale=s)
    tensor(f"{c}value.weight", dim, hidden, scale=hidden**-0.5)
    if m["arch"] == "rwkv6":
        plain(f"{c}lerp_r.weight", rng.random((1, 1, dim)))
        tensor(f"{c}receptance.weight", dim, dim, scale=s)


def add_deltas(m: dict, b: str, tensor, norm, plain, rng) -> None:
    """A layer with a matrix for each head instead of attention."""
    dim, (kernel, size, heads, key_heads) = m["dim"], m["deltas"]
    s, values = dim**-0.5, size * heads
    wide = values + 2 * size * key_heads
    norm(f"{b}attn_norm", dim)
    if m.get("joint"):
        tensor(f"{b}attn_qkv_gate.weight", wide + values, dim, scale=s)
    elif m.get("older"):
        tensor(f"{b}ssm_in.weight", wide + values, dim, scale=s)
    else:
        tensor(f"{b}attn_qkv.weight", wide, dim, scale=s)
        tensor(f"{b}attn_gate.weight", values, dim, scale=s)
    if m.get("joint"):
        tensor(f"{b}ssm_beta_alpha.weight", 2 * heads, dim, scale=s)
    elif m["arch"] == "qwen3next":
        tensor(f"{b}ssm_ba.weight", 2 * heads, dim, scale=s)
    else:
        tensor(f"{b}ssm_beta.weight", heads, dim, scale=s)
        tensor(f"{b}ssm_alpha.weight", heads, dim, scale=s)
    plain(f"{b}ssm_conv1d.weight", rng.standard_normal((wide, kernel)) * 0.6)
    tensor(f"{b}ssm_dt.bias", heads, scale=1.5, offset=-2.0)
    plain(f"{b}ssm_a", -np.exp(rng.standard_normal(heads)))
    norm(f"{b}ssm_norm", size)
    tensor(f"{b}ssm_out.weight", dim, values, scale=values**-0.5)


def add_kda(m: dict, b: str, tensor, norm, plain, rng) -> None:
    """A layer of Kimi Linear or Bailing 3 with a matrix for each head."""
    dim, heads, (kernel, size) = m["dim"], m["heads"], m["kda"]
    s, values = dim**-0.5, size * heads
    for part in "qkv":
        plain(f"{b}ssm_conv1d_{part}.weight", rng.standard_normal((1, values, 1, kernel)) * 0.6)
        if not m.get("fused"):
            tensor(f"{b}attn_{part}.weight", values, dim, scale=s)
    if m.get("fused"):
        tensor(f"{b}attn_qkv.weight", 3 * values, dim, scale=s)
    for part in "fg":
        if m["arch"] == "kimi-linear":
            tensor(f"{b}ssm_{part}_a.weight", size, dim, scale=s)
            tensor(f"{b}ssm_{part}_b.weight", values, size, scale=size**-0.5)
        else:
            tensor(f"{b}ssm_{part}_a.weight", values, dim, scale=s)
    tensor(f"{b}ssm_beta.weight", heads, dim, scale=s)
    tensor(f"{b}ssm_dt.bias", values, scale=1.5, offset=-2.0)
    plain(f"{b}ssm_a", (-1 if m["arch"] == "kimi-linear" else 1) * np.exp(rng.standard_normal((heads, 1))))
    norm(f"{b}ssm_norm", size)
    tensor(f"{b}attn_output.weight", dim, values, scale=values**-0.5)


def write(path: Path, name: str, spec: dict, vocab: GGUFReader) -> None:
    m = {**BASE, **spec}
    if m.get("only"):
        m |= {"heads": 0, "kv": 0, "hidden": 0}
    if m.get("echo"):
        m |= {"heads": 0, "kv": m.get("kv", 0) if "kv" in spec else 0}
    rng = np.random.default_rng(sum(name.encode()))
    w = GGUFWriter(path, m["arch"])
    dim, heads, kv, hd, hidden = m["dim"], m["heads"], m["kv"], m["head_dim"], m["hidden"]
    vd = m.get("value_dim", hd)
    words = m.get("vocab", VOCAB)
    w.add_name(name)
    w.add_context_length(256)
    w.add_embedding_length(dim)
    extra = m.get("extra", 0)
    sizes = m.get("sizes")
    if sizes:
        m["layers"] = len(sizes)
    w.add_block_count(m["layers"] + extra)
    if extra:
        w.add_uint32(f"{m['arch']}.nextn_predict_layers", extra)
    if sizes:
        sizes = sizes + sizes[-1:] * extra
        w.add_head_count([a for a, _, _ in sizes])
        w.add_head_count_kv([b for _, b, _ in sizes])
        w.add_feed_forward_length([c for _, _, c in sizes])
    else:
        w.add_feed_forward_length(hidden * 2 if m["arch"] == "qwen" else hidden)
        w.add_head_count(heads)
        w.add_head_count_kv(kv)
    if m.get("short"):
        w.add_uint32(f"{m['arch']}.shortconv.l_cache", m["short"])
    if m.get("scan"):
        for key, value in zip(("conv_kernel", "inner_size", "state_size", "time_step_rank", "group_count"), m["scan"]):
            w.add_uint32(f"{m['arch']}.ssm.{key}", value)
    if m.get("kda"):
        w.add_uint32(f"{m['arch']}.ssm.conv_kernel", m["kda"][0])
        w.add_uint32(f"{m['arch']}.kda.head_dim", m["kda"][1])
    if m.get("deltas"):
        kernel, size, count, shared = m["deltas"]
        for key, value in {"conv_kernel": kernel, "inner_size": size * count, "state_size": size, "time_step_rank": count, "group_count": shared}.items():
            w.add_uint32(f"{m['arch']}.ssm.{key}", value)
    if m.get("curves"):
        w.add_xielu_alpha_n([0.3 + 0.2 * i for i in range(m["layers"])])
        w.add_xielu_alpha_p([0.5 - 0.3 * i for i in range(m["layers"])])
        w.add_xielu_beta([0.5 + 0.1 * i for i in range(m["layers"])])
        w.add_xielu_eps([1e-4 if i % 2 else -0.1 for i in range(m["layers"])])
    if m.get("centers"):
        w.add_layer_norm_eps(1e-5)
    else:
        w.add_layer_norm_rms_eps(1e-6)
    query_rank, rank, unpacked = m.get("squeeze", (0, 0, hd))
    if rank:
        w.add_uint32(f"{m['arch']}.attention.q_lora_rank", query_rank)
        w.add_uint32(f"{m['arch']}.attention.kv_lora_rank", rank)
        if m.get("absorbed"):
            w.add_uint32(f"{m['arch']}.attention.key_length_mla", hd)
            w.add_uint32(f"{m['arch']}.attention.value_length_mla", unpacked)
        w.add_key_length(rank + m["turned"] if m.get("absorbed") else hd)
        w.add_value_length(rank if m.get("absorbed") else unpacked)
    elif hd * heads != dim and heads:
        w.add_key_length(hd)
        w.add_value_length(vd)
    if hd * heads != dim and heads or m.get("turned"):
        w.add_rope_dimension_count(m.get("turned", hd))
    for key, value in m["floats"].items():
        w.add_float32(f"{m['arch']}.{key}", value)
    for key, value in m["ints"].items():
        w.add_uint32(f"{m['arch']}.{key}", value)
    for key, value in m["strs"].items():
        w.add_string(f"{m['arch']}.{key}", value)
    for key, value in m["bools"].items():
        w.add_bool(f"{m['arch']}.{key}", value)
    for key, value in m.get("lists", {}).items():
        w.add_array(f"{m['arch']}.{key}", value)
    if m.get("windows"):
        w.add_array(f"{m['arch']}.attention.sliding_window_pattern", m["windows"])

    experts, used = m.get("experts", (0, 0))
    if experts:
        w.add_expert_count(experts)
        w.add_expert_used_count(used)
        expert_hidden = m["ints"].get("expert_feed_forward_length", hidden)

    def field(key: str) -> list:
        f = vocab.fields[key]
        return [f.parts[i] for i in f.data[:words]]

    # These replace the last tokens. A Phi-3 file must have the first.
    keep = words - len(SPECIAL)
    if m.get("words"):
        w.add_tokenizer_model(m["words"])
        texts, scores, types = make_words(m["words"], words)
        w.add_token_list(texts)
        w.add_token_scores(scores)
        w.add_token_types(types)
        w.add_eos_token_id(words - 1 if m["words"] == "rwkv" else 2)
        if m["words"] == "plamo2":
            w.add_add_bos_token(True)
    else:
        w.add_tokenizer_model("llama")
        w.add_token_list([bytes(p) for p in field("tokenizer.ggml.tokens")[:keep]] + SPECIAL)
        w.add_token_scores([float(p[0]) for p in field("tokenizer.ggml.scores")[:keep]] + [0.0] * len(SPECIAL))
        w.add_token_types([int(p[0]) for p in field("tokenizer.ggml.token_type")[:keep]] + [3] * len(SPECIAL))
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
    if m["arch"] in ("dream", "llada", "llada-moe", "rnd1"):
        w.add_mask_token_id(keep)

    def tensor(key: str, *shape: int, scale: float = 1.0, offset: float = 0.0) -> None:
        values = (rng.standard_normal(shape) * scale + offset).astype(np.float32)
        if "kind" in m and len(shape) == 2:
            w.add_tensor(key, quantize(m["kind"], values), raw_dtype=m["kind"])
        else:
            w.add_tensor(key, values)

    def norm(key: str, *shape: int, end: str = ".weight") -> None:
        tensor(f"{key}{end}", *shape, scale=0.2, offset=1.0)
        if m.get("norm_bias") and len(shape) == 1:
            tensor(f"{key}.bias", *shape, scale=0.1)

    inner, kv_dim = heads * hd, kv * hd
    if m.get("embedding", True):
        tensor("token_embd.weight", words, dim)
    if m.get("own_output"):
        tensor("output.weight", words, dim)
    if m.get("output_bias"):
        tensor("output.bias", VOCAB, scale=0.3)
    if m.get("positions"):
        tensor("position_embd.weight", 256, dim, scale=0.5)
    if m.get("embedding_norm"):
        norm("token_embd_norm", dim)
    if m.get("norms", True):
        norm(m.get("last_norm", "output_norm"), dim)
    if m.get("kinds"):
        w.add_token_type_count(m["kinds"])
        w.add_tensor("token_types.weight", (rng.standard_normal((m["kinds"], dim)) * 0.5).astype(np.float32))
    for key in m.get("judge", ()):
        # The last matrix has one row, and the first one too if it is alone.
        rows = 1 if "output" in key or len(m["judge"]) == 2 else dim
        if key == "cls.norm.weight":
            norm("cls.norm", rows)
        else:
            tensor(key, *((rows,) if key.endswith("bias") else (rows, dim)), scale=0.1)
    if m.get("refines"):
        for number, (rows, cols) in {2: (m["refines"], dim), 3: (dim, m["refines"])}.items():
            w.add_uint32(f"{m['arch']}.dense_{number}_feat_in", cols)
            w.add_uint32(f"{m['arch']}.dense_{number}_feat_out", rows)
            tensor(f"dense_{number}.weight", rows, cols, scale=cols**-0.5)
    for key, (low, high) in m.get("factors", {}).items():
        w.add_tensor(f"{key}.weight", np.linspace(low, high, m.get("turned", hd) // 2, dtype=np.float32))
    s = dim**-0.5
    for i in range(m["layers"] + extra):
        b = f"blk.{i}."
        if m.get("echo"):
            add_echo(m, i, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
            continue
        mixed = experts and (sizes is None or sizes[i][2] or i >= m["layers"]) and i >= m.get("lead", 0) and (i + 1) % m.get("every", 1) == 0
        reads = m.get("narrow", dim)
        strong = 40 if m.get("strong") else 1
        if sizes:
            heads, kv, hidden = sizes[i]
            inner, kv_dim = heads * hd, kv * hd
        if m.get("kda") and i < m["layers"] and not kv:
            add_kda(m, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
        if m.get("deltas"):
            keeps = i < m["layers"] and (m["lists"]["attention.recurrent_layers"][i] if "attention.recurrent_layers" in m.get("lists", {}) else (i + 1) % m["ints"].get("full_attention_interval", 4) != 0)
            heads, kv = (0, 0) if keeps else (m["heads"], m["kv"])
            if keeps:
                add_deltas(m, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
        for key in m.get("pre", ["attn_norm", "ffn_norm"]):
            if (i or not m.get("starts_plain") or key != "attn_norm") and (heads or key != "attn_norm" or m.get("only")) and (hidden or key != "ffn_norm"):
                norm(f"{b}{key}", dim)
        if m.get("bare_norm"):
            norm(f"{b}ffn_norm", dim, end="")
        if m.get("short") and not kv:
            tensor(f"{b}shortconv.in_proj.weight", 3 * dim, dim, scale=s)
            tensor(f"{b}shortconv.conv.weight", dim, m["short"], scale=0.6)
            tensor(f"{b}shortconv.out_proj.weight", dim, dim, scale=s)
        if m.get("scan") and m["arch"] == "plamo2" and not kv:
            kernel, through, state, steps, _ = m["scan"]
            short = max(64, dim // 16)
            tensor(f"{b}ssm_in.weight", 2 * through, dim, scale=s)
            tensor(f"{b}ssm_conv1d.weight", through, kernel, scale=0.6)
            tensor(f"{b}ssm_x.weight", short + 2 * state, through, scale=through**-0.5)
            tensor(f"{b}ssm_dt.weight", steps, short, scale=short**-0.5)
            tensor(f"{b}ssm_dt.bias", steps, scale=1.5, offset=-2.0)
            w.add_tensor(f"{b}ssm_a", -np.exp(rng.standard_normal(steps)).astype(np.float32))
            tensor(f"{b}ssm_d", steps)
            for key, size in (("dt", short), ("b", state), ("c", state)):
                norm(f"{b}ssm_{key}_norm", size, end="")
            tensor(f"{b}ssm_out.weight", dim, through, scale=through**-0.5)
        elif m.get("scan") and (not kv and not (hidden and m["arch"].startswith("nemotron")) or m["arch"] == "falcon-h1"):
            kernel, through, state, steps, groups = m["scan"]
            wide = through + 2 * groups * state
            paces = steps if groups else through
            tensor(f"{b}ssm_in.weight", through + wide + steps if groups else 2 * through, dim, scale=s)
            values = (rng.standard_normal((wide, kernel)) * 0.6).astype(np.float32)
            w.add_tensor(f"{b}ssm_conv1d.weight", values)
            tensor(f"{b}ssm_conv1d.bias", wide, scale=0.2)
            if not groups:
                tensor(f"{b}ssm_x.weight", steps + 2 * state, through, scale=through**-0.5)
                tensor(f"{b}ssm_dt.weight", through, steps, scale=steps**-0.5)
            tensor(f"{b}ssm_dt.bias", paces, scale=1.5, offset=-2.0)
            values = -np.exp(rng.standard_normal((paces, 1 if groups else state))).astype(np.float32)
            w.add_tensor(f"{b}ssm_a", values)
            tensor_shape = (steps, 1) if groups else (through,)
            w.add_tensor(f"{b}ssm_d", rng.standard_normal(tensor_shape).astype(np.float32))
            if m["arch"] == "jamba":
                norm(f"{b}ssm_dt_norm", steps)
                norm(f"{b}ssm_b_norm", state)
                norm(f"{b}ssm_c_norm", state)
            if groups and m.get("scan_norm", True):
                w.add_tensor(f"{b}ssm_norm.weight", (rng.standard_normal((groups, through // groups)) * 0.2 + 1).astype(np.float32))
            tensor(f"{b}ssm_out.weight", dim, through, scale=through**-0.5)
        post = m.get("post", [])
        for key in ["post_attention_norm", "post_ffw_norm"] if post is True else post:
            norm(f"{b}{key}", dim, end=m.get("post_end", ".weight"))
        if m.get("beside"):
            norm(f"{b}ffn_norm_exps", dim)
        if i >= m["layers"]:
            tensor(f"{b}nextn.eh_proj.weight", dim, 2 * dim)
            norm(f"{b}nextn.enorm", dim)
            norm(f"{b}nextn.hnorm", dim)
            if m["arch"] == "mellum" or m["arch"].startswith("nemotron"):
                norm(f"{b}nextn.shared_head_norm", dim)
            if m["arch"].startswith("nemotron"):
                norm(f"{b}post_attention_norm", dim)
        if m.get("late"):
            norm(f"{b}attn_sub_norm", inner)
            norm(f"{b}ffn_sub_norm", hidden)
        if m.get("qk_norm") and kv:
            for key, count in (("attn_q_norm", heads), ("attn_k_norm", kv)):
                norm(f"{b}{key}", *((count, hd) if m.get("apart") else (count * hd,) if m.get("whole") else (hd,)))
                if m.get("apart_bias"):
                    tensor(f"{b}{key}.bias", count, hd, scale=0.1)
        if rank and kv:
            still = hd - m["turned"]
            if query_rank:
                tensor(f"{b}attn_q_a.weight", query_rank, dim, scale=s)
                norm(f"{b}attn_q_a_norm", query_rank)
                tensor(f"{b}attn_q_b.weight", inner, query_rank, scale=s)
            else:
                tensor(f"{b}attn_q.weight", inner, dim, scale=s)
            tensor(f"{b}attn_kv_a_mqa.weight", rank + m["turned"], dim, scale=s)
            norm(f"{b}attn_kv_a_norm", rank)
            if m.get("absorbed"):
                tensor(f"{b}attn_k_b.weight", heads, rank, still, scale=s)
                tensor(f"{b}attn_v_b.weight", heads, unpacked, rank, scale=s)
            else:
                tensor(f"{b}attn_kv_b.weight", heads * (still + unpacked), rank, scale=s)
        elif not kv:
            pass
        elif m.get("fused"):
            tensor(f"{b}attn_qkv.weight", inner + kv_dim + kv * vd, dim, scale=s)
        else:
            tensor(f"{b}attn_q.weight", inner * (2 if m.get("deltas") else 1), dim, scale=s)
            tensor(f"{b}attn_k.weight", kv_dim, dim, scale=s)
            tensor(f"{b}attn_v.weight", kv * vd, dim, scale=s)
        if m.get("sees_pictures"):
            tensor(f"{b}vis_attn_qkv.weight", inner + 2 * kv_dim, dim, scale=s)
            tensor(f"{b}vis_attn_output.weight", dim, inner, scale=s)
            tensor(f"{b}vis_gate.weight", hidden, dim, scale=s)
            tensor(f"{b}vis_up.weight", hidden, dim, scale=s)
            tensor(f"{b}vis_down.weight", dim, hidden, scale=s)
        if hidden and m.get("merged", m["arch"] == "phi3"):
            tensor(f"{b}ffn_up.weight", hidden * 2, dim, scale=s)
        elif hidden and (not mixed or m.get("beside") or m.get("keeps")):
            # The network beside Arctic's experts is as wide as the vectors.
            wide = dim if m.get("beside") else hidden
            if m.get("gate", True):
                tensor(f"{b}ffn_gate.weight", wide, dim, scale=s)
            tensor(f"{b}ffn_up.weight", wide, dim, scale=s)
        if heads and (kv or not (m.get("scan") or m.get("short") or m.get("kda"))):
            tensor(f"{b}attn_output.weight", dim, heads * (unpacked if rank else vd) if kv else dim, scale=s)
        if m.get("doors"):
            if kv or not (m.get("kda") or m.get("short")):
                tensor(f"{b}attn_gate.weight", heads if m["doors"] == "heads" else inner, dim, scale=s)
        if m.get("starts"):
            tensor(f"{b}attn_q_norm.weight", heads, 1, scale=0.2, offset=1.0)
            tensor(f"{b}layer_output_scale.weight", 1, scale=0.3)
        if m.get("sinks") == "only":
            tensor(f"{b}attn_sinks.weight", heads)
        if mixed:
            tensor(f"{b}ffn_gate_inp.weight", experts, dim, scale=s)
            if m.get("joined"):
                tensor(f"{b}ffn_gate_up_exps.weight", experts, expert_hidden * 2, reads, scale=s * strong)
            else:
                if m.get("gate", True):
                    tensor(f"{b}ffn_gate_exps.weight", experts, expert_hidden, reads, scale=s * strong)
                tensor(f"{b}ffn_up_exps.weight", experts, expert_hidden, reads, scale=s * strong)
            tensor(f"{b}ffn_down_exps.weight", experts, reads, expert_hidden, scale=s / strong**2)
            if m.get("helpers"):
                count, size = m["helpers"]
                tensor(f"{b}ffn_gate_chexps.weight", count, size, dim, scale=s)
                tensor(f"{b}ffn_up_chexps.weight", count, size, dim, scale=s)
                tensor(f"{b}ffn_down_chexps.weight", count, dim, size, scale=s)
            if reads != dim:
                tensor(f"{b}ffn_latent_down.weight", reads, dim, scale=s)
                tensor(f"{b}ffn_latent_up.weight", dim, reads, scale=s)
            if m.get("sinks") is True:
                tensor(f"{b}attn_sinks.weight", heads)
                tensor(f"{b}ffn_gate_inp.bias", experts, scale=0.3)
                tensor(f"{b}ffn_gate_exps.bias", experts, expert_hidden, scale=3.0)
                tensor(f"{b}ffn_up_exps.bias", experts, expert_hidden, scale=3.0)
                tensor(f"{b}ffn_down_exps.bias", experts, dim, scale=0.3)
            if "leaning" in m:
                tensor(f"{b}exp_probs_b{m['leaning']}", experts, scale=0.1)
        if hidden and (not mixed or m.get("beside") or m.get("keeps")):
            tensor(f"{b}ffn_down.weight", dim, dim if m.get("beside") else hidden, scale=s)
        if mixed and m.get("shared"):
            size = m["shared"]
            if m["arch"] in ("qwen2moe", "qwen3next", "qwen35moe"):
                tensor(f"{b}ffn_gate_inp_shexp.weight", 1, dim, scale=s)
            if not m.get("shared_joined") and m.get("gate", True):
                tensor(f"{b}ffn_gate_shexp.weight", size, dim, scale=s)
            tensor(f"{b}ffn_up_shexp.weight", size * (2 if m.get("shared_joined") else 1), dim, scale=s)
            tensor(f"{b}ffn_down_shexp.weight", dim, size, scale=s)
        biased = {"q": ("attn_q", inner), "k": ("attn_k", kv_dim), "v": ("attn_v", kv_dim), "o": ("attn_output", dim),
                  "g": ("ffn_gate", hidden), "u": ("ffn_up", hidden * (2 if m.get("merged") and m.get("kinds") else 1)), "d": ("ffn_down", dim), "a": ("attn_qkv", inner + 2 * kv_dim)}
        for letter in m.get("bias", ""):
            tensor(f"{b}{biased[letter][0]}.bias", biased[letter][1], scale=0.3)
    if m.get("answers"):
        w.add_classifier_output_labels(m["answers"])
        w.add_string("tokenizer.chat_template.rerank", "<|im_start|>Query: {query}\nDocument: {document}<|im_end|>\n")
        tensor("cls.output.weight", len(m["answers"]), dim, scale=0.1)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_vision(path: Path, dim: int, rng: np.random.Generator) -> None:
    """A tiny vision model of the kind that SmolVLM has, for a text model of size `dim`. The kernels, biases and norms are F32."""
    side, patch, width, heads, hidden, layers, merge = 96, 8, 40, 5, 52, 2, 3
    w = GGUFWriter(path, "clip")
    w.add_type("mmproj")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_bool("clip.use_gelu", True)
    w.add_string("clip.projector_type", "idefics3")
    for key, value in {"image_size": side, "patch_size": patch, "embedding_length": width, "feed_forward_length": hidden, "block_count": layers,
                       "attention.head_count": heads, "projection_dim": dim, "projector.scale_factor": merge}.items():
        w.add_uint32(f"clip.vision.{key}", value)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.5, 0.45, 0.4])
    w.add_array("clip.vision.image_std", [0.5, 0.25, 0.3])

    def tensor(key: str, *shape: int, scale: float = 1.0, offset: float = 0.0, kind: type = np.float32) -> None:
        w.add_tensor(key, (rng.standard_normal(shape) * scale + offset).astype(kind))

    tensor("v.patch_embd.weight", width, 3, patch, patch, scale=0.05)
    tensor("v.patch_embd.bias", width, scale=0.1)
    tensor("v.position_embd.weight", (side // patch) ** 2, width, scale=0.3)
    tensor("v.post_ln.weight", width, scale=0.2, offset=1.0)
    tensor("v.post_ln.bias", width, scale=0.1)
    for i in range(layers):
        for key in ("ln1", "ln2"):
            tensor(f"v.blk.{i}.{key}.weight", width, scale=0.2, offset=1.0)
            tensor(f"v.blk.{i}.{key}.bias", width, scale=0.1)
        # Files call the first of the last two "down".
        for key, rows, cols in (("attn_q", width, width), ("attn_k", width, width), ("attn_v", width, width), ("attn_out", width, width),
                                ("ffn_down", hidden, width), ("ffn_up", width, hidden)):
            tensor(f"v.blk.{i}.{key}.weight", rows, cols, scale=1.5 * cols**-0.5, kind=np.float16 if i else np.float32)
            tensor(f"v.blk.{i}.{key}.bias", rows, scale=0.1)
    tensor("mm.model.fc.weight", dim, width * merge**2, scale=0.05)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_hearing(path: Path, dim: int, rng: np.random.Generator) -> None:
    """A tiny audio model of the kind that Ultravox has, for a text model of size `dim`."""
    pitches, width, heads, hidden, layers, stack, gated = 80, 40, 5, 52, 2, 8, 44
    w = GGUFWriter(path, "clip")
    w.add_type("mmproj")
    w.add_bool("clip.has_audio_encoder", True)
    w.add_string("clip.projector_type", "ultravox")
    for key, value in {"num_mel_bins": pitches, "embedding_length": width, "feed_forward_length": hidden, "block_count": layers,
                       "attention.head_count": heads, "projection_dim": dim, "projector.stack_factor": stack}.items():
        w.add_uint32(f"clip.audio.{key}", value)
    w.add_float32("clip.audio.attention.layer_norm_epsilon", 1e-5)

    def tensor(key: str, *shape: int, scale: float = 1.0, offset: float = 0.0, kind: type = np.float32) -> None:
        w.add_tensor(key, (rng.standard_normal(shape) * scale + offset).astype(kind))

    tensor("a.conv1d.1.weight", width, pitches, 3, scale=0.05, kind=np.float16)
    tensor("a.conv1d.1.bias", width, 1, scale=0.1)
    tensor("a.conv1d.2.weight", width, width, 3, scale=0.1, kind=np.float16)
    tensor("a.conv1d.2.bias", width, 1, scale=0.1)
    tensor("a.position_embd.weight", 1500, width, scale=0.3)
    tensor("a.post_ln.weight", width, scale=0.2, offset=1.0)
    tensor("a.post_ln.bias", width, scale=0.1)
    for i in range(layers):
        for key in ("ln1", "ln2"):
            tensor(f"a.blk.{i}.{key}.weight", width, scale=0.2, offset=1.0)
            tensor(f"a.blk.{i}.{key}.bias", width, scale=0.1)
        for key, rows, cols in (("attn_q", width, width), ("attn_k", width, width), ("attn_v", width, width), ("attn_out", width, width),
                                ("ffn_up", hidden, width), ("ffn_down", width, hidden)):
            tensor(f"a.blk.{i}.{key}.weight", rows, cols, scale=1.5 * cols**-0.5, kind=np.float16)
            if key != "attn_k":
                tensor(f"a.blk.{i}.{key}.bias", rows, scale=0.1)
    tensor("mm.a.norm_pre.weight", width * stack, scale=0.2, offset=1.0)
    tensor("mm.a.mlp.1.weight", gated, width * stack, scale=0.05, kind=np.float16)
    tensor("mm.a.norm_mid.weight", gated // 2, scale=0.2, offset=1.0)
    tensor("mm.a.mlp.2.weight", dim, gated // 2, scale=0.05, kind=np.float16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> int:
    vocab, out = GGUFReader(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in MODELS.items():
        write(out / f"{name}.gguf", name, spec, vocab)
        print(name, (out / f"{name}.gguf").stat().st_size)
    write_vision(out / "vision.gguf", MODELS["llama-bias"].get("dim", BASE["dim"]), np.random.default_rng(5))
    write_hearing(out / "hearing.gguf", MODELS["llama-bias"].get("dim", BASE["dim"]), np.random.default_rng(6))
    if len(sys.argv) > 3:
        out = Path(sys.argv[3])
        out.mkdir(parents=True, exist_ok=True)
        for name in KINDS:
            kind = GGMLQuantizationType[name]
            spec = {"arch": "llama", "dim": 256, "hidden": 512, "head_dim": 64, "layers": 2, "own_output": True, "kind": kind}
            write(out / f"{name.lower()}.gguf", name.lower(), spec, vocab)
        print(f"{len(KINDS)} tensor types")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
