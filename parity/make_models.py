#!/usr/bin/env python3
"""Writes tiny models with random weights, one or more per architecture, that use every feature the
loader supports. Needs numpy and llama.cpp's gguf-py (put it on PYTHONPATH).

    python3 parity/make_models.py models/stories15M.gguf models/arch

With a third argument, writes one Llama model per tensor type there. This also needs llama-cpp-python,
whose ggml quantizes the weights.
"""
from __future__ import annotations

import ctypes
import itertools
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
MUSE = {"head_dim": 16, "qk_norm": True, "doors": True, "own_output": True}
GEMMA4 = {"arch": "gemma4", "head_dim": 16, "window_dim": 12, "post": True, "qk_norm": True, "factors": {"rope_freqs": (1.0, 9.0)},
          "ints": {"attention.sliding_window": 7}, "floats": {"rope.freq_base": 1000000.0, "rope.freq_base_swa": 10000.0, "final_logit_softcapping": 3.0}}
# DeepSeek 4: `press` has the size of a query, the groups and rank of what attention finds, the index's heads and size, and for each layer
# how many tokens a vector stands for. For 4.1, `newer` has the layers that make those vectors, those whose index finds them, how many tokens
# the hashes are of, hashes of each kind, the size of their vectors, and the layers that read those.
PRESS = {"arch": "deepseek4", "kv": 1, "head_dim": 16, "own_output": True, "experts": (8, 3), "shared": 72,
         "ints": {"attention.sliding_window": 7, "expert_feed_forward_length": 36, "expert_shared_count": 2, "expert_gating_func": 4, "rope.dimension_count": 8, "hash_layer_count": 1,
                  "hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 5, "attention.indexer.top_k": 4},
         "floats": {"expert_weights_scale": 1.5, "swiglu_clamp_exp": 1.2, "attention.compress_rope_freq_base": 40000.0, "hyper_connection.epsilon": 1e-6},
         "bools": {"expert_weights_norm": True}}

HYPER = {"arch": "hy_v4", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "squeeze": (28, 32, 16), "own_output": True, "shared": 36, "doors": "values", "sinks": "only",
         "floats": {"hyper_connection.epsilon": 1e-6, "hyper_connection.magnitude": 1.7}, "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 2}}

XING = {"arch": "xing4_0", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "squeeze": (28, 32, 16), "shared": 36, "hyper": 4, "floats": {"hyper_connection.epsilon": 1e-6},
        "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 1, "hyper_connection.sinkhorn_iterations": 4}}

GLM = {"arch": "glm5-next", "kv": 1, "head_dim": 24, "turned": 0, "absorbed": True, "experts": (8, 3), "leaning": ".bias", "squeeze": (28, 32, 16), "kda": (4, 16), "own_output": True, "shared": 36, "hyper": 4,
       "floats": {"hyper_connection.epsilon": 1e-6}, "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 1, "hyper_connection.sinkhorn_iterations": 4}}

# Qwen 4: `low` has the number of streams and the size of what their gates are made from, `compress` how many tokens a block of the index has in
# each layer, and `hashes` the layer that reads the last tokens, how many, hashes for each number of them, and tokens that its convolution reads.
QWEN4 = {"arch": "qwen4exp", "head_dim": 16, "qk_norm": True, "pre": [], "experts": (8, 3), "shared": 48, "deltas": (4, 16, 4, 2), "low": (4, 10), "indexer": (3, 18, 8, None),
         "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48, "full_attention_interval": 2}}


def pressed(ints: dict = {}, floats: dict = {}, **spec) -> dict:
    return {**PRESS, "ints": {**PRESS["ints"], **ints}, "floats": {**PRESS["floats"], **floats}, **spec}


INKLING = {"arch": "inkling2", "head_dim": 16, "own_output": True, "experts": (8, 3), "embedding_norm": True, "ints": {"attention.sliding_window": 7, "attention.log_scale_floor": 12},
           "floats": {"attention.qk_clip": 6.0, "attention.relative_clip": 3.0, "attention.log_scale_alpha": 0.1, "activation.situ_beta": 1.5, "activation.situ_linear_beta": 2.5}}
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
    "llama-scaled": {"arch": "llama", "own_output": True, "scaled": True},
    "llama-scaled-last": {"arch": "llama", "own_output": True, "scaled": "output"},
    "llama-scaled-nvfp4": {"arch": "llama", "dim": 128, "hidden": 192, "head_dim": 32, "own_output": True, "scaled": True, "kind": GGMLQuantizationType.NVFP4},
    "llama-e4m3": {"arch": "llama", "dim": 60, "hidden": 77, "head_dim": 12, "own_output": True, "scaled": True, "kind": GGMLQuantizationType.F8_E4M3},
    # Weights that were turned before they were rounded: columns in a block, whether signs change, and whether the embeddings are turned too.
    "llama-folded": {"arch": "llama", "own_output": True, "folded": (16, True, True)},
    "llama-folded-tied": {"arch": "llama", "folded": (8, True, True)},
    "llama-folded-q1_0": {"arch": "llama", "dim": 128, "hidden": 256, "head_dim": 32, "own_output": True, "scaled": True, "folded": (128, True, False), "kind": GGMLQuantizationType.Q1_0},
    "qwen3moe-folded": {"arch": "qwen3moe", "head_dim": 16, "qk_norm": True, "experts": (19, 3), "folded": (8, False, False), "ints": {"expert_feed_forward_length": 40}},
    "llama-moe": {"arch": "llama", "experts": (8, 2)},
    "qwen2moe-scaled": {"arch": "qwen2moe", "bias": "qkv", "experts": (12, 4), "own_output": True, "shared": 70, "scaled": True, "ints": {"expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 70}},
    "qwen2moe": {"arch": "qwen2moe", "bias": "qkv", "experts": (12, 4), "own_output": True, "shared": 70,
                 "ints": {"expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 70}},
    "qwen3moe": {"arch": "qwen3moe", "head_dim": 16, "qk_norm": True, "experts": (19, 3),
                 "ints": {"expert_feed_forward_length": 40}},
    "gemma": {"arch": "gemma", "head_dim": 16, "kv": 1},
    "gemma2": {"arch": "gemma2", "head_dim": 16, "post": True, "layers": 4, "ints": SWA,
               "floats": {"attn_logit_softcapping": 5.0, "final_logit_softcapping": 3.0}},
    "gemma3": {"arch": "gemma3", "head_dim": 16, "kv": 1, "post": True, "qk_norm": True, "layers": 7, "ints": SWA,
               "floats": {"rope.freq_base": 1000000.0, "rope.scaling.factor": 8.0}, "strs": {"rope.scaling.type": "linear"}},
    # Heads of the layers with a window have another size, and the last layers use the keys and values of earlier ones.
    "gemma4": {**GEMMA4, "layers": 7, "windows": [True, True, True, False, True, False, True], "lends": 3, "reads": 20, "tail": True},
    "gemma4-plain": {**GEMMA4, "layers": 4, "windows": [True, False, True, False], "own_output": True, "skips": ["attn_v"]},
    # The last two layers are a windowed one and one that sees everything, as the helper of `make_drafts.py` needs, and both read the cache of others.
    "gemma4-lent": {**GEMMA4, "layers": 6, "windows": [True, False, True, False, True, False], "lends": 2, "own_output": True},
    "gemma4-varied": {**GEMMA4, "windows": [True, False, True], "sizes": [(4, 2, 80), (4, 1, 96), (2, 2, 112)], "fused": True, "tail": True},
    "gemma4-moe": {**GEMMA4, "windows": [True, False, True], "experts": (8, 3), "aside": True, "beside_all": True, "lead": 1, "scales": True, "tail": True,
                   "ints": {**GEMMA4["ints"], "expert_feed_forward_length": 36}},
    "gemma4-joined": {**GEMMA4, "windows": [True, False, False], "experts": (8, 3), "aside": True, "beside_all": True, "joined": True, "reads": 20, "lends": 1,
                      "ints": {**GEMMA4["ints"], "expert_feed_forward_length": 36}},
    "gemma3n": {"arch": "gemma3n", "head_dim": 16, "kv": 1, "post": True, "qk_norm": True, "layers": 22, "reads": 256, "braids": True, "vocab": 300, "ints": SWA,
                "floats": {"rope.freq_base": 1000000.0}},
    "gemma3n-short": {"arch": "gemma3n", "post": True, "qk_norm": True, "reads": 256, "braids": True, "own_output": True, "ints": SWA},
    "muse-glimmer": {**MUSE, "arch": "muse-glimmer", "layers": 5, "post": True, "ints": SWA, "floats": {"logit_scale": 0.7, "rope.freq_base_swa": 5000.0}},
    "muse-spark": {**MUSE, "arch": "muse-spark", "kv": 1, "windows": [True, False, True], "pre": ["attn_norm", "ffn_norm"], "post": ["post_ffw_norm"], "experts": (8, 3), "narrow": 32, "leaning": ".bias",
                   "bent": True, "ints": {**SWA, "expert_feed_forward_length": 40, "moe_latent_size": 32, "expert_gating_func": 2}, "bools": {"expert_weights_norm": True},
                   "floats": {"logit_scale": 0.7, "rope.freq_base_swa": 5000.0, "post_norm_epsilon": 1e-5, "final_logit_softcapping": 9.0, "expert_weights_scale": 1.5}},
    "ricursive": {"arch": "ricursive", "head_dim": 16, "qk_norm": True, "post": True, "doors": True, "lerps": True, "layers": 6, "ints": SWA, "floats": {"embedding_scale": 5.0, "swiglu_clamp": 0.4}},
    "ricursive-plain": {"arch": "ricursive", "qk_norm": True, "post": True, "own_output": True, "windows": [False, True, True], "ints": SWA, "lists": {"swiglu_clamp": [0.0, 0.5, 0.0]}},
    "beam": {"arch": "beam", "head_dim": 16, "qk_norm": True, "post": True, "doors": True, "door_bias": True, "windows": [True, False, True, False], "layers": 4, "experts": (8, 3), "lead": 1, "leaning": ".bias",
             "ints": {**SWA, "expert_feed_forward_length": 40, "leading_dense_block_count": 1, "attention.temperature_length": 20}, "bools": {"expert_weights_norm": True},
             "floats": {"expert_weights_scale": 1.3, "final_logit_softcapping": 9.0, "attention.temperature_scale": 0.3}},
    "domynedge": {"arch": "domynedge", "head_dim": 16, "window_dim": 20, "window_turned": 12, "qk_norm": "keys", "post": True, "layers": 4, "windows": [True, False, True, False], "ints": SWA,
                  "lists": {"attention.rope_pattern": [True, True, False, True]}},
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
    "bitnet-scaled": {"arch": "bitnet", "late": True, "scaled": True},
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
    # A part of YaRN, none of it, and YaRN for a scaling that has another name.
    "grok-part": {"arch": "grok", "post": ["attn_output_norm", "layer_output_norm"], "experts": (8, 2),
                  "floats": {"rope.scaling.factor": 4.0, "rope.scaling.yarn_ext_factor": 0.4, "rope.scaling.yarn_attn_factor": 1.3},
                  "strs": {"rope.scaling.type": "yarn"}, "ints": {"rope.scaling.original_context_length": 64}},
    "grok-none": {"arch": "grok", "post": ["attn_output_norm", "layer_output_norm"], "experts": (8, 2),
                  "floats": {"rope.scaling.factor": 4.0, "rope.scaling.yarn_ext_factor": 0.0, "rope.scaling.yarn_attn_factor": 1.3},
                  "strs": {"rope.scaling.type": "yarn"}, "ints": {"rope.scaling.original_context_length": 64}},
    "grok-linear": {"arch": "grok", "post": ["attn_output_norm", "layer_output_norm"], "experts": (8, 2),
                    "floats": {"rope.scaling.factor": 4.0, "rope.scaling.yarn_ext_factor": 0.7},
                    "strs": {"rope.scaling.type": "linear"}, "ints": {"rope.scaling.original_context_length": 64}},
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
    "t5": {"arch": "t5", "kv": 4, "layers": 3, "norms": False, "own_output": True, "talk": {"enc": 3, "dec": 2},
           "ints": {"attention.relative_buckets_count": 32, "decoder_block_count": 2, "decoder_start_token_id": 0}},
    "t5-relu": {"arch": "t5", "heads": 1, "kv": 1, "head_dim": 34, "layers": 2, "norms": False, "talk": {"enc": 2, "dec": 2}, "talk_gated": False, "each_near": True,
                "ints": {"attention.relative_buckets_count": 12}},
    "t5-q8": {"arch": "t5", "dim": 64, "hidden": 96, "kv": 4, "head_dim": 16, "layers": 3, "norms": False, "talk": {"enc": 3, "dec": 1}, "kind": GGMLQuantizationType.Q8_0,
              "ints": {"attention.relative_buckets_count": 32, "decoder_block_count": 1}},
    "t5encoder": {"arch": "t5encoder", "kv": 4, "norms": False, "talk": {"enc": 3}, "ints": {"attention.relative_buckets_count": 32}},
    "t5encoder-relu": {"arch": "t5encoder", "heads": 1, "kv": 1, "head_dim": 48, "norms": False, "talk": {"enc": 3}, "talk_gated": False, "ints": {"attention.relative_buckets_count": 32}},
    "gemma-embedding2": {"arch": "gemma-embedding2", "head_dim": 16, "window_dim": 12, "kv": 1, "post": True, "qk_norm": True, "layers": 7, "reads": 20, "tail": True, "makes": 32,
                         "ints": {"attention.sliding_window": 8, "pooling_type": 1}, "floats": {"rope.freq_base": 1000000.0}, "bools": SEES_BOTH},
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
    "qwen3next-folded": {"arch": "qwen3next", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 16, 4, 2), "own_output": True,
                         "folded": (8, True, True), "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48, "full_attention_interval": 2}},
    "qwen3next-older": {"arch": "qwen3next", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 32, 4, 2), "older": True, "extra": 1, "layers": 5,
                        "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48}},
    "qwen35": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (4, 40, 2, 2), "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"full_attention_interval": 3},
               "floats": {"rope.freq_base": 5000000.0}},
    "qwen35-listed": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (6, 12, 8, 2), "own_output": True, "layers": 4, "joint": True,
                      "lists": {"rope.dimension_sections": [4, 2, 2, 0], "attention.recurrent_layers": [False, True, True, False]}},
    "qwen35moe": {"arch": "qwen35moe", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 16, 8, 8), "lists": {"rope.dimension_sections": [3, 2, 2, 0]},
                  "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48, "full_attention_interval": 2}},
    "clover": {"arch": "clover_moe", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 16, 4, 2), "joined": True,
               "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48, "expert_shared_count": 1, "full_attention_interval": 2}},
    "clover-eps": {"arch": "clover_moe", "eps": 1e-2, "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "deltas": (4, 16, 4, 2), "own_output": True,
                   "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 0, "full_attention_interval": 3}},
    "clover-alone": {"arch": "clover_moe", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "deltas": (3, 12, 6, 3), "own_output": True,
                     "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 0}, "lists": {"attention.recurrent_layers": [False, True, True]}},
    "hrm-text": {"arch": "hrm_text", "layers": 16, "blocks": 4, "pre": [], "norms": False, "doors": True, "own_output": True, "floats": {"embedding_scale": 6.9},
                 "ints": {"hrm.layers_per_stack": 2, "hrm.h_cycles": 2, "hrm.l_cycles": 3}},
    "hrm-text-wide": {"arch": "hrm_text", "layers": 6, "blocks": 2, "pre": [], "norms": False, "doors": True, "fused": True, "head_dim": 16,
                      "ints": {"hrm.layers_per_stack": 1, "hrm.h_cycles": 3, "hrm.l_cycles": 1}, "bools": {"hrm.prefix_lm": True}},
    "limite": {"arch": "limite", "layers": 5, "pre": [], "norms": False, "linked": (4, 20), "own_output": True, "head_dim": 16,
               "ints": {"attention.sliding_window": 7, "mudd.tap_count": 4, "mudd.feed_forward_length": 20}, "floats": {"attention.scale": 3.0, "attention.xsa_epsilon": 1e-6},
               "lists": {"mudd.tap_indices": [-1, -1, -1, -1, 0, 1, 1, 0, 2, 0, 1, 1, -1, 0, 0, 0, 0, 1, 3, 4], "final_logit_sigmoid_capping": [30.0, 0.5, 4.0]}},
    "limite-three": {"arch": "limite", "pre": [], "norms": False, "linked": (3, 12), "fused": True, "kv": 4,
                     "ints": {"attention.sliding_window": 9, "attention.sliding_window_pattern": 2, "mudd.tap_count": 3, "mudd.feed_forward_length": 12}, "floats": {"attention.scale": 1.5},
                     "lists": {"mudd.tap_indices": [0, 0, 0, 0, 1, 0, 2, 1, 0], "final_logit_sigmoid_capping": [20.0, 0.0, 3.0]}},
    "limite-plain": {"arch": "limite", "pre": [], "norms": False, "linked": (0, 0), "bare": True, "ints": {"attention.sliding_window": 5}, "floats": {"attention.scale": 2.0}},
    # "indexer": its heads, their size, how many tokens it finds, and which layers have one.
    "deepseek32": {"arch": "deepseek32", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "own_output": True, "experts": (8, 3),
                   "shared": 36, "lead": 1, "extra": 1, "leaning": ".bias", "indexer": (3, 64, 7, None), "bools": {"expert_weights_norm": True},
                   "floats": {"expert_weights_scale": 2.5, "rope.scaling.factor": 40.0, "rope.scaling.yarn_log_multiplier": 0.1},
                   "strs": {"rope.scaling.type": "yarn"},
                   "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 2,
                            "rope.scaling.original_context_length": 32}},
    "deepseek32-one": {"arch": "deepseek32", "kv": 1, "head_dim": 24, "turned": 24 - 8, "squeeze": (28, 32, 16), "absorbed": True, "experts": (8, 3),
                       "shared": 72, "indexer": (1, 128, 24, None),
                       "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 2, "expert_gating_func": 1}},
    "glm-dsa": {"arch": "glm-dsa", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "own_output": True, "experts": (8, 3), "layers": 6,
                "shared": 36, "lead": 2, "extra": 1, "leaning": ".bias", "indexer": (4, 64, 9, [True, False, True, True, False, False]), "floats": {"expert_weights_scale": 2.5, "rope.freq_base": 1000000.0},
                "ints": {"leading_dense_block_count": 2, "expert_feed_forward_length": 36, "expert_shared_count": 1}},
    "glm-dsa-older": {"arch": "glm-dsa", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "experts": (8, 3),
                      "shared": 36, "indexer": (2, 64, 5, None), "floats": {"rope.scaling.factor": 8.0}, "strs": {"rope.scaling.type": "yarn"},
                      "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 1, "rope.scaling.original_context_length": 64}},
    "minimax-m3": {"arch": "minimax-m3", "head_dim": 16, "turned": 8, "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 72, "lead": 1, "leaning": ".bias",
                   "floats": {"expert_weights_scale": 2.0}, "blocks_found": (2, 32),
                   "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 2, "expert_gating_func": 2,
                            "attention.indexer.head_count": 2, "attention.indexer.key_length": 32, "attention.indexer.top_k": 16,
                            "attention.indexer.block_size": 128, "attention.indexer.local_blocks": 1}},
    # "routed_values": how many networks make values, and how many of them each token uses.
    "k2-horizon": {"arch": "k2-horizon", "own_output": True, "qk_norm": True, "apart": True, "doors": True, "experts": (8, 3), "shared": 40, "lead": 1, "leaning": ".bias",
                   "routed_values": (5, 2), "ints": {"leading_dense_block_count": 1, "expert_shared_count": 1, "attention.group_norm_groups": 4,
                                                     "attention.value_expert_count": 5, "attention.value_expert_used_count": 2},
                   "lists": {"expert_feed_forward_length": [0, 36, 40]}, "expert_sizes": [0, 36, 40], "floats": {"expert_weights_scale": 1.5}, "bools": {"expert_weights_norm": True},
                   },
    "k2-horizon-plain": {"arch": "k2-horizon"},
    # "near": the ranks and sizes of the shorter vectors in layers with a window.
    "dots3note": {"arch": "dots3note", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "own_output": True, "experts": (8, 3), "layers": 5,
                  "shared": 72, "lead": 1, "extra": 1, "leaning": ".bias", "doors": "heads", "indexer": (3, 64, 9, [True, False, False, True, False]),
                  "windows": [False, True, True, False, True], "near": (20, 18, 12), "sizes": [(4, 1, 80), (3, 1, 80), (3, 1, 80), (4, 1, 80), (3, 1, 80)],
                  "bools": {"expert_weights_norm": True}, "floats": {"expert_weights_scale": 2.5, "rope.freq_base_swa": 5000.0, "rope.freq_base": 100000.0},
                  "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 2, "expert_gating_func": 2, "attention.sliding_window": 8}},
    # "sharp": the queries of each head grow with a token's place. "sources": whose keys each layer uses.
    "mistral-large4": {"arch": "mistral-large4", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (0, 32, 16), "absorbed": True, "own_output": True, "experts": (8, 3), "layers": 6,
                       "shared": 36, "lead": 1, "indexer": (3, 64, 9, [True, False, True, True, False, False]), "sharp": True, "sources": [0, 1, 1, 3, 0, 5],
                       "factors": {"rope_freqs": (1.0, 4.0)}, "floats": {"expert_weights_scale": 1.5, "attention.layer_norm_epsilon": 0.00001, "final_logit_softcapping": 20.0},
                       "lists": {"attention.rope_pattern": [1, 0, 0, 1, 1, 0], "attention.kv_source_map": [0, 1, 1, 3, 0, 5]},
                       "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 2}},
    "mistral-large4-plain": {"arch": "mistral-large4", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (0, 32, 16), "absorbed": True, "own_output": True, "experts": (8, 3),
                             "shared": 72, "indexer": (2, 128, 30, None), "sharp": True, "factors": {"rope_freqs": (1.0, 4.0)}, "bools": {"expert_weights_norm": True},
                             "floats": {"attention.layer_norm_epsilon": 0.00001, "rope.scaling.factor": 8.0, "rope.scaling.yarn_log_multiplier": 1.0}, "strs": {"rope.scaling.type": "yarn"},
                             "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 2, "expert_gating_func": 1, "rope.scaling.original_context_length": 32}},
    "qwen3tts": {"arch": "qwen3tts", "head_dim": 16, "qk_norm": True, "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"n_deepstack_layers": 0}, "speaks": 300},
    # Here the last tokens have no logits, and in the one before the first.
    "moshi": {"arch": "moshi", "ints": {"attention.sliding_window": 7}, "speaks": 480},
    "moshi-plain": {"arch": "moshi", "kv": 4, "ints": {"attention.sliding_window": 50}, "own_output": True, "fused": True},
    "pockettts": {"arch": "pockettts", "kv": 4, "centers": True, "norm_bias": True, "gate": False},
    "pockettts-q8": {"arch": "pockettts", "dim": 64, "hidden": 96, "kv": 4, "head_dim": 16, "centers": True, "norm_bias": True, "gate": False, "fused": True, "kind": GGMLQuantizationType.Q8_0},
    # `front`: the size of the tokens' and positions' vectors.
    "kokoro": {"arch": "kokoro", "front": 20, "kv": 4, "centers": True, "norm_bias": True, "gate": False, "bias": "qkvoud", "pre": [], "post": ["attn_output_norm", "layer_output_norm"], "norms": False, "bools": SEES_BOTH},
    "kokoro-q8": {"arch": "kokoro", "dim": 64, "hidden": 96, "layers": 2, "front": 32, "kv": 4, "head_dim": 16, "centers": True, "norm_bias": True, "gate": False, "bias": "oud", "pre": [],
                  "post": ["attn_output_norm", "layer_output_norm"], "norms": False, "bools": SEES_BOTH, "kind": GGMLQuantizationType.Q8_0},
    "tiny-voca": {"arch": "tiny-voca", "kv": 4, "centers": True, "norm_bias": True, "gate": False, "bias": "qkvoud", "taps": True, "bools": SEES_BOTH},
    "tiny-voca-short": {"arch": "tiny-voca", "kv": 2, "layers": 2, "centers": True, "norm_bias": True, "gate": False, "bias": "oud", "taps": True, "fused": True, "bools": SEES_BOTH},
    "zonos3": {"arch": "zonos3", "layers": 5, "head_dim": 16, "deltas": (4, 16, 3, 3), "experts": (8, 3), "lead": 1, "leaning": ".bias", "narrow": 24, "doors": "heads", "routes": True,
               "ints": {"full_attention_interval": 4, "leading_dense_block_count": 1, "expert_feed_forward_length": 36, "moe_latent_size": 24}},
    "zonos3-listed": {"arch": "zonos3", "layers": 4, "kv": 1, "deltas": (3, 24, 2, 2), "experts": (6, 2), "lead": 2, "leaning": ".bias", "narrow": 20, "doors": "heads", "routes": True, "eps": 1e-3,
                      "lists": {"attention.recurrent_layers": [False, True, False, True]}, "floats": {"rope.freq_base": 50000.0},
                      "ints": {"leading_dense_block_count": 2, "expert_feed_forward_length": 28, "moe_latent_size": 20}},
    "qwen3vl-few": {"arch": "qwen3vl", "head_dim": 16, "qk_norm": True, "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"n_deepstack_layers": 0}, "speaks": 12},
    # `bolts`: how many layers there are for each with ordinary attention.
    "minimax-01": {"arch": "minimax-01", "layers": 5, "head_dim": 16, "turned": 8, "own_output": True, "bolts": 3, "experts": (8, 3), "floats": {"residual_scale": 1.7}, "ints": {"full_attention_interval": 3}},
    "minimax-01-six": {"arch": "minimax-01", "layers": 9, "heads": 6, "kv": 3, "head_dim": 12, "bolts": 8, "experts": (5, 2), "floats": {"residual_scale": 3.5565588200778455}},
    "minimax-01-q8": {"arch": "minimax-01", "layers": 3, "dim": 64, "hidden": 96, "head_dim": 16, "bolts": 2, "experts": (4, 2), "floats": {"residual_scale": 1.0},
                      "lists": {"attention.recurrent_layers": [False, True, True]}, "kind": GGMLQuantizationType.Q8_0},
    # `adapters`: their rank and the tokens that stand for them, each with the one whose vector it has.
    "graniteswitch": {"arch": "graniteswitch", "fused": True, "adapters": (5, [(260, 11), (300, 300), (17, 40)]), "floats": {"logit_scale": 8.0, "residual_scale": 0.22, "embedding_scale": 12.0, "attention.scale": 0.015625}},
    "graniteswitch-many": {"arch": "graniteswitch", "fused": True, "kv": 1, "head_dim": 16, "own_output": True, "adapters": (3, [(i, i // 2) for i in range(0, 500, 3)]), "floats": {"logit_scale": 4.0, "adapters.router_gain": 2.0}},
    "graniteswitch-q8": {"arch": "graniteswitch", "dim": 64, "hidden": 96, "head_dim": 16, "fused": True, "adapters": (4, [(i, i) for i in range(5, 500, 7)]), "floats": {"logit_scale": 4.0}, "bools": {"rope.scaling.finetuned": False}, "kind": GGMLQuantizationType.Q8_0},
    # `passes`: how often it goes through its layers, streams, and the sizes of an entry of its memory, of what helps to choose experts and
    # of what each pass has of its own. `sizes` has one pass.
    "metis16": {"arch": "metis16", "head_dim": 16, "passes": (2, 4, 24, 10, 6), "scan": (4, 96, 16, 8, 2), "sizes": [(4, 0, 36), (4, 2, 36), (4, 0, 36)], "experts": (8, 3), "shared": 40, "narrow": 32,
                "floats": {"ssm.norm_epsilon": 1e-5, "metis.continuation_logit_limit": 4.0}},
    "metis16-varied": {"arch": "metis16", "passes": (3, 3, 17, 7, 5), "scan": (4, 72, 16, 6, 1), "sizes": [(4, 4, 40), (4, 0, 24), (4, 1, 24)], "experts": (5, 2), "shared": 28, "narrow": 20, "own_output": True,
                       "floats": {"ssm.norm_epsilon": 0.0, "metis.continuation_logit_limit": 0.05}},
    "metis16-q8": {"arch": "metis16", "dim": 64, "head_dim": 16, "passes": (2, 2, 32, 32, 32), "scan": (4, 128, 16, 8, 1), "sizes": [(4, 2, 64), (4, 0, 64)], "experts": (4, 2), "shared": 64, "narrow": 32,
                   "kind": GGMLQuantizationType.Q8_0, "own_output": True, "floats": {"ssm.norm_epsilon": 1e-6, "metis.continuation_logit_limit": 8.0}},
    "zaya1": {"arch": "zaya1", "kv": 2, "head_dim": 16, "experts": (5, 1), "delays": 24, "ints": {"ssm.conv_kernel": 2, "router_hidden_size": 24, "expert_feed_forward_length": 40}},
    "zaya1-wide": {"arch": "zaya1", "heads": 2, "kv": 2, "head_dim": 34, "experts": (3, 1), "delays": 37, "own_output": True, "layers": 4,
                   "ints": {"ssm.conv_kernel": 2, "router_hidden_size": 37, "expert_feed_forward_length": 54}, "floats": {"rope.freq_base": 1000000.0}},
    "zaya1-q8": {"arch": "zaya1", "dim": 64, "hidden": 96, "kv": 2, "head_dim": 32, "experts": (4, 1), "delays": 32, "kind": GGMLQuantizationType.Q8_0,
                 "ints": {"ssm.conv_kernel": 2, "router_hidden_size": 32, "expert_feed_forward_length": 64}},
    # Models that score options.
    "decision2": {"arch": "vllm-decision2", "head_dim": 16, "qk_norm": True, "head": 40},
    "decision2-odd": {"arch": "vllm-decision2", "heads": 1, "kv": 1, "head_dim": 16, "qk_norm": True, "head": 27, "own_output": True},
    "clef": {"arch": "clef", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (4, 40, 2, 2), "lists": {"rope.dimension_sections": [3, 2, 2, 0]},
             "ints": {"full_attention_interval": 3}, "head": (48, 64, 4, 2, 2)},
    "clef-odd": {"arch": "clef", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (4, 16, 4, 2), "own_output": True,
                 "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"full_attention_interval": 2}, "head": (30, 41, 1, 1, 3)},
    "clef-heads": {"arch": "clef", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (4, 16, 4, 2),
                   "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"full_attention_interval": 2}, "head": (54, 40, 3, 0, 1)},
    "qwen35-q8": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "dim": 64, "hidden": 96, "deltas": (4, 32, 4, 2), "lists": {"rope.dimension_sections": [3, 2, 2, 0]},
                  "ints": {"full_attention_interval": 2}, "kind": GGMLQuantizationType.Q8_0},
    "kimi-linear": {"arch": "kimi-linear", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (0, 32, 16), "kda": (4, 16), "own_output": True, "shared": 40,
                    "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 0, 80)], "floats": {"expert_weights_scale": 2.446},
                    "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}},
    "kimi-linear-fused": {"arch": "kimi-linear", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (0, 32, 16), "kda": (3, 40), "own_output": True, "shared": 80, "fused": True,
                          "sizes": [(4, 1, 80), (4, 0, 80), (4, 1, 80)],
                          "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 2, "leading_dense_block_count": 1, "expert_gating_func": 1}},
    "wavtokenizer-dec": {"arch": "wavtokenizer-dec", "voice": (6, 48, 8, 3, 54), "hidden": 80, "centers": True, "bools": SEES_BOTH},
    "wavtokenizer-dec-few": {"arch": "wavtokenizer-dec", "voice": (3, 40, 7, 1, 33), "hidden": 72, "centers": True, "bools": SEES_BOTH, "kernels": np.float32},
    "wavtokenizer-dec-q8": {"arch": "wavtokenizer-dec", "voice": (6, 64, 32, 2, 96), "dim": 32, "hidden": 128, "centers": True, "bools": SEES_BOTH, "kind": GGMLQuantizationType.Q8_0},
    "kimi-k3": {"arch": "kimi-k3", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (28, 32, 16), "kda": (4, 16), "own_output": True, "shared": 80, "doors": "values", "narrow": 36, "narrow_norm": True,
                "banks": 2, "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 0, 80), (4, 1, 80), (4, 0, 80)],
                "floats": {"expert_weights_scale": 2.4, "kda.gate_lower_bound": -5.0, "activation.situ_beta": 1.5, "activation.situ_linear_beta": 2.5},
                "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 2, "leading_dense_block_count": 1, "expert_gating_func": 2}},
    "kimi-k3-plain": {"arch": "kimi-k3", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (6, 2), "lead": 2, "leaning": ".bias", "squeeze": (0, 32, 16), "kda": (3, 12), "own_output": True,
                      "sizes": [(4, 1, 72), (4, 0, 72), (4, 0, 72), (4, 1, 72)], "floats": {"activation.situ_beta": 0.7, "activation.situ_linear_beta": 0.0}, "bools": {"expert_weights_norm": True},
                      "ints": {"expert_feed_forward_length": 36, "expert_shared_count": 0, "leading_dense_block_count": 2, "expert_gating_func": 1, "attn_res.block_size": 0}},
    "kimi-k3-q8": {"arch": "kimi-k3", "dim": 64, "kv": 1, "head_dim": 48, "turned": 16, "absorbed": True, "experts": (4, 2), "lead": 1, "leaning": ".bias", "squeeze": (32, 32, 32), "kda": (4, 32), "own_output": True, "shared": 64, "doors": "values", "narrow": 32,
                   "banks": 3, "sizes": [(4, 0, 96), (4, 1, 96), (4, 0, 96), (4, 1, 96)], "floats": {"kda.gate_lower_bound": -5.0, "activation.situ_beta": 2.0, "activation.situ_linear_beta": 2.0},
                   "ints": {"expert_feed_forward_length": 64, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}, "kind": GGMLQuantizationType.Q8_0},
    "kimi-k31": {"arch": "kimi-k31", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (28, 32, 16), "kda": (4, 16), "own_output": True, "shared": 40, "doors": "values", "narrow": 36, "narrow_norm": True,
                 "banks": 2, "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 1, 80), (4, 1, 80)], "indexer": (3, 20, 9, None),
                 "floats": {"kda.gate_lower_bound": -5.0, "activation.situ_beta": 1.5, "activation.situ_linear_beta": 2.5},
                 "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}},
    "kimi-k31-listed": {"arch": "kimi-k31", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (28, 32, 16), "kda": (4, 16), "own_output": True,
                        "banks": 3, "sizes": [(4, 1, 80), (4, 0, 80), (4, 1, 80), (4, 1, 80), (4, 0, 80)], "indexer": (1, 32, 5, [True, False, False, True, False]),
                        "floats": {"activation.situ_beta": 1.0, "activation.situ_linear_beta": 1.0, "attention.layer_norm_epsilon": 0.001},
                        "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}},
    # `hyper`: the number of streams.
    "hy_v4": {**HYPER, "hyper": 4, "layers": 5, "lead": 1, "leaning": ".bias", "indexer": (3, 20, 9, [True, False, True, True, False]),
              "floats": {**HYPER["floats"], "expert_weights_scale": 1.5, "swiglu_clamp_exp": 0.05}, "ints": {**HYPER["ints"], "leading_dense_block_count": 1}},
    "hy_v4-plain": {**HYPER, "hyper": 3, "dim": 51, "shared": 72, "bools": {"expert_weights_norm": True}, "floats": {**HYPER["floats"], "rope.scaling.factor": 8.0}, "strs": {"rope.scaling.type": "yarn"},
                    "ints": {**HYPER["ints"], "expert_shared_count": 2, "expert_gating_func": 1, "rope.scaling.original_context_length": 32}},
    "hy_v4-one": {**HYPER, "hyper": 1, "lead": 2, "indexer": (1, 64, 5, [True, False, True]), "ints": {**HYPER["ints"], "leading_dense_block_count": 2}},
    "xing4_0": {**XING, "layers": 4, "lead": 1, "extra": 1, "leaning": ".bias", "own_output": True, "bools": {"expert_weights_norm": True},
                "floats": {**XING["floats"], "expert_weights_scale": 1.5}, "ints": {**XING["ints"], "leading_dense_block_count": 1, "expert_gating_func": 2}},
    "xing4_0-yarn": {**XING, "dim": 51, "shared": 72, "joined": True, "floats": {**XING["floats"], "rope.scaling.factor": 40.0, "rope.scaling.yarn_log_multiplier": 0.0707}, "strs": {"rope.scaling.type": "yarn"},
                     "ints": {**XING["ints"], "expert_shared_count": 2, "hyper_connection.sinkhorn_iterations": 1, "rope.scaling.original_context_length": 32}},
    "xing4_0-q8": {**XING, "dim": 64, "head_dim": 48, "turned": 16, "squeeze": (32, 32, 32), "hidden": 96, "shared": 64, "lead": 1,
                   "ints": {**XING["ints"], "expert_feed_forward_length": 64, "leading_dense_block_count": 1}, "kind": GGMLQuantizationType.Q8_0},
    # `pool`: how many tokens the index finds together.
    "glm5-next": {**GLM, "indexer": (3, 20, 8, [False, True, False, False, False, True]), "pool": 4, "extra": 1, "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 1, 80)], "lead": 1,
                  "ints": {**GLM["ints"], "leading_dense_block_count": 1}, "floats": {**GLM["floats"], "kda.gate_lower_bound": -5.0, "swiglu_clamp_exp": 0.05, "expert_weights_scale": 1.5}},
    "glm5-next-plain": {**GLM, "kda": (3, 12), "indexer": (1, 33, 6, None), "pool": 3, "sizes": [(4, 1, 80), (4, 0, 80), (4, 1, 80)], "bools": {"expert_weights_norm": True},
                        "ints": {**GLM["ints"], "expert_gating_func": 1, "hyper_connection.sinkhorn_iterations": 1}, "floats": {**GLM["floats"], "attention.layer_norm_epsilon": 0.001, "swiglu_clamp_exp": 0.3, "swiglu_clamp_shexp": 0.02}},
    "glm5-next-blocks": {**GLM, "indexer": (2, 16, 4, None), "pool": 2, "sizes": [(4, 0, 80), (4, 1, 80)]},
    "glm5-next-q8": {**GLM, "dim": 64, "head_dim": 32, "squeeze": (32, 32, 32), "shared": 64, "kda": (4, 32), "indexer": (2, 32, 8, None), "pool": 4, "sizes": [(4, 0, 96), (4, 1, 96), (4, 1, 96)],
                     "ints": {**GLM["ints"], "expert_feed_forward_length": 64}, "kind": GGMLQuantizationType.Q8_0},
    "hy_v4-q8": {**HYPER, "hyper": 2, "dim": 64, "head_dim": 48, "turned": 16, "squeeze": (32, 32, 32), "hidden": 96, "shared": 64, "lead": 1, "indexer": (2, 32, 12, [True, False, False]),
                 "ints": {**HYPER["ints"], "expert_feed_forward_length": 64, "leading_dense_block_count": 1}, "kind": GGMLQuantizationType.Q8_0},
    "qwen4exp": {**QWEN4, "layers": 4, "compress": [0, 4, 0, 4], "hashes": (2, 3, 2, 3), "own_output": True},
    "qwen4exp-plain": {**QWEN4, "low": (2, 7), "dim": 51, "hidden": 108, "compress": [0, 0, 0], "ints": {"expert_feed_forward_length": 36, "expert_shared_feed_forward_length": 48}, "extra": 1, "floats": {"rope.freq_base": 5000000.0},
                       "lists": {"rope.dimension_sections": [4, 2, 2, 0], "attention.recurrent_layers": [False, True, True, False]}, "hashes": (1, 4, 1, 2)},
    "qwen4exp-joint": {**QWEN4, "low": (3, 16), "layers": 4, "joint": True, "joined": True, "compress": 2, "indexer": (2, 20, 6, None), "deltas": (6, 12, 8, 2), "hashes": (0, 2, 4, 4), "flat": True,
                       "image": 7},
    "qwen4exp-q8": {**QWEN4, "dim": 64, "hidden": 96, "shared": 64, "low": (2, 32), "deltas": (4, 32, 4, 2), "joint": True, "compress": 3, "indexer": (2, 32, 6, None), "hashes": (0, 3, 1, 2),
                    "ints": {**QWEN4["ints"], "expert_feed_forward_length": 64, "expert_shared_feed_forward_length": 64}, "kind": GGMLQuantizationType.Q8_0},
    # `ink`: tokens that a convolution reads, numbers for each distance, distances, layers that add to one sum, rows without a token, and a loop's
    # first layer, end, passes and the size of its gates.
    "deepseek4": pressed(layers=4, press=(20, 2, 6, 3, 64, [4, 0, 128, 4])),
    "deepseek4-yarn": pressed({"hash_layer_count": 2, "rope.dimension_count": 32, "rope.scaling.original_context_length": 32, "nextn_predict_layers": 1}, {"rope.scaling.factor": 8.0, "swiglu_clamp_shexp": 0.4},
                               strs={"rope.scaling.type": "yarn"}, heads=2, head_dim=32, layers=3, press=(17, 1, 9, 1, 64, [0, 4, 4])),
    "deepseek4-plain": pressed({"hash_layer_count": 0, "hyper_connection.sinkhorn_iterations": 1}, bools={"expert_weights_norm": False}, dim=51, heads=3, layers=2, press=(21, 3, 5, 2, 128, [128, 4])),
    "deepseek4-q8": pressed({"expert_feed_forward_length": 64, "expert_shared_count": 1, "rope.dimension_count": 32}, dim=64, head_dim=32, shared=64, layers=2, press=(32, 4, 32, 2, 64, [4, 128]), kind=GGMLQuantizationType.Q8_0),
    "deepseek41": pressed({"attention.indexer.candidate_top_k_blocks": 3, "attention.indexer.candidate_block_size": 5, "attention.indexer.top_k": 9},
                          arch="deepseek41", layers=5, press=(20, 2, 6, 3, 24, [0, 2, 2, 2, 2]), newer=([1, 3], [1, 3, 4], 3, 2, 10, [0, 3]), source=1),
    "deepseek41-alike": pressed({"rope.dimension_count": 64, "rope.scaling.original_context_length": 32}, {"rope.scaling.factor": 4.0}, strs={"rope.scaling.type": "yarn"},
                                arch="deepseek41", heads=2, head_dim=64, layers=4, press=(18, 1, 7, 2, 64, [1, 1, 2, 2]), newer=([0, 2], [0, 2, 3], 0, 0, 0, [])),
    "deepseek41-one": pressed({}, {"swiglu_clamp_exp": 0.0}, arch="deepseek41", experts=(4, 1), layers=3, press=(20, 4, 4, 1, 16, [1, 0, 1]), newer=([0], [0, 2], 5, 1, 7, [1])),
    "deepseek41-q8": pressed({"expert_feed_forward_length": 64, "expert_shared_count": 1, "attention.indexer.candidate_top_k_blocks": 2,
                              "attention.indexer.candidate_block_size": 8}, arch="deepseek41", dim=64, head_dim=32, shared=64, layers=2, press=(32, 2, 32, 2, 32, [2, 2]),
                             newer=([0], [0, 1], 2, 2, 32, [0, 1]), source=0, kind=GGMLQuantizationType.Q8_0),
    "inkling2": {**INKLING, "sizes": [(4, 2, 40), (4, 4, 36), (4, 1, 40), (2, 2, 40), (4, 2, 40)], "window_dim": 16, "windows": [True, False, True, True, False], "ink": (4, 16, 40, 2, 24, None),
                 "leaning": ".bias", "floats": {**INKLING["floats"], "expert_weights_scale": 1.5}},
    "inkling2-few": {**INKLING, "dim": 51, "head_dim": 18, "sizes": [(3, 3, 33), (3, 1, 35), (3, 3, 33), (3, 1, 31), (3, 3, 33)], "windows": [False, True, False, False, True], "ink": (3, 6, 11, 1, 0, None), "experts": (5, [2, 1, 3, 2, 5]),
                     "floats": {**INKLING["floats"], "attention.qk_clip": 1.5, "attention.relative_clip": 0.8, "final_logit_softcapping": 3.0, "attention.log_scale_alpha": 0.4}, "ints": {"attention.sliding_window": 8, "attention.log_scale_floor": 3}},
    "inkling2-q8": {**INKLING, "dim": 64, "head_dim": 32, "sizes": [(4, 2, 64), (4, 2, 64), (4, 4, 64), (4, 2, 64)], "windows": [True, False, False, True], "ink": (9, 32, 15, 1, 8, None), "kind": GGMLQuantizationType.Q8_0},
    "inkling2-loop": {**INKLING, "arch": "inkling2_loop", "sizes": [(4, 2, 40), (4, 4, 36), (4, 1, 40), (2, 2, 40), (4, 2, 40), (4, 2, 40)], "windows": [True, False, True, False, False, True],
                      "ink": (4, 16, 40, 2, 24, (2, 4, 3, 10))},
    "inkling2-loop-long": {**INKLING, "arch": "inkling2_loop", "sizes": [(4, 2, 40)] * 6, "windows": [False, True, False, True, True, False], "ink": (5, 8, 19, 1, 5, (1, 6, 2, 7))},
    "inkling2-loop-once": {**INKLING, "arch": "inkling2_loop", "sizes": [(4, 2, 40)] * 3, "windows": [False, True, False], "ink": (2, 8, 19, 1, 0, (1, 3, 1, 7)), "bools": {"loop.varying": True}},
    "bailingmoe3": {"arch": "bailingmoe3", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (28, 32, 16), "kda": (4, 16), "shared": 56, "doors": "heads",
                    "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 1, 80)], "floats": {"expert_weights_scale": 2.5, "kda.gate_lower_bound": -8.0},
                    "bools": {"expert_weights_norm": True},
                    "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 56, "expert_shared_count": 1, "leading_dense_block_count": 1,
                             "expert_gating_func": 2}},
    "bailingmoe3-parts": {"arch": "bailingmoe3", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (0, 32, 16), "kda": (4, 12), "own_output": True, "shared": 40, "doors": "heads",
                          "sizes": [(4, 1, 80), (4, 0, 80), (4, 1, 80)], "floats": {"kda.gate_lower_bound": -3.0},
                          "lists": {"rope.dimension_sections": [2, 1, 1, 0], "swiglu_clamp_exp": [0.0, 0.7, 0.0], "swiglu_clamp_shexp": [0.0, 0.0, 0.6]},
                          "ints": {"expert_feed_forward_length": 40, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}},
    # Their last layers guess what comes after the next token. See `draft-suite`.
    "glm4moe-ahead": {"arch": "glm4moe", "dim": 64, "head_dim": 16, "hidden": 96, "own_output": True, "experts": (8, 3), "shared": 64, "lead": 1, "extra": 1, "own_ends": True, "leaning": ".bias",
                      "pre": ["attn_norm", "post_attention_norm"], "bools": {"expert_weights_norm": True},
                      "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 64, "expert_shared_count": 1}, "kind": GGMLQuantizationType.Q8_0},
    "hy_v3-ahead": {"arch": "hy_v3", "head_dim": 16, "own_output": True, "qk_norm": True, "experts": (8, 3), "shared": 36, "lead": 1, "extra": 3,
                    "bools": {"expert_weights_norm": True}, "ints": {"expert_feed_forward_length": 36}},
    "deepseek2-ahead": {"arch": "deepseek2", "kv": 1, "head_dim": 24, "turned": 8, "squeeze": (28, 32, 16), "absorbed": True, "experts": (8, 3), "shared": 36, "lead": 1, "extra": 1,
                        "leaning": ".bias", "bools": {"expert_weights_norm": True}, "floats": {"expert_weights_scale": 1.8},
                        "ints": {"leading_dense_block_count": 1, "expert_feed_forward_length": 36, "expert_shared_count": 1, "expert_gating_func": 2}},
    "mimo2-ahead": {"arch": "mimo2", "head_dim": 16, "value_dim": 12, "own_output": True, "fused": True, "layers": 4, "extra": 2, "sinks": "only",
                    "windows": [False, True, True, False, True, True], "ints": {"attention.sliding_window": 7, "expert_feed_forward_length": 36},
                    "floats": {"attention.value_scale": 0.612, "rope.freq_base": 5000000.0}},
    "qwen35-ahead": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (4, 40, 2, 2), "layers": 4, "extra": 1,
                     "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"full_attention_interval": 2}},
    "qwen35-ahead-folded": {"arch": "qwen35", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "deltas": (4, 40, 4, 2), "layers": 4, "extra": 1, "folded": (16, True, True),
                            "lists": {"rope.dimension_sections": [3, 2, 2, 0]}, "ints": {"full_attention_interval": 2}},
    "qwen35moe-ahead": {"arch": "qwen35moe", "head_dim": 16, "qk_norm": True, "pre": ["attn_norm"], "post": ["post_attention_norm"], "experts": (8, 3), "shared": 48, "deltas": (4, 16, 8, 8), "layers": 4,
                        "extra": 1, "own_ends": True, "lists": {"rope.dimension_sections": [3, 2, 2, 0]},
                        "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 48, "full_attention_interval": 2}},
    "deepseek4-ahead": pressed(layers=4, press=(20, 2, 6, 3, 64, [4, 0, 128, 4]), extra=1),
    "qwen4exp-ahead": {**QWEN4, "layers": 4, "compress": [0, 4, 0, 4], "compress_ahead": 4, "hashes": (2, 3, 2, 3), "own_output": True, "extra": 1,
                       "lists": {**QWEN4["lists"], "attention.recurrent_layers": [True, False, True, False, False]}},
    "bailingmoe3-ahead": {"arch": "bailingmoe3", "kv": 1, "head_dim": 24, "turned": 8, "absorbed": True, "experts": (8, 3), "lead": 1, "leaning": ".bias", "squeeze": (28, 32, 16), "kda": (4, 16),
                          "shared": 56, "doors": "heads", "sizes": [(4, 0, 80), (4, 1, 80), (4, 0, 80), (4, 1, 80)], "extra": 1,
                          "floats": {"expert_weights_scale": 2.5, "kda.gate_lower_bound": -8.0}, "bools": {"expert_weights_norm": True},
                          "lists": {"swiglu_clamp_exp": [0.0, 0.7, 0.0, 0.0, 0.5], "swiglu_clamp_shexp": [0.0, 0.0, 0.6, 0.0, 0.4]},
                          "ints": {"expert_feed_forward_length": 40, "expert_shared_feed_forward_length": 56, "expert_shared_count": 1, "leading_dense_block_count": 1, "expert_gating_func": 2}},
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
    # Puzzle: every layer has experts of its own number and size, and a token goes through its own number of them.
    "nemotron-h-puzzle": {"arch": "nemotron_h_moe", "scan": (4, 96, 16, 8, 1), "sizes": [(4, 0, 0), (4, 0, 36), (4, 2, 0), (4, 0, 52), (4, 0, 20), (4, 2, 0)], "pre": ["attn_norm"],
                          "gate": False, "experts": (8, [0, 3, 0, 1, 4, 0]), "crowds": [0, (8, 36), 0, (5, 52), (6, 20), 0], "shared": 70, "leaning": ".bias", "narrow": 24, "own_output": True,
                          "lists": {"expert_feed_forward_length": [0, 36, 0, 52, 20, 0]}, "ints": {"expert_shared_feed_forward_length": 70, "moe_latent_size": 24, "expert_shared_count": 1},
                          "floats": {"attention.layer_norm_epsilon": 1e-5, "expert_weights_scale": 2.5}, "bools": {"expert_weights_norm": True}},
    # The same without a list of sizes, so they come from the networks' sizes.
    "nemotron-h-uneven": {"arch": "nemotron_h_moe", "scan": (4, 96, 16, 8, 1), "sizes": [(4, 0, 72), (4, 0, 0), (4, 0, 80), (4, 2, 0)], "pre": ["attn_norm"],
                          "gate": False, "experts": (8, [2, 0, 4, 0]), "crowds": [(8, 36), 0, (7, 20), 0], "shared": 70, "leaning": ".bias",
                          "ints": {"expert_shared_feed_forward_length": 70, "expert_shared_count": 1}, "floats": {"attention.layer_norm_epsilon": 1e-5, "expert_weights_scale": 1.5}},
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
    **{f"words-{kind}": {"arch": "llama", "vocab": 1500, "words": kind} for kind in (
        "gemma4", "sarvam-moe", "domyn-small", "mmbert", "whitespace", "whitespace-lower", "soprano", "kimi-k2", "nemotron-3.5-embed", "first",
        "gpt-oss")},
    "words-hybriddna": {"arch": "llama", "vocab": 6500, "words": "hybriddna"},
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
    "IQ1_M F16 BF16 TQ1_0 TQ2_0 MXFP4 NVFP4 Q1_0 Q2_0 F8_E4M3".split()

# What the names of weights that may have a scale end with.
SCALED = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_down", "ffn_up", "ffn_gate_shexp", "ffn_down_shexp", "ffn_up_shexp",
          "ffn_gate_exps", "ffn_down_exps", "ffn_up_exps", "output")
# The same for weights that may be turned.
FOLDED = (*SCALED, "attn_qkv", "attn_gate", "ssm_out")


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


def make_pairs(kind: str, count: int) -> tuple[list[bytes], list[int], list[str]]:
    """A random vocabulary that joins pairs of tokens: texts, types and merges."""
    rng = random.Random(count + len(kind))
    by_bytes = kind not in ("gemma4", "sarvam-moe", "domyn-small", "mmbert", "whitespace", "whitespace-lower", "soprano")
    escapes = kind in ("gemma4", "sarvam-moe", "domyn-small", "mmbert")
    common = "abehtinouprsdl  \n\n01239.,'<|>[]_-\u00e9\u3042\u65e5\u672c\u4f60\u597d\U0001f600\u0301\u200c\u2581ABOTSH\r\t"
    plain = {b: chr(b) for b in [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]}
    spelled = {b: plain.get(b) or chr(256 + sorted(set(range(256)) - set(plain)).index(b)) for b in range(256)}

    def spell(text: str) -> str:
        return "".join(spelled[b] for b in text.encode()) if by_bytes else text.replace(" ", "\u2581") if escapes else text

    texts = ["<unk>", "<s>", "<|im_end|>", "<pad>", "</s>", "<mask>"]
    types = [2, 3, 3, 3, 3, 4]
    if kind == "gpt-oss":
        texts += ["<|end|>", "<|return|>", "<|call|>", "<|start|>", "<|channel|>", "<|message|>", "<|constrain|>"]
        types += [3] * 7
    if kind == "gemma4":
        texts += ["<|tool_response>", "<eos>", "<turn|>"]
        types += [3] * 3
    if by_bytes:
        texts += [spelled[b] for b in range(256)]
        types += [1] * 256
    else:
        # Some vocabularies lack tokens for a few bytes.
        texts += [f"<0x{b:02X}>" for b in range(256) if kind == "gemma4" or b % 11]
        types += [6] * (len(texts) - len(types))
        texts += [t for t in dict.fromkeys(spell(c) for c in common) if t not in texts]
        types += [1] * (len(texts) - len(types))
    if kind == "hybriddna":
        texts += ["<dna>", "</dna>", "<oov>"] + ["".join(p) + "\ue000" for p in itertools.product("ACGT", repeat=6)]
        texts += ["".join(p) + "N" * (6 - n) + "\ue000" for n in range(1, 6) for p in itertools.product("ACGT", repeat=n)]
        types += [1] * (len(texts) - len(types))
    parts = [spell(c) for c in common] if not by_bytes else [spelled[b] for c in common for b in c.encode()]
    known, merges = set(texts), []
    for whole in ("\n\n", "\n\n\n") if escapes else ():
        texts.append(whole)
        types.append(1)
        known.add(whole)
    while len(texts) < count:
        # One without line ends inside, as those never meet anything else.
        a, b = rng.choice(parts), rng.choice(parts)
        if a + b in known or len(a + b) > 12 or "\n" in a + b or " " in a + b and (len(a) == len(b) == 1 or a.startswith(" ") or b.startswith(" ")):
            continue
        known.add(a + b)
        parts.append(a + b)
        texts.append(a + b)
        types.append(1)
        merges.append(f"{a} {b}")
    order = list(range(len(merges)))
    rng.shuffle(order)
    return [t.encode() for t in texts], types, [merges[i] for i in order]


def add_talk(m: dict, tensor, norm, plain, rng) -> None:
    """T5's stacks: one reads a text and the other, if there is one, writes about it."""
    dim, inner, s = m["dim"], m["heads"] * m["head_dim"], m["dim"] ** -0.5
    for side, count in m["talk"].items():
        norm(f"{side}.output_norm", dim)
        for i in range(count):
            b = f"{side}.blk.{i}."
            if i == 0 or m.get("each_near"):
                plain(f"{b}attn_rel_b.weight", rng.standard_normal((m["ints"]["attention.relative_buckets_count"], m["heads"])) * 0.7)
            for name in ("attn", "cross_attn")[: 2 if side == "dec" else 1]:
                norm(f"{b}{name}_norm", dim)
                for key in "qkv":
                    tensor(f"{b}{name}_{key}.weight", inner, dim, scale=s)
                tensor(f"{b}{name}_o.weight", dim, inner, scale=s)
            norm(f"{b}ffn_norm", dim)
            for key in ("ffn_gate", "ffn_up") if m.get("talk_gated", True) else ("ffn_up",):
                tensor(f"{b}{key}.weight", m["hidden"], dim, scale=s)
            tensor(f"{b}ffn_down.weight", dim, m["hidden"], scale=s)


def add_head(m: dict, tensor, norm, w, rng) -> None:
    """What scores options in the models that answer questions."""
    dim, s = m["dim"], m["dim"] ** -0.5

    def level(key: str, size: int) -> None:
        norm(key, size)
        tensor(f"{key}.bias", size, scale=0.1)

    def mapping(key: str, rows: int, cols: int) -> None:
        tensor(f"{key}.weight", rows, cols, scale=cols**-0.5)
        w.add_tensor(f"{key}.bias", (rng.standard_normal(rows) * 0.1).astype(np.float32))

    w.add_layer_norm_eps(1e-5)
    if m["arch"] == "vllm-decision2":
        wide = m["head"]
        level("decision.option_norm", dim)
        level("decision.query_norm", dim)
        for key in ("key", "query", "query_mlp"):
            tensor(f"decision.{key}.weight", wide, dim, scale=s)
        mapping("decision.option_mlp", wide, dim)
        tensor("decision.scorer_out.weight", 1, wide)
        return
    wide, hidden, heads, reading, joint = m["head"]
    for key, value in {"routing_block_count": reading, "block_count": joint, "head_count": heads}.items():
        w.add_uint32(f"{m['arch']}.decision.{key}", value)
    for i in range(reading + joint):
        b = f"dec.blk.{i}."
        level(f"{b}cross_attn_norm_kv" if i < reading else f"{b}attn_norm", wide)
        level(f"{b}cross_attn_norm", wide)
        level(f"{b}ffn_norm", wide)
        for name in ("cross_attn",) if i < reading else ("attn", "cross_attn"):
            for key in "qkvo":
                mapping(f"{b}{name}_{key}", wide, wide)
        mapping(f"{b}ffn_up", hidden, wide)
        mapping(f"{b}ffn_down", wide, hidden)
    level("decision.hidden_norm", dim)
    for key in ("option_summary_norm", "field_norm", "option_norm"):
        level(f"decision.{key}", wide)
    for key in ("memory", "question", "option_question", "global", "option_context", "option_lexical"):
        tensor(f"decision.proj_{key}.weight", wide, dim, scale=s)
    tensor("decision.scales", 3, offset=1.0)
    w.add_tensor("token_types.weight", (rng.standard_normal((3, wide)) * 0.5).astype(np.float32))
    mapping("decision.scorer", wide, 4 * wide)
    mapping("decision.scorer_out", 1, wide)


def add_passes(m: dict, tensor, plain, rng) -> None:
    """What all layers of a Metis share."""
    dim, (count, streams, memory, route, _) = m["dim"], m["passes"]
    attends = sum(kv != 0 for _, kv, _ in m["sizes"])
    plain("stream_embd.weight", rng.standard_normal((dim, streams)) * 0.2)
    for key, rows, cols in (("state_write", memory, dim), ("meta_write", memory, route + 3), ("query", memory, dim), ("key", memory, memory), ("value", memory, memory),
                            ("out", dim, memory), ("route_state", route, dim), ("route_retr", route, dim), ("route_diff", route, dim), ("route_hist", route, route)):
        # Only sizes that blocks fit in can be quantized.
        (tensor if cols % 32 == 0 else plain_of(plain, rng))(f"depth_mem_{key}.weight", rows, cols, scale=cols**-0.5)
    for key, size in (("query", memory), ("key", memory), ("value", memory), ("out", dim), ("route", route), ("stream_gate", streams)):
        plain(f"depth_mem_{key}.bias", rng.standard_normal(size) * 0.1)
    plain("depth_mem_entry_bias.weight", rng.standard_normal((count * (attends + 1), memory)) * 0.3)
    plain("depth_mem_stream_gate.weight", rng.standard_normal((streams, dim)) * dim**-0.5)
    for key, cols in (("state", dim), ("retr", dim), ("diff", dim), ("route", route)):
        plain(f"cont_hidden_{key}.weight", rng.standard_normal((route, cols)) * cols**-0.5)
    plain("cont_hidden.bias", rng.standard_normal(route) * 0.1)
    plain("cont_output.weight", rng.standard_normal((1, route)))
    plain("cont_output.bias", rng.standard_normal(1) * 0.1)


def plain_of(plain, rng):
    return lambda key, *shape, scale: plain(key, rng.standard_normal(shape) * scale)


def add_passing(m: dict, i: int, b: str, tensor, plain, rng) -> None:
    """What only a layer of Metis has."""
    dim, (count, streams, _, route, rank), (heads, kv, hidden) = m["dim"], m["passes"], m["sizes"][i]
    (experts, _), short, rows = m["experts"], m["narrow"], m["head_dim"] * (heads + 2 * kv)
    for part in ("attn", "ffn"):
        plain(f"{b}hc_{part}_mix.weight", np.eye(streams) + rng.standard_normal((count, streams, streams)) * 0.2)
        plain(f"{b}hc_{part}_read.weight", 1 / streams + rng.standard_normal((count, streams)) * 0.2)
        plain(f"{b}hc_{part}_write.weight", 1 + rng.standard_normal((count, streams)) * 0.2)
    if kv:
        tensor(f"{b}attn_qkv.weight", rows, dim, scale=dim**-0.5)
        tensor(f"{b}attn_output.weight", dim, heads * m["head_dim"], scale=dim**-0.5)
        tensor(f"{b}attn_pass_lora_down.weight", rank, dim, scale=dim**-0.5)
        tensor(f"{b}attn_pass_lora_up.weight", rows, rank, scale=rank**-0.5)
        plain(f"{b}attn_pass_gate.weight", rng.standard_normal(count) * 0.5)
    tensor(f"{b}ffn_latent_down.weight", short, dim, scale=dim**-0.5)
    tensor(f"{b}ffn_latent_up.weight", dim, short, scale=short**-0.5)
    tensor(f"{b}ffn_gate_inp.weight", experts, short + route, scale=short**-0.5)
    plain(f"{b}ffn_gate_inp.bias", rng.standard_normal(experts) * 0.3)
    plain(f"{b}exp_probs_b.bias", rng.standard_normal(experts) * 0.1)
    plain(f"{b}ffn_exp_embd.weight", rng.standard_normal((experts, route)))
    plain(f"{b}ffn_gate_up_exps.weight", rng.standard_normal((experts, 2 * hidden, short)) * short**-0.5)
    plain(f"{b}ffn_down_exps.weight", rng.standard_normal((experts, short, hidden)) * hidden**-0.5)
    for key in ("gate", "up"):
        tensor(f"{b}ffn_{key}_shexp.weight", m["shared"], short, scale=short**-0.5)
    tensor(f"{b}ffn_down_shexp.weight", short, m["shared"], scale=m["shared"]**-0.5)


def add_delays(m: dict, i: int, b: str, tensor, norm, plain, rng) -> None:
    """A layer of ZAYA1. `delays` is the size of its router's vectors."""
    dim, heads, kv, size, wide, s = m["dim"], m["heads"], m["kv"], m["head_dim"], m["delays"], m["dim"] ** -0.5
    parts, (experts, _), hidden = heads + kv, m["experts"], m["ints"]["expert_feed_forward_length"]
    norm(f"{b}attn_norm", dim)
    for key, count in (("q", heads), ("k", kv), ("v", kv)):
        tensor(f"{b}attn_{key}.weight", count * size, dim, scale=s)
    plain(f"{b}ssm_conv1d.weight", rng.standard_normal((parts * size, 2)) * 0.7)
    plain(f"{b}ssm_conv1d.bias", rng.standard_normal(parts * size) * 0.1)
    plain(f"{b}cca_conv_grp.weight", rng.standard_normal((2, parts, size, size)) * size**-0.5)
    plain(f"{b}cca_conv_grp.bias", rng.standard_normal(parts * size) * 0.1)
    plain(f"{b}cca_temp.weight", 1 + rng.standard_normal(kv) * 0.2)
    tensor(f"{b}attn_output.weight", dim, heads * size, scale=s)
    norm(f"{b}ffn_norm", dim)
    for part in ("attn", "ffn"):
        norm(f"{b}{part}_res_scale_hs", dim)
        norm(f"{b}{part}_resid_scale", dim)
        plain(f"{b}{part}_resid_scale.bias", rng.standard_normal(dim) * 0.05)
    tensor(f"{b}ffn_gate_inp.weight", wide, dim, scale=s)
    plain(f"{b}ffn_gate_inp.bias", rng.standard_normal(wide) * 0.1)
    if i:
        norm(f"{b}ffn_router_eda", wide)
    norm(f"{b}ffn_router_norm", wide)
    for key in ("fc1", "fc2"):
        tensor(f"{b}ffn_router_{key}.weight", wide, wide, scale=wide**-0.5)
        plain(f"{b}ffn_router_{key}.bias", rng.standard_normal(wide) * 0.1)
    tensor(f"{b}ffn_router_out.weight", experts + 1, wide, scale=2 * wide**-0.5)
    plain(f"{b}exp_probs_b.bias", rng.standard_normal(experts + 1) * 0.1)
    plain(f"{b}ffn_gate_up_exps.weight", rng.standard_normal((experts, 2 * hidden, dim)) * s)
    plain(f"{b}ffn_down_exps.weight", rng.standard_normal((experts, dim, hidden)) * s)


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
    if "low" not in m:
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


def add_last_words(m: dict, w: GGUFWriter, words: int, tensor, plain, rng) -> None:
    """The keys for the streams of a Qwen 4, what mixes them in the end, and the vectors that one layer finds by hashes."""
    arch, dim, (count, low) = m["arch"], m["dim"], m["low"]
    w.add_uint32(f"{arch}.hyper_connection.count", count)
    w.add_uint32(f"{arch}.hyper_connection.low_rank", low)
    every = m["compress"]
    if isinstance(every, list):
        w.add_array(f"{arch}.attention.compress_ratios", every + [m.get("compress_ahead", 0)] * m.get("extra", 0))
    else:
        w.add_uint32(f"{arch}.attention.compress_ratios", every)
    add_low(m, "output_hc", False, tensor, plain, rng)
    layer, longest, each, kernel = m["hashes"]
    columns = (longest - 1) * each
    counts = [int(v) for v in rng.integers(20, 90, columns)]
    w.add_ple_layers([layer])
    w.add_ple_ngram_size(longest)
    w.add_ple_heads_per_ngram(each)
    w.add_uint32(f"{arch}.embedding_length_per_layer_input", dim // columns)
    w.add_uint32(f"{arch}.ple.conv_kernel", kernel)
    w.add_uint32(f"{arch}.ple.eos_token_id", 13)
    if "image" in m:
        w.add_uint32(f"{arch}.ple.image_token_id", m["image"])
    w.add_ple_layer_multipliers([int(v) * 2 + 1 for v in rng.integers(0, 2**63 - 1, longest)])
    w.add_ple_head_offsets([sum(counts[:i]) for i in range(columns)])
    w.add_ple_head_vocab_sizes(counts)
    kind, table = m.get("kind"), rng.standard_normal((sum(counts) + 3, dim // columns)).astype(np.float32)
    w.add_tensor("per_layer_token_embd.weight", quantize(kind, table) if kind else table, raw_dtype=kind)
    if m.get("flat"):
        plain("per_layer_token_embd.scale", np.array([0.7]))
    b = f"blk.{layer}.ple_"
    tensor(f"{b}key.weight", count * dim, dim, scale=dim**-0.5)
    tensor(f"{b}value.weight", dim, dim, scale=dim**-0.5)
    for part in ("key", "query", "conv"):
        plain(f"{b}norm_{part}.weight", gammas(m, rng))
    plain(f"{b}conv1d.weight", rng.standard_normal((count * dim, kernel)) * 0.5)


def gammas(m: dict, rng) -> np.ndarray:
    """The weights of a norm for every stream."""
    count, dim = m["low"][0], m["dim"]
    return rng.standard_normal(count * dim if m.get("flat") else (count, dim)) * 0.2 + 1


def add_low(m: dict, name: str, writes: bool, tensor, plain, rng) -> None:
    """What mixes the streams of a Qwen 4 for one part of a layer."""
    dim, (count, low) = m["dim"], m["low"]
    s = (count * dim) ** -0.5
    plain(f"{name}_norm.weight", gammas(m, rng))
    tensor(f"{name}_up.weight", count * dim, low, scale=2 * low**-0.5)
    if writes and m.get("joint"):
        tensor(f"{name}_down_inject.weight", low + count, count * dim, scale=3 * s)
        return
    tensor(f"{name}_down.weight", low, count * dim, scale=3 * s)
    if writes:
        tensor(f"{name}_inject.weight", count, count * dim, scale=3 * s)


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
    third, flat = m["arch"].startswith("kimi-k3"), m["arch"] == "glm5-next"
    for part in "f" if third else "fg":
        if third or flat or m["arch"] == "kimi-linear":
            tensor(f"{b}ssm_{part}_a.weight", size, dim, scale=s)
            tensor(f"{b}ssm_{part}_b.weight", values, size, scale=size**-0.5)
        else:
            tensor(f"{b}ssm_{part}_a.weight", values, dim, scale=s)
    if third:
        tensor(f"{b}ssm_g.weight", values, dim, scale=s)
    tensor(f"{b}ssm_beta.weight", heads, dim, scale=s)
    tensor(f"{b}ssm_dt.bias", values, scale=1.5, offset=-2.0)
    plain(f"{b}ssm_a", (1 if m["arch"] == "bailingmoe3" else -1) * np.exp(rng.standard_normal(heads if third or flat else (heads, 1))))
    norm(f"{b}ssm_norm", size)
    tensor(f"{b}attn_output.weight", dim, values, scale=values**-0.5)


def add_hashes(m: dict, w: GGUFWriter, words: int, rng) -> None:
    """The keys of a DeepSeek 4, and the vectors that 4.1 finds by hashes."""
    arch, dim = m["arch"], m["dim"]
    rank, groups, short, count, size, ratios = m["press"]
    for key, value in {"attention.q_lora_rank": rank, "attention.output_group_count": groups, "attention.output_lora_rank": short, "attention.indexer.head_count": count,
                       "attention.indexer.key_length": size}.items():
        w.add_uint32(f"{arch}.{key}", value)
    w.add_array(f"{arch}.attention.compress_ratios", ratios + [0])
    if "newer" not in m:
        for key, shape in {"fn": (4, 4 * dim), "base": (4,), "scale": (1,)}.items():
            w.add_tensor(f"output_hc_{key}.weight", (rng.standard_normal(shape) * (0.3 * dim**-0.5 if key == "fn" else 1) + (key == "scale")).astype(np.float32))
        return
    makes, finds, longest, each, wide, layers = m["newer"]
    w.add_array(f"{arch}.attention.kv_source_layers", makes)
    w.add_array(f"{arch}.attention.indexer.source_layers", finds)
    if "source" in m:
        w.add_int32(f"{arch}.attention.indexer.candidate_source_layer", m["source"])
    if not layers:
        return
    columns = (longest - 1) * each * len(layers)
    counts = [int(v) for v in rng.integers(20, 90, columns)]
    w.add_ple_layers(layers)
    w.add_ple_ngram_size(longest)
    w.add_ple_heads_per_ngram(each)
    w.add_uint32(f"{arch}.embedding_length_per_layer_input", wide)
    w.add_ple_layer_multipliers([int(v) * 2 + 1 for v in rng.integers(0, 2**63 - 1, longest * len(layers))])
    w.add_ple_head_offsets([sum(counts[:i]) for i in range(columns)])
    w.add_ple_head_vocab_sizes(counts)
    w.add_uint32(f"{arch}.engram.pad_token_id", 2)
    # Some tokens are the same to it, and some end what it looks at.
    w.add_engram_token_map([-1 if v % 31 == 3 else v % 400 for v in range(words)])
    table = rng.standard_normal((sum(counts) + 3, wide)).astype(np.float32)
    kind = m.get("kind")
    w.add_tensor("per_layer_token_embd.weight", quantize(kind, table) if kind else table, raw_dtype=kind)


def add_press(m: dict, i: int, b: str, words: int, tensor, norm, plain, rng) -> None:
    """A layer of a DeepSeek 4 or 4.1."""
    dim, heads, hd, hidden, shared = m["dim"], m["heads"], m["head_dim"], m["ints"]["expert_feed_forward_length"], m["shared"]
    rank, groups, short, count, size, ratios = m["press"]
    (experts, used), s, ratio = m["experts"], dim**-0.5, (ratios + [0])[i]
    newer = m.get("newer")
    for key, length in {"attn_norm": dim, "ffn_norm": dim, "attn_q_a_norm": rank, "attn_kv_a_norm": hd}.items():
        norm(f"{b}{key}", length)
    plain(f"{b}attn_sinks.weight", rng.standard_normal(heads))
    for key, rows, cols in (("attn_q_a", rank, dim), ("attn_q_b", heads * hd, rank), ("attn_kv", hd, dim), ("attn_output_a", short * groups, heads * hd // groups),
                            ("attn_output_b", dim, short * groups), ("ffn_gate_inp", experts, dim), ("ffn_gate_shexp", shared, dim), ("ffn_up_shexp", shared, dim),
                            ("ffn_down_shexp", dim, shared)):
        tensor(f"{b}{key}.weight", rows, cols, scale=1.5 * cols**-0.5)
    for part in ("attn", "ffn"):
        tensor(f"{b}hc_{part}_fn.weight", 24, 4 * dim, scale=0.5 * s)
        plain(f"{b}hc_{part}_base.weight", rng.standard_normal(24))
        plain(f"{b}hc_{part}_scale.weight", 1 + rng.standard_normal(3) * 0.3)
    if newer:
        if i in newer[0]:
            tensor(f"{b}attn_compressor_kv.weight", hd, dim, scale=s)
            if ratio > 1:
                tensor(f"{b}attn_compressor_gate.weight", hd, dim, scale=s)
            norm(f"{b}attn_compressor_norm", hd)
            tensor(f"{b}indexer.attn_k.weight", size, hd, scale=hd**-0.5)
            norm(f"{b}indexer.k_norm", size)
        if i in newer[5]:
            tensor(f"{b}engram_kv.weight", 5 * dim, (newer[2] - 1) * newer[3] * newer[4], scale=0.2)
            plain(f"{b}engram_gate.weight", rng.standard_normal((4, dim)))
    elif ratio:
        for key, wide in {"attn_compressor": hd, **({"indexer_compressor": size} if ratio == 4 else {})}.items():
            for part in ("kv", "gate"):
                tensor(f"{b}{key}_{part}.weight", wide * (2 if ratio == 4 else 1), dim, scale=s)
            plain(f"{b}{key}_ape.weight", rng.standard_normal((ratio, wide * (2 if ratio == 4 else 1))) * 0.5)
            norm(f"{b}{key}_norm", wide)
    if i in newer[1] if newer else ratio == 4:
        tensor(f"{b}indexer.attn_q_b.weight", count * size, rank, scale=rank**-0.5)
        tensor(f"{b}indexer.proj.weight", count, dim, scale=s)
    if i < m["ints"]["hash_layer_count"] and not newer:
        plain(f"{b}ffn_gate_tid2eid.weight", np.stack([rng.permutation(experts)[:used] for _ in range(words)]), np.int32)
    else:
        plain(f"{b}exp_probs_b.bias", rng.standard_normal(experts) * 0.1)
    if i % 2:
        plain(f"{b}exp_probs_b_vl.bias", rng.standard_normal(experts) * 0.1)
    for key, rows, cols in (("ffn_gate_exps", hidden, dim), ("ffn_up_exps", hidden, dim), ("ffn_down_exps", dim, hidden)):
        tensor(f"{b}{key}.weight", experts, rows, cols, scale=1.5 * s)


def add_ink(m: dict, i: int, b: str, tensor, norm, plain, rng) -> None:
    """A layer of an Inkling 2."""
    kernel, traits, extent, _, _, loop = m["ink"]
    dim, (heads, kv, hidden), near = m["dim"], m["sizes"][i], m["windows"][i]
    hd = m.get("window_dim", m["head_dim"]) if near else m["head_dim"]
    s, experts = dim**-0.5, m["experts"][0]
    some = lambda *shape, by=1.0: rng.standard_normal(shape) * by
    for key in ("attn_norm",) if near else ("attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm"):
        norm(f"{b}{key}", dim)
    for key, rows in {"attn_q": heads * hd, "attn_k": kv * hd, "attn_v": kv * hd, "attn_gate": heads * hd, "attn_sink_proj": heads, "attn_rel": traits * heads}.items():
        tensor(f"{b}{key}.weight", rows, dim, scale=2 * s)
    tensor(f"{b}attn_output.weight", dim, heads * hd, scale=s)
    plain(f"{b}attn_q_clip.weight", 1 + some(heads, hd, by=0.2))
    plain(f"{b}attn_rel_clip.weight", 1 + some(heads, traits, by=0.2))
    plain(f"{b}attn_rel_bias.weight", some(m["ints"]["attention.sliding_window"] if near else extent, traits))
    for key, rows in {"attn_k_conv": kv * hd, "attn_v_conv": kv * hd, "attn_post_conv": dim, "ffn_post_conv": dim}.items():
        plain(f"{b}{key}.weight", some(rows, kernel, by=0.5))
    if not near:
        for key in "kv":
            tensor(f"{b}attn_{key}_conv_proj.weight", kernel * kv, dim, scale=s)
    if i:
        plain(f"{b}attn_res_query.weight", some(1 if near else 3, dim))
    plain(f"{b}ffn_res_query.weight", some(dim))
    norm(f"{b}ffn_norm", dim)
    tensor(f"{b}ffn_gate_inp.weight", experts, dim, scale=s)
    if "leaning" in m:
        tensor(f"{b}exp_probs_b{m['leaning']}", experts, scale=0.1)
    # These are stacks, which `tensor` leaves as they are.
    for key, rows, cols in (("ffn_gate_up_exps", 2 * hidden, dim), ("ffn_down_exps", dim, hidden)):
        tensor(f"{b}{key}.weight", experts, rows, cols, scale=s)
    if loop and loop[0] <= i < loop[1]:
        plain(f"{b}loop_msg_query.weight", some(4, dim))
        for part in ("q", "k", "v", "ffn"):
            plain(f"{b}loop_{part}_ctrl_down.weight", some(loop[3], 2 * dim, by=s))
            for key in ("gain", "forget"):
                plain(f"{b}loop_{part}_ctrl_{key}.weight", some(dim, loop[3], by=0.5))


def add_voice(m: dict, w: GGUFWriter, tensor, rng) -> None:
    """The settings and tensors of a WavTokenizer decoder after its token vectors."""
    (parts, wide, groups, sweeps, out), hidden, kind = m["voice"], m["hidden"], m.get("kernels", np.float16)
    a = m["arch"]
    for key, value in {"features_length": m["dim"], "attention.group_norm_groups": groups, "posnet.embedding_length": wide, "posnet.block_count": parts,
                       "convnext.embedding_length": wide, "convnext.block_count": sweeps}.items():
        w.add_uint32(f"{a}.{key}", value)
    w.add_float32(f"{a}.attention.group_norm_epsilon", 1e-6)

    def convolution(key: str, kernel: int, read: int) -> None:
        w.add_tensor(f"{key}.weight", (rng.standard_normal((wide, read, kernel)) * (read * kernel)**-0.5).astype(kind))
        w.add_tensor(f"{key}.bias", (rng.standard_normal((wide, 1)) * 0.1).astype(np.float32))

    def level(key: str) -> None:
        w.add_tensor(f"{key}.weight", (rng.standard_normal((wide, 1)) * 0.2 + 1).astype(np.float32))
        w.add_tensor(f"{key}.bias", (rng.standard_normal((wide, 1)) * 0.1).astype(np.float32))

    def norm(key: str) -> None:
        tensor(f"{key}.weight", wide, scale=0.2, offset=1.0)
        tensor(f"{key}.bias", wide, scale=0.1)

    convolution("conv1d", 7, m["dim"])
    for p in range(parts):
        if p in (2, 5):
            level(f"posnet.{p}.attn_norm")
        if p == 2:
            for key in ("attn_q", "attn_k", "attn_v", "attn_output"):
                convolution(f"posnet.{p}.{key}", 1, wide)
        elif p != 5:
            for number in (1, 2):
                level(f"posnet.{p}.norm{number}")
                convolution(f"posnet.{p}.conv{number}", 3, wide)
    norm("token_embd_norm")
    for i in range(sweeps):
        b = f"convnext.{i}"
        convolution(f"{b}.dw", 7, 1)
        norm(f"{b}.norm")
        tensor(f"{b}.pw1.weight", hidden, wide, scale=wide**-0.5)
        tensor(f"{b}.pw1.bias", hidden, scale=0.1)
        tensor(f"{b}.pw2.weight", wide, hidden, scale=hidden**-0.5)
        tensor(f"{b}.pw2.bias", wide, scale=0.1)
        tensor(f"{b}.gamma.weight", wide, scale=0.3)
    norm("output_norm")
    tensor("output.weight", out, wide, scale=wide**-0.5)
    tensor("output.bias", out, scale=0.1)


def write(path: Path, name: str, spec: dict, vocab: GGUFReader) -> None:
    m = {**BASE, **spec}
    if "voice" in m:
        m |= {"heads": 0, "kv": 0, "layers": max(m["voice"][0], m["voice"][3])}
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
    w.add_embedding_length(m["voice"][4] if "voice" in m else dim)
    extra = m.get("extra", 0)
    sizes = m.get("sizes")
    if sizes:
        m["layers"] = len(sizes)
    rounds = m["passes"][0] if "passes" in m else 1
    w.add_block_count(m["layers"] * rounds + extra)
    if extra:
        w.add_uint32(f"{m['arch']}.nextn_predict_layers", extra)
    if sizes:
        sizes = sizes + sizes[-1:] * extra
        w.add_head_count([a for a, _, _ in sizes * rounds])
        w.add_head_count_kv([b for _, b, _ in sizes * rounds])
        if "passes" in m:
            w.add_array(f"{m['arch']}.expert_feed_forward_length", [c for _, _, c in sizes * rounds])
            w.add_uint32(f"{m['arch']}.expert_shared_feed_forward_length", m["shared"])
            w.add_uint32(f"{m['arch']}.moe_latent_size", m["narrow"])
            for key, value in zip(("metis.pass_count", "hyper_connection.count", "metis.memory_length", "metis.route_length", "attention.pass_lora_rank"), m["passes"]):
                w.add_uint32(f"{m['arch']}.{key}", value)
        elif "ink" in m:
            w.add_array(f"{m['arch']}.expert_feed_forward_length", [c for _, _, c in sizes])
            for key, value in {"shortconv.l_cache": m["ink"][0], "attention.relative_length": m["ink"][1], "attention.relative_extent": m["ink"][2], "attn_res.block_size": m["ink"][3],
                               "vocab_size": words + m["ink"][4], "vocab_size_unpadded": words}.items():
                w.add_uint32(f"{m['arch']}.{key}", value)
            for key, value in zip(("start", "end", "count", "gate_rank"), m["ink"][5] or ()):
                w.add_uint32(f"{m['arch']}.loop.{key}", value)
        else:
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
        if m.get("banks"):
            w.add_uint32(f"{m['arch']}.attn_res.block_size", m["banks"])
        if m.get("narrow"):
            w.add_uint32(f"{m['arch']}.expert_latent_length", m["narrow"])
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
        w.add_layer_norm_rms_eps(m.get("eps", 1e-6))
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
    if "near" in m:
        for key, value in {"kv_lora_rank": m["near"][0], "key_length_mla": m["near"][1], "value_length_mla": m["near"][2],
                           "key_length": m["near"][0] + m["turned"], "value_length": m["near"][0]}.items():
            w.add_uint32(f"{m['arch']}.attention.{key}_swa", value)
    if "window_dim" in m:
        w.add_uint32(f"{m['arch']}.attention.key_length_swa", m["window_dim"])
        w.add_uint32(f"{m['arch']}.attention.value_length_swa", m["window_dim"])
        w.add_uint32(f"{m['arch']}.rope.dimension_count_swa", m.get("window_turned", m["window_dim"]))
    if "window_dim" in m and m["arch"].startswith("gemma"):
        w.add_uint32(f"{m['arch']}.embedding_length_per_layer_input", m.get("reads", 0))
    if m.get("lends"):
        w.add_uint32(f"{m['arch']}.attention.shared_kv_layers", m["lends"])
    if "makes" in m:
        w.add_uint32(f"{m['arch']}.embedding_length_out", m["makes"])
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
    if "pool" in m:
        w.add_uint32(f"{m['arch']}.attention.indexer.kpool", m["pool"])
    if "indexer" in m:
        count, size, most, owns = m["indexer"]
        for key, value in {"head_count": count, "key_length": size, "top_k": most}.items():
            w.add_uint32(f"{m['arch']}.attention.indexer.{key}", value)
        if owns:
            w.add_array(f"{m['arch']}.attention.indexer.types", [int(v) for v in owns])
    if m.get("windows"):
        w.add_array(f"{m['arch']}.attention.sliding_window_pattern", m["windows"])

    experts, used = m.get("experts", (0, 0))
    if experts:
        w.add_expert_count(experts)
        if isinstance(used, list):
            w.add_array(f"{m['arch']}.expert_used_count", used)
        else:
            w.add_expert_used_count(used)
        expert_hidden = m["ints"].get("expert_feed_forward_length", hidden)

    def field(key: str) -> list:
        f = vocab.fields[key]
        return [f.parts[i] for i in f.data[:words]]

    # These replace the last tokens. A Phi-3 file must have the first.
    keep = words - len(SPECIAL)
    if m.get("words") in ("plamo2", "plamo3", "rwkv", None):
        pairs = None
    else:
        pairs = make_pairs(m["words"], words)
    if pairs:
        kind = m["words"]
        texts, types, merges = pairs
        w.add_tokenizer_model({"gemma4": "gemma4", "hybriddna": "hybriddna", "whitespace-lower": "whitespace"}.get(kind, "gpt2"))
        w.add_tokenizer_pre({"hybriddna": "qwen2", "whitespace-lower": "gpt-2", "first": "gpt-2", "gpt-oss": "gpt-4o"}.get(kind, kind))
        w.add_token_list(texts)
        w.add_token_types(types)
        if kind != "kimi-k2":
            w.add_token_merges(merges)
        w.add_unk_token_id(0)
        w.add_bos_token_id(1)
        w.add_eos_token_id(2)
        if kind == "hybriddna":
            w.add_bool("tokenizer.ggml.dna_auto_tags", True)
        if kind == "first":
            w.add_string("tokenizer.ggml.metaspace.prepend_scheme", "first")
    elif m.get("words"):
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

    stretch = np.random.default_rng(len(name))
    turned: dict[str, int] = {}

    def tensor(key: str, *shape: int, scale: float = 1.0, offset: float = 0.0) -> None:
        values = (rng.standard_normal(shape) * scale + offset).astype(np.float32)
        if "kind" in m and len(shape) == 2:
            w.add_tensor(key, quantize(m["kind"], values), raw_dtype=m["kind"])
        else:
            w.add_tensor(key, values)
        base = key.removesuffix(".weight")
        if "folded" in m and base != key and base.split(".")[-1] in FOLDED and shape[-1] % m["folded"][0] == 0 and not key.startswith(f"blk.{m['layers']}."):  # llama.cpp only finds those of guessing layers when it guesses
            turned[key] = shape[-1]
        if m.get("scaled") and "norm" not in key and base != key and base.split(".")[-1] in (SCALED if m["scaled"] is True else (m["scaled"],)):
            w.add_tensor(f"{base}.scale", stretch.uniform(0.6, 1.6, shape[0] if len(shape) == 3 else 1).astype(np.float32))

    def norm(key: str, *shape: int, end: str = ".weight") -> None:
        tensor(f"{key}{end}", *shape, scale=0.2, offset=1.0)
        if m.get("norm_bias") and len(shape) == 1:
            tensor(f"{key}.bias", *shape, scale=0.1)

    inner, kv_dim = heads * hd, kv * hd
    if m.get("embedding", True):
        tensor("token_embd.weight", words + (m["ink"][4] if "ink" in m else 0), dim)
    if "voice" in m:
        add_voice(m, w, tensor, rng)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return
    if "linked" in m:
        tensor("value_embd.weight", words, kv_dim)
    if m.get("blocks"):
        tensor("hrm.z_l_init", dim)
    if "speaks" in m:
        tensor("output.weight", m["speaks"], dim)
    if m.get("own_output"):
        tensor("output.weight", words + (m["ink"][4] if "ink" in m else 0), dim)
    if "ink" in m:
        w.add_tensor("output_res_query.weight", rng.standard_normal(dim).astype(np.float32))
    if "makes" in m:
        tensor("output.weight", m["makes"], dim, scale=dim**-0.5)
    if m.get("braids"):
        for key in ("altup_proj", "altup_unembd_proj"):
            tensor(f"{key}.weight", 3, dim, dim, scale=dim**-0.5)
    if m.get("reads"):
        size = m["reads"]
        if "makes" not in m:
            tensor("per_layer_token_embd.weight", words, size * m["layers"], scale=0.3)
        tensor("per_layer_model_proj.weight", size * m["layers"], dim, scale=dim**-0.5)
        norm("per_layer_proj_norm", size)
    if m.get("output_bias"):
        tensor("output.bias", VOCAB, scale=0.3)
    if m.get("positions"):
        tensor("position_embd.weight", 256, dim, scale=0.5)
    if "front" in m:
        tensor("position_embd.weight", 256, m["front"], scale=0.5)
        norm("token_embd_norm", m["front"])
        tensor("token_embd_proj.weight", dim, m["front"], scale=m["front"]**-0.5)
        tensor("token_embd_proj.bias", dim, scale=0.1)
    if m.get("routes") or m.get("banks"):
        tensor("output_res_score.weight", dim, scale=0.1)
    if m.get("embedding_norm"):
        norm("token_embd_norm", dim)
    if m.get("norms", True):
        if "low" not in m:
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
    if "talk" in m:
        add_talk(m, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
    if "delays" in m:
        norm("res_scale_in", dim)
        w.add_tensor("res_scale_in.bias", (rng.standard_normal(dim) * 0.1).astype(np.float32))
    if "adapters" in m:
        short, given = m["adapters"]
        w.add_uint32(f"{m['arch']}.adapters.count", len(given))
        w.add_uint32(f"{m['arch']}.adapters.lora_rank", short)
        w.add_array(f"{m['arch']}.adapters.token_ids_activate", [a for a, _ in given])
        w.add_array(f"{m['arch']}.adapters.token_ids_substitute", [a for _, a in given])
    if "press" in m:
        add_hashes(m, w, words, rng)
    if "hyper" in m:
        count = m["hyper"]
        w.add_uint32(f"{m['arch']}.hyper_connection.count", count)
        for key, shape in {"fn": (count, count * m["dim"]), "base": (count,), "scale": (1,)}.items() if m["arch"] == "hy_v4" else ():
            w.add_tensor(f"output_hc_{key}.weight", (rng.standard_normal(shape) * (0.3 * m["dim"] ** -0.5 if key == "fn" else 1) + (key == "scale")).astype(np.float32))
    if "low" in m:
        add_last_words(m, w, words, tensor, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
    if "passes" in m:
        add_passes(m, tensor, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
    if "head" in m:
        add_head(m, tensor, norm, w, rng)
    for i in range(0 if "talk" in m else 1 if "front" in m else m.get("blocks", m["layers"]) + extra):
        b = f"blk.{i}."
        if "delays" in m:
            add_delays(m, i, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
            continue
        if "ink" in m:
            add_ink(m, i, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
            continue
        if "press" in m:
            add_press(m, i, b, words, tensor, norm, lambda key, values, kind=np.float32: w.add_tensor(key, values.astype(kind)), rng)
            if i >= m["layers"]:
                tensor(f"{b}nextn.eh_proj.weight", m["dim"], 2 * m["dim"])
                for key in ("enorm", "hnorm"):
                    norm(f"{b}nextn.{key}", m["dim"])
            continue
        if m.get("echo"):
            add_echo(m, i, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
            continue
        if "passes" in m:
            add_passing(m, i, b, tensor, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
        mixed = "passes" not in m and experts and (sizes is None or sizes[i][2] or i >= m["layers"]) and i >= m.get("lead", 0) and (i + 1) % m.get("every", 1) == 0
        if "near" in m and i >= m["layers"]:
            mixed = False
        if m.get("taps"):
            w.add_tensor(f"{b}ssm_conv1d.weight", (rng.standard_normal((dim, 7)) * 0.4).astype(np.float32))
            w.add_tensor(f"{b}ssm_conv1d.bias", (rng.standard_normal(dim) * 0.1).astype(np.float32))
        if "adapters" in m:
            short, slots = m["adapters"][0], len(m["adapters"][1]) + 1
            for key, rows, cols in (("attn_q", inner, dim), ("attn_k", kv_dim, dim), ("attn_v", kv_dim, dim), ("attn_output", dim, inner), ("ffn_gate", hidden, dim), ("ffn_up", hidden, dim), ("ffn_down", dim, hidden)):
                for end, shape in (("lora_a", (slots, short, cols)), ("lora_b", (slots, rows, short))):
                    values = rng.standard_normal(shape).astype(np.float32) * shape[2]**-0.5
                    values[0] = 0
                    w.add_tensor(f"{b}{key}.{end}", values.astype(np.float16) if "attn" in key else values)
        if m.get("banks"):
            for key in ("attn", "ffn"):
                tensor(f"{b}{key}_res_score.weight", dim, scale=0.1)
        if m.get("routes"):
            for key in ("attn", "ffn"):
                tensor(f"{b}{key}_res_score.weight", dim, scale=0.1)
            if not m["lists"]["attention.recurrent_layers"][i] if "lists" in m else (i + 1) % m["ints"]["full_attention_interval"] == 0:
                tensor(f"{b}attn_q_norm.weight", m["heads"], hd, scale=0.2, offset=1.0)
        reads = m.get("narrow", dim)
        strong = 40 if m.get("strong") else 1
        if sizes:
            heads, kv, hidden = sizes[i]
            inner, kv_dim = heads * hd, kv * hd
        if "window_dim" in m:
            # EmbeddingGemma 2 has a window in all but every sixth layer.
            near = m["windows"][i] if "windows" in m else (i + 1) % 6 != 0
            hd = vd = m["window_dim"] if near else m["head_dim"]
            inner, kv_dim = heads * hd, kv * hd
        if "near" in m:
            if i >= m["layers"] or m["windows"][i]:
                rank, hd, unpacked = m["near"]
            else:
                (_, rank, unpacked), hd = m["squeeze"], m["head_dim"]
            inner, kv_dim = heads * hd, kv * hd
            norm(f"{b}attn_k_norm", m["turned"])
        if m.get("kda") and i < m["layers"] and not kv:
            add_kda(m, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
        if m.get("deltas"):
            keeps = i < m["layers"] and (m["lists"]["attention.recurrent_layers"][i] if "attention.recurrent_layers" in m.get("lists", {}) else (i + 1) % m["ints"].get("full_attention_interval", 4) != 0)
            heads, kv = (0, 0) if keeps else (m["heads"], m["kv"])
            if keeps:
                add_deltas(m, b, tensor, norm, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
        bolt = "bolts" in m and (m["lists"]["attention.recurrent_layers"][i] if "lists" in m else (i + 1) % m["bolts"] != 0)
        if bolt:
            norm(f"{b}attn_norm_2", inner)
            tensor(f"{b}attn_gate.weight", inner, dim, scale=s)
            tensor(f"{b}attn_qkv.weight", 3 * inner, dim, scale=s)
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
            if "low" in m:
                plain = lambda key, values: w.add_tensor(key, values.astype(np.float32))
                plain(f"{b}nextn.hnorm.weight", gammas(m, rng))
                add_low(m, f"{b}nextn.hc_head", False, tensor, plain, rng)
            else:
                norm(f"{b}nextn.hnorm", dim)
            if m.get("own_ends"):
                tensor(f"{b}nextn.embed_tokens.weight", words, dim)
                tensor(f"{b}nextn.shared_head_head.weight", words, dim)
            if m["arch"] == "bailingmoe3":
                norm(f"{b}layer_output_norm", dim)
            if m["arch"] == "mellum" or m["arch"].startswith("nemotron") or m.get("own_ends"):
                norm(f"{b}nextn.shared_head_norm", dim)
            if m["arch"].startswith("nemotron"):
                norm(f"{b}post_attention_norm", dim)
        if "blocks_found" in m and i >= m.get("lead", 0):
            count, size = m["blocks_found"]
            tensor(f"{b}indexer.q_proj.weight", count * size, dim, scale=s)
            tensor(f"{b}indexer.k_proj.weight", size, dim, scale=s)
            norm(f"{b}indexer.q_norm", size)
            norm(f"{b}indexer.k_norm", size)
        if m.get("late"):
            norm(f"{b}attn_sub_norm", inner)
            norm(f"{b}ffn_sub_norm", hidden)
        if m.get("qk_norm") and kv:
            for key, count in (("attn_q_norm", heads), ("attn_k_norm", kv))[m["qk_norm"] == "keys":]:
                norm(f"{b}{key}", *((count, hd) if m.get("apart") else (count * hd,) if m.get("whole") else (hd,)))
                if m.get("apart_bias"):
                    tensor(f"{b}{key}.bias", count, hd, scale=0.1)
        if rank and kv:
            turns = m["turned"] if m.get("lists", {}).get("attention.rope_pattern", [1] * i + [1])[i] else 0
            makes = m["sources"][i] == i if "sources" in m else True
            still = hd - turns
            if query_rank:
                tensor(f"{b}attn_q_a.weight", query_rank, dim, scale=s)
                norm(f"{b}attn_q_a_norm", query_rank)
                tensor(f"{b}attn_q_b.weight", inner, query_rank, scale=s)
            else:
                tensor(f"{b}attn_q.weight", inner, dim, scale=s)
            if makes:
                tensor(f"{b}attn_kv_a_mqa.weight", rank + turns, dim, scale=s)
                norm(f"{b}attn_kv_a_norm", rank)
            if m.get("sharp"):
                tensor(f"{b}attn_ssmax.weight", heads, scale=0.1, offset=0.2)
                tensor(f"{b}attn_ssmax.bias", heads, scale=0.2, offset=1.0)
            if m.get("absorbed"):
                tensor(f"{b}attn_k_b.weight", heads, rank, still, scale=s)
                tensor(f"{b}attn_v_b.weight", heads, unpacked, rank, scale=s)
            else:
                tensor(f"{b}attn_kv_b.weight", heads * (still + unpacked), rank, scale=s)
            if "indexer" in m and (m["indexer"][3] is None or (i >= m["layers"] and "near" not in m) or (i < m["layers"] and m["indexer"][3][i])):
                count, size, *_ = m["indexer"]
                tensor(f"{b}indexer.attn_q_b.weight", count * size, query_rank or dim, scale=s)
                if m.get("sharp"):
                    norm(f"{b}indexer.q_norm", dim)
                    tensor(f"{b}indexer.q_norm.bias", dim, scale=0.1)
                    tensor(f"{b}indexer.ssmax.weight", count, scale=0.1, offset=0.2)
                    tensor(f"{b}indexer.ssmax.bias", count, scale=0.2, offset=1.0)
                tensor(f"{b}indexer.attn_k.weight", size, dim, scale=s)
                norm(f"{b}indexer.k_norm", size)
                tensor(f"{b}indexer.k_norm.bias", size, scale=0.1)
                if "pool" in m:
                    tensor(f"{b}indexer_compressor_gate.weight", size, dim, scale=2 * s)
                    w.add_tensor(f"{b}indexer_compressor_ape.weight", (rng.standard_normal((m["pool"], size)) * 0.5).astype(np.float32))
                tensor(f"{b}indexer.proj.weight", count, dim, scale=s)
        elif not kv or "passes" in m or bolt:
            pass
        elif m.get("fused"):
            tensor(f"{b}attn_qkv.weight", inner + kv_dim + kv * vd, dim, scale=s)
        else:
            tensor(f"{b}attn_q.weight", inner * (2 if m.get("deltas") and not m.get("routes") else 1), dim, scale=s)
            if not m["layers"] - m.get("lends", 0) <= i < m["layers"] or m.get("braids"):
                tensor(f"{b}attn_k.weight", kv_dim, dim, scale=s)
                if mixed and "routed_values" in m:
                    count = m["routed_values"][0]
                    tensor(f"{b}attn_v_gate.weight", count, dim, scale=s)
                    tensor(f"{b}attn_v_gate.bias", count, scale=0.1)
                    tensor(f"{b}attn_v_exps.weight", count, kv * vd, dim, scale=2 * s)
                elif "attn_v" not in m.get("skips", ()):
                    tensor(f"{b}attn_v.weight", kv * vd, dim, scale=s)
        if m.get("sees_pictures"):
            tensor(f"{b}vis_attn_qkv.weight", inner + 2 * kv_dim, dim, scale=s)
            tensor(f"{b}vis_attn_output.weight", dim, inner, scale=s)
            tensor(f"{b}vis_gate.weight", hidden, dim, scale=s)
            tensor(f"{b}vis_up.weight", hidden, dim, scale=s)
            tensor(f"{b}vis_down.weight", dim, hidden, scale=s)
        if hidden and m.get("merged", m["arch"] == "phi3"):
            tensor(f"{b}ffn_up.weight", hidden * 2, dim, scale=s)
        elif hidden and "passes" not in m and (not mixed or m.get("beside") or m.get("keeps") or m.get("beside_all")):
            # The network beside Arctic's experts is as wide as the vectors.
            wide = dim if m.get("beside") else hidden
            if m.get("gate", True):
                tensor(f"{b}ffn_gate.weight", wide, dim, scale=s)
            tensor(f"{b}ffn_up.weight", wide, dim, scale=s)
        if heads and "passes" not in m and (kv or not (m.get("scan") or m.get("short") or m.get("kda"))):
            tensor(f"{b}attn_output.weight", dim, heads * (unpacked if rank else vd) if kv else dim, scale=s)
        if m.get("doors"):
            if kv or not (m.get("kda") or m.get("short") or m.get("routes")):
                tensor(f"{b}attn_gate.weight", heads if m["doors"] == "heads" else heads * unpacked if m["doors"] == "values" else inner, dim, scale=s)
        if "linked" in m:
            taps, short = m["linked"]
            if not m.get("bare"):
                tensor(f"{b}attn_gate.weight", heads, dim, scale=s)
                tensor(f"{b}attn_ve_gate.weight", kv, dim, scale=s)
                tensor(f"{b}attn_xsa_alpha.weight", heads)
            tensor(f"{b}attn_resid_scale.weight", 1, scale=0.2, offset=0.9)
            tensor(f"{b}ffn_resid_scale.weight", 1, scale=0.2, offset=0.9)
            if taps and m["lists"]["mudd.tap_indices"][i * taps] >= 0:
                tensor(f"{b}mudd_down.weight", short, dim, scale=s)
                tensor(f"{b}mudd_up.weight", 2 * taps, short, scale=short**-0.5)
                tensor(f"{b}mudd_up.bias", 2 * taps, scale=0.5)
        if m.get("starts"):
            tensor(f"{b}attn_q_norm.weight", heads, 1, scale=0.2, offset=1.0)
            tensor(f"{b}layer_output_scale.weight", 1, scale=0.3)
        if "hyper" in m:
            count = m["hyper"]
            across = m["arch"] != "hy_v4"
            rows = (2 + count) * count if across else 2 * count
            for part in ("attn", "ffn") if i < m["layers"] else ():
                tensor(f"{b}hc_{part}_fn.weight", rows, count * dim, scale=0.5 * s)
                tensor(f"{b}hc_{part}_base.weight", rows)
                tensor(f"{b}hc_{part}_scale.weight", 2 + across, scale=0.3, offset=1.0)
        for part in ("attn", "ffn") if "low" in m else ():
            add_low(m, f"{b}hc_{part}", True, tensor, lambda key, values: w.add_tensor(key, values.astype(np.float32)), rng)
        if "low" in m and heads:
            count, size, *_ = m["indexer"]
            tensor(f"{b}indexer.q_proj.weight", count * size, dim, scale=s)
            tensor(f"{b}indexer.k_proj.weight", size, dim, scale=s)
            norm(f"{b}indexer.q_norm", size)
            norm(f"{b}indexer.k_norm", size)
        if m.get("sinks") == "only":
            tensor(f"{b}attn_sinks.weight", heads)
        if m.get("reads"):
            tensor(f"{b}inp_gate.weight", m["reads"], dim, scale=s)
            tensor(f"{b}proj.weight", dim, m["reads"], scale=s)
            norm(f"{b}post_norm", dim)
        if m.get("braids"):
            tensor(f"{b}altup_router.weight", 4, dim, scale=dim**0.5)
            norm(f"{b}altup_router_norm", dim)
            tensor(f"{b}altup_predict_coef.weight", 16, 4, scale=0.3)
            tensor(f"{b}altup_correct_coef.weight", 4, 4, scale=0.5)
            norm(f"{b}altup_correct_scale", dim)
            tensor(f"{b}laurel_l.weight", 64, dim, scale=s)
            tensor(f"{b}laurel_r.weight", dim, 64, scale=0.125)
            norm(f"{b}laurel_post_norm", dim)
        if m.get("bent"):
            for key in ("attn", "ffn"):
                norm(f"{b}{key}_resid_alpha", dim)
                tensor(f"{b}{key}_resid_beta.weight", dim, scale=0.2, offset=0.5)
            norm(f"{b}ffn_pre_exp_norm", reads)
            norm(f"{b}ffn_post_exp_norm", reads)
        if m.get("lerps"):
            tensor(f"{b}attn_vres_lambda.weight", 1)
        if m.get("door_bias"):
            tensor(f"{b}attn_gate.bias", heads, scale=0.5)
        if m.get("tail"):
            tensor(f"{b}layer_output_scale.weight", 1, scale=0.2, offset=0.8)
        if mixed and m.get("aside"):
            # Its input is divided by the root of its size.
            tensor(f"{b}ffn_gate_inp.scale", dim, scale=2.0, offset=6.0)
            for key in ("pre_ffw_norm_2", "post_ffw_norm_1", "post_ffw_norm_2"):
                norm(f"{b}{key}", dim)
            if m.get("scales"):
                for key in ("gate", "up", "down"):
                    tensor(f"{b}ffn_{key}_exps.scale", experts, scale=0.3, offset=1.0)
        if mixed:
            expert_hidden = m["expert_sizes"][i] if "expert_sizes" in m else expert_hidden
            if "crowds" in m:
                experts, expert_hidden = m["crowds"][i]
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
                name = "routed" if m.get("kda") else "latent"
                tensor(f"{b}ffn_{name}_down.weight", reads, dim, scale=s)
                tensor(f"{b}ffn_{name}_up.weight", dim, reads, scale=s)
                if m.get("narrow_norm"):
                    norm(f"{b}ffn_routed_norm", reads)
            if m.get("sinks") is True:
                tensor(f"{b}attn_sinks.weight", heads)
                tensor(f"{b}ffn_gate_inp.bias", experts, scale=0.3)
                tensor(f"{b}ffn_gate_exps.bias", experts, expert_hidden, scale=3.0)
                tensor(f"{b}ffn_up_exps.bias", experts, expert_hidden, scale=3.0)
                tensor(f"{b}ffn_down_exps.bias", experts, dim, scale=0.3)
            if "leaning" in m:
                tensor(f"{b}exp_probs_b{m['leaning']}", experts, scale=0.1)
        if hidden and "passes" not in m and (not mixed or m.get("beside") or m.get("keeps") or m.get("beside_all")):
            tensor(f"{b}ffn_down.weight", dim, dim if m.get("beside") else hidden, scale=s)
        if mixed and m.get("shared"):
            size = m["expert_sizes"][i] if "expert_sizes" in m else m["shared"]
            if m["arch"] in ("qwen2moe", "qwen4exp", "qwen3next", "qwen35moe", "clover_moe"):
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
    if "folded" in m:
        block, signs, latent = m["folded"]
        tied = latent and "output.weight" not in turned
        w.add_uint32("prism.hadamard.version", 2 if tied else 1)
        w.add_bool("prism.hadamard.tied_output", tied)
        w.add_uint32("prism.hadamard.block_size", block)
        w.add_string("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
        w.add_string("prism.hadamard.axis", "input-last-dimension")
        w.add_string("prism.hadamard.sign_mode", "explicit" if signs else "identity")
        w.add_array("prism.hadamard.weight_names", list(turned))
        w.add_bool("prism.hadamard.gdn_v_grouped", "deltas" in m)
        if latent:
            w.add_array("prism.hadamard.inverse_weight_names", ["token_embd.weight"])
        if signs:
            widths = sorted({dim, *turned.values()})
            w.add_array("prism.hadamard.sign_widths", widths)
            w.add_array("prism.hadamard.sign_values", [int(v) for v in rng.choice([-1, 1], sum(widths))])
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
