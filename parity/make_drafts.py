#!/usr/bin/env python3
"""Writes tiny draft models with random weights for models of `make_models.py`, as `<target>+<name>.gguf`. Needs numpy and
llama.cpp's gguf-py.

    python3 parity/make_drafts.py models/stories15M.gguf models/drafts
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter

from make_models import BASE, MODELS, SPECIAL, VOCAB, quantize

EAGLE = {"arch": "eagle3", "dim": 40, "heads": 4, "kv": 2, "head_dim": 10, "hidden": 72, "reads": [0, 1, 2], "words": True, "last": True}
HELPER = {"arch": "gemma4-assistant", "dim": 32, "hidden": 56}
# Vectors are as wide as the target's. `block` has the most tokens of a block.
FLASH = {"arch": "dflash", "dim": 48, "layers": 2, "heads": 4, "kv": 2, "head_dim": 16, "hidden": 72, "reads": [0, 2], "words": True, "last": True, "block": 6}
FLASH2 = {**FLASH, "taps": 3, "group": 8, "lattice": (5, 12)}
# `press` has the size of a query, the groups and rank of what attention finds, the experts, those used for a token and numbers in each.
STAGED = {**FLASH, "kv": 1, "turned": 8, "press": (20, 2, 6, 8, 3, 36),
          "ints": {"attention.sliding_window": 9, "expert_shared_count": 2, "expert_gating_func": 4, "hyper_connection.count": 4, "hyper_connection.sinkhorn_iterations": 3},
          "floats": {"expert_weights_scale": 1.5, "swiglu_clamp_exp": 1.2, "hyper_connection.epsilon": 1e-6}, "bools": {"expert_weights_norm": True}}
NEWER = {**STAGED, "bools": {**STAGED["bools"], "hyper_connection.single_pass": True}}
# The rank of the cache's vectors, and the sizes of a query and a value.
DENSE = {**FLASH, "kv": 1, "turned": 8, "head_dim": 24, "dense": (16, 24, 20), "ints": {"attention.sliding_window": 9}}
LILY = {**FLASH, "scorer": (4, 32, 4, 2, 20, 56)}

# The key has the target's name first.
DRAFTS: dict[str, dict] = {
    "llama-headdim+eagle3": EAGLE,
    # Uses the target's embeddings and last matrix, so its vectors have the same size.
    "llama-headdim+eagle3-bare": {**EAGLE, "dim": 48, "head_dim": 12, "words": False, "last": False, "bools": {"norm_before_fc": True, "norm_before_residual": True}},
    "qwen3+eagle3-few": {**EAGLE, "heads": 3, "kv": 1, "head_dim": 16, "names": 200, "reads": [2, 0, 1], "factors": True},
    "qwen3+eagle3-q8": {**EAGLE, "dim": 64, "head_dim": 16, "hidden": 96, "kind": GGMLQuantizationType.Q8_0},
    # Large enough for several threads.
    "qwen3+eagle3-wide": {**EAGLE, "dim": 256, "head_dim": 64, "hidden": 1024, "kind": GGMLQuantizationType.Q8_0},
    # Reads the target's last state too.
    "qwen35+eagle3-last": {**EAGLE, "reads": [1, 2, 3]},
    "gemma4-plain+assistant": {**HELPER, "windows": [True, False]},
    "gemma4-lent+assistant": {**HELPER, "windows": [True, True, False, True], "heads": [4, 2, 4, 6]},
    "gemma4-plain+assistant-q8": {**HELPER, "windows": [False, True], "dim": 64, "hidden": 96, "kind": GGMLQuantizationType.Q8_0},
    "llama-headdim+dflash": FLASH,
    # Uses the target's embeddings and last matrix, and the keys as values.
    "llama-headdim+dflash-bare": {**FLASH, "words": False, "last": False, "shares": True, "late": True, "act": "gelu", "scales": True, "sinks": True, "factors": True,
                                  "floats": {"embedding_scale": 6.9, "attention.scale": 0.2, "attention.value_scale": 0.7}},
    "qwen3+dflash-few": {**FLASH, "heads": 3, "kv": 1, "names": 200, "act": "swigluoai", "layers": 3, "windows": [True, False, True], "ints": {"attention.sliding_window": 9}, "turns": [1, 0, 1]},
    "qwen35+dflash-last": {**FLASH, "reads": [1, 2, 3], "sections": True, "bools": {"attention.causal": True}},
    "qwen3+dflash-q8": {**FLASH, "head_dim": 32, "hidden": 96, "kind": GGMLQuantizationType.Q8_0},
    "llama-headdim+dflash2": {**FLASH2, "floats": {"logit_scale": 0.8, "final_logit_softcapping": 4.0}},
    "qwen3+dflash2-few": {**FLASH2, "lattice": (4, 10), "names": 200, "taps": 8, "group": 1, "windows": [True, True], "ints": {"attention.sliding_window": 7}},
    "llama-headdim+dspark": {**FLASH, "markov": 14, "sure": True},
    "qwen3+dspark-anchor": {**FLASH, "markov": 16, "sure": True, "names": 200, "bools": {"sample_from_anchor": False}, "words": False},
    "qwen3+dspark-plain": {**FLASH, "markov": 16, "kind": GGMLQuantizationType.Q8_0, "head_dim": 32, "hidden": 96},
    "llama-headdim+lilicorr": LILY,
    "qwen3+lilicorr-same": {**LILY, "scorer": (3, 48, 3, 1, 17, 64), "taps": 2, "group": 4, "words": False},
    "llama-headdim+dflash-ds4": STAGED,
    "qwen3+dspark-ds4": {**STAGED, "layers": 3, "markov": 14, "sure": True, "press": (20, 1, 7, 8, 3, 36), "floats": {**STAGED["floats"], "swiglu_clamp_exp": 0.0, "swiglu_clamp_shexp": 0.7}},
    "llama-headdim+dspark-ds41": {**NEWER, "layers": 3, "markov": 16, "sure": True, "words": False, "last": False},
    "qwen3+dspark-ds41-q8": {**NEWER, "markov": 32, "press": (32, 2, 32, 4, 1, 64), "head_dim": 32, "kind": GGMLQuantizationType.Q8_0},
    "llama-headdim+dflash-large4": DENSE,
    "llama-headdim+dflash-f16": {**FLASH, "head_dim": 32, "hidden": 96, "kind": GGMLQuantizationType.F16},
    "qwen3+dspark-ds4-f16": {**STAGED, "markov": 32, "press": (32, 2, 32, 4, 2, 64), "head_dim": 32, "kind": GGMLQuantizationType.F16},
    "qwen3+dspark-ds4-bf16": {**STAGED, "markov": 32, "press": (32, 2, 32, 4, 2, 64), "head_dim": 32, "kind": GGMLQuantizationType.BF16},
    "qwen3+dspark-ds41-f16": {**NEWER, "markov": 32, "press": (32, 1, 32, 4, 2, 64), "head_dim": 32, "kind": GGMLQuantizationType.F16},
    "qwen3+dspark-large4-f16": {**DENSE, "markov": 32, "joint": True, "turned": 32, "head_dim": 64, "dense": (32, 64, 32), "hidden": 96, "kind": GGMLQuantizationType.F16},
    "qwen3+dflash-large4-bf16": {**DENSE, "turned": 32, "head_dim": 64, "dense": (32, 64, 32), "hidden": 96, "kind": GGMLQuantizationType.BF16},
    "qwen3+dspark-large4": {**DENSE, "layers": 3, "markov": 14, "joint": True, "sure": True, "bools": {"sample_from_anchor": False},
                            "floats": {"final_logit_softcapping": 5.0, "rope.scaling.factor": 4.0, "rope.scaling.yarn_log_multiplier": 1.0}, "strs": {"rope.scaling.type": "yarn"},
                            "ints": {"attention.sliding_window": 7, "rope.scaling.original_context_length": 64}},
    "llama-headdim+dspark-large4-q8": {**DENSE, "markov": 32, "joint": True, "heads": 1, "turned": 32, "head_dim": 64, "dense": (32, 64, 32), "hidden": 96, "kind": GGMLQuantizationType.Q8_0},
}


def write(path: Path, name: str, spec: dict, vocab: GGUFReader) -> None:
    m = {"names": 0, "factors": False, "bools": {}, "ints": {}, "floats": {}, "strs": {}, "kind": None, **spec}
    target = {**BASE, **MODELS[name.split("+")[0]]}
    arch, dim, wide = m["arch"], m["dim"], target["dim"]
    rng = np.random.default_rng(sum(name.encode()))
    w = GGUFWriter(path, arch)
    w.add_name(name)
    w.add_context_length(256)
    w.add_embedding_length(dim)
    w.add_feed_forward_length(m["hidden"])
    w.add_layer_norm_rms_eps(1e-5)
    for key, value in m["bools"].items():
        w.add_bool(f"{arch}.{key}", value)
    for key, value in m["ints"].items():
        w.add_uint32(f"{arch}.{key}", value)
    for key, value in m["floats"].items():
        w.add_float32(f"{arch}.{key}", value)
    for key, value in m["strs"].items():
        w.add_string(f"{arch}.{key}", value)

    def field(key: str) -> list:
        f = vocab.fields[key]
        return [f.parts[i] for i in f.data[: VOCAB - len(SPECIAL)]]

    w.add_tokenizer_model("llama")
    w.add_token_list([bytes(p) for p in field("tokenizer.ggml.tokens")] + SPECIAL)
    w.add_token_scores([float(p[0]) for p in field("tokenizer.ggml.scores")] + [0.0] * len(SPECIAL))
    w.add_token_types([int(p[0]) for p in field("tokenizer.ggml.token_type")] + [3] * len(SPECIAL))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)

    def tensor(key: str, *shape: int, scale: float = 1.0, offset: float = 0.0) -> None:
        values = (rng.standard_normal(shape) * scale + offset).astype(np.float32)
        if m["kind"] is not None and len(shape) in (2, 3) and shape[-1] % 32 == 0 and "conv_base" not in key and "lilicorr" not in key:
            w.add_tensor(key, quantize(m["kind"], values.reshape(-1, shape[-1])).reshape(*shape[:-1], -1), raw_dtype=m["kind"])
        else:
            w.add_tensor(key, values)

    def norm(key: str, size: int) -> None:
        tensor(f"{key}.weight", size, scale=0.2, offset=1.0)

    def matrix(key: str, rows: int, cols: int) -> None:
        tensor(f"{key}.weight", rows, cols, scale=1.5 * cols**-0.5)

    def network(b: str) -> None:
        norm(f"{b}.ffn_norm", dim)
        matrix(f"{b}.ffn_gate", m["hidden"], dim)
        matrix(f"{b}.ffn_up", m["hidden"], dim)
        matrix(f"{b}.ffn_down", dim, m["hidden"])

    def full(key: str, rows: int, cols: int) -> None:
        matrix(key, rows, cols)
        tensor(f"{key}.bias", rows, scale=0.3)

    norm("output_norm", dim)
    if arch == "eagle3":
        heads, kv, size = m["heads"], m["kv"], m["head_dim"]
        w.add_block_count(1)
        w.add_head_count(heads)
        w.add_head_count_kv(kv)
        w.add_key_length(size)
        w.add_value_length(size)
        w.add_array(f"{arch}.target_layers", m["reads"])
        w.add_uint32(f"{arch}.target_hidden_size", wide)
        if m["words"]:
            tensor("token_embd.weight", VOCAB, dim)
        if m["last"]:
            matrix("output", m["names"] or VOCAB, dim)
        if m["names"]:
            w.add_tensor("d2t", np.sort(rng.choice(VOCAB, m["names"], replace=False)).astype(np.int64))
        if m["factors"]:
            w.add_tensor("rope_freqs.weight", np.linspace(1.0, 9.0, size // 2, dtype=np.float32))
        matrix("fc", dim, 3 * wide)
        if m["bools"].get("norm_before_fc"):
            norm("enc.output_norm", 3 * wide)
        norm("blk.0.attn_norm", dim)
        norm("blk.0.attn_norm_2", dim)
        for key, count in (("q", heads), ("k", kv), ("v", kv)):
            matrix(f"blk.0.attn_{key}", count * size, 2 * dim)
        matrix("blk.0.attn_output", dim, heads * size)
        network("blk.0")
    elif arch == "dflash":
        write_flash(w, m, wide, rng, tensor, norm, matrix, full, network)
    else:
        windows = m["windows"]
        layers = len(windows)
        heads = m.get("heads", [4] * layers)
        w.add_block_count(layers)
        w.add_uint32(f"{arch}.nextn_predict_layers", layers)
        w.add_uint32(f"{arch}.embedding_length_out", wide)
        w.add_head_count(heads)
        # Those of the target, whose cache it reads.
        w.add_head_count_kv(target["kv"])
        w.add_key_length(target["head_dim"])
        w.add_value_length(target["head_dim"])
        w.add_uint32(f"{arch}.attention.key_length_swa", target["window_dim"])
        w.add_uint32(f"{arch}.attention.value_length_swa", target["window_dim"])
        w.add_sliding_window(target["ints"]["attention.sliding_window"])
        w.add_array(f"{arch}.attention.sliding_window_pattern", windows)
        w.add_uint32(f"{arch}.rope.dimension_count", target["head_dim"])
        w.add_uint32(f"{arch}.rope.dimension_count_swa", target["window_dim"])
        w.add_float32(f"{arch}.rope.freq_base", 1000000.0)
        w.add_float32(f"{arch}.rope.freq_base_swa", 10000.0)
        tensor("token_embd.weight", VOCAB, dim)
        w.add_tensor("rope_freqs.weight", np.linspace(1.0, 9.0, target["head_dim"] // 2, dtype=np.float32))
        matrix("nextn.pre_projection", dim, 2 * wide)
        matrix("nextn.post_projection", wide, dim)
        for i, windowed in enumerate(windows):
            b, size = f"blk.{i}", target["window_dim"] if windowed else target["head_dim"]
            norm(f"{b}.attn_norm", dim)
            matrix(f"{b}.attn_q", heads[i] * size, dim)
            matrix(f"{b}.attn_output", dim, heads[i] * size)
            norm(f"{b}.attn_q_norm", size)
            norm(f"{b}.post_attention_norm", dim)
            norm(f"{b}.post_ffw_norm", dim)
            tensor(f"{b}.layer_output_scale.weight", 1, scale=0.1, offset=0.8)
            network(b)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_flash(w: GGUFWriter, m: dict, wide: int, rng: np.random.Generator, tensor, norm, matrix, full, network) -> None:
    dim, heads, kv, size, layers = m["dim"], m["heads"], m["kv"], m["head_dim"], m["layers"]
    assert dim == wide, "dflash counts the target's numbers as its own"
    w.add_block_count(layers)
    w.add_head_count(heads)
    w.add_head_count_kv(kv)
    w.add_key_length(size)
    w.add_value_length(size)
    w.add_mask_token_id(VOCAB - 1)
    w.add_array("dflash.target_layers", m["reads"])
    w.add_uint32("dflash.block_size", m["block"])
    if "act" in m:
        w.add_string("dflash.hidden_activation", m["act"])
    if "windows" in m:
        w.add_array("dflash.attention.sliding_window_pattern", m["windows"])
    if "turns" in m:
        w.add_array("dflash.attention.rope_pattern", m["turns"])
    if m.get("sections"):
        w.add_array("dflash.rope.dimension_sections", [size // 2, 0, 0, 0])
    if m["words"]:
        tensor("token_embd.weight", VOCAB, dim)
    if m["last"]:
        matrix("output", m["names"] or VOCAB, dim)
    elif m["names"]:
        raise ValueError("names need a last matrix")
    if m["names"]:
        w.add_tensor("d2t", np.sort(rng.choice(VOCAB, m["names"], replace=False)).astype(np.int64))
    if m["factors"]:
        w.add_tensor("rope_freqs.weight", np.linspace(1.0, 9.0, size // 2, dtype=np.float32))
    matrix("fc", dim, len(m["reads"]) * wide)
    norm("enc.output_norm", dim)
    if "taps" in m:
        w.add_uint32("dflash.conv_kernel_size", m["taps"])
        w.add_uint32("dflash.conv_group_size", m["group"])
    if "turned" in m:
        w.add_uint32("dflash.rope.dimension_count", m["turned"])
    if "press" in m:
        write_stages(w, m, tensor, norm, matrix)
    if "dense" in m:
        write_dense(w, m, tensor, norm, matrix, network)
    for i in range(0 if "press" in m or "dense" in m else layers):
        b = f"blk.{i}"
        norm(f"{b}.attn_norm", dim)
        for key, count in (("q", heads), ("k", kv), ("v", kv)):
            if key != "v" or not m.get("shares"):
                matrix(f"{b}.attn_{key}", count * size, dim)
        matrix(f"{b}.attn_output", dim, heads * size)
        norm(f"{b}.attn_q_norm", size)
        norm(f"{b}.attn_k_norm", size)
        if m.get("late"):
            norm(f"{b}.post_attention_norm", dim)
            norm(f"{b}.post_ffw_norm", dim)
        if m.get("scales"):
            tensor(f"{b}.layer_output_scale.weight", 1, scale=0.1, offset=0.8)
        if m.get("sinks"):
            tensor(f"{b}.attn_sinks.weight", heads)
        network(b)
        if "taps" in m:
            for part in ("attn", "ffn"):
                tensor(f"{b}.{part}_conv_base", 2, m["taps"], dim, scale=0.4)
                matrix(f"{b}.{part}_conv_proj", 2 * m["taps"] * (dim // m["group"]), dim)
    if "lattice" in m:
        top, rank = m["lattice"]
        w.add_uint32("dflash.selector_top_k", top)
        w.add_uint32("dflash.selector_rank", rank)
        tensor("selector_predecessor.weight", VOCAB, rank)
        tensor("selector_successor.weight", VOCAB, rank)
        matrix("selector_hidden", rank, dim)
    if "markov" in m:
        rank = m["markov"]
        tensor("markov_w1.weight", VOCAB, rank)
        matrix("markov_w2", m["names"] or VOCAB, rank)
        if m.get("sure"):
            full("conf_proj", 1, dim + rank)
        if m.get("joint"):
            full("joint_proj", 3 * rank, dim + 2 * rank)
    if "scorer" in m:
        top, inner, count, deep, factor, net = m["scorer"]
        for key, value in {"hidden_size": inner, "candidate_topk": top, "num_heads": count, "num_layers": deep, "factor_dim": factor, "mlp_hidden_size": net}.items():
            w.add_uint32(f"lilicorr.{key}", value)
        w.add_float32("lilicorr.vector_eps", 1e-6)
        w.add_float32("lilicorr.logit_scale", 7.5)
        slots = m["block"] - 1
        if inner != dim:
            full("lilicorr.token_proj", inner, dim)
        full("lilicorr.pass_hidden_proj", inner, dim)
        full("lilicorr.context_proj", inner, dim)
        tensor("lilicorr.slot_embedding.weight", slots, inner, scale=0.3)
        tensor("lilicorr.rank_embedding.weight", top, inner, scale=0.3)
        tensor("lilicorr.attention_bias.bias", count, slots * top, slots * top)
        for i in range(deep):
            b = f"blk.{layers + i}"
            norm(f"{b}.attn_norm", inner)
            norm(f"{b}.ffn_norm", inner)
            full(f"lilicorr.layers.{i}.attn.in_proj", 3 * inner, inner)
            full(f"{b}.attn_output", inner, inner)
            full(f"{b}.ffn_up", net, inner)
            full(f"{b}.ffn_down", inner, net)
        f = f"blk.{layers + deep}"
        norm(f"{f}.ffn_norm", 5)
        tensor(f"{f}.ffn_norm.bias", 5, scale=0.3)
        full(f"{f}.ffn_up", inner, 5)
        full(f"{f}.ffn_down", inner, inner)
        norm("lilicorr.output_norm", inner)
        norm("lilicorr.anchor_norm", inner)
        full("lilicorr.factor_input_proj", inner, 3 * inner)
        for key in ("out_head", "in_head", "anchor_out_head"):
            full(f"lilicorr.{key}", factor, inner)


def write_stages(w: GGUFWriter, m: dict, tensor, norm, matrix) -> None:
    """Layers like those of `press` in `make_models.py`."""
    dim, heads, size, streams = m["dim"], m["heads"], m["head_dim"], 4
    query, groups, rank, experts, used, hidden = m["press"]
    shared = hidden * m["ints"]["expert_shared_count"]
    w.add_uint32("dflash.attention.q_lora_rank", query)
    w.add_uint32("dflash.attention.output_group_count", groups)
    w.add_uint32("dflash.attention.output_lora_rank", rank)
    w.add_expert_count(experts)
    w.add_expert_used_count(used)
    w.add_uint32("dflash.expert_feed_forward_length", hidden)

    def mixing(name: str, rows: int, scales: int) -> None:
        matrix(f"{name}_fn", rows, streams * dim)
        tensor(f"{name}_scale.weight", scales)
        tensor(f"{name}_base.weight", rows)

    if not m["bools"].get("hyper_connection.single_pass"):
        mixing("output_hc", streams, 1)
    for i in range(m["layers"]):
        b = f"blk.{i}"
        mixing(f"{b}.hc_attn", (2 + streams) * streams, 3)
        mixing(f"{b}.hc_ffn", (2 + streams) * streams, 3)
        norm(f"{b}.attn_norm", dim)
        norm(f"{b}.ffn_norm", dim)
        tensor(f"{b}.attn_sinks.weight", heads)
        matrix(f"{b}.attn_q_a", query, dim)
        norm(f"{b}.attn_q_a_norm", query)
        matrix(f"{b}.attn_q_b", heads * size, query)
        matrix(f"{b}.attn_kv", size, dim)
        norm(f"{b}.attn_kv_a_norm", size)
        matrix(f"{b}.attn_output_a", groups * rank, heads * size // groups)
        matrix(f"{b}.attn_output_b", dim, groups * rank)
        matrix(f"{b}.ffn_gate_inp", experts, dim)
        tensor(f"{b}.exp_probs_b.bias", experts, scale=0.3)
        for part, rows, cols in (("gate", hidden, dim), ("up", hidden, dim), ("down", dim, hidden)):
            tensor(f"{b}.ffn_{part}_exps.weight", experts, rows, cols, scale=1.5 * cols**-0.5)
        for part, rows, cols in (("gate", shared, dim), ("up", shared, dim), ("down", dim, shared)):
            matrix(f"{b}.ffn_{part}_shexp", rows, cols)


def write_dense(w: GGUFWriter, m: dict, tensor, norm, matrix, network) -> None:
    dim, heads, turned = m["dim"], m["heads"], m["turned"]
    rank, query, value = m["dense"]
    w.add_uint32("dflash.attention.kv_lora_rank", rank)
    w.add_uint32("dflash.attention.key_length_mla", query)
    w.add_uint32("dflash.attention.value_length_mla", value)
    tensor("mask_embd.weight", m["block"] - 1, dim)
    for i in range(m["layers"]):
        b = f"blk.{i}"
        norm(f"{b}.attn_norm", dim)
        matrix(f"{b}.attn_q", heads * query, dim)
        matrix(f"{b}.attn_kv_a_mqa", rank + turned, dim)
        norm(f"{b}.attn_kv_a_norm", rank)
        tensor(f"{b}.attn_k_b.weight", heads, rank, query - turned, scale=1.5 * (query - turned) ** -0.5)
        tensor(f"{b}.attn_v_b.weight", heads, value, rank, scale=1.5 * rank**-0.5)
        matrix(f"{b}.attn_output", dim, heads * value)
        network(b)


def main() -> int:
    vocab, out = GGUFReader(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in DRAFTS.items():
        write(out / f"{name}.gguf", name, spec, vocab)
        print(name, (out / f"{name}.gguf").stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
