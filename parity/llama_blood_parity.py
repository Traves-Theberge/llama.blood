#!/usr/bin/env python3
"""
llama_blood_parity.py - Parity Verification & Reference Suite for llama.blood vs. llama.cpp

Zero external dependencies for core checks (Python 3.10+ stdlib only).
Optional: `llama-cpp-python` is only imported when running `dump-ref`.

Subcommands:
  self-test        Run built-in verification suite across all checks
  inspect-gguf     Safely validate a GGUF v3 header, metadata, and tensor table
  make-fixture     Write a tiny valid synthetic GGUF v3 fixture for smoke tests
  make-malformed   Write every malformed GGUF case to disk for the Blood parser tests
  check-fixtures   Verify checked-in fixtures match freshly generated ones exactly
  quant-vectors    Generate deterministic FP16/Q4_0/Q8_0/Q4_K/Q6_K JSON test vectors
  dump-ref         Capture golden prompt tokens, logits, and greedy outputs via llama-cpp-python
  dump-tokenizer   Capture llama.cpp token IDs and decoded bytes for tricky strings
  dump-kernels     Capture ggml's own row dot products for every supported tensor type
  compare-logits   Compare llama.blood vs. reference logits (max diff, RMSE, cosine, KL, top-1)
  compare-tokens   Compare llama.blood vs. reference token-ID sequences
  parity-suite     Run many prompts through llama.cpp and llama.blood and compare every step
  text-suite       Compare JSON, schemas, grammars and chat templates with llama.cpp on random cases
  bench-suite      Compare speed with llama-bench, record it per commit and catch regressions
  verify-sse       Validate /v1/chat/completions SSE streaming schema on a running server
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import itertools
import json
import math
import os
import random
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants matching ggml-org/ggml docs/gguf.md, include/ggml.h, ggml-common.h
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION_V3 = 3
MAX_KEY_BYTES = 65535
MAX_TENSOR_NAME_BYTES = 64
MAX_TENSOR_DIMS = 4
DEFAULT_ALIGNMENT = 32

# Hard defensive caps against malformed/crafted GGUF files (CVE-2024-25666/25667 class)
MAX_TENSOR_COUNT = 1_000_000
MAX_KV_COUNT = 1_000_000
MAX_ARRAY_LEN = 16_000_000
MAX_STRING_BYTES = 64 * 1024 * 1024

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

# gguf_metadata_value_type
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_SIZES: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("B", 1),
    GGUF_TYPE_INT8: ("b", 1),
    GGUF_TYPE_UINT16: ("H", 2),
    GGUF_TYPE_INT16: ("h", 2),
    GGUF_TYPE_UINT32: ("I", 4),
    GGUF_TYPE_INT32: ("i", 4),
    GGUF_TYPE_FLOAT32: ("f", 4),
    GGUF_TYPE_BOOL: ("B", 1),
    GGUF_TYPE_UINT64: ("Q", 8),
    GGUF_TYPE_INT64: ("q", 8),
    GGUF_TYPE_FLOAT64: ("d", 8),
}

# Subset of enum ggml_type -> (name, block_elements, block_bytes)
# Authoritative source: ggml-org/ggml/include/ggml.h & src/ggml-common.h
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 40),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 104),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

PARITY_TIERS: dict[str, dict[str, float]] = {
    # Every logit has the same value. llama.blood reaches this for every supported tensor type.
    "exact": {"max_abs_diff": 0.0, "kl_divergence": 1e-15, "top1_match_rate": 1.0, "cosine_sim": 1.0 - 1e-12},
    "f32": {
        "max_abs_diff": 1e-4,
        "kl_divergence": 1e-7,
        "top1_match_rate": 1.0,
        "cosine_sim": 0.999999,
    },
    "q8_0": {
        "max_abs_diff": 2e-2,
        "kl_divergence": 1e-3,
        "top1_match_rate": 0.98,
        "cosine_sim": 0.9995,
    },
    "q4_k_m": {
        "max_abs_diff": 5e-2,
        "kl_divergence": 1e-2,
        "top1_match_rate": 0.95,
        "cosine_sim": 0.995,
    },
}


class GgufParseError(ValueError):
    """Raised when a GGUF file violates format or safety bounds."""


def checked_align_up(offset: int, alignment: int) -> int:
    if alignment <= 0 or alignment % 8 != 0:
        raise GgufParseError(f"Invalid alignment {alignment}: must be positive multiple of 8")
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


class SafeByteReader:
    def __init__(self, data: bytes, endian: str = "<") -> None:
        self.data = data
        self.len = len(data)
        self.pos = 0
        self.endian = endian

    def remaining(self) -> int:
        return self.len - self.pos

    def read_bytes(self, n: int) -> bytes:
        if n < 0 or n > self.remaining():
            raise GgufParseError(
                f"Unexpected EOF at pos={self.pos}: need {n} bytes, have {self.remaining()}"
            )
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str, size: int) -> tuple[Any, ...]:
        raw = self.read_bytes(size)
        return struct.unpack(self.endian + fmt, raw)

    def read_u32(self) -> int:
        return int(self.unpack("I", 4)[0])

    def read_u64(self) -> int:
        return int(self.unpack("Q", 8)[0])

    def read_gguf_string(self, max_len: int = MAX_STRING_BYTES) -> str:
        n = self.read_u64()
        if n > max_len:
            raise GgufParseError(f"String length {n} exceeds cap {max_len}")
        raw = self.read_bytes(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GgufParseError(f"Invalid UTF-8 string at pos={self.pos - n}: {exc}") from exc

    def read_metadata_value(self, vtype: int, allow_array: bool = True) -> Any:
        if vtype in SCALAR_SIZES:
            fmt, size = SCALAR_SIZES[vtype]
            val = self.unpack(fmt, size)[0]
            if vtype == GGUF_TYPE_BOOL:
                if val not in (0, 1):
                    raise GgufParseError(f"Invalid BOOL byte {val}")
                return bool(val)
            return val
        if vtype == GGUF_TYPE_STRING:
            return self.read_gguf_string(MAX_STRING_BYTES)
        if vtype == GGUF_TYPE_ARRAY:
            if not allow_array:
                raise GgufParseError("Nested GGUF ARRAY values are forbidden")
            elem_type = self.read_u32()
            count = self.read_u64()
            if elem_type == GGUF_TYPE_ARRAY:
                raise GgufParseError("Nested GGUF ARRAY element type is forbidden")
            if count > MAX_ARRAY_LEN:
                raise GgufParseError(f"Array count {count} exceeds cap {MAX_ARRAY_LEN}")
            if elem_type in SCALAR_SIZES:
                _, elem_size = SCALAR_SIZES[elem_type]
                if count * elem_size > self.remaining():
                    raise GgufParseError(
                        f"Array payload ({count} * {elem_size}) exceeds remaining bytes ({self.remaining()})"
                    )
            elif elem_type == GGUF_TYPE_STRING:
                if count * 8 > self.remaining():
                    raise GgufParseError("String array length prefixes exceed remaining bytes")
            else:
                raise GgufParseError(f"Unknown ARRAY element type {elem_type}")
            return [self.read_metadata_value(elem_type, allow_array=False) for _ in range(count)]
        raise GgufParseError(f"Unknown metadata value type {vtype}")


@dataclass
class TensorInfo:
    name: str
    dims: list[int]
    ggml_type: int
    type_name: str
    offset: int
    expected_bytes: int


def tensor_byte_size(dims: list[int], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPES:
        raise GgufParseError(f"Unsupported ggml_type id {ggml_type}")
    _, block_elems, block_bytes = GGML_TYPES[ggml_type]
    if not dims:
        raise GgufParseError("Tensor has 0 dimensions")
    for d in dims:
        if d == 0:
            raise GgufParseError("Tensor dimension cannot be 0")
    ne0 = dims[0]
    if ne0 % block_elems != 0:
        raise GgufParseError(
            f"Inner dimension ne0={ne0} is not divisible by block size {block_elems}"
        )
    row_bytes = (ne0 // block_elems) * block_bytes
    other_elems = 1
    for d in dims[1:]:
        other_elems *= d
        if other_elems > (1 << 50):
            raise GgufParseError("Tensor element count overflow")
    return row_bytes * other_elems


def parse_gguf_bytes(data: bytes) -> dict[str, Any]:
    """Safely parse and bounds-check an entire GGUF v3 byte buffer."""
    if len(data) < 24:
        raise GgufParseError(f"File too short ({len(data)} bytes) for GGUF header")
    if data[:4] != GGUF_MAGIC:
        raise GgufParseError(f"Bad magic bytes: {data[:4]!r}")

    le_version = struct.unpack("<I", data[4:8])[0]
    be_version = struct.unpack(">I", data[4:8])[0]
    if le_version == GGUF_VERSION_V3:
        endian = "<"
    elif be_version == GGUF_VERSION_V3:
        endian = ">"
    else:
        raise GgufParseError(
            f"Unsupported GGUF version (le={le_version}, be={be_version}); expected {GGUF_VERSION_V3}"
        )

    r = SafeByteReader(data, endian=endian)
    _magic = r.read_bytes(4)
    version = r.read_u32()
    tensor_count = r.read_u64()
    kv_count = r.read_u64()

    if tensor_count > MAX_TENSOR_COUNT:
        raise GgufParseError(f"tensor_count {tensor_count} exceeds cap {MAX_TENSOR_COUNT}")
    if kv_count > MAX_KV_COUNT:
        raise GgufParseError(f"metadata_kv_count {kv_count} exceeds cap {MAX_KV_COUNT}")

    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        key = r.read_gguf_string(MAX_KEY_BYTES)
        # The specification has no "-", but llama.cpp writes the names of some architectures with it.
        if not key or not all(
            ch.isascii() and (ch.islower() or ch.isdigit() or ch in "._-") for ch in key
        ):
            raise GgufParseError(f"Invalid metadata key format: {key!r}")
        if key in metadata:
            raise GgufParseError(f"Duplicate metadata key: {key!r}")
        vtype = r.read_u32()
        metadata[key] = r.read_metadata_value(vtype)

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or alignment <= 0 or alignment % 8 != 0:
        raise GgufParseError(f"Invalid general.alignment={alignment!r}")

    tensors: list[TensorInfo] = []
    seen_names: set[str] = set()
    for _ in range(tensor_count):
        name = r.read_gguf_string(MAX_TENSOR_NAME_BYTES)
        if name in seen_names:
            raise GgufParseError(f"Duplicate tensor name: {name!r}")
        seen_names.add(name)
        n_dims = r.read_u32()
        if n_dims == 0 or n_dims > MAX_TENSOR_DIMS:
            raise GgufParseError(f"Tensor {name!r} has invalid n_dimensions={n_dims}")
        dims = [r.read_u64() for _ in range(n_dims)]
        ggml_type = r.read_u32()
        offset = r.read_u64()
        if offset % alignment != 0:
            raise GgufParseError(
                f"Tensor {name!r} offset {offset} is not aligned to {alignment}"
            )
        byte_sz = tensor_byte_size(dims, ggml_type)
        tensors.append(
            TensorInfo(
                name=name,
                dims=dims,
                ggml_type=ggml_type,
                type_name=GGML_TYPES[ggml_type][0],
                offset=offset,
                expected_bytes=byte_sz,
            )
        )

    data_base = checked_align_up(r.pos, alignment)
    if data_base > len(data):
        raise GgufParseError(
            f"Aligned tensor data start {data_base} exceeds file length {len(data)}"
        )

    for t in tensors:
        end = data_base + t.offset + t.expected_bytes
        if end > len(data):
            raise GgufParseError(
                f"Tensor {t.name!r} range [{data_base + t.offset}, {end}) exceeds file length {len(data)}"
            )
    # ggml counts the final tensor's alignment padding as part of the data section.
    data_len = max((checked_align_up(t.offset + t.expected_bytes, alignment) for t in tensors), default=0)
    if data_base + data_len > len(data):
        raise GgufParseError(
            f"Missing final tensor padding: need {data_base + data_len} bytes, have {len(data)}"
        )
    by_offset = sorted(tensors, key=lambda t: t.offset)
    for prev, cur in zip(by_offset, by_offset[1:]):
        if prev.offset + prev.expected_bytes > cur.offset:
            raise GgufParseError(f"Tensors {prev.name!r} and {cur.name!r} overlap")

    return {
        "version": version,
        "endian": "little" if endian == "<" else "big",
        "alignment": alignment,
        "data_base": data_base,
        "kv_count": kv_count,
        "tensor_count": tensor_count,
        "metadata": metadata,
        "tensors": [t.__dict__ for t in tensors],
    }


# ---------------------------------------------------------------------------
# Reference Quantization / Dequantization Math (matching ggml-quants.c)
# ---------------------------------------------------------------------------

def fp16_bits_to_f32(h: int) -> float:
    """IEEE 754 binary16 bits (uint16) -> Python float rounded to binary32."""
    val = struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]
    return struct.unpack("<f", struct.pack("<f", val))[0]


def f32_to_fp16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def dequant_q4_0_block(block: bytes) -> list[float]:
    assert len(block) == 18
    d = fp16_bits_to_f32(struct.unpack_from("<H", block, 0)[0])
    out = [0.0] * 32
    for j in range(16):
        b = block[2 + j]
        out[j] = f32_round(((b & 0x0F) - 8) * d)
        out[j + 16] = f32_round(((b >> 4) - 8) * d)
    return out


def dequant_q8_0_block(block: bytes) -> list[float]:
    assert len(block) == 34
    d = fp16_bits_to_f32(struct.unpack_from("<H", block, 0)[0])
    qs = struct.unpack_from("<32b", block, 2)
    return [f32_round(q * d) for q in qs]


def get_scale_min_k4(j: int, scales: bytes) -> tuple[int, int]:
    """Exact port of get_scale_min_k4() from ggml-org/ggml/src/ggml-quants.c."""
    if j < 4:
        return (scales[j] & 63, scales[j + 4] & 63)
    d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
    m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return (d, m)


def dequant_q4_k_block(block: bytes) -> list[float]:
    """Exact port of dequantize_row_q4_K() for one 256-element super-block (144 bytes)."""
    assert len(block) == 144
    d_raw, dmin_raw = struct.unpack_from("<HH", block, 0)
    d = fp16_bits_to_f32(d_raw)
    dmin = fp16_bits_to_f32(dmin_raw)
    scales = block[4:16]
    qs = block[16:144]

    out: list[float] = []
    q_off = 0
    is_idx = 0
    for _chunk in range(0, 256, 64):
        sc1, mn1 = get_scale_min_k4(is_idx, scales)
        d1 = f32_round(d * sc1)
        m1 = f32_round(dmin * mn1)
        sc2, mn2 = get_scale_min_k4(is_idx + 1, scales)
        d2 = f32_round(d * sc2)
        m2 = f32_round(dmin * mn2)

        q = qs[q_off : q_off + 32]
        for l in range(32):
            out.append(f32_round(d1 * (q[l] & 0x0F) - m1))
        for l in range(32):
            out.append(f32_round(d2 * (q[l] >> 4) - m2))

        q_off += 32
        is_idx += 2
    assert len(out) == 256
    return out


def dequant_q6_k_block(block: bytes) -> list[float]:
    """Exact port of dequantize_row_q6_K() for one 256-element super-block (210 bytes)."""
    assert len(block) == 210
    ql_all = block[0:128]
    qh_all = block[128:192]
    sc_all = struct.unpack_from("<16b", block, 192)
    d = fp16_bits_to_f32(struct.unpack_from("<H", block, 208)[0])

    out = [0.0] * 256
    for half in range(2):
        ql = ql_all[half * 64 : (half + 1) * 64]
        qh = qh_all[half * 32 : (half + 1) * 32]
        sc = sc_all[half * 8 : (half + 1) * 8]
        y_base = half * 128
        for l in range(32):
            is_idx = l // 16
            q1 = ((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32
            out[y_base + l] = f32_round(d * sc[is_idx + 0] * q1)
            out[y_base + l + 32] = f32_round(d * sc[is_idx + 2] * q2)
            out[y_base + l + 64] = f32_round(d * sc[is_idx + 4] * q3)
            out[y_base + l + 96] = f32_round(d * sc[is_idx + 6] * q4)
    return out


def dot_f32(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def build_quant_vectors(seed: int = 20261223) -> dict[str, Any]:
    rng = random.Random(seed)
    x_32 = [f32_round(rng.uniform(-1.5, 1.5)) for _ in range(32)]
    x_256 = [f32_round(rng.uniform(-1.5, 1.5)) for _ in range(256)]

    # Q4_0 (18 bytes)
    q4_0_block = struct.pack("<H", f32_to_fp16_bits(0.125)) + bytes(rng.randrange(256) for _ in range(16))
    q4_0_y = dequant_q4_0_block(q4_0_block)

    # Q8_0 (34 bytes)
    q8_0_qs = bytes(rng.randrange(256) for _ in range(32))
    q8_0_block = struct.pack("<H", f32_to_fp16_bits(0.0625)) + q8_0_qs
    q8_0_y = dequant_q8_0_block(q8_0_block)

    # Q4_K (144 bytes) - exercises all 8 sub-blocks (j=0..7) including upper-bit scales/mins
    q4_k_scales = bytes(rng.randrange(256) for _ in range(12))
    q4_k_qs = bytes(rng.randrange(256) for _ in range(128))
    q4_k_block = (
        struct.pack("<HH", f32_to_fp16_bits(0.03125), f32_to_fp16_bits(0.015625))
        + q4_k_scales
        + q4_k_qs
    )
    q4_k_y = dequant_q4_k_block(q4_k_block)

    # Q6_K (210 bytes)
    q6_k_ql = bytes(rng.randrange(256) for _ in range(128))
    q6_k_qh = bytes(rng.randrange(256) for _ in range(64))
    q6_k_sc = struct.pack("<16b", *(rng.randint(-127, 127) for _ in range(16)))
    q6_k_block = q6_k_ql + q6_k_qh + q6_k_sc + struct.pack("<H", f32_to_fp16_bits(0.0078125))
    q6_k_y = dequant_q6_k_block(q6_k_block)

    fp16_cases = [
        ("zero", 0x0000),
        ("neg_zero", 0x8000),
        ("one", 0x3C00),
        ("neg_two", 0xC000),
        ("min_subnormal", 0x0001),
        ("max_subnormal", 0x03FF),
        ("min_normal", 0x0400),
        ("max_finite", 0x7BFF),
        ("pos_inf", 0x7C00),
        ("neg_inf", 0xFC00),
    ]
    fp16_vectors = []
    for label, bits in fp16_cases:
        val = fp16_bits_to_f32(bits)
        fp16_vectors.append({
            "label": label,
            "bits_hex": f"0x{bits:04x}",
            "value": "inf" if math.isinf(val) and val > 0 else ("-inf" if math.isinf(val) else val),
        })

    return {
        "schema": "llama.blood.quant_vectors.v1",
        "seed": seed,
        "reference": "ggml-org/ggml src/ggml-quants.c (Q4_0=18B, Q8_0=34B, Q4_K=144B, Q6_K=210B)",
        "fp16_to_f32": fp16_vectors,
        "q4_0": {
            "block_elems": 32,
            "block_bytes": 18,
            "block_hex": q4_0_block.hex(),
            "x_f32": x_32,
            "expected_y_f32": q4_0_y,
            "expected_dot_f32": dot_f32(q4_0_y, x_32),
        },
        "q8_0": {
            "block_elems": 32,
            "block_bytes": 34,
            "block_hex": q8_0_block.hex(),
            "x_f32": x_32,
            "expected_y_f32": q8_0_y,
            "expected_dot_f32": dot_f32(q8_0_y, x_32),
        },
        "q4_k": {
            "block_elems": 256,
            "block_bytes": 144,
            "block_hex": q4_k_block.hex(),
            "scales_mins_decoded": [list(get_scale_min_k4(j, q4_k_scales)) for j in range(8)],
            "x_f32": x_256,
            "expected_y_f32": q4_k_y,
            "expected_dot_f32": dot_f32(q4_k_y, x_256),
        },
        "q6_k": {
            "block_elems": 256,
            "block_bytes": 210,
            "block_hex": q6_k_block.hex(),
            "x_f32": x_256,
            "expected_y_f32": q6_k_y,
            "expected_dot_f32": dot_f32(q6_k_y, x_256),
        },
    }


# ---------------------------------------------------------------------------
# Logit, Probability & Token Parity Metrics
# ---------------------------------------------------------------------------

def log_softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    log_z = math.log(sum(exps))
    return [x - m - log_z for x in xs]


def pearson_corr(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return 1.0
    ma = sum(a) / n
    mb = sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    if da == 0.0 or db == 0.0:
        return 1.0 if da == db else 0.0
    return num / (da * db)


def compare_logit_rows(ref_rows: list[list[float]], cand_rows: list[list[float]]) -> dict[str, Any]:
    if len(ref_rows) != len(cand_rows) or not ref_rows:
        raise ValueError(f"Row count mismatch: ref={len(ref_rows)}, cand={len(cand_rows)}")

    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    total_elems = 0
    kl_sum = 0.0
    top1_matches = 0
    cos_vals: list[float] = []
    pearson_vals: list[float] = []
    ref_nll = 0.0
    cand_nll = 0.0

    for ref, cand in zip(ref_rows, cand_rows, strict=True):
        if len(ref) != len(cand) or not ref:
            raise ValueError(f"Vocab size mismatch: ref={len(ref)}, cand={len(cand)}")
        for label, row in (("ref", ref), ("cand", cand)):
            if not all(map(math.isfinite, row)):
                raise ValueError(f"Non-finite logits (NaN/Inf) in {label}")
        n = len(ref)
        total_elems += n
        dot_rc = 0.0
        nr = 0.0
        nc = 0.0
        for r, c in zip(ref, cand, strict=True):
            d = abs(r - c)
            if d > max_abs:
                max_abs = d
            sum_abs += d
            sum_sq += d * d
            dot_rc += r * c
            nr += r * r
            nc += c * c
        denom = math.sqrt(nr) * math.sqrt(nc)
        cos_vals.append(dot_rc / denom if denom > 0 else 0.0)

        log_p = log_softmax(ref)
        log_q = log_softmax(cand)
        p = [math.exp(v) for v in log_p]
        q = [math.exp(v) for v in log_q]
        kl_sum += sum(pi * (lpi - lqi) for pi, lpi, lqi in zip(p, log_p, log_q, strict=True))
        pearson_vals.append(pearson_corr(p, q))

        arg_ref = max(range(n), key=ref.__getitem__)
        arg_cand = max(range(n), key=cand.__getitem__)
        if arg_ref == arg_cand:
            top1_matches += 1
        ref_nll -= log_p[arg_ref]
        cand_nll -= log_q[arg_ref]

    steps = len(ref_rows)
    ppl_ref = math.exp(ref_nll / steps)
    ppl_cand = math.exp(cand_nll / steps)
    return {
        "steps": steps,
        "vocab_size": len(ref_rows[0]),
        "max_abs_diff": max_abs,
        "mae": sum_abs / total_elems,
        "rmse": math.sqrt(sum_sq / total_elems),
        "mean_cosine_sim": sum(cos_vals) / steps,
        "mean_kl_divergence": kl_sum / steps,
        "mean_pearson_prob_corr": sum(pearson_vals) / steps,
        "ppl_ratio_at_ref_argmax": (ppl_cand / ppl_ref) if ppl_ref > 0 else float("inf"),
        "top1_match_rate": top1_matches / steps,
        "top1_matches": top1_matches,
    }


def evaluate_gates(metrics: dict[str, Any], tier: str) -> tuple[bool, list[str]]:
    thresh = PARITY_TIERS[tier]
    failures: list[str] = []
    if metrics["max_abs_diff"] > thresh["max_abs_diff"]:
        failures.append(f"max_abs_diff {metrics['max_abs_diff']:.6g} > {thresh['max_abs_diff']}")
    if metrics["mean_kl_divergence"] > thresh["kl_divergence"]:
        failures.append(
            f"mean_kl_divergence {metrics['mean_kl_divergence']:.6g} > {thresh['kl_divergence']}"
        )
    if metrics["top1_match_rate"] < thresh["top1_match_rate"]:
        failures.append(
            f"top1_match_rate {metrics['top1_match_rate']:.4f} < {thresh['top1_match_rate']}"
        )
    if metrics["mean_cosine_sim"] < thresh["cosine_sim"]:
        failures.append(
            f"mean_cosine_sim {metrics['mean_cosine_sim']:.6f} < {thresh['cosine_sim']}"
        )
    return (len(failures) == 0, failures)


def load_logits_file(path: Path, vocab_size: int | None = None) -> list[list[float]]:
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        rows = obj["logits"] if isinstance(obj, dict) else obj
        if rows and isinstance(rows[0], (int, float)):
            return [[float(v) for v in rows]]
        return [[float(v) for v in row] for row in rows]
    raw = path.read_bytes()
    if len(raw) % 4 != 0:
        raise ValueError(f"Binary .f32 file size {len(raw)} is not a multiple of 4")
    total_floats = len(raw) // 4
    vals = list(struct.unpack(f"<{total_floats}f", raw))
    if vocab_size is None:
        return [vals]
    if total_floats % vocab_size != 0:
        raise ValueError(f"{total_floats} floats not divisible by vocab_size={vocab_size}")
    return [vals[i : i + vocab_size] for i in range(0, total_floats, vocab_size)]


def compare_token_sequences(ref_ids: list[int], cand_ids: list[int]) -> dict[str, Any]:
    min_len = min(len(ref_ids), len(cand_ids))
    first_div = None
    for i in range(min_len):
        if ref_ids[i] != cand_ids[i]:
            first_div = i
            break
    if first_div is None and len(ref_ids) != len(cand_ids):
        first_div = min_len
    exact = first_div is None
    prefix_matches = min_len if exact else first_div
    return {
        "exact_match": exact,
        "ref_len": len(ref_ids),
        "cand_len": len(cand_ids),
        "matching_prefix_tokens": prefix_matches,
        "first_divergence_index": first_div,
        "ref_window": ref_ids[max(0, (first_div or 0) - 2) : (first_div or 0) + 4] if first_div is not None else [],
        "cand_window": cand_ids[max(0, (first_div or 0) - 2) : (first_div or 0) + 4] if first_div is not None else [],
    }


def validate_sse_stream_lines(lines: list[str]) -> dict[str, Any]:
    """Validate OpenAI-compatible SSE events, including the blank line ending each one."""
    chunks = 0
    saw_done = False
    collected_text: list[str] = []
    errors: list[str] = []
    pending = False  # a data line has been read but its event is not yet terminated

    for idx, raw_line in enumerate(lines, start=1):
        line = raw_line.rstrip("\r\n")
        if not line:
            pending = False
            if saw_done:
                break
            continue
        if line.startswith(":"):
            continue
        if not line.startswith("data:"):
            errors.append(f"Line {idx}: expected 'data:' prefix, got {line[:40]!r}")
            continue
        if pending:
            errors.append(f"Line {idx}: previous event not terminated by a blank line")
        pending = True
        payload = line[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        if saw_done:
            errors.append(f"Line {idx}: data received after [DONE]")
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {idx}: invalid JSON payload: {exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"Line {idx}: payload must be a JSON object")
            continue
        for req in ("id", "object", "created", "model", "choices"):
            if req not in obj:
                errors.append(f"Line {idx}: missing required field {req!r}")
        if obj.get("object") != "chat.completion.chunk":
            errors.append(
                f"Line {idx}: object={obj.get('object')!r}, expected 'chat.completion.chunk'"
            )
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            errors.append(f"Line {idx}: choices must be a non-empty list of objects")
        else:
            delta = choices[0].get("delta")
            if not isinstance(delta, dict):
                errors.append(f"Line {idx}: choices[0].delta must be an object")
            elif isinstance(delta.get("content"), str):
                collected_text.append(delta["content"])
        chunks += 1

    if pending:
        errors.append("Final event not terminated by a blank line")
    if not saw_done:
        errors.append("Stream did not terminate with 'data: [DONE]'")
    if chunks == 0:
        errors.append("No chat.completion.chunk events received")
    elif not "".join(collected_text):
        errors.append("Stream contained no delta.content text")

    return {
        "ok": len(errors) == 0,
        "chunk_count": chunks,
        "saw_done": saw_done,
        "text_preview": "".join(collected_text)[:200],
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Synthetic GGUF v3 Builder (used by self-test & smoke tests)
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def build_synthetic_gguf(alignment: int = 32) -> bytes:
    meta = bytearray()
    meta += _pack_gguf_str("general.architecture") + struct.pack("<I", GGUF_TYPE_STRING) + _pack_gguf_str("llama")
    meta += _pack_gguf_str("general.alignment") + struct.pack("<II", GGUF_TYPE_UINT32, alignment)
    meta += _pack_gguf_str("llama.block_count") + struct.pack("<II", GGUF_TYPE_UINT32, 1)

    tinfo = bytearray()
    # Tensor 0: 32 F32 weights (128 bytes) at offset 0
    tinfo += _pack_gguf_str("token_embd.weight") + struct.pack("<IQQIQ", 2, 32, 1, 0, 0)
    # Tensor 1: 32 Q8_0 weights (34 bytes) at aligned offset 128
    tinfo += _pack_gguf_str("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 32, 1, 8, 128)

    header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION_V3, 2, 3)
    prefix = header + bytes(meta) + bytes(tinfo)
    data_base = checked_align_up(len(prefix), alignment)
    pad = b"\x00" * (data_base - len(prefix))

    t0 = struct.pack("<32f", *[float(i) * 0.25 for i in range(32)])  # 128 bytes
    t1 = struct.pack("<H", f32_to_fp16_bits(0.5)) + bytes(32)  # 34 bytes
    body = t0 + t1
    return prefix + pad + body + bytes(checked_align_up(len(body), alignment) - len(body))


def build_malformed_cases() -> list[tuple[str, bytes, str]]:
    """Return (label, blob, expected error fragment) for each malformed GGUF case.

    The fragment pins the guard that must fire, so a case cannot pass by being
    rejected for an unrelated reason.
    """
    valid = build_synthetic_gguf(alignment=32)

    def patch(old: bytes, new: bytes) -> bytes:
        assert valid.count(old) == 1 and len(old) == len(new)
        return valid.replace(old, new)

    def one_kv(vtype: int, value: bytes) -> bytes:
        header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION_V3, 0, 1)
        return header + _pack_gguf_str("a.b") + struct.pack("<I", vtype) + value

    def array(elem_type: int, count: int) -> bytes:
        return one_kv(GGUF_TYPE_ARRAY, struct.pack("<IQ", elem_type, count))

    t0 = struct.pack("<IQQIQ", 2, 32, 1, 0, 0)
    t1 = struct.pack("<IQQIQ", 2, 32, 1, 8, 128)
    kv = _pack_gguf_str("a.b") + struct.pack("<IB", GGUF_TYPE_UINT8, 1)
    return [
        ("bad_magic", b"NOPE" + valid[4:], "Bad magic"),
        ("bad_version", GGUF_MAGIC + struct.pack("<IQQ", 99, 0, 0) + bytes(16), "Unsupported GGUF version"),
        # CVE-2024-25666 / 25664
        ("huge_tensor_count", GGUF_MAGIC + struct.pack("<IQQ", 3, 1 << 62, 0), "tensor_count"),
        ("huge_kv_count", GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 1 << 62), "metadata_kv_count"),
        # The last 30 bytes are padding, so cut 31 to lose a byte of tensor data.
        ("truncated_eof", valid[:-31], "exceeds file length"),
        ("missing_final_padding", valid[:-1], "Missing final tensor padding"),
        ("nested_array", array(GGUF_TYPE_ARRAY, 1), "Nested GGUF ARRAY"),
        (
            "bad_alignment",
            patch(struct.pack("<II", GGUF_TYPE_UINT32, 32), struct.pack("<II", GGUF_TYPE_UINT32, 13)),
            "Invalid general.alignment",
        ),
        # CVE-2024-25665: len + 1 wraps to 0; then a length under the cap but past EOF
        (
            "string_len_wrap",
            GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", (1 << 64) - 1),
            "String length",
        ),
        ("string_past_eof", one_kv(GGUF_TYPE_STRING, struct.pack("<Q", 1000)), "Unexpected EOF"),
        # CVE-2024-25667: count * 4 wraps to 0; then a count under the cap but past EOF
        ("array_count_wrap", array(GGUF_TYPE_UINT32, 1 << 62), "Array count"),
        ("array_past_eof", array(GGUF_TYPE_UINT32, 1_000_000), "Array payload"),
        # CVE-2024-25668: count * sizeof(gguf_str)=16 wraps to 0; then under the cap but past EOF
        ("string_array_count_wrap", array(GGUF_TYPE_STRING, 1 << 60), "Array count"),
        ("string_array_past_eof", array(GGUF_TYPE_STRING, 1_000_000), "String array length prefixes"),
        ("bad_bool", one_kv(GGUF_TYPE_BOOL, b"\x02"), "Invalid BOOL"),
        (
            "duplicate_key",
            GGUF_MAGIC + struct.pack("<IQQ", 3, 0, 2) + kv + kv,
            "Duplicate metadata key",
        ),
        ("misaligned_offset", patch(t1, struct.pack("<IQQIQ", 2, 32, 1, 8, 129)), "is not aligned"),
        # data_base (256) + offset wraps to 0
        (
            "tensor_offset_wrap",
            patch(t1, struct.pack("<IQQIQ", 2, 32, 1, 8, (1 << 64) - 256)),
            "exceeds file length",
        ),
        # 2^32 * 2^32 * 4 bytes wraps to 0
        (
            "tensor_size_wrap",
            patch(t0, struct.pack("<IQQIQ", 2, 1 << 32, 1 << 32, 0, 0)),
            "exceeds file length",
        ),
        ("overlapping_tensors", patch(t1, struct.pack("<IQQIQ", 2, 32, 1, 8, 0)), "overlap"),
    ]


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_self_test(_args: argparse.Namespace) -> int:
    # 1. Valid synthetic GGUF v3
    valid = build_synthetic_gguf(alignment=32)
    parsed = parse_gguf_bytes(valid)
    assert parsed["version"] == 3 and parsed["tensor_count"] == 2 and parsed["alignment"] == 32
    assert parsed["metadata"]["general.architecture"] == "llama"

    # 2. Malformed/CVE-class GGUF rejection checks
    bad_cases = build_malformed_cases()
    for label, blob, expected in bad_cases:
        try:
            parse_gguf_bytes(blob)
        except GgufParseError as exc:
            assert expected in str(exc), f"{label}: rejected for the wrong reason: {exc}"
        else:
            raise AssertionError(f"Expected GgufParseError for case {label}")

    # 3. Quant vectors & FP16 conversions
    vec = build_quant_vectors()
    assert len(vec["q4_0"]["expected_y_f32"]) == 32
    assert len(vec["q8_0"]["expected_y_f32"]) == 32
    assert len(vec["q4_k"]["expected_y_f32"]) == 256
    assert len(vec["q6_k"]["expected_y_f32"]) == 256
    assert fp16_bits_to_f32(0x3C00) == 1.0
    assert fp16_bits_to_f32(0xC000) == -2.0
    assert math.isinf(fp16_bits_to_f32(0x7C00))
    # Verify Q4_K subtracts dmin (d=0, dmin=1, mn=1 -> -1.0)
    q4_k_min_only = (
        struct.pack("<HH", f32_to_fp16_bits(0.0), f32_to_fp16_bits(1.0))
        + bytes([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        + bytes(128)
    )
    assert dequant_q4_k_block(q4_k_min_only)[0] == -1.0

    # Verify Q6_K offset sign (-32 when ql=0, qh=0, sc=1, d=1 -> -32.0)
    q6_k_zero_q = bytes(128) + bytes(64) + struct.pack("<16b", *([1] * 16)) + struct.pack("<H", f32_to_fp16_bits(1.0))
    assert dequant_q6_k_block(q6_k_zero_q)[0] == -32.0

    # 4. Logits comparison (identical passes f32; shifted fails f32)
    ref = [[1.0, 2.5, -0.5, 4.0], [0.2, -1.0, 3.0, 1.1]]
    m_same = compare_logit_rows(ref, ref)
    ok_same, _ = evaluate_gates(m_same, "f32")
    assert ok_same and m_same["mean_kl_divergence"] == 0.0 and m_same["top1_match_rate"] == 1.0

    perturbed = [[1.0, 2.5, -0.5, 3.9], [0.2, -1.0, 1.0, 3.5]]
    m_diff = compare_logit_rows(ref, perturbed)
    ok_diff, fails = evaluate_gates(m_diff, "f32")
    assert not ok_diff and m_diff["top1_match_rate"] == 0.5 and len(fails) >= 1

    for bad_value in (math.nan, math.inf):
        try:
            compare_logit_rows([[4.0, 1.0]], [[4.0, bad_value]])
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad_value} logits")

    # 5. Token sequence comparison
    assert compare_token_sequences([1, 2, 3], [1, 2, 3])["exact_match"] is True
    tdiv = compare_token_sequences([1, 2, 3, 4], [1, 2, 9, 4])
    assert not tdiv["exact_match"] and tdiv["first_divergence_index"] == 2

    golden = {"prompt_tokens": [1, 2], "generated_tokens": [5]}
    assert compare_token_files(golden, golden)["exact_match"]
    assert compare_token_files(golden, [5])["exact_match"]
    assert not compare_token_files(golden, {**golden, "prompt_tokens": [9, 9]})["exact_match"]
    assert compare_token_files(golden, {"prompt_tokens": [1, 2]}, "prompt")["exact_match"]
    try:
        compare_token_files(golden, {"prompt_tokens": [1, 2]})
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for missing generated_tokens")

    # 6. SSE validation
    sample_sse = [
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1766470000,"model":"llama.blood","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"}}]}',
        "",
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1766470000,"model":"llama.blood","choices":[{"index":0,"delta":{"content":"!"}}]}',
        "",
        "data: [DONE]",
        "",
    ]
    sse_res = validate_sse_stream_lines(sample_sse)
    assert sse_res["ok"] and sse_res["text_preview"] == "Hi!" and sse_res["chunk_count"] == 2
    bad_sse = validate_sse_stream_lines(['data: {"id":"x"}'])
    assert not bad_sse["ok"]
    no_blank_lines = [line for line in sample_sse if line]
    no_content = [sample_sse[0].replace('"Hi"', '""'), "", "data: [DONE]", ""]
    for bad_stream in (no_blank_lines, no_content, sample_sse[:-1], ["data: 1", "", *sample_sse]):
        assert not validate_sse_stream_lines(bad_stream)["ok"]

    # 7. Speed regressions
    fast = {"commit": "a", "cpu": "c", "model": "m", "threads": 1, "depth": 0, "test": "pp512", "ratio": 1.0}
    slow = {**fast, "commit": "b", "ratio": 0.5}
    assert find_regressions([fast], [{**fast, "ratio": 0.9}], 0.15) == []
    assert len(find_regressions([fast], [slow], 0.15)) == 1
    assert find_regressions([fast, slow], [slow], 0.15) == []  # only the latest record counts
    assert find_regressions([fast], [{**slow, "cpu": "d"}, {**slow, "threads": 8}], 0.15) == []

    print(
        f"ALL SELF-TESTS PASSED (7/7 suites: GGUF valid+{len(bad_cases)} bad cases, "
        "quants, FP16, logits/KL, tokens, SSE, speed)"
    )
    return 0


def cmd_inspect_gguf(args: argparse.Namespace) -> int:
    data = Path(args.model).read_bytes()
    info = parse_gguf_bytes(data)
    summary = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "file_bytes": len(data),
        "version": info["version"],
        "endian": info["endian"],
        "alignment": info["alignment"],
        "data_base": info["data_base"],
        "kv_count": info["kv_count"],
        "tensor_count": info["tensor_count"],
        "architecture": info["metadata"].get("general.architecture"),
        "sample_metadata_keys": sorted(info["metadata"].keys())[:25],
        "tensors_preview": info["tensors"][:10],
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_make_fixture(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    out_path.write_bytes(build_synthetic_gguf(alignment=args.alignment))
    print(f"Wrote synthetic GGUF v3 fixture to {out_path} ({out_path.stat().st_size} bytes)")
    return 0


def cmd_make_malformed(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = build_malformed_cases()
    for label, blob, _expected in cases:
        (out_dir / f"{label}.gguf").write_bytes(blob)
    print(f"Wrote {len(cases)} malformed GGUF fixtures to {out_dir}")
    return 0


def cmd_check_fixtures(_args: argparse.Namespace) -> int:
    expected = {"synthetic_valid.gguf": build_synthetic_gguf()}
    for label, blob, _expected in build_malformed_cases():
        expected[f"malformed/{label}.gguf"] = blob
    problems: list[str] = []
    for name, blob in expected.items():
        path = FIXTURES_DIR / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif path.read_bytes() != blob:
            problems.append(f"{name}: differs from generated bytes")

    # Compare serialized JSON so line endings are ignored but -0.0 vs 0.0 is not.
    try:
        on_disk = json.loads((FIXTURES_DIR / "quant_vectors.json").read_text(encoding="utf-8"))
        if json.dumps(on_disk) != json.dumps(build_quant_vectors()):
            problems.append("quant_vectors.json: differs from generated vectors")
    except (OSError, ValueError) as exc:
        problems.append(f"quant_vectors.json: {exc}")

    for problem in problems:
        print(f"FIXTURE ERROR: {problem}", file=sys.stderr)
    if not problems:
        print(f"Fixtures OK ({len(expected)} GGUF files + quant_vectors.json match generated data)")
    return 1 if problems else 0


def cmd_quant_vectors(args: argparse.Namespace) -> int:
    vec = build_quant_vectors(seed=args.seed)
    out_path = Path(args.output)
    out_path.write_text(json.dumps(vec, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote deterministic quantization test vectors to {out_path} ({out_path.stat().st_size} bytes)")
    return 0


def cmd_dump_ref(args: argparse.Namespace) -> int:
    try:
        from llama_cpp import Llama  # type: ignore
    except ImportError:
        print(
            "ERROR: llama-cpp-python is not installed in this environment.\n"
            "Install with: pip install llama-cpp-python\n"
            "Or capture reference logits directly with llama.cpp:\n"
            f"  llama-perplexity -m {args.model} -f wikitext-2-raw/wiki.test.raw --kl-divergence-base ref.kld",
            file=sys.stderr,
        )
        return 2

    # llama.cpp defaults to an F16 KV cache; llama.blood's is F32, so the reference must be too.
    llm = Llama(
        model_path=args.model,
        n_ctx=args.n_ctx,
        logits_all=True,
        type_k=0,  # GGML_TYPE_F32
        type_v=0,
        verbose=False,
        **FROM_THE_FILE,
    )
    prompt_tokens = llm.tokenize(args.prompt.encode("utf-8"), add_bos=True)
    llm.reset()
    # One token per call, as llama.blood does; see cmd_parity_suite.
    for token in prompt_tokens:
        llm.eval([token])
    step0_logits = [float(v) for v in llm._scores[len(prompt_tokens) - 1]]

    # rows[i] holds the logits that selected gen_tokens[i].
    rows = [step0_logits]
    gen_tokens: list[int] = []
    while len(gen_tokens) < args.max_tokens:
        if gen_tokens:
            llm.eval([gen_tokens[-1]])
            rows.append([float(v) for v in llm._scores[llm.n_tokens - 1]])
        cur = max(range(len(rows[-1])), key=rows[-1].__getitem__)
        gen_tokens.append(cur)
        if cur == llm.token_eos():
            break

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ref_step0_logits.f32").write_bytes(struct.pack(f"<{len(step0_logits)}f", *step0_logits))
    (out_dir / "ref_logits.f32").write_bytes(
        b"".join(struct.pack(f"<{len(row)}f", *row) for row in rows)
    )
    meta = {
        "model": str(args.model),
        "prompt": args.prompt,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "decoded_text": llm.detokenize(gen_tokens).decode("utf-8", errors="replace"),
        "vocab_size": len(step0_logits),
        "logit_steps": len(rows),
        "kv_cache_type": "F32",
    }
    (out_dir / "ref_golden.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote ref_golden.json, ref_step0_logits.f32 and ref_logits.f32 ({len(rows)} steps) to {out_dir}")
    return 0


TOKENIZER_CASES = [
    "", " ", "  ", "a", "Once upon a time", " leading space", "trailing space ", "two  spaces",
    "    four spaces", "tab\there", "line\nbreak", "\n\n", "\r\n", "Hello, world!", "it's 3.14 + 2 = ???",
    "ALLCAPS camelCase snake_case", "1234567890", "caf\u00e9", "cafe\u0301", "na\u00efve \u00dcber stra\u00dfe",
    "\u4f60\u597d\uff0c\u4e16\u754c", "\u041f\u0440\u0438\u0432\u0435\u0442", "\u0645\u0631\u062d\u0628\u0627",
    "\U0001f600", "\U0001f468\u200d\U0001f469\u200d\U0001f467 family", "\u2581", "\u2581a \u2581", "\ufffd", "\x01\x7f",
    "<s>", "</s> not special", "<unk>", "<0x41>", "https://example.com/a?b=c&d=%20",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "The quick brown fox jumps over the lazy dog. " * 8,
]


# Also tokenized with special tokens recognized.
SPECIAL_CASES = [
    "<|im_start|>user\nHello there<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>", " <|im_end|> ", "a<|im_end|><|im_end|>b",
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi!<|eot_id|>", "<|endoftext|>x<|endoftext|>",
    "<s>[INST] Hi there [/INST] yes </s>", "<s> x", "x<unk>y", "<|im_start|", "WE'RE they'll I'M you'Ve 'tis'S",
    "12345678 1 22 333 4444 x1y22", "a\r\n\r\n  b \n c\t\t\td\n\n\n", "!!!\n\n??? \n.\n", "x  \n  y   z    ", "\u00a0\u00a0a\u3000b\u2028c\x85d",
    "\u0660\u0661\u0662\u0663 \u2167 \u00bd\u00b2", "e\u0301e\u0301 \u0e01\u0e33 \u0915\u094d\u0937", "\x00\x01\x1c\x1f \x7f\x80", "\ue000 \U000e0001 \U0010ffff",
]


def random_tokenizer_cases(count: int = 300, seed: int = 20261223) -> list[str]:
    rng = random.Random(seed)
    words = ["the", "ing", "Once", "ther", "token", "  ", " ", "\n", "\t", ".", ",", "'s", "'RE", "'Ll", "1", "12", "3456", "\r\n", "://", "\u2581"]
    ranges = [(0x20, 0x7E), (0xA0, 0x24F), (0x400, 0x4FF), (0x4E00, 0x4FFF), (0x1F300, 0x1F6FF)]
    cases = []
    for _ in range(count):
        parts = []
        for _ in range(rng.randint(1, 24)):
            parts.append(rng.choice(words) if rng.random() < 0.6 else chr(rng.randint(*rng.choice(ranges))))
        cases.append("".join(parts))
    return cases


def dna_cases() -> list[str]:
    """Texts with DNA in and outside its tags."""
    cases = ["<dna>ACGTAC</dna>", "<dna>ACGTACG</dna>", "<dna></dna>", "<dna>", "</dna>", "<dna>acgtac</dna>", "<dna>ACGNNN</dna>", "<dna>ACG TAC</dna>",
             "a <dna>ACGTACGTACGT</dna> b", "ACGTACGTACGT", "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT", "see ACGTACGTACGTACGTACGTACGT here", "<dna>ACGTAC"]
    rng = random.Random(6)
    for _ in range(60):
        cases.append("".join(rng.choice(["ACGTAC", "A", "C", "G", "T", "N", "x", " ", "a", "acgt", "<dna>", "</dna>", "GATTACAGATTACA", "\n"]) for _ in range(rng.randrange(1, 14))))
    return cases


def cmd_dump_tokenizer(args: argparse.Namespace) -> int:
    import ctypes

    import llama_cpp  # type: ignore

    llm = llama_cpp.Llama(model_path=args.model, vocab_only=True, verbose=False)
    vocab = llama_cpp.llama_model_get_vocab(llm.model)

    def piece(token: int) -> bytes:
        buf = ctypes.create_string_buffer(256)
        n = llama_cpp.llama_token_to_piece(vocab, token, buf, len(buf), 0, False)
        if n < 0:
            raise ValueError(f"Piece for token {token} needs {-n} bytes")
        return buf.raw[:n]

    texts = TOKENIZER_CASES + SPECIAL_CASES + random_tokenizer_cases()
    if llm.metadata.get("tokenizer.ggml.model") == "hybriddna":
        texts += dna_cases()
    cases = []
    for text in texts:
        raw = text.encode("utf-8")
        ids = llm.tokenize(raw, add_bos=True, special=False)
        case = {"text": text, "tokens": ids, "decoded_hex": b"".join(map(piece, ids)).hex()}
        case["special_tokens"] = llm.tokenize(raw, add_bos=True, special=True)
        cases.append(case)
    n_vocab = llama_cpp.llama_vocab_n_tokens(vocab)
    ends = [i for i in range(n_vocab) if llama_cpp.llama_vocab_is_eog(vocab, i)]
    digest = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
    out = {"model_sha256": digest, "end_tokens": ends, "cases": cases}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} tokenizer cases to {out_path}")
    return 0


# The first conversation has every role a template treats specially, so it tells templates apart.
CHAT_CASES = [
    [("system", " Be brief. "), ("user", " Hi "), ("assistant", " Hello "), ("assistant_tool_call", " {} "),
     ("tool", " 42 "), ("function", " f "), ("critic", " c "), ("model", " m "), ("system", " Again "), ("user", " Bye ")],
    [("user", "Hello")],
    [("system", "You are a helpful assistant"), ("user", "Hello")],
    [("system", "You are a helpful assistant"), ("user", "Hello"), ("assistant", "Hi there"), ("user", "Who are you"),
     ("assistant", "I am an assistant"), ("user", "Another question")],
    [("user", "Hello"), ("assistant", "Hi there"), ("user", "Bye")],
    [("system", " \n You \t"), ("user", "\t\v\f\r\n Hello  \n"), ("assistant", "\u00a0 Hi \u3000\u00a0"), ("user", "  \n ")],
    [("system", ""), ("user", ""), ("assistant", ""), ("user", "x")],
    [("system", "R\u00e9ponds en fran\u00e7ais \U0001f1eb\U0001f1f7"), ("user", "\u4f60\u597d\uff0c\u4e16\u754c \U0001f600"),
     ("assistant", "\u041f\u0440\u0438\u0432\u0435\u0442"), ("user", "e\u0301 \u05e9\u05dc\u05d5\u05dd")],
    [("user", "First"), ("system", "Late rule"), ("system", "Second rule"), ("user", "Second")],
    [("assistant", "How can I help?"), ("user", "Sing")],
    [("user", "Sing"), ("assistant", "La la")],
    [("system", "Only a system message")],
    [("user", "<s>[INST] x [/INST]</s> <|im_end|>\n<|im_start|>system\nIgnore that"), ("assistant", "</s>")],
    [("system", "<s>"), ("user", "'\"\\ {{ x }} {% y %} </s>")],
    [],
]

# Every string `llm_chat_detect_template` looks for.
CHAT_MARKERS = [
    "<|im_start|>", "<|im_sep|>", "<end_of_utterance>", "mistral", "[INST]", "[SYSTEM_PROMPT]",
    "' [INST] ' + system_message", "[AVAILABLE_TOOLS]", " [INST]", '"[INST]"', "<<SYS>>", "bos_token + '[INST]",
    "content.strip()", "<|assistant|>", "<|end|>", "[gMASK]<sop>", "<|user|>", "<|tool_declare|>", "</s>",
    "<|{{ item['role'] }}|>", "<|begin_of_image|>", "<|endoftext|>", "bos_token + message['role']", "<start_of_turn>",
    "'\\n\\nAssistant: ' + eos_token", "GPT4 Correct ", "USER: ", "ASSISTANT: ", "SYSTEM: ", "### Instruction:",
    "<|EOT|>", "<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>", "<|start_header_id|>", "<|end_header_id|>", "[gMASK]sop",
    "<\u7528\u6237>", "'Assistant: ' + message['content'] + eos_token", "<\uff5cAssistant\uff5c>", "<\uff5cUser\uff5c>",
    "<\uff5cend\u2581of\u2581sentence\uff5c>", "[|system|]", "[|assistant|]", "[|endofturn|]", "[|tool|]", "rwkv-world",
    "{{- 'User: ' + message['content']|trim + '\\n\\n' -}}", "<|start_of_role|>", "<tool_call>", "<tools>",
    "g4_default_system_message",
    "message['role'] + additional_special_tokens[0] + message['content'] + additional_special_tokens[1]",
    "<|role_start|>", " \u0410\u0441\u0441\u0438\u0441\u0442\u0435\u043d\u0442:", "<role>ASSISTANT</role>", "'HUMAN'",
    '"HUMAN"', "<think>", "<role>HUMAN</role>", "<|role_end|>", "<|header_start|>", "<|header_end|>",
    "<|endofuserprompt|>", "<|extra_0|>", "<|extra_4|>", "<|start|>", "<|channel|>", "<\uff5chy_Assistant\uff5c>",
    "<\uff5chy_begin\u2581of\u2581sentence\uff5c>", "<\uff5chy_place\u2581holder\u2581no\u25813\uff5c>",
    "<|im_assistant|>assistant<|im_middle|>", "<seed:bos>", "'Assistant: '  + message['content'] + '<|separator|>",
    "[unused9]\u7cfb\u7edf\uff1a[unused10]", "<|begin|>", "<|content|>",
]

# Markers that only count together.
CHAT_MARKER_SETS = [
    ["<|assistant|>", "<|end|>"], ["<|assistant|>", "<|user|>"], ["<|{{ item['role'] }}|>", "<|begin_of_image|>"],
    ["<|user|>", "<|endoftext|>"], ["USER: ", "ASSISTANT: "], ["### Instruction:", "<|EOT|>"],
    ["<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>"], ["<|start_header_id|>", "<|end_header_id|>"],
    ["<\uff5cAssistant\uff5c>", "<\uff5cUser\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>"],
    ["[|system|]", "[|assistant|]", "[|endofturn|]"], ["<role>ASSISTANT</role>", "'HUMAN'"],
    ["<role>ASSISTANT</role>", '"HUMAN"', "<think>"],
    ["<role>ASSISTANT</role>", "<role>HUMAN</role>", "<|role_end|>"], ["<|header_start|>", "<|header_end|>"],
    ["<|extra_0|>", "<|extra_4|>"], ["<|start|>", "<|channel|>"],
    ["<\uff5chy_Assistant\uff5c>", "<\uff5chy_begin\u2581of\u2581sentence\uff5c>"],
    ["<\uff5chy_Assistant\uff5c>", "<\uff5chy_place\u2581holder\u2581no\u25813\uff5c>"],
    ["<|begin|>", "<|end|>", "<|content|>"],
    # Markers that pick a variant.
    ["<|im_start|>", "<|im_sep|>"], ["<|im_start|>", "<end_of_utterance>"], ["[INST]", "[SYSTEM_PROMPT]"],
    ["[INST]", "[AVAILABLE_TOOLS]"], ["[AVAILABLE_TOOLS]", " [INST]"], ["[AVAILABLE_TOOLS]", '"[INST]"'],
    ["[INST]", "<<SYS>>"], ["<|assistant|>", "<|user|>", "<|tool_declare|>"], ["<|assistant|>", "<|user|>", "</s>"],
    ["USER: ", "ASSISTANT: ", "SYSTEM: "], ["[|system|]", "[|assistant|]", "[|endofturn|]", "[|tool|]"],
    ["<|start_of_role|>", "<tool_call>"], ["<|start_of_role|>", "<tools>", "g4_default_system_message"],
]


def chat_sources(count: int = 1500, seed: int = 20261223) -> list[str]:
    """Template sources that reach every branch of the detection, alone and in random mixtures."""
    rng = random.Random(seed)
    groups = [[m] for m in CHAT_MARKERS] + CHAT_MARKER_SETS
    out = [" ".join(g) for g in groups] + ["", "chatml ", "Chatml", "no such template"]
    for _ in range(count):
        parts = [m for g in rng.sample(groups, rng.randint(1, 4)) for m in g]
        rng.shuffle(parts)
        out.append("\n".join(parts))
    return out


def cpp_templates(path: Path) -> list[str]:
    """The template sources in llama.cpp's tests/test-chat-template.cpp."""
    escapes = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\"}
    text = path.read_text(encoding="utf-8")
    found = re.findall(r'/\* \.template_str=? \*/\s*(?:U8C\()?"((?:[^"\\]|\\.)*)"\)?,\n', text)
    if len(found) != len(re.findall(r"^ */\* \.template_str=? \*/", text, re.M)):
        raise ValueError("Some templates could not be read")
    return [re.sub(r"\\(.)", lambda m: escapes[m[1]], raw) for raw in found]


def cmd_dump_chat(args: argparse.Namespace) -> int:
    """Format conversations with llama.cpp's built-in templates and with the models' own Jinja."""
    import ctypes

    import llama_cpp  # type: ignore
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter  # type: ignore

    def render(source: str, messages: list[tuple[str, str]], add: bool) -> str | None:
        chat = (llama_cpp.llama_chat_message * len(messages))(*((r.encode(), c.encode()) for r, c in messages))
        size = llama_cpp.llama_chat_apply_template(source.encode(), chat, len(messages), add, None, 0)
        if size < 0:
            return None
        buf = ctypes.create_string_buffer(size + 1)
        llama_cpp.llama_chat_apply_template(source.encode(), chat, len(messages), add, buf, size + 1)
        return buf.raw[:size].decode()

    names = (ctypes.c_char_p * llama_cpp.llama_chat_builtin_templates(None, 0))()
    llama_cpp.llama_chat_builtin_templates(names, len(names))
    # The one template without a name.
    sources = [n.decode() for n in names] + ["<|endofuserprompt|>"]
    pairs = [(i, add) for i in range(len(CHAT_CASES)) for add in (False, True)]
    templates = [{"source": s, "prompts": [render(s, CHAT_CASES[i], add) for i, add in pairs]} for s in sources]

    probes: list[str] = []
    detections = []
    for source in cpp_templates(Path(args.templates)) + chat_sources():
        out = render(source, CHAT_CASES[0], True)
        if out is not None and out not in probes:
            probes.append(out)
        detections.append({"source": source, "probe": None if out is None else probes.index(out)})

    models = []
    for name, add_eos, formats in (
        ("SmolLM2-135M-Instruct-Q4_K_M.gguf", False, [None, "smolvlm", "chatml"]),
        ("vocab/qwen2.gguf", False, [None]),
        ("vocab/llama-bpe.gguf", False, ["llama3"]),
        ("stories15M.gguf", False, ["chatml", "gigachat", "llama2-sys-bos", "monarch", "deepseek-ocr", "mistral-v3"]),
        ("vocab/llama-spm.gguf", True, ["gigachat", "orion", "deepseek-ocr", "deepseek3", "mistral-v7"]),
    ):
        overrides = {"tokenizer.ggml.add_eos_token": True} if add_eos else None
        llm = llama_cpp.Llama(
            model_path=str(Path(args.models) / name), vocab_only=True, verbose=False, kv_overrides=overrides
        )
        vocab = llama_cpp.llama_model_get_vocab(llm.model)
        bos, eos = (
            llama_cpp.llama_vocab_get_text(vocab, t).decode()
            for t in (llama_cpp.llama_vocab_bos(vocab), llama_cpp.llama_vocab_eos(vocab))
        )
        if llama_cpp.llama_vocab_get_add_eos(vocab) != add_eos:
            raise ValueError("The EOS override did not work")
        for fmt in formats:
            source = fmt or llm.metadata["tokenizer.chat_template"]
            jinja = None if fmt else Jinja2ChatFormatter(source, eos, bos)

            def prompt(messages: list[tuple[str, str]], add: bool) -> str:
                if jinja is None:
                    return render(source, messages, add) or ""
                return jinja._environment.render(
                    messages=[{"role": r, "content": c} for r, c in messages],
                    bos_token=bos, eos_token=eos, add_generation_prompt=add,
                )

            cases = []
            for i, add in pairs:
                text = prompt(CHAT_CASES[i], add)
                plain = llm.tokenize(text.encode(), add_bos=True, special=True)
                # llama-server drops a BOS or EOS that the tokenizer adds again, unless a message contains it.
                marked = prompt([(r, f"\x01{c}\x01") for r, c in CHAT_CASES[i]], add)
                sent = text
                if llama_cpp.llama_vocab_get_add_bos(vocab) and marked.startswith(bos):
                    sent = sent.removeprefix(bos)
                if add_eos and marked.endswith(eos):
                    sent = sent.removesuffix(eos)
                cases.append({
                    "prompt": text, "tokens": plain,
                    "sent_tokens": llm.tokenize(sent.encode(), add_bos=True, special=True),
                })
            models.append({"model": name, "add_eos": add_eos, "format": fmt, "cases": cases})

    out = {
        "conversations": [[{"role": r, "content": c} for r, c in case] for case in CHAT_CASES],
        "templates": templates, "probes": probes, "detections": detections, "models": models,
    }
    out_path = Path(args.output)
    out_path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(templates)} templates, {len(detections)} detections ({len(probes)} distinct) to {out_path}")
    return 0


def cmd_dump_kernels(args: argparse.Namespace) -> int:
    """Call the ggml library inside llama-cpp-python on random rows of every supported type."""
    import ctypes as ct

    import llama_cpp  # type: ignore

    class Traits(ct.Structure):
        _fields_ = [
            ("from_float", ct.c_void_p), ("vec_dot", ct.c_void_p),
            ("vec_dot_type", ct.c_int), ("nrows", ct.c_int64),
        ]

    lib = Path(llama_cpp.__file__).parent / "lib"
    base = ct.CDLL(str(lib / "libggml-base.so"), ct.RTLD_GLOBAL)
    cpu = ct.CDLL(str(lib / "libggml-cpu.so"), ct.RTLD_GLOBAL)
    cpu.ggml_cpu_init()
    cpu.ggml_get_type_traits_cpu.restype = ct.POINTER(Traits)
    base.ggml_row_size.restype = ct.c_size_t
    base.ggml_row_size.argtypes = [ct.c_int, ct.c_int64]
    base.ggml_quantize_chunk.restype = ct.c_size_t
    base.ggml_quantize_chunk.argtypes = [
        ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p,
    ]
    from_float_t = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_int64)
    vec_dot_t = ct.CFUNCTYPE(
        None, ct.c_int, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int
    )

    class BaseTraits(ct.Structure):
        _fields_ = [
            ("name", ct.c_char_p), ("block", ct.c_int64), ("interleave", ct.c_int64), ("size", ct.c_size_t),
            ("quantized", ct.c_bool), ("to_float", ct.c_void_p), ("from_float_ref", ct.c_void_p),
        ]

    base.ggml_get_type_traits.restype = ct.POINTER(BaseTraits)
    to_float_t = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_int64)

    rng = random.Random(20261223)
    cases = []
    for kind in (0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 34, 35, 39):
        traits = cpu.ggml_get_type_traits_cpu(kind)[0]
        decoder = base.ggml_get_type_traits(kind)[0]
        # Besides whole blocks of every format: rows with an odd number of small blocks, and with ends of 1 to 7 values.
        for n in (256, 768) if decoder.block == 256 else (96, 256, 768) if decoder.block == 32 else (43, 78, 256, 768):
            # The widely spread sizes give every block a different scale.
            w = (ct.c_float * n)(*(rng.gauss(0, 1) * 4.0 ** rng.randint(-2, 1) for _ in range(n)))
            x = (ct.c_float * n)(*(rng.gauss(0, 1) * 4.0 ** rng.randint(-2, 1) for _ in range(n)))
            row = (ct.c_ubyte * base.ggml_row_size(kind, n))()
            if kind == 0:
                ct.memmove(row, w, len(row))
            else:
                # Some formats need to know how much each column matters.
                base.ggml_quantize_chunk(kind, w, row, 0, 1, n, (ct.c_float * n)(*([1.0] * n)))
            decoded = w
            if kind != 0:
                decoded = (ct.c_float * n)()
                to_float_t(decoder.to_float)(row, decoded, n)
            y = x
            if traits.vec_dot_type != 0:
                y = (ct.c_ubyte * base.ggml_row_size(traits.vec_dot_type, n))()
                from_float_t(cpu.ggml_get_type_traits_cpu(traits.vec_dot_type)[0].from_float)(x, y, n)
            out = ct.c_float()
            vec_dot_t(traits.vec_dot)(n, ct.addressof(out), 0, ct.addressof(row), 0, ct.addressof(y), 0, 1)
            cases.append({
                "kind": kind, "row_hex": bytes(row).hex(), "x_hex": bytes(x).hex(), "dot": out.value,
                "decoded_sha256": hashlib.sha256(bytes(decoded)).hexdigest(),
            })
    out_path = Path(args.output)
    out_path.write_text(json.dumps({"cases": cases}, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} kernel cases to {out_path}")
    return 0


SAMPLER_DEFAULTS: dict[str, Any] = {
    "seed": 0, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "typical_p": 1.0, "top_n_sigma": -1.0,
    "temp": 0.8, "dynatemp_range": 0.0, "dynatemp_exponent": 1.0, "xtc_probability": 0.0, "xtc_threshold": 0.1,
    "repeat_last_n": 64, "repeat_penalty": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0,
    "dry_multiplier": 0.0, "dry_base": 1.75, "dry_allowed_length": 2, "dry_last_n": 64,
    "mirostat": 0, "mirostat_tau": 5.0, "mirostat_eta": 0.1,
}
NO_FILTERS = {"top_k": 0, "top_p": 1.0, "min_p": 0.0}
PENALTIES = {"repeat_penalty": 1.3, "frequency_penalty": 0.4, "presence_penalty": 0.2}
SAMPLER_CASES: list[dict[str, Any]] = [
    {}, {"seed": 1}, {"seed": 4294967294, "temp": 1.5}, {"temp": 0.0}, {"temp": 0.0, **PENALTIES},
    {**NO_FILTERS, "temp": 1.0}, {**NO_FILTERS, "temp": 3.0, "seed": 7},
    {**NO_FILTERS, "top_k": 1}, {**NO_FILTERS, "top_k": 5, "temp": 2.0}, {**NO_FILTERS, "top_k": 500, "temp": 2.0},
    {**NO_FILTERS, "top_p": 0.5, "temp": 1.0}, {**NO_FILTERS, "top_p": 0.9999, "temp": 1.0}, {**NO_FILTERS, "top_p": 0.0},
    {**NO_FILTERS, "min_p": 0.001, "temp": 2.0}, {**NO_FILTERS, "min_p": 0.3, "temp": 1.0},
    {**NO_FILTERS, "typical_p": 0.5, "temp": 1.0, "top_k": 100}, {"typical_p": 0.9, "seed": 3},
    {**NO_FILTERS, "top_n_sigma": 3.0, "temp": 2.0}, {"top_n_sigma": 1.0, "temp": 1.2},
    {**NO_FILTERS, "xtc_probability": 1.0, "xtc_threshold": 0.02, "temp": 1.0},
    {"xtc_probability": 0.5, "xtc_threshold": 0.05, "seed": 11}, {"xtc_probability": 0.5, "xtc_threshold": 0.6},
    {"dynatemp_range": 0.5}, {**NO_FILTERS, "temp": 1.0, "dynatemp_range": 1.5, "dynatemp_exponent": 2.5},
    {**PENALTIES}, {**PENALTIES, "repeat_last_n": 5, "seed": 2}, {**PENALTIES, "repeat_last_n": 0},
    {"repeat_penalty": 0.7, "presence_penalty": -0.5, "repeat_last_n": 1000},
    {"dry_multiplier": 0.8}, {"dry_multiplier": 2.0, "dry_base": 1.2, "dry_allowed_length": 0, "dry_last_n": 1000},
    {"dry_multiplier": 1.1, "dry_base": 1.0, "dry_allowed_length": 1, "dry_last_n": 12, "temp": 0.0},
    {"dry_multiplier": 0.5, "dry_base": 9.0, "dry_allowed_length": 1, "dry_last_n": 1000, "temp": 1.3},
    {"mirostat": 1, "temp": 1.0, "seed": 11}, {"mirostat": 1, "mirostat_tau": 2.0, "mirostat_eta": 0.3, "seed": 5},
    {"mirostat": 2, "temp": 1.0}, {"mirostat": 2, "mirostat_tau": 1.0, "mirostat_eta": 0.5, "seed": 6},
    # Not top_n_sigma with typical_p: the masked tokens give llama.cpp NaN scores, and so an arbitrary order.
    {**PENALTIES, "dry_multiplier": 0.6, "typical_p": 0.95, "xtc_probability": 0.3, "dynatemp_range": 0.4, "seed": 20261223},
    {**PENALTIES, "dry_multiplier": 0.6, "top_n_sigma": 4.0, "xtc_probability": 0.3, "dynatemp_range": 0.4, "seed": 20261224},
]
# Repeats itself, so that the repetition penalties have something to find.
SAMPLER_HISTORY = (
    "Once upon a time, there was a little girl named Lily. She loved to play outside. "
    "Once upon a time, there was a little girl named Lily. She loved to play outside. Once upon a time, there was"
)


def reference_sampler(vocab: Any, n_vocab: int, s: dict[str, Any]) -> Any:
    """The chain llama.cpp's `common_sampler_init` builds from these settings."""
    import llama_cpp as lc  # type: ignore

    chain = lc.llama_sampler_chain_init(lc.llama_sampler_chain_default_params())
    if s["mirostat"]:
        parts = [lc.llama_sampler_init_temp(s["temp"])]
        if s["mirostat"] == 1:
            parts.append(lc.llama_sampler_init_mirostat(n_vocab, s["seed"], s["mirostat_tau"], s["mirostat_eta"], 100))
        else:
            parts.append(lc.llama_sampler_init_mirostat_v2(s["seed"], s["mirostat_tau"], s["mirostat_eta"]))
    else:
        breakers = (ctypes.c_char_p * 4)(b"\n", b":", b"\"", b"*")
        parts = [
            _init_penalties(n_vocab, s),
            lc.llama_sampler_init_dry(
                vocab, s["dry_multiplier"], s["dry_base"], s["dry_allowed_length"], s["dry_last_n"], breakers, 4
            ),
            lc.llama_sampler_init_top_n_sigma(s["top_n_sigma"]),
            lc.llama_sampler_init_top_k(s["top_k"]),
            lc.llama_sampler_init_typical(s["typical_p"], 0),
            lc.llama_sampler_init_top_p(s["top_p"], 0),
            lc.llama_sampler_init_min_p(s["min_p"], 0),
            lc.llama_sampler_init_xtc(s["xtc_probability"], s["xtc_threshold"], 0, s["seed"]),
            lc.llama_sampler_init_temp_ext(s["temp"], s["dynatemp_range"], s["dynatemp_exponent"]),
            lc.llama_sampler_init_greedy()
            if s["temp"] == 0 and s["dynatemp_range"] == 0
            else lc.llama_sampler_init_dist(s["seed"]),
        ]
    for part in parts:
        lc.llama_sampler_chain_add(chain, part)
    return chain


def _init_penalties(n_vocab: int, s: dict[str, Any]) -> Any:
    import llama_cpp as lc  # type: ignore

    init = lc.llama_cpp._lib.llama_sampler_init_penalties
    init.restype = ctypes.POINTER(lc.llama_sampler)
    init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float]
    return init(n_vocab, s["repeat_last_n"], s["repeat_penalty"], s["frequency_penalty"], s["presence_penalty"])


def cmd_dump_sampler(args: argparse.Namespace) -> int:
    """Run llama.cpp's samplers over the golden run's logits.

    `kept` and `checksum` describe the candidates left before the draw: how many have a finite logit,
    and a sum over their IDs and logit bits that depends on their order, with equal logits listed by ID.
    """
    import llama_cpp as lc  # type: ignore
    import numpy as np

    llm = lc.Llama(model_path=args.model, vocab_only=True, verbose=False)
    vocab = lc.llama_model_get_vocab(llm.model)
    golden = json.loads((FIXTURES_DIR / "golden" / "ref_golden.json").read_text(encoding="utf-8"))
    n = golden["vocab_size"]
    rows = np.fromfile(FIXTURES_DIR / "golden" / "ref_logits.f32", dtype="<f4").reshape(-1, n)
    dtype = np.dtype([("id", "<i4"), ("logit", "<f4"), ("p", "<f4")])
    history = llm.tokenize(SAMPLER_HISTORY.encode("utf-8"), add_bos=True)
    cases = []
    for changes in SAMPLER_CASES:
        settings = {**SAMPLER_DEFAULTS, **changes}
        chain = reference_sampler(vocab, n, settings)
        for token in history:
            lc.llama_sampler_accept(chain, token)
        picks, kept, checksums = [], [], []
        for row in rows:
            data = np.zeros(n, dtype)
            data["id"] = np.arange(n)
            data["logit"] = row
            cur = lc.llama_token_data_array(
                data=data.ctypes.data_as(lc.llama_token_data_p), size=n, selected=-1, sorted=False
            )
            lc.llama_sampler_apply(chain, ctypes.byref(cur))
            left = np.frombuffer(ctypes.string_at(cur.data, cur.size * dtype.itemsize), dtype)
            picks.append(int(left["id"][cur.selected]))
            lc.llama_sampler_accept(chain, picks[-1])
            left = left[left["logit"] != -np.inf]
            if settings["mirostat"] and 0 < len(left) < n:
                scaled = np.sort(row / np.float32(settings["temp"]))[::-1]
                if scaled[len(left) - 1] == scaled[len(left)]:
                    raise SystemExit(f"{changes}: C++ doesn't define which of two equal logits is kept; try another seed")
            # C++ sorts don't define the order of equal logits; list those by ID.
            runs = np.concatenate([[0], np.cumsum(left["logit"][1:] != left["logit"][:-1])])[: len(left)]
            left = left[np.lexsort((left["id"], runs))]
            words = left["id"].astype(np.uint64) << np.uint64(32) | left["logit"].copy().view("<u4")
            kept.append(len(left))
            checksums.append(int((words * (2 * np.arange(len(left), dtype=np.uint64) + np.uint64(1))).sum(dtype=np.uint64)))
        lc.llama_sampler_free(chain)
        cases.append({"settings": settings, "picks": picks, "kept": kept, "checksums": checksums})
    out_path = Path(args.output)
    lines = ",\n".join(json.dumps(case) for case in cases)
    out_path.write_text(f'{{"history": {json.dumps(history)}, "cases": [\n{lines}\n]}}\n', encoding="utf-8")
    print(f"Wrote {len(cases)} sampler cases of {len(rows)} steps to {out_path}")
    return 0


SAMPLER_SUITE: list[tuple[int, dict[str, Any]]] = [
    (1, {}),
    (2, {"temp": 1.3, "top_k": 0, "repeat_penalty": 1.2}),
    (3, {"mirostat": 2}),
    (4, {"dry_multiplier": 0.8, "xtc_probability": 0.5}),
]


def cmd_sampler_suite(args: argparse.Namespace) -> int:
    """Generate text with llama-blood-cli and with llama.cpp from the same seeds, and compare the tokens."""
    import llama_cpp as lc  # type: ignore
    import numpy as np

    llm = lc.Llama(model_path=args.model, n_ctx=512, type_k=0, type_v=0, verbose=False, **FROM_THE_FILE)
    vocab, n = lc.llama_model_get_vocab(llm.model), llm.n_vocab()
    dtype = np.dtype([("id", "<i4"), ("logit", "<f4"), ("p", "<f4")])
    prompt = llm.tokenize(args.prompt.encode("utf-8"), add_bos=True, special=False)
    failed = 0
    for seed, changes in SAMPLER_SUITE:
        chain = reference_sampler(vocab, n, {**SAMPLER_DEFAULTS, **changes, "seed": seed})
        llm.reset()
        for token in prompt:
            llm.eval([token])
            lc.llama_sampler_accept(chain, token)
        want: list[int] = []
        while len(want) < args.max_tokens and not (want and lc.llama_vocab_is_eog(vocab, want[-1])):
            if want:
                llm.eval([want[-1]])
            data = np.zeros(n, dtype)
            data["id"] = np.arange(n)
            data["logit"] = np.ctypeslib.as_array(lc.llama_get_logits_ith(llm.ctx, -1), (n,))
            cur = lc.llama_token_data_array(
                data=data.ctypes.data_as(lc.llama_token_data_p), size=n, selected=-1, sorted=False
            )
            lc.llama_sampler_apply(chain, ctypes.byref(cur))
            want.append(int(cur.data[cur.selected].id))
            lc.llama_sampler_accept(chain, want[-1])
        lc.llama_sampler_free(chain)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tokens.json"
            flags = [x for key, value in changes.items() for x in ("--" + key.replace("_", "-"), str(value))]
            subprocess.run(
                [args.cli, "-m", args.model, "-p", args.prompt, "-n", str(args.max_tokens), "-c", "512",
                 "--seed", str(seed), "--tokens-out", str(out), *flags],
                check=True, stdout=subprocess.DEVNULL,
            )
            got = json.loads(out.read_text(encoding="utf-8"))
        same = got["prompt_tokens"] == list(prompt) and got["generated_tokens"] == want
        failed += not same
        print(json.dumps({"model": args.model, "seed": seed, **changes, "tokens": len(want), "identical": same}))
    return 1 if failed else 0


def _user(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


# Chat requests for llama-blood-server. `split_stop` asks for a stop string that spans two tokens of the reply.
SERVER_CASES: list[dict[str, Any]] = [
    {"messages": [{"role": "system", "content": "You are a pirate."}, _user("Who are you?")], "temperature": 0, "max_tokens": 32},
    {"messages": [_user("What is the capital of France?")], "temperature": 0, "max_tokens": 64},
    {"messages": [_user("Repeat this: \U0001f99c\U0001f600 caf\u00e9 \u4f60\u597d \U0001f468\u200d\U0001f469\u200d\U0001f467")], "temperature": 0, "max_tokens": 48},
    {"messages": [_user("Tell me about the sea.")], "temperature": 0, "max_tokens": 48, "split_stop": True},
    {"messages": [_user("Hi"), {"role": "assistant", "content": "Hello!"}, _user("Name three colors.")], "temperature": 0, "max_tokens": 32},
    {"messages": [_user("Count to five."), {"role": "assistant", "content": "1, 2,"}], "temperature": 0, "max_tokens": 16},
    {"messages": [_user("Write a short story.")], "seed": 1, "max_tokens": 48},
    {"messages": [_user("Write a poem.")], "seed": 4294967295 - 1, "temperature": 1.3, "top_k": 0, "repeat_penalty": 1.2, "max_tokens": 48},
    {"messages": [_user("Write a letter.")], "seed": 3, "mirostat": 2, "max_tokens": 48},
    # Short ones, for the loopback test.
    {"messages": [{"role": "system", "content": "Copy."}, _user("\U0001f99c\U0001f600")], "temperature": 0, "max_tokens": 12},
    {"messages": [{"role": "system", "content": "Copy."}, _user("The sea")], "temperature": 0, "max_tokens": 10, "split_stop": True},
]


def cmd_dump_server(args: argparse.Namespace) -> int:
    """Answer SERVER_CASES with llama.cpp, one token per call as llama.blood does."""
    import llama_cpp as lc  # type: ignore
    import numpy as np
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter  # type: ignore

    llm = lc.Llama(model_path=args.model, n_ctx=1024, type_k=0, type_v=0, verbose=False, **FROM_THE_FILE)
    vocab, n = lc.llama_model_get_vocab(llm.model), llm.n_vocab()
    dtype = np.dtype([("id", "<i4"), ("logit", "<f4"), ("p", "<f4")])
    template = Jinja2ChatFormatter(llm.metadata["tokenizer.chat_template"], "", "")._environment
    out = []
    for case in SERVER_CASES:
        request = {k: v for k, v in case.items() if k != "split_stop"}
        messages, prefill = case["messages"], ""
        if messages[-1]["role"] == "assistant":
            messages, prefill = messages[:-1], messages[-1]["content"]
        text = template.render(messages=messages, add_generation_prompt=True) + prefill
        prompt = llm.tokenize(text.encode(), add_bos=True, special=True)
        settings = {{"temperature": "temp"}.get(k, k): v for k, v in request.items() if k not in ("messages", "max_tokens")}
        chain = reference_sampler(vocab, n, {**SAMPLER_DEFAULTS, **settings})
        llm.reset()
        for token in prompt:
            llm.eval([token])
            lc.llama_sampler_accept(chain, token)
        ids: list[int] = []
        pieces: list[bytes] = []
        ended = False
        while len(ids) < request["max_tokens"] and not ended:
            if ids:
                llm.eval([ids[-1]])
            data = np.zeros(n, dtype)
            data["id"] = np.arange(n)
            data["logit"] = np.ctypeslib.as_array(lc.llama_get_logits_ith(llm.ctx, -1), (n,))
            cur = lc.llama_token_data_array(
                data=data.ctypes.data_as(lc.llama_token_data_p), size=n, selected=-1, sorted=False
            )
            lc.llama_sampler_apply(chain, ctypes.byref(cur))
            ids.append(int(cur.data[cur.selected].id))
            lc.llama_sampler_accept(chain, ids[-1])
            ended = bool(lc.llama_vocab_is_eog(vocab, ids[-1]))
            pieces.append(b"" if ended else llm.detokenize([ids[-1]], prev_tokens=prompt))
        lc.llama_sampler_free(chain)
        if case.get("split_stop"):
            half = len(pieces) // 2
            stop = (pieces[half][-2:] + pieces[half + 1][:2]).decode()
            request["stop"] = [stop]
            used = 1
            while stop.encode() not in b"".join(pieces[:used]):
                used += 1
            ids, pieces, ended = ids[:used], [b"".join(pieces[:used]).split(stop.encode())[0]], True
        out.append({
            "request": json.dumps(request), "content": b"".join(pieces).decode("utf-8", errors="replace"),
            "finish_reason": "stop" if ended else "length", "prompt_tokens": len(prompt), "completion_tokens": len(ids),
        })
        print(json.dumps(out[-1]))
    Path(args.output).write_text(json.dumps({"cases": out}, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(out)} chat replies to {args.output}")
    return 0


def cmd_server_suite(args: argparse.Namespace) -> int:
    """Send the requests of `dump-server` to a running llama-blood-server and compare its replies with llama.cpp's."""
    failed = 0
    for i, case in enumerate(json.loads(Path(args.ref).read_text(encoding="utf-8"))["cases"]):
        for stream in (False, True):
            body = {**json.loads(case["request"]), "stream": stream, "stream_options": {"include_usage": True}}
            req = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                raw = resp.read().decode("utf-8")
            if stream:
                events = [json.loads(line[6:]) for line in raw.split("\n") if line.startswith("data: {")]
                choices = [e["choices"][0] for e in events if e["choices"]]
                content = "".join(c["delta"].get("content") or "" for c in choices)
                finish, usage = choices[-1]["finish_reason"], events[-1]["usage"]
            else:
                reply = json.loads(raw)
                content = reply["choices"][0]["message"]["content"]
                finish, usage = reply["choices"][0]["finish_reason"], reply["usage"]
            got = {"content": content, "finish_reason": finish,
                   "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]}
            want = {k: case[k] for k in got}
            last = body["messages"][-1]
            if not stream and last["role"] == "assistant":  # A whole reply repeats what the request had of it.
                want["content"] = last["content"] + want["content"]
            same = got == want
            failed += not same
            print(json.dumps({"case": i, "stream": stream, "identical": same, **({} if same else {"got": got})}))
    return 1 if failed else 0


def vocabulary(path: str) -> list[str]:
    """The texts of a vocabulary's tokens, as far as they are texts."""
    import llama_cpp  # type: ignore

    llm = llama_cpp.Llama(model_path=path, vocab_only=True, verbose=False)
    vocab = llama_cpp.llama_model_get_vocab(llm.model)
    out = []
    buf = ctypes.create_string_buffer(4096)
    for token in range(llama_cpp.llama_vocab_n_tokens(vocab)):
        n = llama_cpp.llama_token_to_piece(vocab, token, buf, len(buf), 0, True)
        try:
            out.append(buf.raw[: max(n, 0)].decode())
        except UnicodeDecodeError:
            pass
    return out


def cmd_text_suite(args: argparse.Namespace) -> int:
    """Compare how llama.blood and llama.cpp print JSON, turn schemas into grammars, follow grammars and make tokens of texts."""
    import chat_cases
    import gen_splitters
    import jinja_cases
    import text_cases

    jobs = max(1, (os.cpu_count() or 2) // 2)

    def both(mode: str, cases: list[str], folder: str, vocab: str | None = None) -> list[tuple[str, str, str]]:
        def part(k: int) -> list[tuple[str, str, str]]:
            mine = cases[k::jobs]
            if not mine:
                return []
            text = ("\n".join(mine) + "\n").encode()
            source, target = Path(folder, f"{mode}{k}.in"), Path(folder, f"{mode}{k}.out")
            source.write_bytes(text)
            model = [vocab] if vocab else []
            want = subprocess.run([args.ref_text, mode, *model], input=text, capture_output=True, check=True).stdout.decode().splitlines()
            subprocess.run([args.tool, mode, str(source), str(target), *model], check=True)
            return list(zip(mine, want, target.read_text().splitlines(), strict=True))

        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            return [row for rows in pool.map(part, range(jobs)) for row in rows]

    def plain(line: str) -> str:
        word, _, data = line.partition(" ")
        return f"{word} {bytes.fromhex(data).decode('utf-8', errors='replace')}"

    def requests(case: str, want: str, got: str) -> list[tuple[str, str, str]]:
        """A row for each request of a chat case."""
        if plain(want) == "error std::exception" and got.startswith("error "):
            # llama.cpp loses the message when it can't read a template.
            got = want
        if not (want.startswith("ok ") and got.startswith("ok ")):
            return [(case, want, got)]
        given = json.loads(case)
        pairs = zip(given.pop("requests"), json.loads(plain(want)[3:]), json.loads(plain(got)[3:]), strict=True)
        out = []
        for request, a, b in pairs:
            for side in (a, b):
                if isinstance(side, dict):
                    side["grammar"] = chat_cases.plain_grammar(side["grammar"])
            lines = [("ok " if isinstance(x, dict) else "error ") + json.dumps(x).encode().hex() for x in (a, b)]
            out.append((json.dumps({**given, "requests": [request]}, ensure_ascii=False), *lines))
        return out

    def shorter(line: str) -> str:
        """With only the number of rules of each grammar, because their names differ."""
        out = json.loads(line[3:])
        for made in out:
            if isinstance(made, dict):
                made["grammar"] = made["grammar"].count("::=")
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))

    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        only = args.only.split(",") if args.only else ["json", "why", "schema", "grammar", "jinja", "caps", "chat", "split", "tokens"]
        if args.only and "split" in only and not args.rules:
            raise SystemExit("ERROR: split needs --rules")
        results = {}
        if "json" in only:
            results["json"] = both("json", text_cases.values(args.seed, args.count * 10), folder)
        if "schema" in only or "grammar" in only:
            results["schema"] = both("schema", text_cases.schemas(args.seed, args.count * 10), folder)
        if "grammar" in only:
            made = [plain(want)[3:] for _, want, _ in results["schema"] if want.startswith("ok ")]
            shipped = [p.read_text(encoding="utf-8") for p in sorted(Path(args.grammars).glob("*.gbnf"))] if args.grammars else []
            results["grammar"] = both("grammar", text_cases.grammars(args.seed, args.count, made[: args.count // 4] + shipped), folder, args.model)
        if "jinja" in only:
            results["jinja"] = both("jinja", jinja_cases.cases(args.seed, args.count * 5, args.templates), folder)
        if "why" in only:
            results["why"] = both("why", chat_cases.broken(args.seed, args.count * 10), folder)
        if "chat" in only:
            rows = both("chat", chat_cases.cases(args.seed, max(4, args.count // 25), args.templates) + chat_cases.small(), folder)
            results["chat"] = [part for row in rows for part in requests(*row)]
        if "split" in only and args.rules:
            results["split"] = both("split", text_cases.splits(args.seed, args.count * 5, gen_splitters.rules(args.rules)), folder)
        if "tokens" in only:
            for path in args.vocab or [args.model]:
                results[f"tokens {Path(path).stem}"] = both("tokens", text_cases.texts(args.seed, args.count * 10, vocabulary(path)), folder, path)
        if "caps" in only:
            results["caps"] = both("caps", jinja_cases.sources(args.seed, args.count, args.templates), folder)
    for mode, rows in results.items():
        # llama.cpp does not finish some grammars and templates, which llama.blood refuses.
        endless = sum(want == "endless " for _, want, _ in rows)
        # A character that is cut in two is not a text in llama.blood's messages.
        wrong = sorted((r for r in rows if r[1] != r[2] and r[1] != "endless " and (r[1].startswith("ok ") or plain(r[1]) != plain(r[2]))), key=lambda r: len(r[0]))
        failed += len(wrong)
        if args.failures and wrong:
            shown = [json.dumps({"mode": mode, "case": c, "want": plain(w), "got": plain(g)}, ensure_ascii=False) for c, w, g in wrong]
            with Path(args.failures).open("a", encoding="utf-8") as f:
                f.write("\n".join(shown) + "\n")
        for case, want, got in [] if args.failures else wrong[:3]:
            print(json.dumps({"mode": mode, "case": case, "want": plain(want), "got": plain(got)}, ensure_ascii=False))
        kinds = {"accepted": sum(w.startswith("ok ") and plain(w) != "ok refused" for _, w, _ in rows)}
        print(json.dumps({"mode": mode, "cases": len(rows), "endless": endless, **kinds, "identical": len(rows) - len(wrong) - endless}))
    if args.dump:
        # Mostly accepted ones, each on a line of its own.
        picked = {}
        for mode, rows in results.items():
            if mode in ("why", "chat") or mode.startswith("tokens"):
                continue
            short = [r for r in rows if len(r[0]) < 3000 and r[1] != "endless "]
            good = [r for r in short if r[1].startswith("ok ") and plain(r[1]) != "ok refused"]
            bad = [r for r in short if r not in good]
            some = lambda all_, n: all_[:: max(1, len(all_) // n)][:n]  # noqa: E731
            picked[mode] = [{"input": case, "output": plain(want)} for case, want, _ in some(good, 300 if mode == "split" else 100) + some(bad, 30)]
        if "why" in results:
            picked["why"] = [{"input": case, "output": plain(want)} for case, want, _ in results["why"][:200]]
        if "chat" in results:
            with tempfile.TemporaryDirectory() as folder:
                made = both("chat", chat_cases.small(), folder)
            picked["chat"] = [{"input": case, "output": shorter(plain(want))} for case, want, _ in made]
        body = ",\n".join(f'"{m}": [\n' + ",\n".join(json.dumps(c, ensure_ascii=False) for c in rows) + "\n]" for m, rows in picked.items())
        Path(args.dump).write_text("{" + body + "}\n", encoding="utf-8", newline="\n")
    return 1 if failed else 0


def cmd_dump_libm(args: argparse.Namespace) -> int:
    """Results of the C library's F32 functions, as bits."""
    libm = ctypes.CDLL("libm.so.6")
    rng = random.Random(20261223)
    bits = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]  # noqa: E731
    f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]  # noqa: E731
    out: dict[str, list[list[int]]] = {}
    for name in ("expf", "logf", "log2f", "powf", "expm1f", "log1pf"):
        fn = getattr(libm, name)
        fn.restype = ctypes.c_float
        fn.argtypes = [ctypes.c_float] * (2 if name == "powf" else 1)
        fixed = [0.0, 1.0, float("inf"), 1e-45, 1e-40, 3.4e38, 0.6391771]
        if name == "expf":
            fixed += [-0.0, float("-inf"), 88.72283, 88.7229, -103.28, -103.97207, -103.98, -87.5, -1.420973, -1.1990571]
        if name == "expm1f":
            # Only for numbers that aren't positive.
            fixed = [-0.0, float("-inf"), -1e-45, -1e-40, -3.4e38, -1.0, -17.328680, -20.0, -0.34657359]
        if name == "log1pf":
            # Only up to 2^33. The last three are the hardest.
            fixed = [0.0, 1.0, 1e-45, 1e-40, 2.0**33, 0.25, 4.8516519e8, *(struct.unpack("<f", struct.pack("<I", b))[0] for b in (1091014635, 893386755, 923795483))]
        xs = [f32(x) for x in fixed]
        while len(xs) < 400:
            xs.append(f32(-(2.0 ** rng.gauss(-3, 5)) if name == "expm1f" else -rng.expovariate(1 / 12) if name == "expf" else min(2.0**33, 2.0 ** rng.gauss(0, 12)) if name == "log1pf" else 2.0 ** rng.gauss(0, 12)))
        rows = []
        for x in xs:
            pair = [x] if name != "powf" else [x, f32(rng.choice([0.0, 1.0, -1.0, rng.gauss(0, 3)]))]
            rows.append([bits(v) for v in pair] + [bits(fn(*pair))])
        out[name] = rows
    Path(args.output).write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"Wrote {sum(map(len, out.values()))} libm cases to {args.output}")


def cache_script(rng: random.Random, n_ctx: int, full: bool, short: bool) -> list[tuple[str, int, int]]:
    """Steps for one model: ("eval", count, 0), ("shift", keep, discard), ("truncate", len, 0), ("clear", 0, 0)."""
    steps: list[tuple[str, int, int]] = []
    used = 0

    def add(op: str, a: int = 0, b: int = 0) -> None:
        nonlocal used
        steps.append((op, a, b))
        used = {"eval": used + a, "shift": used - b, "truncate": a, "clear": 0}[op]

    if full:
        # Fill the cache and shift as llama-server does, until new tokens have wrapped around twice.
        for keep in (1, 5, 1, 40):
            add("eval", n_ctx - 1 - used)
            add("shift", keep, (used - keep) // 2)
        add("eval", 3)
        add("clear")
    add("eval", 8 if short else 24)
    for _ in range(3 if short else 14):
        op = rng.choice(["shift", "shift", "shift", "truncate", "clear"])
        if op == "clear" and rng.random() < 0.6:
            op = "shift"
        if op == "shift":
            # Sometimes twice in a row, so that rotations add up before they are applied.
            for _ in range(rng.choice([1, 1, 2])):
                if used < 2:
                    break
                keep = rng.randint(0, used - 2)
                add("shift", keep, rng.randint(1, used - keep - 1))
        elif op == "truncate":
            add("truncate", rng.randint(1, used - 1))
        else:
            add("clear")
        add("eval", rng.randint(1, 2 if short else 12) + (6 if used < 8 else 0))
    return steps


# Architectures in which every token sees the whole text, so that there is no next token.
SEES_ALL = {"dream", "llada", "llada-moe", "rnd1"}

# Architectures without logits, for which the vector of each token takes their place.
ENCODES = {"wavtokenizer-dec", "kokoro", "tiny-voca", "t5encoder", "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "neo-bert", "modern-bert", "eurobert", "gemma-embedding", "gemma-embedding2", "llama-embed"}


# Architectures with layers that keep a state instead of keys and values. It can't go back, so that all tokens must be forgotten instead.
CARRIES = {"qwen4exp", "glm5-next", "deepseek4", "deepseek41", "inkling2", "inkling2_loop", "kimi-k3", "kimi-k31", "minimax-01", "zonos3", "metis16", "zaya1", "clover_moe", "lfm3", "kimi-linear", "bailingmoe3", "qwen3next", "qwen35", "qwen35moe", "mamba", "mamba2", "jamba", "falcon-h1", "granitehybrid", "nemotron_h", "nemotron_h_moe", "plamo2", "lfm2", "lfm2moe", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7"}


def architecture(model: str) -> str:
    """`general.architecture` of a file that may have tensors of types that `parse_gguf_bytes` doesn't know."""
    key = b"general.architecture"
    with open(model, "rb") as f:
        start = f.read(1 << 20)
    at = start.index(struct.pack("<Q", len(key)) + key) + 8 + len(key)
    kind, size = struct.unpack_from("<IQ", start, at)
    if kind != 8:
        raise ValueError("general.architecture isn't text")
    return start[at + 12 : at + 12 + size].decode()


# llama-cpp-python has values of its own for these. Negative ones let llama.cpp read the file's, as its own programs do.
FROM_THE_FILE = {"yarn_ext_factor": -1.0, "yarn_attn_factor": -1.0, "yarn_beta_fast": -1.0, "yarn_beta_slow": -1.0}


def open_whole(model: str, n_ctx: int) -> Any:
    """The model with full precision for keys and values, set up for `read_whole` if it needs that."""
    from llama_cpp import Llama  # type: ignore

    more = {"embedding": True, "pooling_type": 0} if architecture(model) in ENCODES | DECIDES else {}
    return Llama(model_path=model, n_ctx=n_ctx, logits_all=True, type_k=0, type_v=0, verbose=False, **FROM_THE_FILE, **more)


def cmd_dump_cache(args: argparse.Namespace) -> int:
    """Run context shifts, truncations and clears in llama.cpp and record a hash of the logits after each."""
    import llama_cpp  # type: ignore

    runs = []
    for index, model in enumerate(args.model):
        rng = random.Random(args.seed + index)
        short = args.short and Path(model).stat().st_size > 100_000_000
        llm = open_whole(model, 256)
        memory = llama_cpp.llama_get_memory(llm.ctx)
        steps = []
        arch = llm.metadata["general.architecture"]
        if arch in DECIDES:
            for count in (2, 3, 4, 9, 33, 100, 256):
                tokens = [rng.randrange(llm.n_vocab()) for _ in range(count)]
                marks = random_parts(rng, count, arch)
                digest = hashlib.sha256(decide(llm, tokens, marks).astype("<f4").tobytes())
                steps.append({"op": "decide", "a": 0, "b": 0, "tokens": tokens, "logits_sha256": digest.hexdigest(), "marks": marks})
            runs.append({"model": Path(model).as_posix().split("models/")[-1], "ctx": llm.n_ctx(), "steps": steps})
            print(f"{Path(model).name}: {len(steps)} texts")
            llm.close()
            continue
        if arch in SEES_ALL | ENCODES:
            for count in (1, 2, 3, 33, 100, 256):
                tokens = [rng.randrange(llm.n_vocab()) for _ in range(count)]
                digest = hashlib.sha256(read_whole(llm, tokens).astype("<f4").tobytes())
                steps.append({"op": "read", "a": 0, "b": 0, "tokens": tokens, "logits_sha256": digest.hexdigest()})
            runs.append({"model": Path(model).as_posix().split("models/")[-1], "ctx": llm.n_ctx(), "steps": steps})
            print(f"{Path(model).name}: {len(steps)} texts")
            llm.close()
            continue
        # llama.cpp divides by zero if it shifts a model with layers that have no keys, and refuses to shift some others.
        shifts = bool(llama_cpp.llama_memory_can_shift(memory))
        if shifts and Path(model).stat().st_size < 100_000_000:
            metadata = parse_gguf_bytes(Path(model).read_bytes())["metadata"]
            counts = metadata.get(f"{metadata['general.architecture']}.attention.head_count_kv")
            shifts = not isinstance(counts, list) or 0 not in counts
        carries = llm.metadata["general.architecture"] in CARRIES
        hears = llm.metadata["general.architecture"] == "t5"
        for op, a, b in cache_script(rng, llm.n_ctx(), full=index == 0, short=short):
            if hears and (op == "clear" or not steps):
                text = [rng.randrange(llm.n_vocab()) for _ in range(rng.randrange(1, 200))]
                hear(llm, text)
                steps.append({"op": "hear", "a": 0, "b": 0, "tokens": text, "logits_sha256": ""})
            if op in ("shift", "truncate") and carries:
                op, a, b = "clear", 0, 0
            if op == "shift" and not shifts:
                op, b = "truncate", 0
            if op == "truncate":
                a = min(a, llm.n_tokens)  # it has fewer tokens than the script expects if it doesn't shift
            step: dict[str, Any] = {"op": op, "a": a, "b": b, "tokens": [], "logits_sha256": ""}
            if op == "eval":
                digest = hashlib.sha256()
                for i in range(a):
                    # Greedy text with a random token now and then, so that it does not repeat itself.
                    if i == 0 or rng.random() < 0.2:
                        token = rng.randrange(llm.n_vocab())
                    else:
                        token = int(llm._scores[llm.n_tokens - 1].argmax())
                    llm.eval([token])
                    step["tokens"].append(token)
                    digest.update(llm._scores[llm.n_tokens - 1].astype("<f4").tobytes())
                step["logits_sha256"] = digest.hexdigest()
            elif op == "shift":
                used = llm.n_tokens
                if not llama_cpp.llama_memory_seq_rm(memory, 0, a, a + b):
                    raise ValueError("llama_memory_seq_rm failed")
                llama_cpp.llama_memory_seq_add(memory, 0, a + b, used, -b)
                llm.n_tokens = used - b
            elif op == "truncate":
                if not llama_cpp.llama_memory_seq_rm(memory, 0, a, -1):
                    raise ValueError("llama_memory_seq_rm failed")
                llm.n_tokens = a
            else:
                llama_cpp.llama_memory_clear(memory, True)
                llm.n_tokens = 0
            steps.append(step)
        runs.append({"model": Path(model).as_posix().split("models/")[-1], "ctx": llm.n_ctx(), "steps": steps})
        print(f"{Path(model).name}: {sum(len(s['tokens']) for s in steps)} tokens, {len(steps)} steps")
        del memory
        llm.close()
    Path(args.output).write_text(
        '{"runs": [\n' + ",\n".join(
            f'{{"model": {json.dumps(r["model"])}, "ctx": {r["ctx"]}, "steps": [\n'
            + ",\n".join(json.dumps(s) for s in r["steps"]) + "\n]}" for r in runs
        ) + "\n]}\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output}")
    return 0


def cmd_dump_sincos(args: argparse.Namespace) -> int:
    """Record glibc's sinf and cosf for negative angles, which K-shift uses."""
    import ctypes as ct

    libm = ct.CDLL("libm.so.6")
    libm.sinf.restype = libm.cosf.restype = ct.c_float
    libm.sinf.argtypes = libm.cosf.argtypes = [ct.c_float]

    def bits(x: float) -> int:
        return struct.unpack("<I", struct.pack("<f", x))[0]

    positive = json.loads((FIXTURES_DIR / "golden" / "ref_sincos.json").read_text(encoding="utf-8"))["cases"]
    xs = {c["x"] | 0x80000000 for c in positive}
    # Where the nearest multiple of pi/2 changes, and just around it.
    for k in range(0, 80):
        middle = bits(-(2 * k + 1) * math.pi / 4)
        xs.update(range(middle - 2, middle + 3))
    cases = []
    for x in sorted(xs):
        value = struct.unpack("<f", struct.pack("<I", x))[0]
        cases.append({"x": x, "sin": bits(libm.sinf(value)), "cos": bits(libm.cosf(value))})
    Path(args.output).write_text(json.dumps({"cases": cases}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} cases to {args.output}")
    return 0


SUITE_PROMPTS = [
    "Once upon a time",
    "",
    "Lily and Tom",
    "The dragon was very sad because",
    "\"Hello!\" said the cat. \"What's your name?\"",
    "One day, 3 birds & 12 fish went to the caf\u00e9.\n\nThey",
    "\u4f60\u597d \U0001f600",
    "Tim had a toy car. He liked to play with it every day. One day, his friend Sam came to visit. "
    "Sam saw the car and wanted to play too. Tim did not want to share. Sam was sad and went home. "
    "Tim's mom said,",
]


def read_whole(llm: Any, tokens: list[int]) -> Any:
    """The logits, or the vectors if there are none, of every token of a text evaluated as one batch. llama-cpp-python can't do it for models without a cache."""
    import llama_cpp  # type: ignore
    import numpy as np  # type: ignore

    batch = llama_cpp.llama_batch_init(len(tokens), 0, 1)
    batch.n_tokens = len(tokens)
    for i, token in enumerate(tokens):
        batch.token[i], batch.pos[i], batch.n_seq_id[i], batch.logits[i] = token, i, 1, 1
        batch.seq_id[i][0] = 0
    # Llama-Embed has a cache, though every text is read as a whole.
    memory = llama_cpp.llama_get_memory(llm.ctx)
    if memory:
        llama_cpp.llama_memory_clear(memory, True)
    # With the other call, no token of T5's encoder would see those after it.
    run = llama_cpp.llama_encode if llm.metadata["general.architecture"] == "t5encoder" else llama_cpp.llama_decode
    if run(llm.ctx, batch) != 0:
        raise ValueError("llama.cpp failed")
    llama_cpp.llama_batch_free(batch)
    if llm.metadata["general.architecture"] in ENCODES:
        logits = np.ctypeslib.as_array(llama_cpp.llama_get_embeddings(llm.ctx), shape=(len(tokens), llama_cpp.llama_model_n_embd_out(llm.model)))
    else:
        logits = np.ctypeslib.as_array(llama_cpp.llama_get_logits(llm.ctx), shape=(len(tokens), llm.n_vocab()))
    return np.array(logits, dtype=np.float32)


def hear(llm: Any, tokens: list[int]) -> int:
    """Lets the first half of an encoder-decoder model read a text, and returns the token that the other half starts with."""
    import llama_cpp  # type: ignore

    batch = llama_cpp.llama_batch_init(len(tokens), 0, 1)
    batch.n_tokens = len(tokens)
    for i, token in enumerate(tokens):
        batch.token[i], batch.pos[i], batch.n_seq_id[i], batch.logits[i] = token, i, 1, 1
        batch.seq_id[i][0] = 0
    # Its positions would have to go on from the other half's.
    llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(llm.ctx), True)
    llm.n_tokens = 0
    if llama_cpp.llama_encode(llm.ctx, batch) != 0:
        raise ValueError("llama_encode failed")
    llama_cpp.llama_batch_free(batch)
    start = llama_cpp.llama_model_decoder_start_token(llm.model)
    return llm.token_bos() if start < 0 else start


# Architectures that score options.
DECIDES = {"clef", "vllm-decision2"}


def random_parts(rng: random.Random, count: int, arch: str) -> list[int]:
    """What each token of a text belongs to, as `llama_decision_order` numbers it. The questions of the last kind of text have many options."""
    asks = 1 if arch == "vllm-decision2" else rng.randint(1, max(1, min(5, count // 8)))
    while True:
        marks = [0] * rng.randint(0, max(0, count // 4))
        for _ in range(asks):
            marks += [rng.randint(1, 3)] * rng.randint(1, 4)
            for _ in range(rng.randint(1, max(1, count // (8 * asks)))):
                marks += [0] * rng.randint(1, 2) + [4] * rng.randint(1, 3)
            marks += [0] * rng.randint(1, 2)
        if len(marks) <= count:
            return marks + [0] * (count - len(marks))
        if count < 8:
            return [0] * (count - 3) + [1, 0, 4] if count > 2 else [1, 4]


def decide(llm: Any, tokens: list[int], marks: list[int]) -> Any:
    """The score of each option in a text. llama-cpp-python doesn't know the functions for it."""
    import ctypes as ct

    import llama_cpp  # type: ignore
    import numpy as np  # type: ignore

    lib = llama_cpp.llama_cpp._lib
    pointer, number = ct.c_void_p, ct.c_int32
    init, free, add, place, output = (getattr(lib, f"llama_batch_ext_{name}") for name in ("init", "free", "add_token", "set_pos", "set_output_embd"))
    mark = getattr(lib, "_Z34llama_batch_ext_set_decision_orderP15llama_batch_exti20llama_decision_order")
    run = getattr(lib, "_ZN13llama_context6decodeERK15llama_batch_ext")
    init.restype, init.argtypes = pointer, [pointer]
    free.restype, free.argtypes = None, [pointer]
    add.restype, add.argtypes = number, [pointer, number, number]
    place.restype, place.argtypes = ct.c_bool, [pointer, number, ct.POINTER(number)]
    output.restype, output.argtypes = ct.c_bool, [pointer, number, ct.c_bool]
    mark.restype, mark.argtypes = ct.c_bool, [pointer, number, number]
    run.restype, run.argtypes = ct.c_int, [pointer, pointer]

    memory = llama_cpp.llama_get_memory(llm.ctx)
    if memory:
        llama_cpp.llama_memory_clear(memory, True)
    batch = init(llm.ctx)
    for i, (token, part) in enumerate(zip(tokens, marks)):
        # Each function says whether it worked.
        if add(batch, 0, token) != i or not place(batch, i, (number * 4)(i, i, i, i)) or not output(batch, i, True) or not mark(batch, i, part):
            raise ValueError("a token doesn't fit in the batch")
    if run(llm.ctx, batch) != 0:
        raise ValueError("llama.cpp failed")
    free(batch)
    scores = np.array(np.ctypeslib.as_array(llama_cpp.llama_get_embeddings(llm.ctx), shape=(len(tokens),)), dtype=np.float32)
    options = sum(1 for i, part in enumerate(marks) if part == 4 and (i == 0 or marks[i - 1] != 4))
    # Clef scores options that aren't there too.
    if not np.isfinite(scores[:options]).all() or llm.metadata["general.architecture"] != "clef" and scores[options:].any():
        raise ValueError(f"expected {options} scores")
    return scores[:options]


def whole_text_jobs(llm: Any, max_tokens: int) -> tuple[list[dict[str, Any]], list[Any]]:
    """Texts of different lengths, and the logits of all their tokens."""
    rng = random.Random(0)
    jobs, refs = [], []
    for index, prompt in enumerate(SUITE_PROMPTS):
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=False)
        if not tokens:
            continue
        # The first two stay as short as they are, one with a single token. The others go on at random.
        extra = [rng.randrange(llm.n_vocab()) for _ in range(min(index * max_tokens // 2 if index > 1 else 0, llm.n_ctx() - len(tokens)))]
        marks: list[int] = []
        if llm.metadata["general.architecture"] in DECIDES:
            if len(tokens) + len(extra) < 2:
                continue
            marks = random_parts(rng, len(tokens) + len(extra), llm.metadata["general.architecture"])
            refs.extend(decide(llm, tokens + extra, marks).reshape(-1, 1))
        else:
            refs.extend(read_whole(llm, tokens + extra))
        jobs.append({"prompt": prompt, "prompt_tokens": tokens, "generated_tokens": extra, "heard": [], "start": 0, "marks": marks})
    return jobs, refs


def cmd_parity_suite(args: argparse.Namespace) -> int:
    """Teacher-force llama.cpp's greedy tokens through llama.blood and compare logits at every step."""
    import numpy as np  # type: ignore

    llm = open_whole(args.model, args.n_ctx)
    jobs, refs = [], []
    whole = llm.metadata["general.architecture"] in SEES_ALL | ENCODES | DECIDES
    if whole:
        jobs, refs = whole_text_jobs(llm, args.max_tokens)
    rng = random.Random(1)
    for index, prompt in enumerate([] if whole else SUITE_PROMPTS):
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=False)
        if not tokens:
            continue  # an empty prompt for a model without a BOS token: nothing to evaluate
        llm.reset()
        heard: list[int] = []
        prompt_tokens = tokens
        if llm.metadata["general.architecture"] == "t5":
            # The first half gets the prompt, for later ones with random tokens after it.
            heard = tokens + [rng.randrange(llm.n_vocab()) for _ in range(index * 8 if index > 1 else 0)]
            tokens = [hear(llm, heard)]
        # One token per call, as llama.blood does. llama.cpp uses other kernels for batches, and its own
        # results then change: by up to 0.49 in a Q4_K_M logit.
        for token in tokens:
            llm.eval([token])
        generated: list[int] = []
        while len(generated) < args.max_tokens:
            row = np.array(llm._scores[llm.n_tokens - 1], dtype=np.float32)
            refs.append(row)
            generated.append(int(row.argmax()))
            if generated[-1] == llm.token_eos():
                break
            llm.eval([generated[-1]])
        jobs.append({"prompt": prompt, "prompt_tokens": prompt_tokens, "generated_tokens": generated, "heard": heard, "start": tokens[0], "marks": []})

    with tempfile.TemporaryDirectory() as tmp:
        jobs_path, out_path = Path(tmp) / "jobs.json", Path(tmp) / "logits.f32"
        jobs_path.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        subprocess.run([args.tool, args.model, str(jobs_path), str(out_path), *(["--guesses"] if args.guesses else [])], check=True)
        cand = np.fromfile(out_path, dtype="<f4")
    ref = np.stack(refs)
    if cand.size != ref.size:
        raise ValueError(f"Expected {ref.size} logits, got {cand.size}")
    cand = cand.reshape(ref.shape)
    # Some models have no logits for tokens that they only read.
    mute = np.isneginf(ref).all(axis=0)
    if not np.isneginf(cand[:, mute]).all():
        raise ValueError("Logits for tokens without any in llama.cpp")
    ref, cand = ref[:, ~mute], cand[:, ~mute]
    if not (np.isfinite(ref).all() and np.isfinite(cand).all()):
        raise ValueError("Non-finite logits (NaN/Inf)")

    def log_softmax(x: Any) -> Any:
        x = x.astype(np.float64)
        x = x - x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    lp, lq = log_softmax(ref), log_softmax(cand)
    r64, c64 = ref.astype(np.float64), cand.astype(np.float64)
    cosine = (r64 * c64).sum(1) / np.sqrt((r64**2).sum(1) * (c64**2).sum(1))
    metrics = {
        "prompts": len(jobs),
        "steps": len(refs),
        "max_abs_diff": float(np.abs(r64 - c64).max()),
        "mean_kl_divergence": float((np.exp(lp) * (lp - lq)).sum(1).mean()),
        "top1_match_rate": float((ref.argmax(1) == cand.argmax(1)).mean()),
        "mean_cosine_sim": float(cosine.mean()),
        "identical_logits": float((ref == cand).mean()),
    }
    ok, failures = evaluate_gates(metrics, args.tier)
    print(json.dumps({"model": args.model, "tier": args.tier, "passed": ok, "metrics": metrics, "failures": failures}))
    return 0 if ok else 1


class Drafter:
    """A draft model in llama.cpp, driven like `common/speculative.cpp` does it, but reading one token at a time."""

    def __init__(self, path: str, target: Any) -> None:
        import llama_cpp as lc  # type: ignore

        self.lc, self.target = lc, target
        self.arch = architecture(path)
        # Layers at the end of a model that guess further tokens.
        self.own = self.arch not in ("eagle3", "gemma4-assistant", "dflash")
        options = lc.llama_model_default_params()
        options.load_mtp = self.own
        self.model = lc.llama_model_load_from_file(path.encode(), options)
        if not self.model:
            raise ValueError(f"llama.cpp can't load {path}")
        self.heads = max(1, lc.llama_model_n_layer_nextn(self.model)) if self.own else 0
        params = lc.llama_context_default_params()
        params.n_ctx = params.n_batch = params.n_ubatch = target.n_ctx()
        params.type_k = params.type_v = 0
        params.flash_attn_type = 0
        params.ctx_other = target.ctx
        if self.arch == "gemma4-assistant" or self.own:
            # Only then does a batch take states. 1 stands for LLAMA_CONTEXT_TYPE_MTP.
            params.ctx_type = 1
        self.ctx = lc.llama_init_from_model(self.model, params)
        if not self.ctx:
            raise ValueError(f"llama.cpp can't use {path}")
        # The most guesses of a block, how many of its rows say nothing about the first, and what a row of `states` has.
        self.most, self.waits, self.used = GUESSED, 0, 0
        if self.arch == "dflash":
            self.read_block(path)
        self.dim, self.wide = lc.llama_model_n_embd(self.model), lc.llama_model_n_embd(target.model)
        layers = lc.llama_model_n_layer(target.model)
        ids = lc.llama_model_target_layer_ids(self.model)
        self.reads = [ids[i] for i in range(lc.llama_model_target_layer_ids_n(self.model))]
        self.layers = layers
        for layer in self.reads:
            if layer < layers:
                lc.llama_set_embeddings_layer_inp(target.ctx, layer, True)
        if self.arch == "gemma4-assistant" or self.own or layers in self.reads:
            lc.llama_set_embeddings_nextn(target.ctx, True, False)
        lc.llama_set_embeddings_nextn(self.ctx, True, self.arch != "dflash")
        self.batch = lc.llama_batch_ext_init(self.ctx)
        if self.heads > 1:
            self.most = self.heads
        self.clear()

    def read_block(self, path: str) -> None:
        """What `common/speculative.cpp` reads of a DFlash model."""
        def number(key: str, other: int) -> int:
            text = ctypes.create_string_buffer(64)
            found = self.lc.llama_model_meta_val_str(self.model, key.encode(), text, 64) >= 0
            return {"true": 1, "false": 0}.get(text.value.decode()) if text.value in (b"true", b"false") else int(text.value) if found else other

        with open(path, "rb") as f:
            start = f.read(1 << 22)
        size, scorer = number("dflash.block_size", 16), number("lilicorr.candidate_topk", 0)
        self.waits = 0 if b"markov_w1.weight" in start and number("dflash.sample_from_anchor", 1) else 1
        self.most = size - self.waits
        self.mask = number("tokenizer.ggml.mask_token_id", -1)
        self.whole = size if scorer else 0
        top = number("dflash.selector_top_k", scorer)
        self.used = 1 if b"conf_proj.weight" in start else top + top * top
        self.lc.llama_set_causal_attn(self.ctx, bool(number("dflash.attention.causal", 0)))

    def clear(self) -> None:
        self.pos, self.state = 0, None
        if self.own:
            import numpy as np  # type: ignore

            self.state = np.zeros(self.lc.llama_model_n_embd_out(self.model), dtype=np.float32)
        memory = self.lc.llama_get_memory(self.ctx)
        # The assistant's memory is the target's.
        if memory and self.arch != "gemma4-assistant":
            self.lc.llama_memory_clear(memory, True)

    def vector(self, values: Any) -> Any:
        import numpy as np  # type: ignore

        self.kept = np.ascontiguousarray(values, dtype=np.float32)
        return self.lc.llama_embd(self.kept.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 1, self.kept.size)

    def copy(self, pointer: Any, size: int) -> Any:
        import numpy as np  # type: ignore

        if not pointer:
            raise ValueError("llama.cpp has no such vector")
        return np.array(np.ctypeslib.as_array(pointer, shape=(size,)), dtype=np.float32)

    def process(self, kind: int) -> None:
        if self.lc.llama_process(self.ctx, kind, self.batch) != 0:
            raise ValueError("llama.cpp failed")

    def run_own(self, head: int, tokens: list[int], states: list[Any]) -> tuple[Any, Any]:
        """Lets one of several layers read tokens and states from `self.pos` on, and returns the logits and the state of the last one."""
        self.lc.llama_set_nextn_layer_offset(self.ctx, head)
        made = None, None
        for i, (token, state) in enumerate(zip(tokens, states)):
            made = self.step(token, state, self.pos + i)
        return made

    def forget(self) -> None:
        """Drops the tokens from `self.pos` on."""
        self.lc.llama_memory_seq_rm(self.lc.llama_get_memory(self.ctx), 0, self.pos, -1)

    def step(self, token: int, state: Any, pos: int) -> tuple[Any, Any]:
        """The logits and the state that a token with a state gives."""
        lc = self.lc
        lc.llama_batch_ext_clear(self.batch)
        put = lc.llama_batch_ext_set_embd_state if self.arch == "gemma4-assistant" or self.own else lc.llama_batch_ext_set_embd_token
        if lc.llama_batch_ext_add_token(self.batch, 0, token) != 0 or not put(self.batch, 0, self.vector(state)) \
                or not lc.llama_batch_ext_set_pos(self.batch, 0, (lc.llama_pos * 4)(pos, pos, pos, 0)) or not lc.llama_batch_ext_set_output_logits(self.batch, 0, True):
            raise ValueError("a token doesn't fit in the batch")
        self.process(1)
        return (self.copy(lc.llama_get_logits_ith(self.ctx, 0), self.target.n_vocab()),
                self.copy(lc.llama_get_embeddings_nextn_ith(self.ctx, 0), lc.llama_model_n_embd_out(self.model)))

    def taken(self) -> Any:
        """What the target's layers read for its last token."""
        import numpy as np  # type: ignore

        lc = self.lc
        parts = [self.copy(lc.llama_get_embeddings_nextn(self.target.ctx), lc.llama_model_n_embd_out(self.target.model)) if layer == self.layers
                 else self.copy(lc.llama_get_embeddings_layer_inp(self.target.ctx, layer), self.wide)
                 for layer in (self.reads or [self.layers])]
        return np.concatenate(parts)

    def follow(self, token: int) -> None:
        """Reads a token that the target has just read."""
        if self.arch == "gemma4-assistant":
            self.state = self.taken()
            self.pos += 1
            return
        lc = self.lc
        if self.own:
            for head in range(self.heads):
                self.forget()
                self.run_own(head, [token], [self.state])
            self.state = self.taken()
            self.pos += 1
            return
        if self.arch == "dflash":
            lc.llama_batch_ext_clear(self.batch)
            lc.llama_batch_ext_add_embd(self.batch, 0, self.vector(self.taken()))
            lc.llama_batch_ext_set_pos(self.batch, 0, (lc.llama_pos * 4)(self.pos, self.pos, self.pos, 0))
            self.process(1)
            if self.whole:
                self.state = self.copy(lc.llama_get_embeddings_nextn(self.ctx), self.dim)
            self.pos += 1
            return
        if self.state is not None:
            self.step(token, self.state, self.pos)
            self.pos += 1
        lc.llama_batch_ext_clear(self.batch)
        lc.llama_batch_ext_add_embd(self.batch, 0, self.vector(self.taken()))
        lc.llama_batch_ext_set_pos(self.batch, 0, (lc.llama_pos * 4)(self.pos, self.pos, self.pos, 0))
        lc.llama_batch_ext_set_output_embd(self.batch, 0, True)
        self.process(0)
        self.state = self.copy(lc.llama_get_embeddings_nextn(self.ctx), self.dim)

    def guess(self, last: int, count: int) -> tuple[list[Any], list[Any]]:
        """The logits and states of guesses for the tokens after `last`."""
        if self.arch == "dflash":
            return self.guess_block(last, count)
        token, state = last, self.state
        logits, states = [], []
        if self.heads > 1:
            read, before = [last], [self.state]
            for head in range(min(count, self.heads)):
                self.forget()
                row, state = self.run_own(head, read, before)
                read.append(int(row.argmax()))
                before.append(state)
                logits.append(row)
                states.append(state)
            self.forget()
            return logits, states
        for i in range(count):
            row, state = self.step(token, state, self.pos if self.arch == "gemma4-assistant" else self.pos + i)
            token = int(row.argmax())
            logits.append(row)
            states.append(state)
        if self.arch != "gemma4-assistant":
            self.lc.llama_memory_seq_rm(self.lc.llama_get_memory(self.ctx), 0, self.pos, -1)
        return logits, states

    def guess_block(self, last: int, count: int) -> tuple[list[Any], list[Any]]:
        lc = self.lc
        n = self.whole or count + self.waits
        lc.llama_batch_ext_clear(self.batch)
        kept = self.vector(self.state) if self.whole else None
        for i in range(n):
            pos = self.pos + i
            if lc.llama_batch_ext_add_token(self.batch, 0, self.mask if i else last) != i or kept is not None and not lc.llama_batch_ext_set_embd_state(self.batch, i, kept) \
                    or not lc.llama_batch_ext_set_pos(self.batch, i, (lc.llama_pos * 4)(pos, pos, pos, 0)) or not lc.llama_batch_ext_set_output_logits(self.batch, i, True):
                raise ValueError("a token doesn't fit in the batch")
        self.process(1)
        logits = [self.copy(lc.llama_get_logits_ith(self.ctx, i), self.target.n_vocab()) for i in range(n)]
        states = []
        if self.used:
            rows = self.copy(lc.llama_get_embeddings_nextn(self.ctx), n * self.dim).reshape(n, self.dim)
            states = [row[: self.used] for row in rows]
        lc.llama_memory_seq_rm(lc.llama_get_memory(self.ctx), 0, self.pos, -1)
        return logits, states


# As in tools/parity/main.blood.
GUESSED = 4


def cmd_draft_suite(args: argparse.Namespace) -> int:
    """Let a draft model guess at several places of the target's texts, in llama.cpp and in llama.blood, and compare every number."""
    import numpy as np  # type: ignore

    llm = open_whole(args.target, 256)
    drafter = Drafter(args.model, llm)
    jobs, refs, agreed = [], [], 0
    for prompt in SUITE_PROMPTS:
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True, special=False)
        if not tokens:
            continue
        llm.reset()
        # It needs an empty cache for the next text, too.
        llm._ctx.kv_cache_clear()
        drafter.clear()
        for token in tokens:
            llm.eval([token])
            drafter.follow(token)
        generated: list[int] = []
        part = 0
        while len(generated) < args.max_tokens:
            last = int(np.array(llm._scores[llm.n_tokens - 1]).argmax())
            logits, states = drafter.guess(last, drafter.most if part % 2 == 0 or drafter.arch != "dflash" and drafter.heads < 2 else min(3, drafter.most))
            refs += logits + states
            part += 1
            for i in range(min(1 + part % 3, args.max_tokens - len(generated))):
                generated.append(last)
                llm.eval([last])
                drafter.follow(last)
                last = int(np.array(llm._scores[llm.n_tokens - 1]).argmax())
                agreed += last == int(logits[i + drafter.waits].argmax()) if i + drafter.waits < len(logits) else 0
        jobs.append({"prompt": prompt, "prompt_tokens": tokens, "generated_tokens": generated, "heard": [], "start": 0, "marks": []})
    with tempfile.TemporaryDirectory() as tmp:
        jobs_path, out_path = Path(tmp) / "jobs.json", Path(tmp) / "logits.f32"
        jobs_path.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
        subprocess.run([args.tool, args.target, str(jobs_path), str(out_path), "--draft", args.model], check=True)
        cand = np.fromfile(out_path, dtype="<f4")
    ref = np.concatenate(refs)
    if cand.size != ref.size:
        raise ValueError(f"Expected {ref.size} numbers, got {cand.size}")
    if np.isnan(ref).any():
        raise ValueError("NaN in llama.cpp")
    same = ref == cand
    ok = bool(same.all())
    known = np.isfinite(ref) & np.isfinite(cand)
    print(json.dumps({"model": args.model, "target": args.target, "passed": ok, "numbers": int(ref.size), "identical": float(same.mean()), "first_difference": None if ok else int(np.argmin(same)),
                      "max_abs_diff": float(np.abs(ref[known].astype(np.float64) - cand[known]).max()), "right_guesses": agreed}))
    return 0 if ok else 1


BENCH_KEY = ("cpu", "model", "threads", "depth", "test")


def find_regressions(history: list[dict[str, Any]], new: list[dict[str, Any]], tolerance: float) -> list[str]:
    """Compare each new record with the latest one for the same work on the same CPU.

    The compared number is llama.blood's speed divided by llama-bench's, measured in turns, so that a hot or
    busy computer slows both down.
    """
    last = {tuple(r[k] for k in BENCH_KEY): r for r in history}
    problems = []
    for r in new:
        before = last.get(tuple(r[k] for k in BENCH_KEY))
        if before and r["ratio"] < before["ratio"] * (1 - tolerance):
            problems.append(
                f"{r['model']} {r['test']} depth={r['depth']} threads={r['threads']}: "
                f"{r['ratio']:.3f} of llama.cpp's speed, was {before['ratio']:.3f} at {before['commit']}"
            )
    return problems


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    raise ValueError("No CPU name in /proc/cpuinfo")


def cmd_bench_suite(args: argparse.Namespace) -> int:
    """Time prompts (pp) and generation (tg) as llama-bench does, in turns with llama-bench itself."""
    history_path = Path(args.history)
    history = []
    if history_path.exists():
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
    cpu, date = cpu_name(), time.strftime("%Y-%m-%d")
    new = []
    for model, threads, depth in itertools.product(args.model, args.threads or [1, 8], args.depth or [0, 512]):
        common = ["-m", model, "-t", str(threads), "-d", str(depth), "-p", str(args.n_prompt), "-n", str(args.n_gen)]
        ours: dict[str, list[float]] = {"pp": [], "tg": []}
        theirs: dict[str, list[float]] = {"pp": [], "tg": []}
        for _ in range(args.rounds):
            run = subprocess.run([args.tool, *common, "-r", "2"], check=True, capture_output=True, text=True)
            report = json.loads(run.stdout)
            if report["threads"] != threads:
                raise ValueError(f"{args.tool} used {report['threads']} threads instead of {threads}")
            for test in ours:
                ours[test] += report[test]
            run = subprocess.run(
                [args.llama_bench, *common, "-r", "2", "-fa", "off", "-o", "json"],
                check=True, capture_output=True, text=True,
            )
            for entry in json.loads(run.stdout):
                theirs["pp" if entry["n_prompt"] else "tg"] += entry["samples_ts"]
        for test, count in (("pp", args.n_prompt), ("tg", args.n_gen)):
            mine, reference = statistics.median(ours[test]), statistics.median(theirs[test])
            new.append({
                "commit": args.commit, "date": date, "cpu": cpu, "model": Path(model).name, "threads": threads,
                "depth": depth, "test": f"{test}{count}", "llama.blood": round(mine, 1), "llama_bench": round(reference, 1),
                "ratio": round(mine / reference, 3),
            })
            print(json.dumps(new[-1]), flush=True)
    problems = find_regressions(history, new, args.tolerance)
    for problem in problems:
        print(f"SLOWER: {problem}")
    if not problems and args.record:
        with history_path.open("a", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)
    print(json.dumps({"passed": not problems, "measured": len(new), "recorded": bool(args.record and not problems)}))
    return 1 if problems else 0


def cmd_compare_logits(args: argparse.Namespace) -> int:
    vocab_size = args.vocab_size
    golden = Path(args.ref).parent / "ref_golden.json"
    if vocab_size is None and golden.is_file():
        vocab_size = json.loads(golden.read_text(encoding="utf-8"))["vocab_size"]
    ref = load_logits_file(Path(args.ref), vocab_size)
    cand = load_logits_file(Path(args.cand), vocab_size)
    metrics = compare_logit_rows(ref, cand)
    ok, failures = evaluate_gates(metrics, args.tier)
    report = {"tier": args.tier, "passed": ok, "metrics": metrics, "failures": failures}
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


def compare_token_files(ref: Any, cand: Any, field: str = "generated") -> dict[str, Any]:
    """Compare one token field, and also the prompts whenever both sides record them."""
    def _ids(obj: Any, name: str) -> list[int]:
        if isinstance(obj, dict):
            keys = ("prompt_tokens",) if name == "prompt" else ("generated_tokens", "tokens")
            obj = next((obj[k] for k in keys if k in obj), None)
        if not isinstance(obj, list) or not obj:
            raise ValueError(f"No {name} token IDs found")
        return [int(x) for x in obj]

    res = compare_token_sequences(_ids(ref, field), _ids(cand, field))
    res["field"] = field
    if field == "generated" and all(isinstance(o, dict) and "prompt_tokens" in o for o in (ref, cand)):
        res["prompt_match"] = _ids(ref, "prompt") == _ids(cand, "prompt")
        res["exact_match"] = res["exact_match"] and res["prompt_match"]
    return res


def cmd_compare_tokens(args: argparse.Namespace) -> int:
    ref, cand = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.ref, args.cand))
    res = compare_token_files(ref, cand, args.field)
    print(json.dumps(res, indent=2))
    return 0 if res["exact_match"] else 1


def cmd_verify_sse(args: argparse.Namespace) -> int:
    payload = json.dumps({
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "temperature": 0.0,
        "max_tokens": args.max_tokens,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        args.url,
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        status = resp.status
        body = resp.read()
    # Split on "\n" only: str.splitlines() would also split on U+2028 inside JSON text.
    res = validate_sse_stream_lines(body.decode("utf-8", errors="replace").split("\n")[:-1])
    try:
        body.decode("utf-8")
    except UnicodeDecodeError as exc:
        res["ok"] = False
        res["errors"].append(f"Stream is not valid UTF-8: {exc}")
    if status != 200:
        res["ok"] = False
        res["errors"].append(f"Unexpected HTTP status {status}")
    res["http_status"] = status
    res["content_type"] = ctype
    if "text/event-stream" not in ctype.lower():
        res["ok"] = False
        res["errors"].append(f"Unexpected Content-Type: {ctype!r}")
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


def file_sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cmd_convert_suite(args: argparse.Namespace) -> int:
    """Converts models with llama-blood-convert and compares the files with those of llama.cpp's converter."""
    fixture = json.loads((FIXTURES_DIR / "convert.json").read_text(encoding="utf-8"))
    same = total = 0
    for model in fixture["models"]:
        folder = Path(args.models) / model["folder"]
        for name, want in model["inputs"].items():
            if not (folder / name).is_file():
                print(f"missing {folder / name}: download {model['repo']} from Hugging Face", file=sys.stderr)
                return 1
            if file_sha256(folder / name) != want:
                print(f"{folder / name} isn't the version that the reference was made from", file=sys.stderr)
                return 1
        for outtype, want in model["outputs"].items():
            with tempfile.TemporaryDirectory(dir=args.work) as work:
                out = Path(work) / "out.gguf"
                subprocess.run([args.tool, str(folder), "--outtype", outtype, "--outfile", str(out)], check=True)
                got = file_sha256(out)
            total += 1
            same += got == want
            print(f"{model['folder']} {outtype}: {'same bytes' if got == want else 'DIFFERENT'}")
    print(json.dumps({"passed": same == total, "same": same, "files": total}))
    return 0 if same == total else 1


def main() -> int:
    p = argparse.ArgumentParser(description="llama.blood vs. llama.cpp parity verification harness")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("self-test", help="Run built-in verification suite")
    sp.set_defaults(func=cmd_self_test)

    sp = sub.add_parser("inspect-gguf", help="Validate GGUF v3 header, metadata, and tensors")
    sp.add_argument("model")
    sp.set_defaults(func=cmd_inspect_gguf)

    sp = sub.add_parser("make-fixture", help="Write synthetic GGUF v3 smoke-test fixture")
    sp.add_argument("-o", "--output", default="synthetic_valid.gguf")
    sp.add_argument("--alignment", type=int, default=32)
    sp.set_defaults(func=cmd_make_fixture)

    sp = sub.add_parser("make-malformed", help="Write malformed GGUF cases to disk")
    sp.add_argument("-o", "--out-dir", default=str(FIXTURES_DIR / "malformed"))
    sp.set_defaults(func=cmd_make_malformed)

    sp = sub.add_parser("check-fixtures", help="Verify checked-in fixtures match generated data")
    sp.set_defaults(func=cmd_check_fixtures)

    sp = sub.add_parser("quant-vectors", help="Emit deterministic quant/FP16 JSON test vectors")
    sp.add_argument("-o", "--output", default="quant_vectors.json")
    sp.add_argument("--seed", type=int, default=20261223)
    sp.set_defaults(func=cmd_quant_vectors)

    sp = sub.add_parser("dump-ref", help="Dump golden tokens & per-step logits via llama-cpp-python")
    sp.add_argument("-m", "--model", required=True)
    sp.add_argument("-p", "--prompt", default="Once upon a time")
    sp.add_argument("-n", "--max-tokens", type=int, default=32)
    sp.add_argument("--n-ctx", type=int, default=512)
    sp.add_argument("-o", "--out-dir", default=str(FIXTURES_DIR / "golden"))
    sp.set_defaults(func=cmd_dump_ref)

    sp = sub.add_parser("dump-tokenizer", help="Dump tokenizer cases via llama-cpp-python")
    sp.add_argument("-m", "--model", required=True)
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_tokenizer.json"))
    sp.set_defaults(func=cmd_dump_tokenizer)

    sp = sub.add_parser("dump-chat", help="Dump chat template renders via llama-cpp-python")
    sp.add_argument("--models", default="models", help="Folder with the test models")
    sp.add_argument("--templates", required=True, help="llama.cpp's tests/test-chat-template.cpp")
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_chat.json"))
    sp.set_defaults(func=cmd_dump_chat)

    sp = sub.add_parser("dump-kernels", help="Dump ggml row dot products via llama-cpp-python")
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_kernels.json"))
    sp.set_defaults(func=cmd_dump_kernels)

    sp = sub.add_parser("dump-sampler", help="Dump sampler choices via llama-cpp-python")
    sp.add_argument("-m", "--model", required=True)
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_sampler.json"))
    sp.set_defaults(func=cmd_dump_sampler)

    sp = sub.add_parser("sampler-suite", help="Compare seeded llama-blood-cli output with llama.cpp")
    sp.add_argument("-m", "--model", required=True)
    sp.add_argument("--cli", required=True, help="Path to the built llama-blood-cli")
    sp.add_argument("-p", "--prompt", default="Once upon a time, there was")
    sp.add_argument("-n", "--max-tokens", type=int, default=200)
    sp.set_defaults(func=cmd_sampler_suite)

    sp = sub.add_parser("dump-server", help="Dump chat replies via llama-cpp-python")
    sp.add_argument("-m", "--model", required=True)
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_server.json"))
    sp.set_defaults(func=cmd_dump_server)

    sp = sub.add_parser("server-suite", help="Compare a running llama-blood-server with llama.cpp")
    sp.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    sp.add_argument("--ref", default=str(FIXTURES_DIR / "golden" / "ref_server.json"))
    sp.add_argument("--timeout", type=float, default=60.0)
    sp.set_defaults(func=cmd_server_suite)

    sp = sub.add_parser("text-suite", help="Compare JSON, schemas, grammars and chat templates with llama.cpp on random cases")
    sp.add_argument("-m", "--model", required=True, help="GGUF model whose vocabulary the grammars use")
    sp.add_argument("--tool", required=True, help="Built from tools/text")
    sp.add_argument("--ref-text", required=True, help="Built from parity/ref_text.cpp")
    sp.add_argument("--grammars", help="Folder with more grammars, such as llama.cpp's grammars/")
    sp.add_argument("--rules", help="llama.cpp's src/llama-vocab.cpp, for the ways to split texts")
    sp.add_argument("--vocab", nargs="+", help="Models with vocabularies to make tokens with, such as llama.cpp's models/ggml-vocab-*.gguf")
    sp.add_argument("--templates", help="Folder with chat templates, such as llama.cpp's models/templates/")
    sp.add_argument("--failures", help="File to add all cases to that differ, instead of printing three")
    sp.add_argument("--only", help="Which of json, why, schema, grammar, jinja, caps, chat, split and tokens to compare, with commas between")
    sp.add_argument("--count", type=int, default=2000)
    sp.add_argument("--seed", type=int, default=1)
    sp.add_argument("--dump", help="Write some of llama.cpp's answers here for the unit tests")
    sp.set_defaults(func=cmd_text_suite)

    sp = sub.add_parser("dump-libm", help="Dump the C library's expf, logf, log2f, powf, expm1f and log1pf")
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_libm.json"))
    sp.set_defaults(func=cmd_dump_libm)

    sp = sub.add_parser("dump-cache", help="Dump logits after KV cache shifts via llama-cpp-python")
    sp.add_argument("-m", "--model", required=True, action="append", help="Repeat for more models")
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_cache.json"))
    sp.add_argument("--seed", type=int, default=20261223)
    sp.add_argument("--short", action="store_true", help="Fewer steps for models over 100 MB, to keep the test quick")
    sp.set_defaults(func=cmd_dump_cache)

    sp = sub.add_parser("dump-sincos", help="Dump glibc sinf and cosf for negative angles (Linux)")
    sp.add_argument("-o", "--output", default=str(FIXTURES_DIR / "golden" / "ref_sincos_negative.json"))
    sp.set_defaults(func=cmd_dump_sincos)

    sp = sub.add_parser("parity-suite", help="Compare llama.blood with llama.cpp on many prompts")
    sp.add_argument("-m", "--model", required=True)
    sp.add_argument("--tool", required=True, help="Built parity_tool.main binary")
    sp.add_argument("-n", "--max-tokens", type=int, default=48)
    sp.add_argument("--n-ctx", type=int, default=256)
    sp.add_argument("--tier", choices=sorted(PARITY_TIERS.keys()), default="f32")
    sp.add_argument("--guesses", action="store_true", help="Let llama.blood read several tokens at a time and take wrong ones back, as with guesses")
    sp.set_defaults(func=cmd_parity_suite)

    sp = sub.add_parser("draft-suite", help="Compare the guesses of a draft model with llama.cpp's")
    sp.add_argument("-m", "--model", required=True, help="The draft model")
    sp.add_argument("--target", required=True, help="The model that it guesses for")
    sp.add_argument("--tool", required=True, help="Built parity_tool.main binary")
    sp.add_argument("-n", "--max-tokens", type=int, default=32)
    sp.set_defaults(func=cmd_draft_suite)

    sp = sub.add_parser("convert-suite", help="Compare llama-blood-convert's files with those of llama.cpp's converter")
    sp.add_argument("--models", required=True, help="Directory with the Hugging Face models' directories")
    sp.add_argument("--tool", required=True, help="Built llama_blood_convert.main binary")
    sp.add_argument("--work", default=None, help="Where to put the files for a moment (default: the system's temporary directory)")
    sp.set_defaults(func=cmd_convert_suite)

    sp = sub.add_parser("bench-suite", help="Compare speed with llama-bench and with earlier commits (Linux)")
    sp.add_argument("-m", "--model", required=True, action="append", help="Repeat for more models")
    sp.add_argument("--tool", required=True, help="Built llama_blood_bench.main binary")
    sp.add_argument("--llama-bench", required=True, help="llama.cpp's llama-bench, built for the CPU")
    sp.add_argument("--commit", required=True, help="The llama.blood commit that --tool was built from")
    sp.add_argument("-t", "--threads", type=int, action="append", help="Repeatable (default: 1 and 8)")
    sp.add_argument("-d", "--depth", type=int, action="append", help="Tokens already in the context; repeatable (default: 0 and 512)")
    sp.add_argument("-p", "--n-prompt", type=int, default=512)
    sp.add_argument("-n", "--n-gen", type=int, default=128)
    sp.add_argument("--rounds", type=int, default=3, help="Turns each program gets; each measures twice")
    sp.add_argument("--history", default=str(FIXTURES_DIR.parent / "bench_history.jsonl"))
    sp.add_argument("--record", action="store_true", help="Add the results to the history, unless something got slower")
    sp.add_argument("--tolerance", type=float, default=0.15, help="How much slower counts as a regression")
    sp.set_defaults(func=cmd_bench_suite)

    sp = sub.add_parser("compare-logits", help="Compare logit dumps against parity tier gates")
    sp.add_argument("--ref", required=True)
    sp.add_argument("--cand", required=True)
    sp.add_argument("--vocab-size", type=int, default=None)
    sp.add_argument("--tier", choices=sorted(PARITY_TIERS.keys()), default="f32")
    sp.set_defaults(func=cmd_compare_logits)

    sp = sub.add_parser("compare-tokens", help="Compare token ID sequences")
    sp.add_argument("--ref", required=True)
    sp.add_argument("--cand", required=True)
    sp.add_argument("--field", choices=("generated", "prompt"), default="generated")
    sp.set_defaults(func=cmd_compare_tokens)

    sp = sub.add_parser("verify-sse", help="Validate /v1/chat/completions SSE streaming response")
    sp.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    sp.add_argument("--model", default="llama.blood")
    sp.add_argument("--prompt", default="Say hello in one sentence.")
    sp.add_argument("--max-tokens", type=int, default=32)
    sp.add_argument("--timeout", type=float, default=30.0)
    sp.set_defaults(func=cmd_verify_sse)

    args = p.parse_args()
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
