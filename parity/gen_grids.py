#!/usr/bin/env python3
"""Writes src/grids.blood from ggml's tables.

    python3 parity/gen_grids.py /path/to/llama.cpp/ggml/src/ggml-common.h src/grids.blood
"""
import re
import sys

NOTE = """\
/// Lookup tables of the IQ formats, copied from ggml's `ggml-common.h` (MIT license, copyright 2023-2026
/// The ggml authors; see `docs/licenses/ggml.txt`). Each entry holds the sizes of 8 neighbouring weights,
/// or 4 for the IQ3 formats, one per byte from the lowest. `parity/gen_grids.py` writes this file.
namespace llama.blood.grids
"""
TABLES = {"iq2xxs": 256, "iq2xs": 512, "iq2s": 1024, "iq3xxs": 256, "iq3s": 512, "iq1s": 2048}


def main() -> int:
    with open(sys.argv[1], encoding="utf-8") as f:
        source = f.read()
    out = [NOTE]
    for name, count in TABLES.items():
        found = re.search(r"GGML_TABLE_BEGIN\((\w+), " + name + r"_grid, \w+\)(.*?)GGML_TABLE_END", source, re.S)
        if not found:
            raise ValueError(f"No table {name}_grid")
        values = re.findall(r"0x[0-9a-fA-F]+", found[2])
        if len(values) != count:
            raise ValueError(f"{name}_grid has {len(values)} entries, not {count}")
        kind, per_line = {"uint64_t": ("u64", 5), "uint32_t": ("u32", 9)}[found[1]]
        out.append(f"pub const {name.upper()}: [{kind}; {count}] = [")
        for i in range(0, count, per_line):
            out.append("    " + ", ".join("0x" + v[2:].upper() for v in values[i : i + per_line]) + ",")
        out.append("]\n")
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
