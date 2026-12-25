#!/usr/bin/env python3
"""Generate src/unicode.blood or src/letters.blood from llama.cpp's src/unicode-data.cpp.

Usage: python3 parity/gen_unicode.py /path/to/llama.cpp/src/unicode-data.cpp kinds > src/unicode.blood
       python3 parity/gen_unicode.py /path/to/llama.cpp/src/unicode-data.cpp letters > src/letters.blood
"""
import bisect
import re
import sys

# llama.cpp's flags of a code point, with our number for each kind.
KINDS = {0x4: ("LETTER", 1), 0x2: ("NUMBER", 2), 0x10: ("MARK", 4), 0x20: ("PUNCTUATION", 5), 0x40: ("SYMBOL", 6), 0x80: ("CONTROL", 7)}
SPACE = 3


def section(text: str, name: str) -> str:
    start = text.index(name)
    return text[start : text.index("};", start)]


def table(doc: str, name: str, values: list[int]) -> None:
    print(f"/// {doc}")
    print(f"const {name}: [u64; {len(values)}] = [")
    for i in range(0, len(values), 6):
        print("    " + ", ".join(str(v) for v in values[i : i + 6]) + ",")
    print("]\n")


def numbers(text: str, name: str, count: int) -> list[tuple[int, ...]]:
    """The rows of a table, each with `count` numbers."""
    rows = re.findall(r"\{[^\n]+\}", section(text, name).split("{", 1)[1])
    found = [tuple(int(x, 0) for x in re.findall(r"0x[0-9A-Fa-f]+|\b\d+\b", row)) for row in rows]
    assert found and all(len(row) == count for row in found), name
    return sorted(found)


LETTERS = """/// The entry of `table` with the largest key that is at most `c`. Keys are the bits above `shift`.
fn below(table: [u64], c: u64, shift: u32) -> u64 {
    let low: u64 = 0
    let high = table.len()
    while high - low > 1 {
        let mid = (low + high) / 2
        if table[mid] >> shift <= c { low = mid } else { high = mid }
    }
    table[low]
}

/// The lowercase form of a code point, or itself.
pub fn lower(c: u32) -> u32 {
    let run = below(LOWER, c.to_u64(), 43)
    let from = c.to_u64() - std.num.min(c.to_u64(), run >> 43)
    let step = (run >> 42 & 1) + 1
    if c.to_u64() < run >> 43 || from > (run >> 21 & MASK) || from % step != 0 { return c }
    ((run & MASK) + from).to_u32()
}

/// The letter that a code point with accents starts with, or itself.
pub fn base(c: u32) -> u32 {
    // No letter before À has an accent.
    if c < 0xC0 { return c }
    let run = below(BASE, c.to_u64(), 42)
    if c.to_u64() < run >> 42 || c.to_u64() > (run >> 21 & MASK) { c } else { (run & MASK).to_u32() }
}

/// Where a mark goes among others after the same letter; 0 for what isn't a mark.
fn order(c: u32) -> u64 {
    if c < 0x300 { return 0 }
    let run = below(ORDERS, c.to_u64(), 29)
    if c.to_u64() < run >> 29 || c.to_u64() > (run >> 8 & MASK) { 0 } else { run & 255 }
}

fn decompose(c: u32, mut out: Vec<u32>) {
    // Korean syllables follow a rule.
    if c >= 0xAC00 && c < 0xAC00 + 11172 {
        let i = c - 0xAC00
        out.push(0x1100 + i / 588)
        out.push(0x1161 + i % 588 / 28)
        if i % 28 != 0 { out.push(0x11A7 + i % 28) }
        return
    }
    if c < 0xC0 {
        out.push(c)
        return
    }
    let row = below(PARTS, c.to_u64(), 42)
    if row >> 42 != c.to_u64() {
        out.push(c)
        return
    }
    decompose((row >> 21 & MASK).to_u32(), mut out)
    if row & MASK != 0 { decompose((row & MASK).to_u32(), mut out) }
}

/// The code point for `a` followed by `b`, or 0.
fn compose(a: u32, b: u32) -> u32 {
    if a >= 0x1100 && a < 0x1100 + 19 && b >= 0x1161 && b < 0x1161 + 21 { return 0xAC00 + ((a - 0x1100) * 21 + b - 0x1161) * 28 }
    if a >= 0xAC00 && a < 0xAC00 + 11172 && (a - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11A7 + 28 { return a + b - 0x11A7 }
    if b < 0x300 { return 0 }
    let pair = a.to_u64() << 21 | b.to_u64()
    let row = below(WHOLES, pair, 21)
    if row >> 21 == pair { (row & MASK).to_u32() } else { 0 }
}

/// Unicode's normalization form C: letters and their accents as one code point where there is one.
pub fn composed(codes: [u32]) -> Vec<u32> {
    let parts: Vec<u32> = []
    for c in codes { decompose(c, mut parts) }
    let at: u64 = 0
    while at < parts.len() {
        if order(parts[at]) == 0 { at += 1 }
        let from = at
        while at < parts.len() && order(parts[at]) != 0 { at += 1 }
        if at - from > 1 {
            let marks = parts[from..at].to_vec()
            marks.sort_by({ a, b => order(a).cmp(order(b)) })
            for i in 0..marks.len() { parts[from + i] = marks[i] }
        }
    }
    let out: Vec<u32> = []
    let starter: u64 = 0
    let last: u64 = 0
    for c in parts {
        let own = order(c)
        let whole = if !out.is_empty() && (last == 0 || last < own) { compose(out[starter], c) } else { 0 }
        if whole != 0 {
            out[starter] = whole
            continue
        }
        if own == 0 { starter = out.len() }
        out.push(c)
        last = own
    }
    out
}"""


def letters(text: str) -> None:
    lower: list[list[int]] = []  # first, last, what the first becomes, step
    for cp, to in numbers(text, "unicode_map_lowercase", 2):
        run = lower[-1] if lower else [0, -9, 0, 1]
        gap = cp - run[1]
        if cp - run[0] == to - run[2] and (gap == run[3] or run[0] == run[1] and gap in (1, 2)):
            run[1], run[3] = cp, gap
        else:
            lower.append([cp, cp, to, 1])
    orders: list[list[int]] = []
    for cp, order in numbers(text, "unicode_combining_class", 2):
        if orders and orders[-1][1] == cp - 1 and orders[-1][2] == order:
            orders[-1][1] = cp
        elif order:
            orders.append([cp, cp, order])
    print("/// Other forms of letters, as llama.cpp's tokenizers need them. Generated by parity/gen_unicode.py; do not edit.")
    print("namespace llama.blood.letters\n")
    print("/// The bits of one code point.\nconst MASK: u64 = 2097151\n")
    table("Runs of capital letters: `first << 43 | (step - 1) << 42 | (last - first) << 21 | lowercase of the first`.", "LOWER",
          [a << 43 | (step - 1) << 42 | (b - a) << 21 | to for a, b, to, step in lower])
    table("Runs of letters with accents: `first << 42 | last << 21 | letter without them`.", "BASE",
          [a << 42 | b << 21 | to for a, b, to in numbers(text, "unicode_ranges_nfd", 3)])
    table("Runs of marks: `first << 29 | last << 8 | order`.", "ORDERS", [a << 29 | b << 8 | order for a, b, order in orders])
    table("What a code point is made of: `whole << 42 | first << 21 | second or 0`.", "PARTS",
          [a << 42 | b << 21 | c for a, b, c in numbers(text, "unicode_decomposition", 3)])
    table("What two code points make: `first << 42 | second << 21 | whole`.", "WHOLES",
          sorted((key >> 32) << 42 | (key & 0xFFFFFFFF) << 21 | to for key, to in numbers(text, "unicode_composition", 2)))
    print(LETTERS)


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        text = f.read()
    if sys.argv[2] == "letters":
        letters(text)
        return
    pairs = re.findall(r"\{(0x[0-9A-Fa-f]+), (0x[0-9A-Fa-f]+)\}", section(text, "unicode_ranges_flags"))
    ranges = [(int(a, 16), int(b, 16)) for a, b in pairs]
    spaces = {int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", section(text, "unicode_set_whitespace"))}
    starts = [a for a, _ in ranges]
    packed: list[int] = []
    for cp in sorted(set(starts) | spaces | {s + 1 for s in spaces}):
        flags = ranges[bisect.bisect_right(starts, cp) - 1][1]
        kind = SPACE if cp in spaces else next((k for f, (_, k) in KINDS.items() if flags & f), 0)
        if not packed or packed[-1] & 7 != kind:
            packed.append(cp << 3 | kind)
    names = {"OTHER": 0, "SPACE": SPACE} | dict(KINDS.values())
    print("/// Kinds of characters used by BPE pre-tokenizers. Generated by parity/gen_unicode.py; do not edit.")
    print("namespace llama.blood.unicode\n")
    print("\n".join(f"pub const {name}: u32 = {kind}" for name, kind in sorted(names.items(), key=lambda n: n[1])) + "\n")
    print("/// Where each run of characters of one kind starts: `first << 3 | kind`.")
    print(f"const RUNS: [u32; {len(packed)}] = [")
    for i in range(0, len(packed), 12):
        print("    " + ", ".join(str(p) for p in packed[i : i + 12]) + ",")
    print("]\n")
    print("/// The kind of a code point, with the same Unicode version as llama.cpp.")
    print("pub fn kind_of(c: u32) -> u32 {")
    print("    let low: u64 = 0\n    let high = RUNS.len()")
    print("    while high - low > 1 {\n        let mid = (low + high) / 2")
    print("        if RUNS[mid] >> 3 <= c { low = mid } else { high = mid }\n    }")
    print("    RUNS[low] & 7\n}")


if __name__ == "__main__":
    main()
