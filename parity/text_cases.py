"""Random JSON schemas, values, grammars and texts to split for `llama_blood_parity.py text-suite`, valid and broken ones alike."""

from __future__ import annotations

import json
import random
import struct

NAMES = ["a", "b", "ab", "abc", "name", "value", "string", "root", "object", "x y", "x!y", "x-y", "é", "日本", "日記", "*", "", '"', "\\", "]", "\n",
         "char", "date", "space", "item", "0", "a-b", "A", "null", "additional", "tuple-0", "alternative-0"]
VALUES = [None, True, False, 0, -1, 1.0, 1.5, 1e-7, 1e22, 123456789012345678901, 18446744073709551615, "", "a", 'q"\\\n\r\t\x01\x7f', "é日",
          [], {}, [1, "a", None], {"b": 1, "a": [2.5]}]
BOUNDS = [0, 1, -1, 3, 9, 10, -10, 25, 30, 99, 100, 123, -123, 999, 1000, 2147483647, 2147483648, 4294967296, 9223372036854775807,
          -9223372036854775808, 9223372036854775808, 18446744073709551615, 0.5, -0.5, 2.0, 1e30, -1e30, "1", None, True]
COUNTS = [0, 1, 2, 3, 10, 2000, 2147483647, 2147483648, 4294967297, -1, 1.0, "1", None]
PATTERN_PARTS = ["a", "b", "abc", "é", "日", " ", '"', "-", ".", "(", ")", "(?:", "(?=", "[a-z]", "[^a-z]", "[é]", "[", "]", "|", "*", "+", "?", "{2}", "{2,}",
                 "{,3}", "{2,3}", "{}", "{1,2,3}", "{x}", "{ 2x}", "{-1}", "{99999999999}", "{", "}", "^", "$", "\\", "\\.", "\\d", "\\w", "\\n", "\\\\", '\\"',
                 "\\x41", "\\x4", "\\u00e9", "\\U0001F600", "\\-", "\\[", "[\\]]", "[\\d]", "[\\-a]", "/", ",", "0", "ab+", "(ab)*", "(a|b)"]
TYPES = ["object", "string", "array", "integer", "number", "boolean", "null"]


def pattern(r: random.Random) -> str:
    body = "".join(r.choice(PATTERN_PARTS) for _ in range(r.randrange(7)))
    return body if r.random() < 0.05 else f"^{body}$"


def reference(r: random.Random) -> object:
    odd = ["#/", "#", "x", "#/none", "#/$defs", "#/$defs/none", "#/$defs/e/0", "#/$defs/e/9", "#/$defs/e/ 1x", "#/$defs/e/-1", "#/$defs/e/x", 5, None]
    return r.choice(odd) if r.random() < 0.1 else "#/$defs/" + r.choice("abc")


def schema(r: random.Random, depth: int) -> object:
    if r.random() < 0.01:
        return r.choice(VALUES)
    if depth <= 0:
        return r.choice([{}, {"type": r.choice(TYPES)}, {"const": r.choice(VALUES)}, {"$ref": reference(r)}])
    s: dict = {}
    kind = r.random()
    if kind < 0.08:
        s["$ref"] = reference(r)
    elif kind < 0.2:
        s[r.choice(["oneOf", "anyOf"])] = several(r, depth)
    elif kind < 0.32:
        s["allOf"] = several(r, depth)
    elif kind < 0.38:
        s["const"] = r.choice(VALUES)
    elif kind < 0.46:
        s["enum"] = r.sample(VALUES, r.randrange(4)) if r.random() < 0.95 else r.choice(VALUES)
    if r.random() < 0.8:
        s["type"] = r.choice(TYPES) if r.random() < 0.85 else r.choice([r.sample(TYPES, 2), [], ["string", 5], "what", 5, None, [["null", "object"]]])
    kind = s.get("type")
    if kind == "object" or r.random() < 0.1:
        if r.random() < 0.85:
            names = r.sample(NAMES, r.randrange(5))
            s["properties"] = {n: schema(r, depth - 1) for n in names}
            if r.random() < 0.6:
                s["required"] = r.sample(names, r.randrange(len(names) + 1)) + r.choice([[], ["other"], [5]])
        if r.random() < 0.4:
            s["additionalProperties"] = r.choice([True, False, {}, schema(r, depth - 1), 5])
        if r.random() < 0.02:
            s["properties"] = r.choice(VALUES)
    if kind == "array" or r.random() < 0.05:
        if r.random() < 0.85:
            s[r.choice(["items", "items", "prefixItems"])] = schema(r, depth - 1) if r.random() < 0.7 else [schema(r, depth - 1) for _ in range(r.randrange(4))]
        for key in ("minItems", "maxItems"):
            if r.random() < 0.3:
                s[key] = r.choice(COUNTS)
    if kind == "string" or r.random() < 0.05:
        if r.random() < 0.4:
            s["pattern"] = pattern(r) if r.random() < 0.97 else 5
        if r.random() < 0.3:
            s["format"] = r.choice(["date", "time", "date-time", "uuid", "uuid4", "uuid6", "email", 5])
        for key in ("minLength", "maxLength"):
            if r.random() < 0.3:
                s[key] = r.choice(COUNTS)
    if kind == "integer" or r.random() < 0.05:
        for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if r.random() < 0.3:
                s[key] = r.choice(BOUNDS) if r.random() < 0.5 else r.randrange(-10 ** r.randrange(1, 19), 10 ** r.randrange(1, 19))
    items = list(s.items())
    r.shuffle(items)
    return dict(items)


def several(r: random.Random, depth: int) -> object:
    return [schema(r, depth - 1) for _ in range(r.randrange(1, 4))] if r.random() < 0.95 else r.choice([[], {}, 5])


def nested(levels: int, wrap) -> object:
    s: object = {"type": "null"}
    for _ in range(levels):
        s = wrap(s)
    return s


def schemas(seed: int, count: int) -> list[str]:
    r = random.Random(seed)
    cases = []
    for _ in range(count):
        s = schema(r, r.randrange(4))
        if isinstance(s, dict) and "$defs" not in s and '"$ref"' in json.dumps(s):
            s["$defs"] = {n: schema(r, 2) for n in "abc"} | {"e": [schema(r, 1), schema(r, 1)]}
        cases.append(s)
    for levels in (126, 127, 128, 129):
        cases += [nested(levels, lambda s: {"type": "array", "items": s}), nested(levels, lambda s: {"allOf": [s]}), nested(levels, lambda s: {"properties": {"a": s}}),
                  {"properties": {"x" * levels: {}}, "additionalProperties": True}, {"type": "string", "pattern": "^" + "(" * levels + "a" + ")" * levels + "$"}]
    return [json.dumps(s, ensure_ascii=False, separators=(",", ":")) for s in cases]


def values(seed: int, count: int) -> list[str]:
    r = random.Random(seed)
    lines = [json.dumps(v, ensure_ascii=False) for v in VALUES if not (isinstance(v, int) and v > 2**64)]
    lines += ["-0", "-0.0", "0e5", "1E2", "1e400", "-1e400", "1e-400", "5e-324", "2.2250738585072014e-308", "1.7976931348623157e308", "01", "1.", "nul", "",
              '{"a":1,"b":2,"a":3}', " [ 1 , 2 ] ", '"\\u00e9\\ud83d\\ude00\\u0001\\/"', '"\\ud800"', "[1,]", "9007199254740993", "9223372036854775808", "18446744073709551616"]
    lines += [f"1e{k}" for k in range(-330, 309)] + [f"{2.0**k!r}" for k in range(-1074, 1024)]
    for _ in range(count):
        x = struct.unpack("<d", struct.pack("<Q", r.getrandbits(64)))[0]
        if x == x and abs(x) != float("inf"):
            lines.append(f"{x!r}")
        lines.append(f"{r.uniform(-1000, 1000):.{r.randrange(18)}f}")
    return lines


LITERALS = ["a", "b", "ab", "the", " ", "\\n", "é", "日本", "日", "\U0001f600", "0", "\\x41", "\\u00e9", '\\"', "yes", "no", "", "\\x80", "\\xff", "-"]
SETS = ["a-z", "^a-z", "0-9", "^\\n", '^"\\\\', "é", "あ-ん", "^あ-ん", "\\U0001F600-\\U0001F64F", " \\t\\n", "a-zA-Z0-9_", "\\]", "a-", "", "^", "z-a", "\\x00-\\x1f",
        "^\\x00-\\x7f", "\\u0080-\\U0010ffff"]
REPEATS = ["*", "+", "?", "{2}", "{0}", "{2,}", "{0,2}", "{1,3}", "{,3}", "{3,2}", "{ 2 }", "{2000}", "{2001}", "**", "+?", "{0,0}", "{1,5}"]
TOKENS = ["<|im_end|>", "<|im_start|>", "<[2]>", "<[1,5-9]>", "<[30-400]>", "!<[300-900]>", "!<|im_end|>", "<[9-5]>", "<nothing>", "<[99999999]>", "<[]>", "!a"]


def item(r: random.Random, depth: int) -> str:
    kind = r.random()
    if kind < 0.35:
        s = '"' + "".join(r.choice(LITERALS) for _ in range(r.randrange(1, 3))) + '"'
    elif kind < 0.55:
        s = "[" + r.choice(SETS) + "]"
    elif kind < 0.6:
        s = "."
    elif kind < 0.66:
        s = r.choice(TOKENS)
    elif kind < 0.82 or depth <= 0:
        s = r.choice(["x", "y", "z", "word", "x", "y", "z", "none"] if r.random() < 0.2 else ["x", "y", "z", "word"])
    else:
        s = "(" + r.choice(["", " ", "\n "]) + choices(r, depth - 1) + ")"
    return s + (r.choice(REPEATS) if r.random() < 0.3 else "")


def choices(r: random.Random, depth: int) -> str:
    # Several choices with the same start are merged by llama.cpp.
    start = item(r, 0) + " " if r.random() < 0.15 else ""
    return r.choice([" | ", "|", " |\n  "]).join(start + " ".join(item(r, depth) for _ in range(r.randrange(0 if r.random() < 0.2 else 1, 4)))
                                                 for _ in range(r.choice([1, 1, 2, 3, 5])))


def grammar(r: random.Random) -> str:
    # Mostly rules that only name later ones, because left recursion is refused.
    rules = {"root": choices(r, 2), "x": choices(r, 1), "y": choices(r, 1), "z": choices(r, 0), "word": "[a-z]+"}
    if r.random() < 0.9:
        for name, later in (("word", "[a-z]+"), ("z", '"z" word?'), ("y", '"y" | z'), ("x", '"x" y | "("  x ")"')):
            if r.random() < 0.7:
                rules[name] = later
    lines = [f"{name} ::= {body}" for name, body in rules.items()]
    if r.random() < 0.3:
        r.shuffle(lines)
    text = r.choice(["\n", "\n\n", "\r\n", " # note\n"]).join(lines) + r.choice(["", "\n"])
    if r.random() < 0.08:
        at = r.randrange(len(text))
        text = text[:at] + r.choice(["", '"', "[", "(", "}", "::=", "\\", "|", "<"]) + text[at + 1:]
    return text


def grammars(seed: int, count: int, more: list[str]) -> list[str]:
    """`count` random grammars and those in `more`, each with a seed for the text to follow."""
    r = random.Random(seed)
    return [json.dumps({"grammar": g, "seed": r.randrange(2**32)}) for g in [grammar(r) for _ in range(count)] + more]


# Characters of each kind that a rule for splitting text can tell apart, and what the rules name.
WORDS = ["a", "b", "Z", "hello", "World", "HTML", "camelCase", "don", "'s", "'S", "'ll", "'Re", "'vE", "'t", "'d", "'m", "'\u017f", "'x", "'", "\u017f", "\u212a", "é", "ß", "Ж", "я",
         "λ", "Ω", "ǅ", "ʰ", "ª", "א", "ع", "क", "ก", "ༀ", "日本", "漢", "\u9fa6", "\u3400", "\U00020000", "\uf900", "ひ", "カ", "ｶ", "ㄅ", "ㄱ", "한", "국어", "ᄀ", "က", "ក", "ꩠ",
         "\U00010400", "\U0001f600", "\U0001f1e6"]
DIGITS = ["0", "1", "7", "12", "345", "6789", "01234567", "٣", "५", "²", "½", "Ⅷ", "一", "\U0001d7ce"]
MARKS = ["\u0301", "\u093f", "\u0e31", "\u20dd", "\ufe0f", "\u200c", "\u200d", "\u00ad", "\u200b"]
SPACES = [" ", " ", " ", "  ", "    ", "\t", "\n", "\n", "\n\n", "\r\n", "\r", "\v", "\f", "\x85", "\xa0", "\u2003", "\u2028", "\u3000", "\x1c"]
SIGNS = [*"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", "...", "->", "==", "//", "\n/", "</", "<|", "…", "。", "，", "、", "！", "：", "～", "｝", "“", "”", "‘", "’", "—", "‟", "«", "€", "©", "×", "∑", "।", "۔", "،",
         "︰", "〆", "\x00", "\x01", "\x7f", "\ue000", "\ufffd", "\U000e0001", "\U0010ffff", "\u0378", "<sentinel:12>", "IMGIMGABCZ", "IMGIMGZ"]


def words(r: random.Random) -> str:
    """A random text."""
    weights = [r.choice([0, 1, 1, 3, 9]) for _ in range(5)]
    weights[r.randrange(5)] += 1
    parts = [r.choice(kind) for kind in r.choices([WORDS, DIGITS, MARKS, SPACES, SIGNS], weights, k=r.choice([1, 2, 4, 8, 16, 40]))]
    if r.random() < 0.1:
        parts.insert(r.randrange(len(parts)), r.choice([" ", "\n", "7", "a", "é", "!"]) * r.randrange(600))
    # Any character at all.
    parts += [chr(c) for c in (r.randrange(0x110000) for _ in range(r.choice([0, 0, 1, 5]))) if not 0xD800 <= c < 0xE000]
    if r.random() < 0.5:
        r.shuffle(parts)
    return "".join(parts)


def splits(seed: int, count: int, rules: dict[str, list[str]]) -> list[str]:
    """`count` random texts for each different set of rules."""
    r = random.Random(seed)
    kinds = {tuple(patterns): name for name, patterns in rules.items()}
    return [json.dumps({"pre": name, "patterns": patterns, "text": words(r)}) for patterns, name in kinds.items() for _ in range(count)]


def texts(seed: int, count: int, pieces: list[str]) -> list[str]:
    """`count` random texts, and each of a vocabulary's `pieces` on its own and between other words."""
    r = random.Random(seed)
    return [json.dumps(t) for t in [words(r) for _ in range(count)] + pieces + [r.choice(WORDS) + p + r.choice(WORDS) for p in pieces]]
