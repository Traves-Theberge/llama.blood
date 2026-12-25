"""Random Jinja templates and conversations for `llama_blood_parity.py text-suite`."""

import json
import math
import random
import struct
from pathlib import Path

NAMES = ["a", "b", "xs", "obj", "s", "n", "f", "msgs", "t", "none", "true", "undef", "ns", "loop", "rows", "big", "neg", "mixed", "words"]
VARS = {
    "a": 3, "b": "x y", "xs": [3, 1, 2, 10, -4], "obj": {"k": "v", "items": 1, "b": [1, 2], "a": None, "z": 2.5}, "s": "Hello, <b>Wörld</b>'s \"x\"\n  two\n\nEnd ",
    "n": -7, "f": 0.1, "t": True, "rows": [{"name": "bo", "n": 2, "ok": True}, {"name": "Al", "n": 1}, {"name": "cy", "n": 2, "ok": False}],
    "big": 9007199254740993, "neg": -0.5, "mixed": [1, "a", None, True, 2.0, [1], {"q": 1}], "words": ["pear", "Fig", "apple", "fig", "日本"],
    "msgs": [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "  Hi {{ x }}\n"}, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "f", "arguments": {"p": 1, "q": "é\u2028\"\\"}}}]}],
}
TEXTS = ["", " ", "a", "Hello world", "x,y,,z", "é日", "it's", 'say \\"hi\\"', "\\n", "\\ta\\n", "\\x41\\xe9", "12", " 0x1F ", "-3.5e2", "nan", "%d", "{}-{}", "aXbXc", "%Y-%m-%d", "%H:%M", "name", "n",
         "0", "1", "items", "k", "odd", "string", "upper", "ok"]
NUMBERS = ["0", "1", "2", "3", "-1", "-2", "10", "1.5", "0.1", "2.0", "1e3", "100000000000000000000", "9223372036854775807", "4611686018427387905", "0.0000001", "123456789.123456789", "3.0000005", "1.0000000001"]
FILTERS = ["abs", "int", "float", "string", "tojson", "safe", "upper", "lower", "title", "capitalize", "trim", "strip", "length", "count", "list", "first", "last", "join", "sort", "reverse", "unique", "min", "max",
           "sum", "items", "keys", "values", "dictsort", "default", "d", "e", "escape", "map", "select", "reject", "selectattr", "rejectattr", "replace", "split", "indent", "wordcount", "truncate", "nothing", "format", "get",
           "append", "pop", "rstrip", "lstrip", "slice"]
CALLS = ["int(7)", "int('5', 16)", "int(default=2, base=2)", "float(1.5)", "tojson(indent=2)", "tojson(true)", "tojson(separators=(',', ':'))", "tojson(sort_keys=true, indent=0)", "trim('Hd ')", "strip(chars='x')", "join(', ')", "join",
         "join(d='-', attribute='name')", "sort(reverse=true)", "sort(attribute='n')", "sort(attribute='name', reverse=true)", "unique(attribute='n')", "min(attribute='n')", "max(attribute='name')", "sum(attribute='n')",
         "sum(start=1.5)", "dictsort(reverse=true)", "dictsort(by='value')", "default('D')", "default('D', true)", "default(boolean=true)", "map('upper')", "map(attribute='name')", "map(attribute='zz', default='?')", "map('int', 4)",
         "map(attribute=0)", "select('odd')", "select('gt', 1)", "reject('none')", "select", "select('nope')", "selectattr('ok')", "selectattr('n', 'equalto', 2)", "rejectattr('ok', 'defined')", "selectattr('role', 'in', ['user', 'system'])",
         "replace('a', 'b')", "replace('', '-')", "replace('l', 'L', 1)", "replace('x', '')", "indent(2)", "indent(2, true)", "indent('> ', blank=true)", "indent(width=1, first=true)", "tojson | length"]
METHODS = ["items()", "keys()", "values()", "get('k')", "get('nope')", "get('nope', 4)", "split(',')", "split()", "split('X', 1)", "rsplit(',', 1)", "rsplit('l')", "strip()", "lstrip()", "rstrip('d ')", "strip(chars='H ')", "startswith('H')",
           "endswith(' ')", "upper()", "lower()", "title()", "capitalize()", "replace('l', '')", "append(4)", "append(a)", "pop()", "pop(0)", "pop(9)", "format(1, 'b')", "length", "name", "k", "b", "items", "role", "content", "0", "1", "index", "last",
           "slice(1, 3)", "slice(0, 9, 2)", "nope", "first", "join('+')", "nope()", "upper"]
TESTS = ["defined", "undefined", "none", "string", "number", "integer", "float", "boolean", "true", "false", "odd", "even", "mapping", "iterable", "sequence", "callable", "lower", "upper", "divisibleby(3)", "divisibleby 2", "eq 3", "equalto('a')",
         "ge(1)", "gt 1", "greaterthan 0", "lt 5", "lessthan 5", "ne 1", "in [1, 2, 3]", "in 'abc'", "in obj", "sameas true", "sameas a", "sameas(xs)", "test", "escaped", "filter", "nope", "divisibleby(0)"]
BINARY = ["+", "-", "*", "/", "//", "%", "~", "==", "!=", "<", ">", "<=", ">=", "and", "or", "in", "not in", "+", "~", "=="]
GLOBALS = ["range(3)", "range(1, 6, 2)", "range(5, 0, -2)", "range(0)", "range(1, 2, 0)", "range('a')", "dict(a=1, b='c')", "dict(obj, z=9)", "dict([(1, 2), ('q', 3)])", "namespace(x=1)", "namespace(obj)", "raise_exception('Oh no')", "strftime_now('%d %b %Y')",
           "strftime_now('%a %A %B %j %U %W %V %G %u %w %I %p %P %y %C %e %-d %_m %k|%l %c %x %X %D %F %T %R %r %n%t%% %z %s %h %g %Q %5d %^a %#p %E')", "strftime_now('')", "tojson(obj)", "test_is_odd(3)", "nope(1)", "range", "f(1)", "m(1)", "m(1, 2, c=3)", "m(*xs)",
           "m(**obj)", "m", "caller()", "dict", "range(3, 1)", "m(b=2)", "m()"]


class Maker:
    def __init__(self, r: random.Random) -> None:
        self.r = r

    def text(self) -> str:
        q = self.r.choice("'\"")
        s = self.r.choice(TEXTS)
        return "'" + s.replace("'", "\\'") + "'" if q == "'" else '"' + s.replace('\\"', '"').replace('"', '\\"') + '"'

    def atom(self) -> str:
        r = self.r
        k = r.random()
        if k < 0.5:
            return r.choice(NAMES)
        if k < 0.65:
            return self.text()
        if k < 0.8:
            return r.choice(NUMBERS)
        return r.choice(GLOBALS)

    def expr(self, depth: int = 3) -> str:
        r = self.r
        if depth <= 0 or r.random() < 0.15:
            return self.atom()
        sub = lambda: self.expr(depth - 1)  # noqa: E731
        k = r.random()
        if k < 0.2:
            return f"{sub()} {r.choice(BINARY)} {sub()}"
        if k < 0.42:
            return f"{sub()}{r.choice([' | ', '|'])}{r.choice(CALLS if r.random() < 0.6 else FILTERS)}"
        if k < 0.56:
            return f"{self.atom()}.{r.choice(METHODS)}"
        if k < 0.64:
            return f"{sub()} is {r.choice(['', '', 'not '])}{r.choice(TESTS)}"
        if k < 0.7:
            return f"{self.atom()}[{r.choice([sub(), self.text(), r.choice(NUMBERS), ':2', '1:', '::-1', '-2:', '1:3', '::2', '3:0:-1', '', ':', '::0', sub() + ':' + sub()])}]"
        if k < 0.75:
            return f"({sub()})"
        if k < 0.79:
            return f"{sub()} if {sub()}" + (f" else {sub()}" if r.random() < 0.7 else "")
        if k < 0.84:
            return r.choice(["not ", "-", "+", "not not ", "- -"]) + sub()
        if k < 0.88:
            return "[" + ", ".join(sub() for _ in range(r.randrange(4))) + r.choice(["", ","]) + "]"
        if k < 0.92:
            return "{" + ", ".join(f"{self.text() if r.random() < 0.8 else self.atom()}: {sub()}" for _ in range(r.randrange(4))) + "}"
        if k < 0.95:
            return "(" + ", ".join(sub() for _ in range(r.randrange(1, 4))) + r.choice(["", ","]) + ")"
        if k < 0.97:
            return f"{sub()} {r.choice(['<', '<=', '==', 'in'])} {sub()} {r.choice(['<', '>', '!='])} {sub()}"
        return self.text() + " " + self.text()

    def tag(self, body: str) -> str:
        r = self.r
        return "{%" + r.choice(["", "", "-", "- "]) + r.choice([" ", "", " "]) + body + r.choice([" ", "", " "]) + r.choice(["", "", "-"]) + "%}" + r.choice(["", "", "\n", " \n", " "])

    def block(self, depth: int) -> str:
        return "".join(self.statement(depth) for _ in range(self.r.randrange(1, 4)))

    def statement(self, depth: int = 3) -> str:
        r = self.r
        k = r.random()
        if k < 0.2:
            return r.choice(["\n", "text ", "  ", " a\n  b ", "<|im_start|>", "é", "{ ", "\r\n", "\t", "} ", "#", "- "])
        if k < 0.52 or depth <= 0:
            e = self.expr(r.randrange(1, 4))
            return "{{" + r.choice(["", "-", " "]) + " " + e + " " + r.choice(["", "-"]) + "}}" + r.choice(["", "\n", " "])
        if k < 0.55:
            return "{#" + r.choice(["", "-"]) + " note " + r.choice(["", "-"]) + "#}" + r.choice(["", "\n"])
        if k < 0.68:
            value = self.expr(2)
            target = r.choice(["a", "b", "xs", "s", "ns.x", "obj.new", "a, b", "ns", "obj['q']", "q"])
            if r.random() < 0.15:
                return self.tag(f"set {target}") + self.block(depth - 1) + self.tag("endset")
            return self.tag(f"set {target} = {value}")
        if k < 0.8:
            s = self.tag("if " + self.expr(2)) + self.block(depth - 1)
            for _ in range(r.choice([0, 0, 1, 2])):
                s += self.tag("elif " + self.expr(1)) + self.block(depth - 1)
            if r.random() < 0.5:
                s += self.tag("else") + self.block(depth - 1)
            return s + self.tag("endif")
        if k < 0.93:
            over = r.choice(["xs", "rows", "obj", "msgs", "words", "obj.items()", "range(4)", "obj | dictsort", "undef", "mixed", self.expr(2)])
            item = r.choice(["x", "row", "a", "k, v", "x"]) if "obj" not in over else r.choice(["k, v", "k"])
            s = self.tag(f"for {item} in {over}" + (" if " + r.choice(["x", "loop", "x != 1", "row.n > 1", self.expr(1)]) if r.random() < 0.2 else "")) + self.block(depth - 1)
            for name in ("loop.index", "loop.last", "loop.previtem", "loop.revindex0", "x", "k", "v", "loop"):
                if r.random() < 0.25:
                    s += "{{ " + name + " }}"
            if r.random() < 0.2:
                s += self.tag("if loop.index" + r.choice(["0 == 1", " > 1"])) + self.tag(r.choice(["break", "continue"])) + self.tag("endif")
            if r.random() < 0.25:
                s += self.tag("else") + self.block(depth - 1)
            return s + self.tag("endfor")
        if k < 0.965:
            args = r.choice(["", "a", "a, b=2", "a, b=2, c=a", "x=1", "p, q", "'x'"])
            s = self.tag(f"macro {r.choice(['m', 'm', 'f'])}({args})") + self.block(depth - 1) + r.choice(["", "{{ caller() }}", "{{ caller(1) }}", "{{ a }}{{ b }}{{ c }}"]) + self.tag("endmacro")
            return s + r.choice(["", "{{ m(1) }}", "{{ m(1, b=5) }}", self.tag("call" + r.choice(["", "(z)", "(z=3)"]) + " m(" + r.choice(["", "4"]) + ")") + self.block(depth - 1) + "{{ z }}" + self.tag("endcall")])
        if k < 0.985:
            return self.tag("filter " + r.choice(["upper", "trim", "replace('a', 'b')", "indent(2)", "length", "nope"])) + self.block(depth - 1) + self.tag("endfilter")
        return self.tag(r.choice(["generation", "endgeneration", "break", "continue", "raw", "include 'x'", "endif", "else"]))

    def template(self) -> str:
        r = self.r
        s = ""
        if r.random() < 0.4:
            s += self.tag("set ns = namespace(x=" + self.expr(1) + ")")
        s += "".join(self.statement() for _ in range(r.randrange(1, 6)))
        if r.random() < 0.05:
            at = r.randrange(len(s) + 1)
            s = s[:at] + r.choice(["", "{%", "%}", "'", "(", "]", "}", "{{", "\\", "$", "|", "-", "{#"]) + s[at + 1:]
        return s


def number(r: random.Random) -> float | int:
    k = r.random()
    if k < 0.2:
        return r.choice([0, -0.0, 1, 5e-324, 1.7976931348623157e308, 1e16, 9999999999999998.0, 1e15, 0.0001, 0.00001, 0.5, 2.5e-6, 0.0000005, 0.0000015, 0.9999995, 1e22, 1e23, 2.0**r.randrange(-1074, 1024),
                         2**53, 2**53 + 1, 2**63 - 1, -(2**63), 2**64 - 1, 123456789012345680.0, 4503599627370497.5])
    if k < 0.4:
        x = struct.unpack("<d", struct.pack("<Q", r.getrandbits(64)))[0]
        return x if math.isfinite(x) else 0.25
    if k < 0.7:
        return r.randrange(-(10**9), 10**9) / 2 ** r.randrange(1, 60)
    if k < 0.85:
        return round(r.uniform(-1000, 1000), r.randrange(12))
    return r.randrange(-(2 ** r.randrange(1, 64)), 2 ** r.randrange(1, 64))


def digits(r: random.Random) -> str:
    """Something that may start with a number."""
    space, sign = r.choice(["", "", " ", "\t\n"]), r.choice(["", "", "-", "+", "--"])
    base = r.choice(["0123456789"] * 3 + ["01", "0123456789abcdefABCDEF", "zZ7", "01234567"])
    some = lambda n: "".join(r.choice(base) for _ in range(r.randrange(n)))  # noqa: E731
    body = r.choice(["", "", "", "0x", "0b", "0", "0X", ".", "inf", "nan", "infinity", "0x."]) + some(12) + r.choice(["", "", ".", "." + some(20), "." + some(4)])
    return space + sign + body + r.choice(["", "", "e", "e5", "E-3", "e+400", "e-320", "e-400", "p3", "p-4", "p", "x", " 1", "p-1080"])


def values(r: random.Random) -> dict:
    """A case about how values are read, written, sorted and compared."""
    k = r.random()
    if k < 0.4:
        return {"source": "{{ v }}|{{ v | string }}|{{ v | tojson }}|{{ v | int }}|{{ v | float }}|{{ v // w if w }}|{{ v % w if w }}|{{ v * w }}|{{ v - w }}|{{ v < w }}|{{ v == w }}|{{ {v: 1}[w] }}|{{ [v, w] }}|{{ v / 3 }}",
                "vars": {"v": number(r), "w": number(r)}}
    if k < 0.65:
        return {"source": "{{ v | int }}|{{ v | int(-9, base) }}|{{ v | float }}|{{ v | float('x' if 0 else 2.5) | tojson }}|{{ v | int(base=0) }}|{{ v | int(base=16) }}|{{ v | int(base=2) }}",
                "vars": {"v": digits(r), "base": r.choice([0, 2, 8, 10, 16, 36, 7])}}
    if k < 0.85:
        n = r.choice([3, 10, 17, 18, 40, 200, 700])
        kind = r.random()
        pick = [lambda: r.randrange(6), lambda: r.choice(["a", "b", "B", "é", "10", "9"]), lambda: r.choice([1, 2.5, "2", "x", None, 3]), lambda: r.random()][int(kind * 4)]
        rows = [{"k": pick(), "i": i} for i in range(n)]
        if r.random() < 0.2:
            rows.sort(key=lambda row: str(row["k"]))
        return {"source": "{{ rows | sort(attribute='k', reverse=down) | map(attribute='i') | join(',') }}|{{ rows | map(attribute='k') | list | sort }}|{{ rows | unique(attribute='k') | length }}|"
                "{{ d | dictsort(by='value', reverse=down) }}|{{ (d | dictsort).k3 }}|{{ rows | min(attribute='k') }}|{{ rows | max(attribute='k') }}",
                "vars": {"rows": rows, "down": r.random() < 0.4, "d": {f"k{i}": row["k"] for i, row in enumerate(rows[:60])}}}
    form = "".join(r.choice(["%", "%", "%-", "%_", "%0", "%^", "%#", "%5", "%012", "%E", "%O"]) + r.choice("aAbBcCdDeFgGhHIjklmMnpPrRsStTuUVwWxXyYzZ%Q") + r.choice(["", " ", "/"]) for _ in range(r.randrange(1, 8)))
    return {"source": "{{ strftime_now(v) }}", "vars": {"v": form}}


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city", "parameters": {"type": "object", "properties": {
    "city": {"type": "string", "description": "The city's name"}, "days": {"type": "integer", "enum": [1, 2]}, "opts": {"type": "object", "properties": {"unit": {"type": "string"}}}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}}}}]


def conversation(r: random.Random) -> list[dict]:
    texts = ["Hello", "What's <b>up</b>?", "日本語 ok\n", "  spaced  ", "", "<think>\nhm\n</think>\n\nFour.", "line\n\nline"]
    out: list[dict] = []
    if r.random() < 0.6:
        out.append({"role": r.choice(["system", "system", "developer"]), "content": r.choice(texts)})
    for _ in range(r.randrange(1, 4)):
        user = r.choice(texts)
        out.append({"role": "user", "content": [{"type": "text", "text": user}] if r.random() < 0.15 else user})
        if r.random() < 0.35:
            args = {"city": "Oslo", "days": 2} if r.random() < 0.7 else {}
            calls = [{"id": f"call{i:05}", "type": "function", "function": {"name": r.choice(["get_weather", "ping"]), "arguments": args if r.random() < 0.7 else json.dumps(args)}} for i in range(r.choice([1, 1, 2]))]
            out.append({"role": "assistant", "content": r.choice([None, "", "Let me see."]), "tool_calls": calls})
            for call in calls:
                out.append({"role": "tool", "content": r.choice(['{"temp": 3}', "rain"]), "tool_call_id": call["id"], "name": call["function"]["name"]})
        reply = {"role": "assistant", "content": r.choice(texts)}
        if r.random() < 0.3:
            reply["reasoning_content"] = r.choice(["Thinking...", ""])
        out.append(reply)
    if r.random() < 0.8:
        out.append({"role": "user", "content": r.choice(texts)})
    if r.random() < 0.05:
        r.shuffle(out)
    return out


def templates(folder: str) -> list[str]:
    return [p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.jinja"))] if folder else []


def cases(seed: int, count: int, folder: str) -> list[str]:
    """`count` random templates, and the ones in `folder` with random conversations."""
    r = random.Random(seed)
    make = Maker(r)
    out = [{"source": make.template(), "vars": VARS, "time": r.randrange(0, 4 * 10**9)} for _ in range(count)]
    out += [{**values(r), "time": r.randrange(0, 4 * 10**9)} for _ in range(count)]
    for source in templates(folder):
        for _ in range(max(3, count // 200)):
            given = {"messages": conversation(r), "bos_token": "<s>", "eos_token": "</s>", "add_generation_prompt": r.random() < 0.7}
            if r.random() < 0.5:
                given["tools"] = TOOLS[: r.choice([1, 2])]
            if r.random() < 0.4:
                given["enable_thinking"] = r.random() < 0.5
            if r.random() < 0.2:
                given["reasoning_effort"] = r.choice(["low", "high", "none", "max"])
            out.append({"source": source, "vars": given, "time": 1766448000})
    return [json.dumps(c, ensure_ascii=False) for c in out]


def sources(seed: int, count: int, folder: str) -> list[str]:
    """Templates to find out the abilities of."""
    r = random.Random(seed)
    make = Maker(r)
    return [json.dumps({"source": s}, ensure_ascii=False) for s in templates(folder) + [make.template() for _ in range(count)]]
