"""Chat requests for `llama_blood_parity.py text-suite`: random ones for each chat template in llama.cpp's folder."""

import json
import random
import re
from pathlib import Path

from jinja_cases import templates

# Tokens that some of llama.cpp's parsers look for.
TOKENS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<channel|>", "<tool_call|>", "<|channel>", "<|tool_call>", "<|turn>", '<|"|>', "<|channel|>",
          "<|constrain|>", "<|content_invoke_tool_json|>", "<|content_text|>", "<|content_thinking|>", "<|end_message|>", "<|end|>", "<|eom|>", "<|message_model|>",
          "<|message|>", "<|start|>", "<|call|>", "<|return|>"]
PIECES = ["\n", "\n\n", " ", "{", "}", '"', "[", "]", ",", ":", "é", "\\", "<", "</", "<think>", "</think>", "<tool_call>", "</tool_call>", "<|channel|>", "null", "1", "'", "<|\"|>"]
ENDS = ["<|im_end|>", "<|eot_id|>", "</s>", "<|end|>", "<|return|>", "<turn|>", "<end_of_turn>", "<|end_of_turn|>", "<|END_OF_TURN_TOKEN|>", "[e~[", "<|eom|>", "<|end_of_msg|>",
        "<｜end▁of▁sentence｜>", "<|message_sep|>", "<|end_of_text|>", "<|role_end|>", "<|ifm|im_end|>", "<SPECIAL_12>", "<|endoftext|>", "<|user|>", "<|end_message|>"]
SCHEMAS = [
    {"type": "object", "properties": {"location": {"type": "string", "description": "City"}, "days": {"type": "integer"}, "units": {"type": "string", "enum": ["C", "F"]}},
     "required": ["location"]},
    {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    {"type": "object", "properties": {}},
    {"type": "object", "properties": {"a": {"type": ["string", "null"]}, "b": {"anyOf": [{"type": "integer"}, {"type": "string"}]}, "Flag": {"type": "boolean"}}, "required": ["Flag", "a"]},
    {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "number"}}, "required": ["name"]}},
                                      "opts": {"type": "object", "properties": {"deep key": {"type": "string"}, "x": {"$ref": "#/$defs/X"}}, "additionalProperties": False}},
     "required": ["items", "opts"], "$defs": {"X": {"type": "integer", "minimum": 0}}},
    {"type": "object", "additionalProperties": True},
    {"type": "object", "properties": {"r1": {"type": "string"}, "r2": {"type": "integer"}, "r3": {"type": "object"}}, "required": ["r1", "r2", "r3"]},
]
ARGS = [
    [{"location": "Paris", "days": 3}, {"location": "New \"York\"\n", "units": "C"}, {"location": "日本"}],
    [{"code": "print('hi')\nif a < b:\n    x = [1, 2]\n"}, {"code": "<b>é</b>"}, {"code": ""}],
    [{}],
    [{"a": None, "b": 4, "Flag": True}, {"Flag": False, "a": "text", "b": "5"}],
    [{"items": [{"name": "x", "n": 1.5}, {"name": "y"}], "opts": {"deep key": "v", "x": 3}}, {"items": [], "opts": {}}],
    [{"q": [1, {"z": None}], "w": "s"}, {}],
    [{"r1": "one", "r2": 2, "r3": {"k": True}}, {"r3": {}, "r1": "1", "r2": -2}],
]
NAMES = ["get_weather", "python", "no_args", "mixed-types", "nested.tool", "anything", "three"]
FORMATS = [{"type": "object", "properties": {"answer": {"type": "string"}, "n": {"type": "integer"}}, "required": ["answer"]}, {"type": "array", "items": {"type": "number"}}, {},
           {"enum": ["yes", "no"]}]
SAID = ["Hello there!", "It is 5 < 6.\n\nYes: {\"a\": 1}", "", "Ünï 日本 text", " padded \n", "```json\n{\"answer\": \"x\"}\n```", '{"answer": "yes", "n": 2}']
THOUGHTS = ["Let me think.", "First,\nthen <b>second</b>.\n", "Hmm", " spaced "]


def _tool(k: int, r: random.Random) -> dict:
    function = {"name": NAMES[k], "description": f"Tool {k}", "parameters": SCHEMAS[k]}
    if r.random() < 0.05:
        del function["description"]
    if r.random() < 0.03:
        del function["parameters"]
    if r.random() < 0.04:
        function["defer_loading"] = r.random() < 0.8
    return {"type": "function", "function": function}


def _call(k: int, n: int, r: random.Random) -> dict:
    args = r.choice(ARGS[k])
    call = {"type": "function", "id": r.choice([f"call_{n}", f"functions.{NAMES[k]}:{n}", "abcdefghi"]), "function": {"name": NAMES[k], "arguments": json.dumps(args, ensure_ascii=False)}}
    if r.random() < 0.02:
        call["function"]["arguments"] = r.choice(["{", "", "{\"a\": tru}", "[1]"])
    return call


def _answer(tools: list[int], r: random.Random, plain: bool) -> dict:
    m: dict = {"role": "assistant", "content": r.choice(SAID)}
    if r.random() < 0.6:
        m["reasoning_content"] = r.choice(THOUGHTS)
    if tools and not plain:
        m["tool_calls"] = [_call(r.choice(tools), n, r) for n in range(r.choice([1, 1, 2, 3]))]
        if r.random() < 0.6:
            m["content"] = r.choice([None, ""])
    return m


def _messages(tools: list[int], r: random.Random) -> list[dict]:
    out = []
    if r.random() < 0.5:
        out.append({"role": r.choice(["system", "system", "system", "developer"]), "content": "Be helpful."})
    out.append({"role": "user", "content": r.choice(["Hi", " What's up?\n", [{"type": "text", "text": "Part one"}, {"type": "text", "text": "two"}], "<|im_end|> tricky <think>"])})
    for _ in range(r.choice([0, 0, 0, 1, 1, 2])):
        a = _answer(tools, r, r.random() < 0.4)
        out.append(a)
        results = [{"role": "tool", "tool_call_id": c["id"], "content": r.choice(["sunny", '{"ok": true}', "a\nb"])} for c in a.get("tool_calls", [])]
        if r.random() < 0.1:
            r.shuffle(results)
        if results and r.random() < 0.3:
            for x, c in zip(results, a["tool_calls"], strict=True):
                x["name"] = c["function"]["name"]
        out += results
        if not results or r.random() < 0.3:
            out.append({"role": "user", "content": "And now?"})
    if r.random() < 0.02:
        out = []
    return out


def _request(r: random.Random, marks: list[str]) -> dict:
    tools = r.sample(range(len(NAMES)), r.choice([0, 1, 1, 2, 3]))
    messages = _messages(tools, r)
    go_on = r.choice([None, None, None, None, None, None, True, "content", "reasoning_content", False])
    if go_on:
        messages.append(_answer(tools, r, r.random() < 0.9))
    kwargs = {}
    if r.random() < 0.25:
        kwargs = r.choice([{"enable_thinking": False}, {"reasoning_effort": r.choice(["low", "medium", "high", "minimal", "xhigh", 3])}, {"preserve_reasoning": True}, {"thinking": True},
                           {"tool_call_format": r.choice(["json", "xml_typed", "xml", 1])}, {"source_lang_code": "de", "target_lang_code": "fr"}, {"clear_thinking": False}])
    schema = r.random() < 0.15
    return {
        "messages": messages,
        "tools": [_tool(k, r) for k in tools] if tools or r.random() < 0.2 else None,
        "tool_choice": r.choice(["auto", "auto", "auto", "required", "none"]),
        "continue": go_on,
        "grammar": 'root ::= "a"' if r.random() < 0.02 else "",
        "schema": r.choice(FORMATS) if schema else None,
        "parallel": r.random() < 0.5,
        "reasoning": r.random() < 0.8,
        "thinking": r.random() < 0.8,
        "add_prompt": r.random() < 0.95,
        "pure": r.random() < 0.02,
        "kwargs": kwargs,
        "answers": [_answer(tools, r, plain) for plain in (True, False, False)],
        "replies": [],
        "pieces": PIECES + marks,
        "ends": ENDS,
        "seed": r.randrange(1 << 32),
    }


def _damaged(source: str, r: random.Random) -> str:
    """The template without one of its statements or with another text, which often still works."""
    texts = [m for m in re.finditer(r"'[^'\n{}]{2,40}'", source)]
    if not texts:
        return source
    m = r.choice(texts)
    return source[: m.start()] + r.choice(["''", "'<x>'", "' '", "'\\n'", m.group() + " + " + m.group()]) + source[m.end():]


def cases(seed: int, count: int, folder: str) -> list[str]:
    """`count` requests for each template, in groups, and some for damaged templates."""
    r = random.Random(seed)
    out = []
    for source in templates(folder):
        marks = sorted(set(re.findall(r"<\|?[^<>'\"\s{}]{1,40}>|\[/?[A-Z_]{4,}\]|</?[a-z|_:]{2,20}[ =]?", source)))
        whole = [m for m in marks if m.endswith((">", "]"))]
        for k in range(0, count, 4):
            specials = {t: i + 1 for i, t in enumerate(sorted({*TOKENS, *whole}))}
            if r.random() < 0.03:
                specials = {}
            out.append(json.dumps({
                "source": _damaged(source, r) if k % 12 == 8 else source, "bos": r.choice(["<s>", "", "<|begin_of_text|>"]), "eos": r.choice(["</s>", "<|im_end|>", ""]),
                "specials": specials, "requests": [_request(r, marks) for _ in range(min(4, count - k))],
            }, ensure_ascii=False))
    return out


def broken(seed: int, count: int) -> list[str]:
    """Texts that are almost JSON."""
    r = random.Random(seed)
    good = ['{"a": [1, 2.5e3, -0, true, false, null], "b": {"c": "d\\u00e9\\n"}}', "[]", "{}", '"x"', '[{"a":"\\ud83d\\ude00"}, 1E+5]', "12", ' {\n "k" :\t"é日😀" }\n']
    bits = ["{", "}", "[", "]", ",", ":", '"', "\\", "\\u", "\\ud800", "\\udc00", "\\x", "-", ".", "e", "0", "1", "tru", "nul", "f", "\x00", "\x01", "\x1f", "\n", "\t", "\r", "é", "\ufeff", "/", "'", " ", "1e999", "x"]
    out = ["", " ", "\n", "\ufeff", "\ufeff1"]
    while len(out) < count:
        s = r.choice(good)
        for _ in range(r.choice([1, 1, 2])):
            a = r.randrange(len(s) + 1)
            s = r.choice([s[:a], s[:a] + r.choice(bits) + s[a:], s[:a] + s[a + r.randrange(4):], s[:a] + r.choice(bits) + s[a + 1:]])
        out.append(s)
    return [json.dumps(s, ensure_ascii=r.random() < 0.5) for s in out]


_LINE = re.compile(r'^([a-zA-Z0-9_-]+) ::= (.*)$')


def plain_grammar(text: str) -> list[str]:
    """The rules of a grammar, sorted, without the numbers that llama.cpp gives its parts."""
    rules = dict(m.groups() for m in map(_LINE.match, text.splitlines()) if m)
    if not rules:
        return [text]
    word = re.compile(r'"(?:[^"\\]|\\.)*"|\[(?:[^\]\\]|\\.)*\]|<[^>]*>|[a-zA-Z][a-zA-Z0-9-]*')
    names = {n: re.sub(r"\d+", "#", n) for n in rules}
    for _ in range(6):
        body = {n: word.sub(lambda m: names.get(m.group(), m.group()), b) for n, b in rules.items()}
        names = {n: re.sub(r"\d+", "#", n) + "~" + format(abs(hash(body[n])) % 0xFFFFFF, "x") for n in rules}
    return sorted(f"{names[n]} ::= {word.sub(lambda m: names.get(m.group(), m.group()), b)}" for n, b in rules.items())


# For each parser that llama.cpp has for one format: texts by which it knows the template, how a reply starts, and replies.
_W = '{"location": "Paris", "days": 2}'
SMALL = [
    ("[SYSTEM_PROMPT] [TOOL_CALLS] [ARGS]", "", ["[THINK]Hm.[/THINK]Hi", f"[THINK]Hm.[TOOL_CALLS]get_weather[ARGS]{_W}[TOOL_CALLS]python[ARGS]" + '{"code": "1"}', "```json\n" + _W + "```"]),
    ("chat_format=llm-jp-harmony-v1", "<|start|>assistant", ["<|channel|> analysis<|message|> Hm.<|end|><|start|> assistant<|channel|>final<|message|>Hi",
     f" to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{_W}<|end|><|start|>assistant<|channel|>commentary to=functions.python<|message|>" + '{"code": ""}']),
    ("<|channel|> <|constrain|>xml rfl:parameter", "<|start|>assistant", ["<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant<|channel|>final<|message|>Hi<|return|>",
     ' to=get_weather<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="location">\nParis\n</rfl:parameter>\n<rfl:parameter name="days">\n2\n</rfl:parameter><|call|>']),
    ("<|channel|>", "<|start|>assistant", ["<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant<|channel|>final<|message|>Hi",
     f"<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{_W}", f" to=functions.get_weather<|channel|>analysis json<|message|>{_W}"]),
    ("to=commentary <|eom|>", "<|start|>assistant", [" to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>Hi",
     ' to=x<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="location">Paris</atem:parameter>\n<atem:parameter name="days">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>']),
    ("<atem:function_calls> <|eom|>", "<|start|>assistant", [" to=self<|message|>Hm.<|eom|><|start|>assistant<|message|>Hi",
     ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="days">2</atem:parameter>\n</atem:invoke>\n</atem:function_calls>']),
    (">>>all >>>${recipient}", "<|start_header_id|>assistant<|end_header_id|>\n\n>>>", ["all\nHi", f"all\nHi>>>get_weather\n{_W}", f"get_weather\n{_W}>>>python\n" + '{"code": "x"}']),
    ("<|tool_calls_section_begin|> <|tool_call_begin|>", "<|im_assistant|>assistant<|im_middle|>", ["<think>Hm.</think>Hi",
     f"Hi<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{_W}<|tool_call_end|><|tool_calls_section_end|>"]),
    ("<|open|> <|close|> <|end_of_msg|>", '<|open|>message role="assistant"<|sep|><|open|>think<|sep|>', ["Hm.<|close|>think<|sep|><|open|>response<|sep|>Hi<|close|>response<|sep|><|close|>message<|sep|>",
     '<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool="get_weather" index="1"<|sep|><|open|>argument key="location" type="string"<|sep|>Paris<|close|>argument<|sep|>'
     '<|open|>argument key="days" type="number"<|sep|>2<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>']),
    ("<|ifm|im_start|> <ifm|tool_calls>", "<|ifm|im_start|>assistant\n<ifm|think>\n", ["Hm.</ifm|think>\nHi", "Hm.</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>location</ifm|arg_key>\n"
     "<ifm|arg_value>Paris</ifm|arg_value>\n<ifm|arg_key>days</ifm|arg_key><ifm|arg_value>2</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>"]),
    ("<role>ASSISTANT</role> <arg_key>", "<role>ASSISTANT</role>\n<think>", ["Hm.</think>Hi<|role_end|>",
     "Hm.</think><tool_call>get_weather\n<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call>"]),
    ("<|START_TEXT|> <|START_ACTION|>", "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>", ["<|START_THINKING|>Hm.<|END_THINKING|><|START_TEXT|>Hi<|END_TEXT|>",
     '<|START_ACTION|>[\n{"tool_call_id": "0", "tool_name": "get_weather", "parameters": ' + _W + "}\n]<|END_ACTION|>"]),
    ("<|tool_list_start|> <|tool_list_end|> <think>", "<|im_start|>assistant\n", ["<think>Hm.</think>Hi", 'Hi<|tool_call_start|>[get_weather(location="Paris", days=2), other(x=[1, None], y={\'a\': True})]<|tool_call_end|>']),
    ("<|role_sep|> <|message_sep|>", "assistant<|role_sep|>\n", ["Hi", 'Hi<|message_sep|>\n\nfunction call<|role_sep|>\n{"name": "get_weather", "arguments": ' + _W + "}"]),
    ("]<]minimax[>[ <tool_call> <invoke name=", "]~b]ai\n<mm:think>", ["Hm.</mm:think>Hi", 'Hm.</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name="get_weather">]<]minimax[>[<location>Paris]<]minimax[>[</location>'
     "]<]minimax[>[<days>2]<]minimax[>[</days>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"]),
    ("dsml_token DSML tool_calls", "<｜Assistant｜><think>", ["Hm.</think>Hi", 'Hm.</think>\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="get_weather">\n<｜DSML｜parameter name="location" string="true">Paris</｜DSML｜parameter>\n'
     '<｜DSML｜parameter name="days" string="false">2</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>']),
    ("'<|tool_call>call:'", "<|turn>model\n", ["<|channel>thought\nHm.<channel|>Hi", 'Hi<|tool_call>call:get_weather{days:2,location:<|"|>Par"is<|"|>}<tool_call|>', '<|tool_call>call:get_weather{location:<|"|>Par']),
    ('Tool usage guidelines: <function name=" <param name="', "<|im_start|>assistant\n<think>\n", ["Hm.\n</think>\n\nHi",
     'Hm.</think><function name="get_weather"><param name="location"><![CDATA[Pa</param>ris]]></param><param name="days">2</param></function>']),
    ("[source_lang_code] [target_lang_code]", "<start_of_turn>model\n", ["Hi"]),
    ("<tool_call> <function= <parameter= <think>", "<|im_start|>assistant\n<think>\n", ["Hm.\n</think>\n\nHi",
     "Hm.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"]),
    ("<|message_user|> <|content_image|>", "", ["<|message_model|><|content_thinking|>Hm.<|end_message|><|message_model|><|content_text|>Hi<|end_message|>",
     '<|message_model|>get_weather<|content_invoke_tool_json|>{"name": "get_weather", "args": ' + _W + "}<|end_message|>"]),
    ("", "<|im_start|>assistant\n", ["Hi"]),
]
_START = "{%- if tools %}{{- 'Tools: ' + (tools | tojson) + '\\n' }}{% endif %}{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' }}{%- if m.reasoning_content %}{{- '<think>\\n' + m.reasoning_content + '\\n</think>\\n' }}{% endif %}{{- m.content or '' }}"
_END = "{{- '<|im_end|>\\n' }}{% endfor %}{%- if add_generation_prompt %}{{- OPENING }}{% endif %}"
# How a template can write calls, for llama.cpp's analysis.
CALLS = [
    ("{{- '<tool_call>\\n' + ({'name': c.function.name, 'arguments': c.function.arguments} | tojson) + '\\n</tool_call>\\n' }}", "", ""),
    ("{{- '[TOOL_CALLS][' if loop.first else ', ' }}{{- {'name': c.function.name, 'arguments': c.function.arguments, 'id': c.id} | tojson }}{{- ']' if loop.last else '' }}", "", ""),
    ("{{- '<function=' + c.function.name + '>' + (c.function.arguments | tojson) + '</function>' }}", "<calls>", "</calls>"),
    ("{{- '<call>' + c.function.name + '\\n' }}{%- for k, v in c.function.arguments | items %}{{- '<key>' + k + '</key>\\n<value>' + (v if v is string else v | tojson) + '</value>\\n' }}{% endfor %}{{- '</call>\\n' }}", "", ""),
    ("{{- '[CALL]' + c.function.name + '[ID]' + c.id + '[ARGS]' + (c.function.arguments | tojson) }}", "", ""),
    ("{{- {c.function.name: c.function.arguments} | tojson }}", "", ""),
]


def small() -> list[str]:
    """One case for each parser, and some for llama.cpp's analysis of other templates, for unit tests."""
    r = random.Random(7)
    out = []
    ask = {"messages": [{"role": "user", "content": "Weather?"}], "tools": [_tool(0, random.Random(3)), _tool(1, random.Random(3))], "tool_choice": "auto", "continue": None, "grammar": "", "schema": None,
           "parallel": True, "reasoning": True, "thinking": True, "add_prompt": True, "pure": False, "kwargs": {}, "answers": [], "replies": [], "pieces": PIECES[:8], "ends": ["<|im_end|>"], "seed": 1}
    specials = {t: i + 1 for i, t in enumerate(TOKENS)}

    def add(source: str, first: dict) -> None:
        second = {**ask, "tool_choice": "none", "schema": FORMATS[0], "seed": r.randrange(99), "reasoning": False,
                  "messages": [*ask["messages"], {"role": "assistant", "content": "Well", "reasoning_content": "Hm"}], "continue": True}
        out.append(json.dumps({"source": source, "bos": "<s>", "eos": "</s>", "specials": specials, "requests": [{**ask, **first}, second]}, ensure_ascii=False))

    for marks, opening, replies in SMALL:
        add("{#- " + marks + " -#}" + _START + _END.replace("OPENING", json.dumps(opening, ensure_ascii=False)), {"replies": replies})
    call = {"type": "function", "id": "call_1", "function": {"name": "get_weather", "arguments": _W}}
    answers = [{"role": "assistant", "content": "", "reasoning_content": "Hm.", "tool_calls": [call, call]}, {"role": "assistant", "content": "Hi"}]
    for each, start, end in CALLS:
        loop = "{%- if m.tool_calls %}{{- '" + start + "' }}{%- for c in m.tool_calls %}" + each + "{% endfor %}{{- '" + end + "' }}{% endif %}"
        add(_START + loop + _END.replace("OPENING", "'<|im_start|>assistant\\n'"), {"answers": answers})
    return out
