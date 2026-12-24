"""Sends the same chat requests to llama.cpp's `llama-server` and to `bllama-server`, and compares the replies whole.

    python parity/api_suite.py --url http://127.0.0.1:8081 --dump parity/fixtures/golden/ref_api.json
    python parity/api_suite.py --url http://127.0.0.1:8080 --ref parity/fixtures/golden/ref_api.json

The reference must run as `llama-server -m models/SmolLM2-135M-Instruct-F16.gguf --no-jinja -c 1024 -np 1 -ctk f32 -ctv f32 -fa off
-b 64 -ub 1 --cache-ram 0`: with larger batches its logits differ slightly from one token at a time, and its cache of earlier
conversations changes `cached_tokens`. bllama-server runs with the same model, `--no-jinja` and `-c 1024`.

Other sets need other options on both servers:
  --set chat      no `--no-jinja`, and `-c 2048`; any model with a chat template will do
  --set samplers  as above, but only needed for replies that don't stream
  --set replies   3 slots of 4096 tokens: `-c 12288 -np 3 --no-kv-unified -b 2048`, and `-c 4096 --parallel 3` for bllama-server
  --set progress  `-c 8192 -b 2048`, as the batch decides when progress is told
  --set verbose   like chat
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def ask(text: str, **more: Any) -> dict[str, Any]:
    # Some templates add a system message of their own if there is none, which --no-jinja does not.
    return {"messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": text}], "temperature": 0, "max_tokens": 24, **more}


def shaped(schema: Any, text: str = "Describe a person.", **more: Any) -> dict[str, Any]:
    return ask(text, response_format={"type": "json_schema", "json_schema": {"schema": schema}}, **{"max_tokens": 64, **more})


PERSON = {"type": "object", "properties": {"name": {"type": "string", "maxLength": 12}, "age": {"type": "integer", "minimum": 0, "maximum": 130},
                                           "likes": {"type": "array", "items": {"enum": ["tea", "coffee", "caf\u00e9"]}, "maxItems": 3}},
          "required": ["name", "age"], "additionalProperties": False}
LIST = 'root ::= item+\nitem ::= "- " [^\\n]{1,20} "\\n"'

CASES: list[dict[str, Any]] = [
    # Odds of tokens.
    ask("What is the capital of France?", logprobs=True, top_logprobs=3),
    ask("What is the capital of France?", logprobs=True, max_tokens=3),
    ask("What is the capital of France?", logprobs=True, top_logprobs=0),
    ask("What is the capital of France?", n_probs=2),
    ask("What is the capital of France?", logprobs=4),
    ask("What is the capital of France?", n_probs=5, post_sampling_probs=True),
    ask("Name a color.", n_probs=5, temperature=0.8, seed=1),
    ask("Name a color.", n_probs=5, temperature=0.8, seed=1, post_sampling_probs=True),
    ask("Name a color.", n_probs=12, temperature=1.5, top_k=8, top_p=0.9, min_p=0.1, seed=2, post_sampling_probs=True),
    ask("Name a color.", n_probs=3, mirostat=2, temperature=1.0, seed=3, post_sampling_probs=True),
    ask("Name a color.", n_probs=3, mirostat=1, temperature=1.0, seed=3),
    ask("Name a color.", n_probs=3, repeat_penalty=1.3, temperature=0.7, seed=4, typical_p=0.9),
    ask("Repeat: \U0001f99c\U0001f600 caf\u00e9 \u4f60\u597d", n_probs=1, max_tokens=40),
    ask("Tell me about the sea.", n_probs=1, stop=["the"]),
    ask("Tell me about the sea.", n_probs=1, stop=[" ocean", "a", "The sea is a vast"]),
    ask("Tell me about the sea.", stop=["sea is", "zzz"]),
    ask("Hi", top_logprobs=3),
    ask("Hi", logprobs=False, top_logprobs=3),
    ask("Hi", logprobs=True, top_logprobs=-1),
    ask("Hi", logprobs="yes"),
    ask("Hi", n_probs=0),
    ask("Hi", n_probs=5, logprobs=2, max_tokens=3),
    ask("Hi", n_probs=5, logprobs=True, top_logprobs="x", max_tokens=1),
    # Beginnings, endings and mistyped values.
    ask("Hi", max_tokens=0),
    ask("Hi", max_tokens=0, n_probs=1),
    ask("Hi", max_tokens=1, stop=["Hel"]),
    ask("Hi", max_tokens=1, stop=["Hello, "]),
    ask("Hi", max_tokens=3, stop=["help me"]),
    ask("Hi", max_tokens=5, n_probs=1, stop=["Hello! How can I hel"]),
    ask("Repeat: \U0001f99c\U0001f600 caf\u00e9 \u4f60\u597d", max_tokens=39),
    ask("Repeat: \U0001f99c\U0001f600 caf\u00e9 \u4f60\u597d", max_tokens=1),
    ask("Repeat: \U0001f99c\U0001f600 caf\u00e9 \u4f60\u597d", max_tokens=1, n_probs=1),
    ask("Hi", max_tokens=5.9),
    ask("Hi", max_tokens=True),
    ask("Hi", max_tokens=4294967298),
    ask("Hi", max_tokens=2147483648),
    ask("Hi", max_tokens=1e30),
    ask("Hi", max_tokens=[5]),
    ask("Hi", temperature="0"),
    ask("Hi", temperature={}, stream=None),
    ask("Hi", top_k=2.5, temperature=True, seed=4294967297, max_tokens=8),
    ask("Hi", cache_prompt=1),
    # Grammars.
    ask("Are you well?", grammar='root ::= "yes" | "no"'),
    ask("Are you well?", grammar='root ::= "yes" | "no"', n_probs=3),
    ask("Are you well?", grammar='root ::= "yes" | "no"', n_probs=3, post_sampling_probs=True),
    ask("Name three animals.", grammar=LIST, max_tokens=48),
    ask("Name three animals.", grammar=LIST, max_tokens=48, temperature=1.0, seed=7),
    ask("Name three animals.", grammar=LIST, max_tokens=48, temperature=1.0, seed=8, mirostat=2),
    ask("Name three animals.", grammar=LIST, max_tokens=48, temperature=1.0, seed=9, repeat_penalty=1.2, xtc_probability=0.5, xtc_threshold=0.1),
    ask("Say something.", grammar="root ::= [\u3042-\u3093]{3,8}", max_tokens=40),
    ask("Say something.", grammar='root ::= "\U0001f600"+ [^a-z]*', max_tokens=20, temperature=1.0, seed=5),
    ask("Say something.", grammar="root ::= ", max_tokens=5),
    ask("Say something.", grammar=".", max_tokens=5),
    ask("Say something.", grammar="root ::= x", max_tokens=5),
    ask("Say something.", grammar='x ::= "a"', max_tokens=5),
    ask("Say something.", grammar='root ::= "a', max_tokens=5),
    ask("Say something.", grammar='root ::= root "a"', max_tokens=5),
    ask("Say something.", grammar='root ::= "a"{3000}', max_tokens=5),
    ask("Say something.", grammar='root ::= <|im_end|>', max_tokens=5),
    ask("Say something.", grammar='root ::= "hello" <[2]>', max_tokens=8),
    ask("Say something.", grammar='root ::= !<|im_end|>{4}', max_tokens=8),
    ask("Say something.", grammar=5),
    ask("Say something.", grammar=""),
    # Schemas.
    shaped(PERSON),
    shaped(PERSON, temperature=1.0, seed=11),
    shaped(PERSON, n_probs=1, max_tokens=12),
    shaped({}, "Give me JSON.", temperature=0.8, seed=1),
    shaped({"type": "string", "pattern": "^[0-9]{3}-[a-f]+$"}, "Give me a code."),
    shaped({"type": "string", "format": "date-time"}, "What time is it?"),
    shaped({"anyOf": [{"const": 5}, {"type": "null"}]}, "Five?"),
    shaped({"$ref": "#/$defs/tree", "$defs": {"tree": {"type": "object", "properties": {"v": {"type": "integer"}, "next": {"$ref": "#/$defs/tree"}}, "required": ["v"]}}}, "Count."),
    shaped({"type": "what"}),
    shaped({"$ref": "http://x"}),
    shaped({"type": "string", "pattern": "^(a$"}),
    shaped({"allOf": [{"type": "integer", "maximum": 1}, {"type": "integer", "minimum": 2}]}),
    shaped(5),
    shaped(None),
    ask("JSON please.", response_format={"type": "json_object"}, max_tokens=40),
    ask("JSON please.", response_format={"type": "json_object", "schema": {"type": "boolean"}}),
    ask("JSON please.", response_format={"type": "json_object"}, json_schema={"type": "boolean"}),
    ask("JSON please.", response_format={"type": "json_schema", "schema": {"type": "boolean"}}),
    ask("JSON please.", response_format={"type": "json_schema"}, max_tokens=30),
    ask("JSON please.", response_format={"type": "text"}),
    ask("JSON please.", response_format={"type": "xml"}),
    ask("JSON please.", response_format={"type": 5}, max_tokens=4),
    ask("JSON please.", response_format="json_object", max_tokens=4),
    ask("JSON please.", json_schema={"type": "boolean"}),
    ask("JSON please.", json_schema={}, max_tokens=20),
    ask("JSON please.", json_schema={"type": "boolean"}, grammar='root ::= "a"'),
    ask("JSON please.", response_format={"type": "json_object", "schema": {"type": "boolean"}}, grammar='root ::= "a"'),
]



def tool(name: str, props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    schema = {"type": "object", "properties": props, "required": list(props) if required is None else required}
    return {"type": "function", "function": {"name": name, "description": f"Use {name}", "parameters": schema}}


WEATHER = tool("get_weather", {"city": {"type": "string"}, "unit": {"enum": ["C", "F"]}}, ["city"])
ADD = tool("add", {"a": {"type": "integer"}, "b": {"type": "integer"}})
TOOLS = [WEATHER, ADD]
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}


def talk(messages: list[Any], **more: Any) -> dict[str, Any]:
    return {"messages": messages, "temperature": 0, "max_tokens": 48, **more}


def say(text: str, **more: Any) -> dict[str, Any]:
    return talk([{"role": "user", "content": text}], **more)


ASKED = "What is the weather in Paris?"
CHAT_CASES: list[dict[str, Any]] = [
    say("Hi"),
    say("Hi", logprobs=True, top_logprobs=2, max_tokens=8),
    say("Hi", max_tokens=1),
    say("Hi", stop=["\n"], max_tokens=30),
    say("Hi", timings_per_token=True, stream_options={"include_usage": True}, max_tokens=5),
    # Tools.
    say(ASKED, tools=TOOLS, max_tokens=200),
    say(ASKED, tools=TOOLS, tool_choice="required", max_tokens=100),
    say(ASKED, tools=TOOLS, tool_choice="required", max_tokens=12),
    say("What is 17 + 25, and the weather in Rome and Oslo?", tools=TOOLS, tool_choice="required", parallel_tool_calls=True, max_tokens=250),
    say("What is 17 + 25?", tools=TOOLS, tool_choice="required", parallel_tool_calls=False, temperature=1.0, seed=3, max_tokens=100),
    say(ASKED, tools=TOOLS, tool_choice="none"),
    say(ASKED, tools=TOOLS, tool_choice="maybe"),
    say(ASKED, tools=TOOLS, tool_choice={"type": "function", "function": {"name": "add"}}, max_tokens=60),
    say(ASKED, tools=[]),
    say(ASKED, tools=[{}]),
    say(ASKED, tools=[{"type": "x"}]),
    say(ASKED, tools=[{"type": "function"}]),
    say(ASKED, tools=5),
    say(ASKED, tools={"a": 1}),
    say(ASKED, tools=TOOLS, grammar='root ::= "a"'),
    say(ASKED, tools=TOOLS, logprobs=True, max_tokens=4),
    say(ASKED, tools=TOOLS, tool_choice="required", stop=["Paris"], max_tokens=60),
    talk([{"role": "user", "content": ASKED}, {"role": "assistant", "content": None, "tool_calls": [CALL]},
          {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"}], tools=TOOLS),
    talk([{"role": "user", "content": ASKED}, {"role": "assistant", "content": "", "tool_calls": [CALL]},
          {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "Sunny"}, {"type": "text", "text": "21 C"}]}]),
    talk([{"role": "user", "content": ASKED}, {"role": "assistant", "tool_calls": [{"function": {}}]}]),
    talk([{"role": "user", "content": ASKED}, {"role": "assistant", "tool_calls": 7}]),
    # Thoughts.
    say("What is 2 + 3?", max_tokens=200),
    say("What is 2 + 3?", reasoning_format="none", max_tokens=60),
    say("What is 2 + 3?", reasoning_format="auto", max_tokens=60),
    say("What is 2 + 3?", reasoning_format="odd"),
    say("What is 2 + 3?", reasoning_format=3),
    say("What is 2 + 3?", chat_template_kwargs={"enable_thinking": False}, max_tokens=60),
    say("What is 2 + 3?", chat_template_kwargs={"enable_thinking": "false"}),
    say("What is 2 + 3?", chat_template_kwargs={"enable_thinking": 1}, max_tokens=20),
    say("What is 2 + 3?", reasoning_effort="none", max_tokens=30),
    say("What is 2 + 3?", reasoning_effort="high", max_tokens=30),
    say("What is 2 + 3?", reasoning_budget_tokens=0, max_tokens=60),
    say("What is 2 + 3?", reasoning_budget_tokens=10, max_tokens=60),
    say("What is 2 + 3?", thinking_budget_tokens=10, reasoning_budget_message=" Enough.", max_tokens=60),
    say("What is 2 + 3?", reasoning_budget_tokens=-2),
    say("What is 2 + 3?", reasoning_budget_tokens=8, response_format={"type": "json_object"}, max_tokens=60),
    say(ASKED, tools=TOOLS, reasoning_budget_tokens=5, max_tokens=80),
    talk([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello", "reasoning_content": "A greeting."}, {"role": "user", "content": "Bye"}]),
    # Continued replies.
    talk([{"role": "user", "content": "Count to ten."}, {"role": "assistant", "content": "One, two,"}]),
    talk([{"role": "user", "content": "Count to ten."}, {"role": "assistant", "content": "One, two,"}], echo=True),
    talk([{"role": "user", "content": "Count to ten."}, {"role": "assistant", "content": "One, two,"}], add_generation_prompt=False),
    talk([{"role": "user", "content": "Count to ten."}, {"role": "assistant", "content": "One,"}], continue_final_message=True),
    talk([{"role": "user", "content": "Count to ten."}, {"role": "assistant", "content": "One,"}], continue_final_message=True, add_generation_prompt=False),
    talk([{"role": "user", "content": "Count to ten."}, {"role": "assistant", "content": "", "reasoning_content": "They want"}],
         continue_final_message="reasoning_content", add_generation_prompt=False),
    talk([{"role": "user", "content": "Count."}, {"role": "assistant", "content": "One,"}], continue_final_message="what", add_generation_prompt=False),
    talk([{"role": "user", "content": "Count."}, {"role": "assistant", "content": "One"}, {"role": "assistant", "content": "Two"}]),
    talk([{"role": "user", "content": "Count."}, {"role": "assistant", "content": "One", "tool_calls": [CALL]}]),
    # Formats, limits and odd values.
    say("A person as JSON.", json_schema=PERSON, max_tokens=60),
    say("A person as JSON.", response_format={"type": "json_object"}, max_tokens=60),
    say("A person as JSON.", json_schema=PERSON, tools=TOOLS, max_tokens=60),
    say("A person as JSON.", json_schema={"type": "what"}),
    say("Yes or no?", grammar='root ::= "yes" | "no"'),
    say("Yes or no?", grammar="root ::= "),
    say("Write a Python function.", n_indent=4, max_tokens=60),
    say("Hi", logit_bias=[[5, 100]], max_tokens=4),
    say("Hi", logit_bias=[["Hello", False], ["!", -5]], max_tokens=8),
    say("Hi", logit_bias={"5": 100}, max_tokens=4),
    say("Hi", ignore_eos=True, max_tokens=30),
    say("Hi", ignore_eos=True, grammar='root ::= "a"', max_tokens=5),
    say("Hi", repeat_penalty=0),
    say("Hi", repeat_last_n=-1),
    say("Hi", dry_penalty_last_n=-1),
    say("Hi", n=0),
    say("Hi", stop=[1]),
    say("Hi", stop="", max_tokens=3),
    say("Hi", never_heard_of=1, max_tokens=3),
    say("word " * 3000),
    talk([]),
    talk(5),
    talk(["x"]),
    talk([{"content": "x"}]),
    talk([{"role": "user"}]),
    talk([{"role": "assistant"}]),
    talk([{"role": "user", "content": 3}]),
    talk([{"role": "user", "content": [{}]}]),
    talk([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]),
    talk([{"role": "user", "content": [{"type": "text", "text": "Hi"}, {"type": "text", "text": "there"}]}], max_tokens=8),
    talk([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], max_tokens=8),
    talk([{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Hi"}], max_tokens=8),
    talk([{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Hi"}], max_tokens=8),
    {"max_tokens": 3},
]


def sampler_cases(count: int) -> list[dict[str, Any]]:
    """Requests with random sampling settings. They always report the odds after sampling, which show what each step left."""
    rng = random.Random(20261223)
    steps = ["dry", "top_k", "top-p", "typ_p", "min_p", "topnsigma", "temperature", "xtc", "infill", "penalties", "adaptive_p", "Nucleus", "temp", "what"]
    ranges: dict[str, list[Any]] = {
        "temperature": [0, 0.3, 0.8, 1.0, 1.7], "top_k": [0, 1, 5, 40, 300], "top_p": [0.3, 0.9, 0.99, 1.0], "min_p": [0, 0.01, 0.1, 0.5],
        "typical_p": [0.4, 0.9, 1.0], "top_n_sigma": [-1, 2.0, 5.0], "xtc_probability": [0, 0.5, 1.0], "xtc_threshold": [0.02, 0.1],
        "dynatemp_range": [0, 0.5], "min_keep": [0, 1, 3, 50], "repeat_penalty": [1.0, 1.3], "presence_penalty": [0, 0.5], "repeat_last_n": [0, 5, 64],
        "dry_multiplier": [0, 0.8, 3.0], "dry_allowed_length": [0, 1, 2], "dry_penalty_last_n": [0, 10, 500], "adaptive_target": [-1, 0.0, 0.3, 0.7, 1.0],
        "adaptive_decay": [0, 0.5, 0.9, 0.99], "mirostat": [0, 0, 0, 0, 0, 1, 2],
        "dry_sequence_breakers": [["\n"], ["the", " and"], [", there was"], ["\u00e9", "Lily", "Lily"]],
    }
    cases = []
    for i in range(count):
        more: dict[str, Any] = {key: rng.choice(values) for key, values in ranges.items() if rng.random() < 0.4}
        kind = rng.random()
        if kind < 0.6:
            order = rng.sample(steps, rng.randint(0, 8))
            # Slow on a whole vocabulary, in llama.cpp too.
            if "infill" in order:
                order = ["top_k", *[s for s in order if s != "top_k"]]
                more["top_k"] = rng.choice([5, 40, 300])
            more["samplers"] = order
        elif kind < 0.7:
            more["samplers"] = "".join(rng.sample("dkypsmtxeaz?", 6))
        text = "Repeat: Once upon a time, there was a girl named Lily, and once upon a time, there was a girl named Ann."
        cases.append(ask(text, **{"max_tokens": 12, "n_probs": rng.choice([0, 3, 12]), "post_sampling_probs": True, "seed": i, **more}))
    return cases


SAMPLER_CASES = [
    *sampler_cases(150),
    ask("Hi", samplers=[], seed=1), ask("Hi", samplers="", seed=1), ask("Hi", samplers=[1]), ask("Hi", samplers=5, max_tokens=3), ask("Hi", samplers={"a": 1}, max_tokens=3),
    ask("Hi", min_keep=-1), ask("Hi", min_keep="x"), ask("Hi", adaptive_decay=1.0), ask("Hi", adaptive_decay=-0.5), ask("Hi", adaptive_decay=1.2345678), ask("Hi", adaptive_target=5, max_tokens=3),
    ask("Hi", dry_sequence_breakers=[]), ask("Hi", dry_sequence_breakers="x"), ask("Hi", dry_sequence_breakers=[1]), ask("Hi", dry_sequence_breakers=None, max_tokens=3),
    ask("Hi", dry_sequence_breakers=[str(i) for i in range(65)]), ask("Hi", dry_sequence_breakers=["a"] * 70, max_tokens=3),
    ask("Hi", lora=[], max_tokens=3), ask("Hi", lora=[{"id": 3, "scale": 1}], max_tokens=3), ask("Hi", lora=5),
    ask("Hi", backend_sampling=True, max_tokens=3), ask("Hi", return_tokens=True, max_tokens=3),
]

STORY = "Once upon a time there was a girl named Lily. "

# Need a server with 3 slots. Which slot has part of a prompt cached is up to the server, so none is reused.
REPLY_CASES = [{**body, "cache_prompt": False} for body in [
    ask("Tell me a story.", n=3, seed=1, max_tokens=20),
    ask("Tell me a story.", n=2, seed=1, max_tokens=20, stream_options={"include_usage": True}),
    ask("Tell me a story.", n_cmpl=2, n=3, seed=1, max_tokens=5),
    ask("Tell me a story.", n=3, temperature=0, max_tokens=12),
    ask("Tell me a story.", n=3, seed=5, temperature=1.5, max_tokens=60, stop=[" the", "."]),
    ask("Tell me a story.", n=3, seed=9, temperature=1.5, max_tokens=60, stop=["\n", ","], logprobs=True, top_logprobs=2),
    ask("Tell me a story.", n=2, seed=4294967293, max_tokens=8, timings_per_token=True),
    ask("Tell me a story.", n=3, seed=3, xtc_probability=0.5, xtc_threshold=0.05, max_tokens=20),
    ask("Tell me a story.", n=2, seed=3, mirostat=2, max_tokens=20),
    ask("Pick a letter.", n=3, seed=2, temperature=2.0, grammar='root ::= "a" "b"* | "c" [d-z]+', max_tokens=12),
    ask("Tell me a story.", n=3, seed=1, max_tokens=4, return_progress=True, timings_per_token=True),
    ask(STORY * 210, n=2, seed=1, max_tokens=3, return_progress=True),
    ask("Hi", n=1, max_tokens=3, temperature=0), ask("Hi", n=4), ask("Hi", n=0), ask("Hi", n="2"), ask("Hi", n=2.9, seed=1, max_tokens=2),
    say("What is 17 + 25, and the weather in Rome?", n=2, seed=1, tools=TOOLS, tool_choice="required", max_tokens=80),
]]

PROGRESS_CASES = [
    ask(text, return_progress=True, temperature=0, max_tokens=2, **more)
    for text, more in [
        ("Hi", {}), ("Hi", {}), (STORY * 10, {}), (STORY * 20, {"timings_per_token": True}), (STORY * 20, {"cache_prompt": False}),
        (STORY * 190, {}), (STORY * 380, {"timings_per_token": True, "logprobs": True, "top_logprobs": 1}), (STORY * 381, {}), (STORY * 2000, {}),
    ]
] + [ask("Hi", return_progress=1), ask("Hi", return_progress=None, max_tokens=2), ask("Hi", return_progress=False, max_tokens=2)]

# Everything that `__verbose` reports.
VERBOSE_CASES = [{"verbose": True, **body} for body in [
    say("Hi \u00e9", max_tokens=4), say("Hi", max_tokens=4, return_tokens=True), say("Hi", max_tokens=30, return_tokens=True),
    say("Hi", max_tokens=4, stream_options={"include_usage": True}, timings_per_token=True),
    say("Hi", max_tokens=8, logprobs=True, top_logprobs=2), say("Hi", max_tokens=8, n_probs=2, post_sampling_probs=True, seed=4, temperature=0.9),
    say("Hi", max_tokens=30, stop=["help", "How can"], logprobs=True, top_logprobs=1), say("Hi", max_tokens=30, stop=["", "!"], return_tokens=True),
    say("Count to five, one per line.", max_tokens=40), say("Count to five, one per line.", max_tokens=40, n_indent=2),
    say(ASKED, tools=TOOLS, max_tokens=60), say(ASKED, tools=TOOLS, tool_choice="required", max_tokens=60), say(ASKED, tools=TOOLS, tool_choice="none", max_tokens=8),
    say("Yes or no?", grammar='root ::= "yes" | "no"'), say("JSON.", response_format={"type": "json_object"}, max_tokens=20), say("JSON.", json_schema=PERSON, max_tokens=20),
    say("Hi", max_tokens=3, reasoning_format="none"), say("Hi", max_tokens=3, reasoning_format="auto"), say("Hi", max_tokens=3, reasoning_format="deepseek-legacy"),
    say("What is 2 + 3?", reasoning_budget_tokens=5, max_tokens=30), say("Hi", chat_template_kwargs={"enable_thinking": False}, max_tokens=5),
    talk([{"role": "user", "content": "Count."}, {"role": "assistant", "content": "One , two ' three 's , 've"}], max_tokens=5),
    say("Hi", max_tokens=3, logit_bias=[[5, -1.5], ["Hello", False], ["!", 2]], ignore_eos=True, seed=1), say("Hi", max_tokens=3, logit_bias={"7": 0.1}),
    say("Hi", max_tokens=3, lora=[{"id": 2, "scale": 1}, {"id": 0, "scale": 0.3}, {}, {"id": 2, "scale": 0.5}], backend_sampling=True),
    say("Hi", max_tokens=3, samplers=["top_k", "typ_p", "infill", "adaptive_p", "temp"], min_keep=2, adaptive_target=0.4, adaptive_decay=0.5, seed=2),
    say("Hi", max_tokens=3, samplers=[], dry_sequence_breakers=["\n", "\u00e9", "\""], dry_base=0.5, dry_multiplier=0.7, dry_allowed_length=4, dry_penalty_last_n=9, seed=3),
    say("Hi", max_tokens=3, temperature=0.123, dynatemp_range=0.3, dynatemp_exponent=1.7, top_k=-5, top_p=1.2, min_p=-1, typical_p=0.77, top_n_sigma=2.5, seed=77,
        xtc_probability=0.1, xtc_threshold=0.3, repeat_last_n=12, repeat_penalty=1.1, presence_penalty=0.2, frequency_penalty=0.3, mirostat=7, mirostat_tau=4.5, mirostat_eta=0.2),
    say("Hi", max_tokens=-1, stop=["!"], n_keep=-1, n_discard=3, t_max_predict_ms=100000), say("Hi"), say("Hi", max_tokens=0),
    # Which of its fields to report.
    *[say("Hi", max_tokens=4, response_fields=f) for f in (
        [], ["content", "stop"], ["generation_settings/n_predict", "generation_settings/seed", "tokens_predicted"], ["prompt", "x", "a/b", "prompt/x", "", "/", "index/"],
        ["generation_settings"], ["stop", "content", "stop"], ["timings/predicted_n", "timings"], ["generation_settings/samplers", "generation_settings/speculative.types"],
        "content", ["content", 5], [5], None, {"a": "content"}, ["generation_settings/top_p", "generation_settings/temperature"])],
    say("Hi", verbose=False, response_fields=["content"], max_tokens=2), say("Hi", verbose=None, max_tokens=2), say("Hi", verbose=1), say("Hi", max_tokens=2, return_tokens=1),
]]

SETS = {"plain": CASES, "chat": CHAT_CASES, "samplers": SAMPLER_CASES, "replies": REPLY_CASES, "progress": PROGRESS_CASES, "verbose": VERBOSE_CASES}

# These differ from run to run or name the program.
VOLATILE = ("id", "created", "model", "system_fingerprint")


def renumbered(grammar: str) -> str:
    """Numbers the `until-N` rules in the order they appear.

    N counts the parts of llama.cpp's parser. It builds them inside expressions such as `a() + b()`, whose order is up to
    the C++ compiler (GCC runs `b` first, Clang `a`), so N differs between builds of llama.cpp.
    """
    numbers: dict[str, int] = {}
    text = re.sub(r"\buntil-(\d+)", lambda m: f"until-#{numbers.setdefault(m[1], len(numbers))}", grammar)
    return "\n".join(sorted(text.split("\n")))


def clean(reply: Any) -> Any:
    if isinstance(reply, dict):
        for key in VOLATILE:
            if key in reply and "choices" in reply:
                reply[key] = type(reply[key]).__name__
        if "__verbose" in reply:
            # Its fields are compared in order.
            about = clean(reply["__verbose"])
            settings = about.get("generation_settings")
            if isinstance(settings, dict) and "grammar" in settings:
                settings["grammar"] = renumbered(settings["grammar"])
            reply["__verbose"] = [[key, type(value).__name__ if key == "model" else value] for key, value in about.items()]
        if "timings" in reply:
            reply["timings"] = list(reply["timings"])
        if "prompt_progress" in reply:
            reply["prompt_progress"]["time_ms"] = type(reply["prompt_progress"]["time_ms"]).__name__
        # IDs of tool calls are random, unless the model gives one.
        for choice in reply.get("choices", []):
            for call in (choice.get("message") or choice.get("delta") or {}).get("tool_calls", []):
                if len(call.get("id", "")) == 32:
                    call["id"] = "random"
    return reply


def several(body: dict[str, Any]) -> bool:
    n = body.get("n_cmpl", body.get("n", 1))
    return isinstance(n, int) and n > 1


def coarse(value: Any) -> Any:
    """Rounds the odds. llama.cpp computes the next tokens of several replies as one batch, which changes their last digits."""
    if isinstance(value, dict):
        return {k: round(v, 2) if k == "logprob" else coarse(v) for k, v in value.items()}
    return [coarse(v) for v in value] if isinstance(value, list) else value


def by_reply(events: list[Any]) -> list[Any]:
    """Sorts the events of several replies. In which order they take turns is up to llama-server's choice of slots."""
    return sorted(events, key=lambda e: e[1]["choices"][0]["index"] if isinstance(e[1], dict) and e[1].get("choices") else 99)


def send(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, raw = resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode("utf-8")
    if raw.startswith("data: ") or raw.startswith("error: "):
        lines = [line.split(": ", 1) for line in raw.split("\n") if line]
        events = [[k, clean(json.loads(v)) if v != "[DONE]" else v] for k, v in lines]
        return {"status": status, "events": coarse(by_reply(events)) if several(body) else events}
    reply = clean(json.loads(raw))
    return {"status": status, "reply": coarse(reply) if several(body) else reply}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--dump", help="Write the replies here as the reference")
    p.add_argument("--ref", help="Compare the replies with these")
    p.add_argument("--set", choices=SETS, default="plain", help="The requests to send: formats and settings, chats with tools and thoughts, random samplers, several replies at once (needs 3 slots), prompt progress, or `verbose`")
    p.add_argument("--timeout", type=float, default=120)
    args = p.parse_args()
    replies = []
    for body in SETS[args.set]:
        for stream in (False,) if args.set == "samplers" else (False, True):
            request = {**body, "stream": True} if stream else body
            # Numbers keep their digits as text, so that they are compared exactly.
            replies.append({"request": json.dumps(request), "got": send(args.url, request, args.timeout)})
    if args.dump:
        Path(args.dump).write_text("{\"cases\": [\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in replies) + "\n]}\n", encoding="utf-8", newline="\n")
        print(f"Wrote {len(replies)} replies to {args.dump}")
        return 0
    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))["cases"]
    failed = 0
    for want, have in zip(ref, replies, strict=True):
        if want["request"] != have["request"]:
            sys.exit("The reference was made with other requests; make it again")
        if json.dumps(want["got"]) != json.dumps(have["got"]):
            failed += 1
            print(json.dumps({"request": want["request"], "identical": False, "want": want["got"], "got": have["got"]}, ensure_ascii=False))
    print(json.dumps({"cases": len(ref), "identical": len(ref) - failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
