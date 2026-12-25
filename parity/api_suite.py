"""Sends the same chat requests to llama.cpp's `llama-server` and to `llama-blood-server`, and compares the replies whole.

    python parity/api_suite.py --url http://127.0.0.1:8081 --dump parity/fixtures/golden/ref_api.json
    python parity/api_suite.py --url http://127.0.0.1:8080 --ref parity/fixtures/golden/ref_api.json

The reference must run as `llama-server -m models/SmolLM2-135M-Instruct-F16.gguf --no-jinja -c 1024 -np 1 -ctk f32 -ctv f32 -fa off
-b 64 -ub 1 --cache-ram 0`: with larger batches its logits differ slightly from one token at a time, and its cache of earlier
conversations changes `cached_tokens`. llama-blood-server runs with the same model, `--no-jinja` and `-c 1024`.

Other sets need other options on both servers:
  --set chat      no `--no-jinja`, and `-c 2048`; any model with a chat template will do
  --set samplers  as above, but only needed for replies that don't stream
  --set replies   3 slots of 4096 tokens: `-c 12288 -np 3 --no-kv-unified -b 2048`, and `-c 4096 --parallel 3` for llama-blood-server
  --set progress  `-c 8192 -b 2048`, as the batch decides when progress is told
  --set verbose   like chat
  --set vectors   `--embeddings --pooling last`, and on the reference `-b 2 -ub 2`. Other kinds of pooling need `-b 1024 -ub 1024` there.
                  llama.cpp's last digits depend on how many tokens it computes at once, so pass `--tolerance 1e-3`, or 1e-2 for
                  quantized models; `embedding_suite.py` compares every bit
  --set ranks     `--reranking` and a reranking model such as `qwen3-rank.gguf` from `make_models.py`, otherwise like `vectors`
  --set images    `--mmproj` with a vision model, `-c 2048`, and LLAMA_MEDIA_MARKER=<__media__> in the environment; SmolVLM-256M-Instruct will do
  --set audio     the same with an audio model: Ultravox, or a tiny one from `write_hearing` in `make_models.py`
  --set forms     recordings to write down, and forms with files, with the same options as for `audio`
  --set kept      `--metrics --slot-save-path DIR`, each server with its own empty directory
"""

from __future__ import annotations

import argparse
import base64
import struct
import json
import math
import random
import re
import sys
import urllib.error
import urllib.request
import zlib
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



class At(dict):
    """A request to another path than the chat's. A body that is a string is sent as it is; None makes it a GET."""

    def __init__(self, path: str, body: Any = None) -> None:
        super().__init__(path=path, body=body)


class Sent(dict):
    """A form with files. `parts` has the name, the file name if any, and the content of each; `raw` replaces all of it."""

    def __init__(self, *parts: Any, path: str = "/v1/audio/transcriptions", raw: str | None = None, kind: str = "multipart/form-data; boundary=XX") -> None:
        super().__init__(path=path, parts=list(parts), raw=raw, kind=kind)

    def data(self) -> bytes:
        if self["raw"] is not None:
            return self["raw"].encode()
        out = b""
        for name, file, text in self["parts"]:
            told = f'; filename="{file}"' if file is not None else ""
            out += f'--XX\r\nContent-Disposition: form-data; name="{name}"{told}\r\n\r\n'.encode()
            out += (text.encode() if file is None else base64.b64decode(text)) + b"\r\n"
        return out + b"--XX--\r\n"


def tell(prompt: Any, path: str = "/completion", **more: Any) -> At:
    return At(path, {"prompt": prompt, "temperature": 0, "n_predict": 8, **more})


STORY = "Once upon a time"
RAW = [
    tell(STORY), tell(""), tell("caf\u00e9 \U0001f99c\U0001f600"), tell("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n", n_predict=20),
    tell([1, 2, 3]), tell([STORY, 5, " there"]), tell([5, STORY]), tell({"prompt_string": STORY}), tell({"prompt_string": [STORY, 7]}), tell({"prompt_string": 5}),
    tell([STORY, "The sea"]), tell([[1, 2, 3], STORY, {"prompt_string": "The"}]), tell([STORY]), tell([[STORY, 5], [6, 7]]), tell([]), tell([[]]), tell({}), tell(5), tell(None),
    tell([1.5]), tell([True]), tell([STORY, None]), tell([STORY, []]), tell([1, None]), tell([-1]), tell([999999]), tell([1, 999999]), tell([[1], [999999]]), tell({"prompt_string": STORY, "multimodal_data": ["AAAA"]}),
    tell("word " * 3000), tell([STORY, "word " * 3000]),
    tell(STORY, n_predict=0), tell(STORY, n_predict=1), tell(STORY, n_predict=-1, stop=["."]), tell(STORY, stop="was"), tell(STORY, stop=["was", 5]), tell(STORY, stop=["", "a"]), tell(STORY, stop=5), tell(STORY, stop=[[]]),
    tell(STORY, n_probs=2), tell(STORY, n_probs=2, post_sampling_probs=True), tell(STORY, logprobs=2), tell(STORY, logprobs=True), tell(STORY, n_probs=2, stop=["little"]), tell(STORY, top_logprobs=2),
    tell(STORY, return_tokens=True), tell(STORY, return_tokens=True, stop=["little"]), tell(STORY, timings_per_token=True), tell(STORY, return_progress=True), tell(STORY, return_progress=True, timings_per_token=True),
    tell(STORY, stream_options={"include_usage": True}), tell(STORY, response_fields=["content", "generation_settings/seed", "tokens_predicted"]), tell(STORY, verbose=True), tell(STORY, echo=True), tell(STORY, best_of=2, suffix="x"),
    tell(STORY, grammar='root ::= "a"+ "b"', n_predict=5), tell(STORY, grammar="root ::= x"), tell(STORY, json_schema=PERSON, n_predict=20), tell(STORY, json_schema={"type": "what"}), tell(STORY, json_schema={}), tell(STORY, json_schema=PERSON, grammar='root ::= "x"'),
    tell(STORY, response_format={"type": "json_object"}), tell(STORY, tools=5, messages="x"), tell(STORY, reasoning_format="none"), tell(STORY, chat_format=1),
    tell(STORY, temperature=1.0, seed=4), tell([STORY, "The sea"], temperature=1.0, seed=4), tell(STORY, temperature="x"), tell(STORY, n_predict="x"), tell(STORY, max_tokens=2), tell(STORY, n_predict=None, max_tokens=2), tell(STORY, n=9), tell(STORY, id_slot=0), tell(STORY, id_slot=7), tell(STORY, model="other"),
    tell(STORY, logit_bias=[[" there", False]]), tell(STORY, ignore_eos=True), tell(STORY, cache_prompt=False), tell("Hello\nthere\n", n_indent=2, n_predict=20), tell(STORY, t_max_predict_ms=1),
]
SEE = [
    *[At("/tokenize", b) for b in (
        {"content": STORY}, {"content": ""}, {"content": "caf\u00e9 \U0001f99c<|im_end|>"}, {"content": "caf\u00e9 \U0001f99c<|im_end|>", "parse_special": False}, {"content": STORY, "add_special": True},
        {"content": "caf\u00e9 \U0001f99c<|im_end|>\n", "with_pieces": True}, {"content": [STORY, 5, " there"]}, {"content": [1, 2]}, {"content": []}, {"content": [1.7, True]}, {"content": [STORY, None]}, {"content": 5}, {"content": None}, {"content": {}},
        {"content": {"a": "b"}}, {"content": STORY, "add_special": "x", "with_pieces": 1}, {}, [], "x", '{"content":', "", {"content": [-1, 99999999999]}, {"content": [-1], "with_pieces": True}, {"content": [999999], "with_pieces": True})],
    *[At("/detokenize", b) for b in (
        {"tokens": [1, 2, 300, 4000]}, {"tokens": []}, {"tokens": None}, {"tokens": "x"}, {"tokens": 5}, {"tokens": {}}, {"tokens": {"a": 7}}, {"tokens": [1.9, 300]}, {"tokens": ["x"]}, {"tokens": [True]}, {"tokens": [None]}, {"tokens": [999999]}, {"tokens": [-1]}, {}, [], 5, "{", {"tokens": [160, 240, 159]})],
    *[At("/apply-template", b) for b in (
        ask("Hi"), ask("Hi", tools=TOOLS), {"messages": []}, {}, [], "{", {"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yes"}]}, ask("Hi", add_generation_prompt=False), ask("Hi", stop=5), ask("Hi", temperature="x"),
        ask("Hi", top_logprobs=1), ask("Hi", chat_template_kwargs={"enable_thinking": False}), ask("Hi", json_schema={"type": "what"}))],
    *[At(p, b) for p in ("/chat/completions/input_tokens", "/v1/chat/completions/input_tokens") for b in (ask("Hi"), ask("Hi", tools=TOOLS), {"messages": []}, {}, "{")],
    At("/health"), At("/v1/health"), At("/props"), At("/props", {}), At("/slots"), At("/slots?fail_on_no_slot=1"), tell(STORY), At("/slots"), tell([STORY, []], top_k=3), At("/slots"), At("/v1/chat/completions", ask("Hi", max_tokens=3)), At("/slots"), At("/slots/0?action=erase", {}), At("/slots/0?action=save", {"filename": "x"}), At("/slots/9", {}), At("/metrics"), At("/models"), At("/v1/models"),
    At("/lora-adapters"), At("/lora-adapters", []), At("/lora-adapters", [{"id": 0, "scale": 1}]), At("/lora-adapters", {}), At("/lora-adapters", [5]), At("/lora-adapters", "{"),
    *[At(p, b) for p in ("/embedding", "/embeddings", "/v1/embeddings", "/rerank", "/reranking", "/v1/rerank", "/v1/reranking") for b in ({"input": "x"}, "{")],
    *[At(p, {"input": "x"}) for p in ("/v1/audio/transcriptions", "/audio/transcriptions", "/v1/audio/speech", "/audio/speech", "/tts", "/v1/systemone")],
    At("/v1/chat/completions/control", {}), At("/v1/chat/completions/control", {"id": "x"}), At("/v1/chat/completions/control", {"id": "x", "action": "reasoning_end"}), At("/v1/chat/completions/control", "{"),
    At("/infill", {"input_prefix": "a", "input_suffix": "b"}), At("/nothing"), At("/nothing", {}), At("/completion"), At("/tokenize"), At("/health", {}), At("/v1/chat/completions", "{"), At("/completion", "{"), At("/completion", {}), At("/completion", []), At("/v1/completions", {}),
    At("/cors-proxy"), At("/tools"), At("/v1/stream"), At("/v1/streams/lookup", {}), At("/models/load", {}),
]
# Need `--metrics` and `--slot-save-path`, and one slot.
KEPT_CASES = [
    At("/metrics"), At("/props"), tell(STORY), At("/metrics"), At("/slots/0?action=save", {"filename": "story.bin"}), At("/slots"), tell("The sea"), At("/slots/0?action=restore", {"filename": "story.bin"}), At("/slots"), tell(STORY),
    At("/metrics"), At("/slots/0?action=erase", {}), At("/slots"), At("/slots/0?action=erase"), At("/slots/0?action=erase", ""), At("/slots/0?action=save", {"filename": "empty.bin"}), At("/slots/0?action=restore", {"filename": "empty.bin"}),
    tell([1, 2, 3, 4, 5], n_predict=0), tell([1, 2, 3, 4, 5], n_predict=1), tell([STORY, "The"]), At("/v1/chat/completions", ask("Hi", max_tokens=5)), At("/metrics"), At("/metrics"), At("/metrics", {}),
    *[At(f"/slots/0?action={a}", {"filename": name}) for a in ("save", "restore") for name in ("", "..", ".", "a/b", "a\\b", "../x", "a.", " a", "a ", "a:b", "a\nb", "x" * 256, 5, None, [], "missing.bin" if a == "restore" else "ok.bin")],
    *[At(f"/slots/0?action={a}", b) for a in ("save", "restore", "erase") for b in ({}, [], "", "{", 5)],
    *[At(f"/slots/{i}?action={a}", {"filename": "ok.bin"}) for i in ("1", "-1", "x", "0x", "+0", "99999999999", "%200") for a in ("erase", "nope")],
    At("/slots/0", {}), At("/slots/0?action=", {}), At("/slots/0?x=1&action=erase", {}), At("/slots/0?action=save&action=erase", {}), At("/slots/", {}), At("/slots/0/1?action=erase", {}),
]
VECTOR_CASES = [At(p, b) for p in ("/embedding", "/embeddings", "/v1/embeddings") for b in (
    {"input": STORY}, {"content": STORY}, {"input": [STORY, "The sea", "caf\u00e9 \U0001f99c"]}, {"input": [1, 2, 3]}, {"input": [[1, 2, 3], STORY]}, {"input": [STORY, 5]}, {"input": STORY, "content": "x"},
    {"input": ""}, {"input": []}, {"input": [""]}, {"input": [[]]}, {"input": None}, {"input": 5}, {"input": {}}, {"input": [None]}, {"input": [999999]}, {}, [], "", "{", 5, {"content": []},
    {"input": {"prompt_string": STORY}}, {"input": {"content": [{"type": "text", "text": "Once "}, {"type": "text", "text": "more"}]}}, {"input": [{"content": [{"type": "text", "text": "Once"}]}, "more"]}, {"input": {"content": "x"}},
    {"input": {"content": []}}, *[{"input": STORY, "embd_normalize": n} for n in (-1, 0, 1, 2, 3, 6, 2.9, True, "x", None)], *[{"input": STORY, "encoding_format": f} for f in ("float", "base64", "x", 5, None)],
    {"input": STORY, "model": "other"}, {"input": STORY, "model": 5}, {"input": STORY, "dimensions": 8}, {"input": "word " * 150}, {"input": "word " * 3000}, {"input": [STORY, "word " * 3000]})]
DOCS = ["The sea is deep and blue.", "Lily has a red ball.", "", "Bread needs flour, water and salt."]
RANK_CASES = [At(p, b) for p in ("/rerank", "/v1/reranking") for b in (
    {"query": "What is deep?", "documents": DOCS}, {"query": "What is deep?", "texts": DOCS}, {"query": "What is deep?", "texts": DOCS, "return_text": True}, {"query": "What is deep?", "documents": DOCS, "return_text": True},
    *[{"query": "ball", "documents": DOCS, "top_n": n} for n in (0, 1, 2, 9, -1, 1.9, "x", None)], {"query": "ball", "texts": DOCS, "top_n": 1, "return_text": True}, {"query": "ball", "documents": DOCS, "model": "other"},
    {"query": "", "documents": DOCS}, {"query": {"text": "ball"}, "documents": [{"text": ["The ", "sea"]}, {"text": None}, {}]}, {"query": 5, "documents": DOCS}, {"query": "x", "documents": [5]}, {"query": "x", "documents": [{"text": 5}]},
    {"query": "x", "documents": [{"text": [5]}]}, {"query": "x", "documents": [{"video": "x"}]}, {"query": "x", "documents": "x"}, {"query": "x", "documents": []}, {"query": "x"}, {"documents": DOCS}, {}, [], "", "{",
    {"query": "x", "documents": None, "texts": ["a"]}, {"query": "x", "documents": 5, "texts": ["a", "b"]}, {"query": "{document}<|im_end|>", "documents": ["{query}", "{", "\u00e9{query"]}, {"query": "x", "documents": ["a", "a", "a"]},
    {"query": "x", "documents": ["word " * 300]})]
RAW_CASES = [*RAW, *[At("/v1/completions", c["body"]) for c in RAW], tell(STORY, "/completions")]
INFILL_CASES = [At("/infill", {"temperature": 0, "n_predict": 8, **b}) for b in (
    {"input_prefix": "def add(a, b):\n    return ", "input_suffix": "\n\nprint(add(1, 2))"}, {"input_prefix": "", "input_suffix": ""}, {"input_prefix": "int x", "input_suffix": ";", "prompt": " ="}, {"input_prefix": ["a", 5], "input_suffix": "b"},
    {"input_prefix": "f(", "input_suffix": ")", "input_extra": [{"text": "def f(x): pass", "filename": "f.py"}, {"text": "def g(): pass"}]}, {"input_prefix": "a " * 900, "input_suffix": " b" * 900}, {"input_prefix": "a " * 900, "input_suffix": " b" * 900, "input_extra": [{"text": "c " * 2500}]},
    {"input_prefix": "f(", "input_suffix": ")", "input_extra": [{"text": 5}]}, {"input_prefix": "f(", "input_suffix": ")", "input_extra": [{}]}, {"input_prefix": "f(", "input_suffix": ")", "input_extra": [{"text": "x", "filename": 5}]}, {"input_prefix": "f(", "input_suffix": ")", "input_extra": 5},
    {"input_prefix": 5, "input_suffix": "b"}, {"input_prefix": "a", "input_suffix": None}, {"input_prefix": "f(", "input_suffix": ")", "input_extra": None}, {"input_prefix": "f(", "input_suffix": ")", "n_probs": 1, "return_tokens": True})]

# Anthropic's and OpenAI's newer APIs, as clients write them and with mistakes.
WEATHER = {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}
CLAUDE_TOOL = {"name": "get_weather", "description": "The weather in a city", "input_schema": WEATHER}
OPENAI_TOOL = {"type": "function", "name": "get_weather", "description": "The weather in a city", "parameters": WEATHER}
PIXEL = {"type": "base64", "media_type": "image/png", "data": "AAAA"}
HEADER = "x-anthropic-billing-header: cc_version=2.1; cc_entrypoint=cli; cch=%s;Be brief."


def claude(content: Any = "Tell me about the sea.", **more: Any) -> At:
    return At("/v1/messages", {"model": "x", "max_tokens": 12, "temperature": 0, "messages": [{"role": "user", "content": content}], **more})


def talk(*messages: Any, **more: Any) -> At:
    return claude(messages=list(messages), **more)


def counted(c: At) -> At:
    return At(c["path"] + ("/count_tokens" if c["path"].endswith("messages") else "/input_tokens"), c["body"])


ASKED = {"role": "user", "content": "Weather in Paris?"}
USED = {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris", "days": 1.50}}


def gave(content: Any, **more: Any) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": content, **more}]}


CLAUDE = [
    claude(), claude(max_tokens=1), claude(max_tokens=60), claude(system="Answer like a pirate."), claude(system=[{"type": "text", "text": "Be "}, {"type": "text", "text": "brief.", "cache_control": {"type": "ephemeral"}}, {"type": "x", "text": "no"}]),
    claude(system=""), claude(system=None), claude(system=5), claude(system=HEADER % "a5145"), claude(system=HEADER % "a514"), claude(system=[{"type": "text", "text": HEADER % "12345"}]), claude(system="x-anthropic-billing-header: cch=a5145"),
    claude([{"type": "text", "text": "Hello"}, {"type": "text", "text": "there"}]), claude([]), claude(None), claude(5), claude({}), claude([{"type": "image", "source": PIXEL}]), claude([{"type": "image", "source": {"type": "url", "url": "http://x/y.png"}}]), claude([{"type": "image"}, {"type": "text", "text": "Hi"}]),
    claude([{"type": "document"}]), claude([5, "x", None]), claude("Count: one, two,", stop_sequences=["sea"], max_tokens=40), claude("Say hello", stop_sequences=["ello", "you"], max_tokens=40), claude(stop_sequences="the", max_tokens=40), claude(stop_sequences=5), claude(stop_sequences=[5]), claude(stop_sequences=None),
    claude("Say only: ok", max_tokens=100), claude(max_tokens=None), claude(max_tokens="x"), claude(max_tokens=0), claude(max_tokens=-1, stop_sequences=["."]), claude(top_k=3, top_p=0.5, temperature=0.9, extra_params={"seed": 5}), claude(temperature="x"), claude(extra_params={"n": 2}), claude(extra_params={"n_predict": 3}), claude(extra_params=5),
    claude(extra_params={"return_progress": True, "timings_per_token": True, "verbose": True}), claude(extra_params={"logprobs": True}), claude(seed=5, temperature=2.0, extra_params={"seed": 3}),
    talk(ASKED, {"role": "assistant", "content": "It is"}), talk(ASKED, {"role": "assistant", "content": [{"type": "text", "text": "It is"}]}), talk(ASKED, {"role": "assistant"}, ASKED), talk(ASKED, {"role": "user"}), talk(), talk(5), talk({"content": "x"}), claude(messages=5), claude(messages={}), claude(messages=None), At("/v1/messages", {}), At("/v1/messages", []), At("/v1/messages", "{"), At("/v1/messages", {"system": "x"}),
    claude("What is the weather in Paris?", tools=[CLAUDE_TOOL], max_tokens=60), claude("What is the weather in Paris?", tools=[CLAUDE_TOOL], tool_choice={"type": "any"}, max_tokens=60), claude("What is the weather in Paris?", tools=[CLAUDE_TOOL], tool_choice={"type": "tool", "name": "get_weather"}, max_tokens=8), claude("Hi", tools=[CLAUDE_TOOL], tool_choice={"type": "auto"}), claude("Hi", tools=[CLAUDE_TOOL], tool_choice={"type": "none"}), claude("Hi", tools=[CLAUDE_TOOL], tool_choice="any"),
    claude(tools=[]), claude(tools=5), claude(tools=[{}]), claude(tools=[{"name": "f"}]), claude(tools=[5]), claude(tools=[{**CLAUDE_TOOL, "defer_loading": True}]), claude(tools=[{**CLAUDE_TOOL, "defer_loading": 5}]), claude(tools=None),
    talk(ASKED, {"role": "assistant", "content": [{"type": "text", "text": "Let me see."}, USED]}, gave("Sunny, 20 degrees"), tools=[CLAUDE_TOOL]), talk(ASKED, {"role": "assistant", "content": [USED]}, gave([{"type": "text", "text": "Sunny, "}, {"type": "text", "text": "20 degrees"}]), tools=[CLAUDE_TOOL]),
    talk(ASKED, {"role": "assistant", "content": [{"type": "thinking", "thinking": "I should look.", "signature": ""}, USED]}, gave(None), tools=[CLAUDE_TOOL]), talk(ASKED, {"role": "assistant", "content": [USED]}, gave([{"type": "image", "source": PIXEL}])), talk(ASKED, {"role": "assistant", "content": [USED]}, gave([{"type": "tool_reference", "tool_name": "get_weather"}, {"type": "text", "text": "x"}]), tools=[CLAUDE_TOOL]),
    talk(ASKED, {"role": "assistant", "content": [{"type": "tool_use"}]}, gave(5)), talk(ASKED, {"role": "assistant", "content": [{"type": "thinking", "thinking": "Hm."}]}), talk(ASKED, {"role": "assistant", "content": [USED, {**USED, "id": "toolu_2"}]}, {"role": "user", "content": [*gave("Sunny")["content"], {"type": "text", "text": "And now?"}]}, tools=[CLAUDE_TOOL]),
    claude("What is 2+3?", thinking={"type": "enabled", "budget_tokens": 8}, max_tokens=60), claude("What is 2+3?", thinking={"type": "enabled"}, max_tokens=60), claude("What is 2+3?", thinking={"type": "disabled"}, max_tokens=60), claude("What is 2+3?", max_tokens=300), claude(thinking=5), claude("Hi", chat_template_kwargs={"enable_thinking": False}), claude("Hi", output_config={"effort": "none"}, max_tokens=30), claude("Hi", output_config={"effort": "high"}), claude("Hi", output_config=5),
    claude(metadata={"user_id": "u"}), claude(id_slot=0), claude("word " * 3000),
]
MESSAGE_CASES = [*CLAUDE, *[counted(c) for c in CLAUDE if isinstance(c["body"], dict) and c["body"].get("stream") is None]]


def respond(given: Any = "Tell me about the sea.", **more: Any) -> At:
    return At("/v1/responses", {"model": "x", "max_output_tokens": 12, "temperature": 0, "input": given, **more})


def said(role: str, content: Any, **more: Any) -> dict[str, Any]:
    return {"role": role, "content": content, **more}


CALLED = {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
RETURNED = {"type": "function_call_output", "call_id": "call_1", "output": "Sunny"}
THOUGHT = {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "I should look."}]}
SPOKE = {"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Let me see."}]}
NEWER = [
    respond(), respond(max_output_tokens=1), respond(max_output_tokens=60), respond("Say only: ok", max_output_tokens=100), respond(instructions="Be brief."), respond(instructions=None), respond(instructions=5), respond(max_output_tokens=None, max_tokens=3), respond(max_output_tokens="x"), respond(max_output_tokens=0),
    respond([]), respond(5), respond(None), respond({}), respond([5]), respond([{}]), respond([said("user", "Hi")]), respond([said("system", "Be brief."), said("developer", "Rhyme."), said("user", "Hi")]), respond([said("tool", "Hi")]), respond([said("user", 5)]), respond([said("user", None)]), respond([said("user", [])]),
    respond([said("user", [{"type": "input_text", "text": "Hello"}, {"type": "input_text", "text": "there"}], type="message", status="completed")]), respond([said("user", [{"type": "input_text"}])]), respond([said("user", [{"type": "input_text", "text": 5}])]), respond([said("user", [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"}])]), respond([said("user", [{"type": "input_image"}])]), respond([said("user", [{"type": "input_file"}])]), respond([said("user", [{"type": "text", "text": "x"}])]), respond([said("user", [5])]),
    respond([said("user", "Hi"), SPOKE]), respond([said("user", "Hi"), SPOKE, said("user", "Go on")]), respond([said("user", "Hi"), SPOKE, SPOKE, said("user", "Go on")]), respond([said("user", "Hi"), said("assistant", "Hello", type="message"), said("user", "Go on")]), respond([said("user", "Hi"), said("assistant", "Hello"), said("user", "Go on")]), respond([said("user", "Hi"), {"type": "message", "role": "assistant"}, said("user", "Go on")]),
    respond([said("user", "Hi"), {**SPOKE, "content": [{"type": "refusal", "refusal": "No."}]}]), respond([said("user", "Hi"), {**SPOKE, "content": [{"type": "refusal"}]}]), respond([said("user", "Hi"), {**SPOKE, "content": [{"type": "output_text"}]}]), respond([said("user", "Hi"), {**SPOKE, "content": [{"type": "x"}]}]),
    respond([said("user", "Weather in Paris?"), CALLED, RETURNED], tools=[OPENAI_TOOL]), respond([said("user", "Weather in Paris?"), THOUGHT, SPOKE, CALLED, {**CALLED, "call_id": "call_2"}, RETURNED, {**RETURNED, "call_id": "call_2"}], tools=[OPENAI_TOOL]), respond([said("user", "Weather in Paris?"), CALLED, {**RETURNED, "output": [{"type": "input_text", "text": "Sunny"}]}], tools=[OPENAI_TOOL]),
    respond([CALLED, {**RETURNED, "output": [{"text": "x"}]}]), respond([CALLED, {**RETURNED, "output": [{"type": "x"}]}]), respond([CALLED, {**RETURNED, "output": [{"type": "input_image"}]}]), respond([CALLED, {**RETURNED, "output": [{"type": "input_image", "image_url": "x"}]}]), respond([CALLED, {**RETURNED, "output": 5}]), respond([{**CALLED, "arguments": {}}]), respond([{**CALLED, "arguments": "{"}, RETURNED]),
    respond([said("user", "Hi"), THOUGHT, said("user", "Go on")]), respond([said("user", "Hi"), SPOKE, THOUGHT, said("user", "Go on")]), respond([{**THOUGHT, "content": []}]), respond([{**THOUGHT, "content": [{}]}]), respond([{"type": "reasoning", "summary": []}]), respond([{"type": "reasoning", "content": []}]),
    respond("What is the weather in Paris?", tools=[OPENAI_TOOL], max_output_tokens=60), respond("What is the weather in Paris?", tools=[OPENAI_TOOL], tool_choice="required", max_output_tokens=60), respond("What is the weather in Paris?", tools=[OPENAI_TOOL], tool_choice="required", max_output_tokens=8), respond("Hi", tools=[{"type": "web_search"}]), respond("Hi", tools=[{"type": "web_search"}, OPENAI_TOOL], tool_choice="none"), respond("Hi", tools=[]), respond("Hi", tools=5), respond("Hi", tools=[5]), respond("Hi", tools=None), respond("Hi", tools=[{**OPENAI_TOOL, "strict": False}]), respond("Hi", tools=[{"type": "function"}]),
    respond("What is 2+3?", reasoning={"effort": "low"}, max_output_tokens=60), respond("What is 2+3?", reasoning={"effort": "none"}), respond("What is 2+3?", reasoning={"effort": 5}), respond("What is 2+3?", reasoning={"summary": "auto"}, max_output_tokens=300), respond("What is 2+3?", reasoning=5),
    respond("A city as JSON", text={"format": {"type": "json_schema", "name": "city", "schema": WEATHER}}, max_output_tokens=60), respond("A city as JSON", text={"format": {"type": "json_object"}}, max_output_tokens=30), respond(text={"format": {"type": "text"}}), respond(text={"format": {"type": "x"}}), respond(text={"format": {}}), respond(text={"format": 5}), respond(text={}), respond(text=5), respond(text=None),
    respond(previous_response_id="resp_1"), respond(previous_response_id=""), respond(extra_params={"seed": 5, "n_predict": 3}), respond(extra_params=5), respond(stream_options={"include_usage": True}), respond(return_progress=True, timings_per_token=True), respond(return_progress=True), respond(n=2), respond(verbose=True), respond(logprobs=True), respond(stop=["the"], max_output_tokens=40), respond(temperature=0.9, seed=4, top_p=0.7), respond(store=False, metadata={"a": "b"}, truncation="disabled"),
    respond("word " * 3000), At("/v1/responses", {}), At("/v1/responses", []), At("/v1/responses", "{"), At("/responses", {"input": "Hi", "max_output_tokens": 2, "temperature": 0}),
]
RESPONSE_CASES = [*NEWER, *[counted(c) for c in NEWER]]


def painted(width: int, height: int, seed: int) -> str:
    """A PNG file with coloured stripes, as base64."""
    rows = b"".join(b"\0" + bytes((x * seed // 3 + y * c * 5 + (x * y) // 90) & 255 for x in range(width) for c in range(3)) for y in range(height))
    out = b"\x89PNG\r\n\x1a\n"
    for kind, data in ((b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)), (b"IDAT", zlib.compress(rows)), (b"IEND", b"")):
        out += struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return base64.b64encode(out).decode()


def shown(url: Any) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def look(*content: Any, **more: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": list(content)}], "temperature": 0, "max_tokens": 16, "logprobs": True, "top_logprobs": 3, **more}


RED, BLUE = painted(90, 70, 7), painted(300, 900, 4)
SMALL, WIDE = "data:image/png;base64," + RED, "data:image/png;base64," + BLUE
WHAT = {"type": "text", "text": "What is this?"}
TOLD = {"role": "assistant", "content": "Stripes."}
IMAGES = [
    look(shown(SMALL), WHAT), look(WHAT, shown(SMALL)), look(shown(SMALL)), look(shown(WIDE), WHAT), look(shown(SMALL), shown(WIDE), WHAT), look(WHAT, shown(SMALL), WHAT, shown(SMALL)), look(shown(RED), WHAT), look(shown(RED + "="), WHAT), look(shown(RED + "*x"), WHAT),
    # The start of these is in the cache, up to a picture or past it.
    look(shown(SMALL), {"type": "text", "text": "What was this?"}), look(shown(SMALL), shown(SMALL), WHAT), {**look(), "messages": [*look(shown(SMALL), WHAT)["messages"], TOLD, {"role": "user", "content": "Go on."}]}, {**look(), "messages": [*look(shown(SMALL), WHAT)["messages"], TOLD, *look(shown(WIDE))["messages"]]},
    look(shown(SMALL), WHAT, temperature=1.0, seed=3), look(shown(SMALL), WHAT, repeat_penalty=1.5, dry_multiplier=0.8, max_tokens=24), look(shown(SMALL), WHAT, cache_prompt=False), look(shown(SMALL), WHAT, verbose=True), look(shown(SMALL), WHAT, response_format={"type": "json_object"}, max_tokens=30),
    {**look(), "messages": [{"role": "system", "content": "Be brief."}, *look(shown(SMALL), WHAT)["messages"]]}, look({"type": "text", "text": "<__media__>"}, shown(SMALL)), look({"type": "text", "text": "<__media__>"}), look(WHAT), ask("Hi"),
    look(shown("data:image/png;base64,AAAA")), look(shown("data:image/png;base64," + RED[:900])), look(shown("data:image/png;base64," + RED[:40])), look(shown("data:image/png;base64,")), look(shown("data:image/png;base64")), look(shown("data:image/png," + RED)), look(shown("data:text/plain;base64," + RED)), look(shown("data:a,b,c")),
    look(shown("")), look(shown("*")), look(shown(5)), look(shown("file:///etc/hostname")), look({"type": "image_url"}), look({"type": "image_url", "image_url": SMALL}), look({"type": "input_audio", "input_audio": {"data": "AAAA"}}), look({"type": "x"}), look(shown(SMALL), {"type": "x"}),
    look(*[shown(WIDE)] * 9), look(shown(SMALL), WHAT, n=2),
]
SIGHT = "What is <__media__> this?"
IMAGE_CASES = [
    *IMAGES, At("/apply-template", look(shown(SMALL), WHAT)), At("/props"), At("/v1/models"), At("/models"),
    tell({"prompt_string": SIGHT, "multimodal_data": [RED]}, n_probs=2), tell({"prompt_string": SIGHT, "multimodal_data": [RED]}, verbose=True), tell({"prompt_string": "<__media__>", "multimodal_data": [RED]}), tell({"prompt_string": "<__media__>a<__media__>", "multimodal_data": [RED, BLUE]}), tell({"prompt_string": SIGHT, "multimodal_data": [RED]}, path="/v1/completions"),
    tell([{"prompt_string": SIGHT, "multimodal_data": [RED]}, STORY]), tell({"prompt_string": SIGHT, "multimodal_data": []}), tell({"prompt_string": SIGHT}), tell({"prompt_string": STORY, "multimodal_data": [RED]}), tell({"prompt_string": STORY, "multimodal_data": []}), tell({"prompt_string": SIGHT, "multimodal_data": ["AAAA"]}), tell({"prompt_string": SIGHT, "multimodal_data": [5]}), tell(SIGHT),
    claude([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": RED}}, {"type": "text", "text": "What is this?"}]), claude([{"type": "image", "source": PIXEL}]), respond([said("user", [{"type": "input_image", "image_url": SMALL}, {"type": "input_text", "text": "What is this?"}])]),
    counted(claude([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": RED}}])), counted(claude([{"type": "image", "source": PIXEL}])), counted(respond([said("user", [{"type": "input_image", "image_url": WIDE}])])),
]

def hummed(seconds: float, rate: int, seed: int) -> str:
    """A WAV file with a few tones, as base64."""
    values = [int(9000 * math.sin(i * seed / 40) * math.sin(i / 3000) + 4000 * math.sin(i * i * seed / 1e7)) for i in range(int(seconds * rate))]
    data = struct.pack(f"<{len(values)}h", *values)
    form = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    body = b"WAVEfmt " + struct.pack("<I", 16) + form + b"data" + struct.pack("<I", len(data)) + data
    return base64.b64encode(b"RIFF" + struct.pack("<I", len(body)) + body).decode()


def heard(data: Any, **more: Any) -> dict[str, Any]:
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav", **more}}


HUM, SONG = hummed(1.5, 16000, 7), hummed(32, 8000, 11)
WHY = {"type": "text", "text": "What do you hear?"}
SOUNDS = [
    look(heard(HUM), WHY), look(WHY, heard(HUM)), look(heard(HUM)), look(heard(SONG), WHY), look(heard(HUM), heard(SONG), WHY), look(WHY, heard(HUM), WHY, heard(HUM)), look(heard("data:audio/wav;base64," + HUM), WHY), look(heard("data:text/plain;base64," + HUM), WHY), look(heard(HUM, format="mp3"), WHY),
    # The start of these is in the cache, up to a sound or past it.
    look(heard(HUM), {"type": "text", "text": "What was that?"}), look(heard(HUM), heard(HUM), WHY), {**look(), "messages": [*look(heard(HUM), WHY)["messages"], TOLD, {"role": "user", "content": "Go on."}]},
    look(heard(HUM), WHY, temperature=1.0, seed=3), look(heard(HUM), WHY, repeat_penalty=1.5, dry_multiplier=0.8, max_tokens=24), look(heard(HUM), WHY, cache_prompt=False), look(heard(HUM), WHY, verbose=True), look(heard(HUM), WHY, n=2), look(WHY), ask("Hi"),
    look({"type": "text", "text": "<__media__>"}, heard(HUM)), look({"type": "text", "text": "<__media__>"}),
    look(heard("AAAA")), look(heard("")), look(heard("*")), look(heard(5)), look(heard(HUM[:40])), look(heard(HUM[:900])), look(heard("data:audio/wav;base64")), look(heard("data:audio/wav," + HUM)), look(heard("file:///etc/hostname")),
    look({"type": "input_audio"}), look({"type": "input_audio", "input_audio": HUM}), look({"type": "input_audio", "input_audio": {}}), look({"type": "input_audio", "input_audio": {"url": "data:audio/wav;base64," + HUM}}), look({"type": "input_audio", "input_audio": {"url": HUM}}),
    look(shown(SMALL), WHAT), look(shown("data:audio/wav;base64," + HUM), WHY), look(heard(RED), WHY), look(*[heard(SONG)] * 6), look({"type": "x"}, heard(HUM)),
]
LISTEN = "What is <__media__> this?"
# No prompt ends with a sound: llama-server aborts on those.
AUDIO_CASES = [
    *SOUNDS, At("/apply-template", look(heard(HUM), WHY)), At("/props"), At("/v1/models"), At("/models"),
    tell({"prompt_string": LISTEN, "multimodal_data": [HUM]}, n_probs=2), tell({"prompt_string": LISTEN, "multimodal_data": [HUM]}, verbose=True), tell({"prompt_string": "<__media__>.", "multimodal_data": [HUM]}), tell({"prompt_string": "<__media__>a<__media__> b", "multimodal_data": [HUM, SONG]}),
    tell([{"prompt_string": LISTEN, "multimodal_data": [HUM]}, STORY]), tell({"prompt_string": LISTEN, "multimodal_data": []}), tell({"prompt_string": LISTEN, "multimodal_data": [RED]}), tell({"prompt_string": LISTEN, "multimodal_data": ["AAAA"]}),
    counted(claude([{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": RED}}])), respond([said("user", [{"type": "input_audio", "input_audio": {"data": HUM, "format": "wav"}}, {"type": "input_text", "text": "What is this?"}])]),
]

# Requests for what is said in a recording. As a chat, the instruction comes first, and the end of the user's turn after the sound.
TAPE = ("file", "a.wav", HUM)


def tape(*more: Any, file: Any = TAPE, **fields: Any) -> Sent:
    """Fields are texts. The reply is short unless `max_tokens` says otherwise."""
    return Sent(*([file] if file else []), *more, *((k, None, v) for k, v in {"temperature": "0", "max_tokens": "12", **fields}.items() if v is not None))


def formed(head: str, body: str = "hi", end: str = "--XX--\r\n", start: str = "--XX\r\n", **more: Any) -> Sent:
    """A form that is written out by hand, for a page that shows what it makes of it."""
    return Sent(path="/tokenize", raw=f"{start}{head}\r\n\r\n{body}\r\n{end}", **more)


NAMED = 'Content-Disposition: form-data; name="content"'
FORM_CASES = [
    tape(), tape(stream="true"), tape(stream="True"), tape(stream="1"), tape(stream="false"), tape(prompt="Say it"), tape(prompt="Say it", stream="true"), tape(prompt=""), tape(language="en"), tape(language="de", prompt="W\u00f6rtlich"), tape(language=""),
    tape(response_format="json"), tape(response_format="text"), tape(response_format="verbose_json"), tape(response_format=""), tape(model="x", foo="bar"), tape(prompt="<__media__>"), tape(prompt="a", messages="b"),
    tape(file=None), tape(file=("file", None, HUM)), tape(file=("file", "", HUM)), tape(file=("sound", "a.wav", HUM)), tape(("file", "b.wav", SONG)), tape(("other", "b.wav", SONG)), tape(file=("file", "a.wav", SONG)), tape(file=("file", "a.wav", RED)), tape(file=("file", "a.wav", "AAAA")), tape(file=("file", "a.wav", "")), tape(file=("file", "a.wav", HUM[:900])),
    *(tape(max_tokens=n) for n in ("3", " 3", "+3", "3x", "3.9", "", "x", "-1", "-2", "0", "2147483647", "2147483648", "4294967299", "18446744073709551615", "18446744073709551616")),
    *(tape(temperature=t) for t in ("0.0", "0.", "-1", "-.5", "0e5", " 0", "0x", "", "x", ".", "1e99", "1e-99", "-0")),
    tape(("prompt", None, "a"), prompt="b"), tape(("max_tokens", None, "3")), tape(("temperature", None, "0")), tape(("stream", None, "true"), stream="true"), tape(("language", None, "a"), language="b"),
    tape(top_k="1"), tape(top_k="x"), tape(seed="5"), tape(n="2"), tape(stop="a"), tape(logprobs="true"), tape(tools="[]"), tape(tool_choice="auto"), tape(grammar='root ::= "yes"'), tape(json_schema="{}"), tape(return_progress="true", stream="true"), tape(timings_per_token="true", stream="true"), tape(cache_prompt="false"), tape(max_completion_tokens="4"), tape(reasoning_format="none"), tape(reasoning_format="x"), tape(chat_template_kwargs="{}"), tape(verbose="true"), tape(add_generation_prompt="false"), tape(ignore_eos="true"),
    At("/v1/audio/transcriptions", {}), At("/v1/audio/transcriptions", {"file": HUM}), At("/v1/audio/transcriptions", "x"), At("/v1/audio/transcriptions", "[]"), Sent(TAPE, ("max_tokens", None, "4"), ("temperature", None, "0"), path="/audio/transcriptions"),
    # Forms on other pages.
    Sent(("content", None, "Hello there")), Sent(("content", None, "Hello there"), path="/tokenize"), Sent(("content", None, "a"), ("content", None, "b"), path="/tokenize"), Sent(("prompt", None, STORY), ("n_predict", None, "4"), path="/completion", raw=None), Sent(("prompt", None, STORY), ("top_k", None, "1"), path="/v1/completions"), Sent(("messages", None, "[]"), path="/v1/chat/completions"), Sent(("a\\\"b", None, "\u00e9\n\"\\"), ("content", None, "\u00e9\n\"\\\x01"), path="/tokenize"),
    # How forms are read.
    formed(NAMED), formed(NAMED.lower()), formed(NAMED.replace("form-data", "FORM-DATA")), formed(NAMED.replace('"', "")), formed(NAMED.replace(": ", ":\t ")), formed(NAMED + " ; x=1"), formed(NAMED + "\r\nContent-Type: text/plain"), formed("X-A: 1\r\n" + NAMED), formed(NAMED + '; name="b"'), formed(NAMED.replace("name", "NAME")), formed(NAMED.replace("name", '"name"')), formed(NAMED.replace('"content"', '"con\\tent"')), formed(NAMED.replace('"content"', '"con\\\\tent"')), formed(NAMED.replace(' name="content"', ' x="a;name=b"; name="content"')), formed(NAMED.replace(' name="content"', "")), formed(NAMED.replace("form-data;", "form-data")), formed(NAMED.replace("form-data", "attachment")), formed("X-A: 1"), formed("X A: 1\r\n" + NAMED), formed("X-A\r\n" + NAMED), formed("X-A: \x01\r\n" + NAMED), formed(": 1\r\n" + NAMED), formed("X-A:\r\n" + NAMED),
    formed(NAMED + "; filename=a"), formed(NAMED + '; filename=""'), formed(NAMED + "; filename*=UTF-8''a"), formed(NAMED + "; filename*=utf-8''a"), formed(NAMED + "; filename*=UTF-8''"), formed(NAMED + "; filename*=a"), formed(NAMED + "; filename"), formed(NAMED + "; name"),
    formed("\r\n".join([NAMED] + ["X: 1"] * 99)), formed("\r\n".join([NAMED] + ["X: 1"] * 100)), formed(NAMED + "\r\nX: " + "a" * 8000), formed(NAMED + "\r\nX: " + "a" * 20000),
    formed(NAMED, start="--XX\n"), formed(NAMED, start="intro\r\n--XX\r\n"), formed(NAMED, start="--XX--XX\r\n"), formed(NAMED, start="--XY\r\n"), formed(NAMED, start=""), formed(NAMED, end="--XX\r\n"), formed(NAMED, end="--XX"), formed(NAMED, end="--XX--"), formed(NAMED, end="--XX-- after"), formed(NAMED, end="--XX --"), formed(NAMED, end=""), formed(NAMED, "a\r\n--X\r\n-- XX"), formed(NAMED, ""), formed(NAMED, "\r\n"), Sent(path="/tokenize", raw=""), Sent(path="/tokenize", raw="--XX--\r\n"), Sent(path="/tokenize", raw=f"--XX\r\n{NAMED}\r\n\r\n--XX--\r\n"),
    *(formed(NAMED, kind=k) for k in ("multipart/form-data", "multipart/form-data; boundary=", 'multipart/form-data; boundary="XX"', "Multipart/Form-Data; BOUNDARY=XX", "multipart/form-data ;boundary = XX", "multipart/form-data; charset=utf-8; boundary=XX; boundary=YY", "multipart/form-data; boundary=XY", "multipart/mixed; boundary=XX", "multipart/form-data; boundary=" + "X" * 71, 'multipart/form-data; a="b;c"; boundary=XX')),
    *(Sent(*[(f"a{i}", None, "x") for i in range(n - 1)], ("content", None, "hi"), path="/tokenize") for n in (1024, 1025)),
]

SETS = {"forms": FORM_CASES, "images": IMAGE_CASES, "audio": AUDIO_CASES, "plain": CASES, "raw": RAW_CASES, "see": SEE, "kept": KEPT_CASES, "vectors": VECTOR_CASES, "ranks": RANK_CASES, "infill": INFILL_CASES, "messages": MESSAGE_CASES, "responses": RESPONSE_CASES, "chat": CHAT_CASES, "samplers": SAMPLER_CASES, "replies": REPLY_CASES, "progress": PROGRESS_CASES, "verbose": VERBOSE_CASES}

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


def plainer(value: Any, path: str) -> Any:
    """Replaces what differs from run to run, and what names the server or its machine."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            # llama.blood doesn't read videos.
            if k == "input_modalities":
                v = [x for x in v if x != "video"]
            elif k == "modalities":
                v = {**v, "video": False}
            if k in ("timings", "created", "system_fingerprint", "model", "time_ms", "build_info", "model_path", "model_alias", "media_marker", "id_task", "n_written", "n_read", "save_ms", "restore_ms", "created_at", "completed_at", "item_id", "call_id") or k in ("name", "aliases") and path.endswith("/models") or k == "id" and isinstance(v, str):
                v = list(v) if k == "timings" else type(v).__name__
            elif k == "grammar":
                v = renumbered(v)
            out[k] = plainer(v, path)
        # Every field in its order, except for the models, whose file names differ.
        return [[k, v] for k, v in out.items()]
    return [plainer(v, path) for v in value] if isinstance(value, list) else value


def seen(path: str, raw: str) -> dict[str, Any]:
    if raw.startswith("data: ") or raw.startswith("error: ") or raw.startswith("event: "):
        lines = [line.split(": ", 1) for line in raw.split("\n") if line]
        return {"events": [[k, plainer(json.loads(v), path) if v[0] in "{[" and v != "[DONE]" else v] for k, v in lines]}
    try:
        return {"reply": plainer(json.loads(raw), path)}
    except ValueError:
        return {"text": raw}


def streams(name: str, body: dict[str, Any]) -> tuple[bool, ...]:
    if isinstance(body, Sent):
        return (False,)
    if isinstance(body, At):
        return (False, True) if name in ("raw", "infill", "messages", "responses") and isinstance(body["body"], dict) else (False,)
    return (False,) if name == "samplers" else (False, True)


def streamed(body: dict[str, Any]) -> dict[str, Any]:
    return At(body["path"], {**body["body"], "stream": True}) if isinstance(body, At) else {**body, "stream": True}


def send(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    kind = "application/json"
    if isinstance(body, Sent):
        path, raw_body, kind = body["path"], body.data(), body["kind"]
    else:
        path, data = (body["path"], body["body"]) if isinstance(body, At) else ("/v1/chat/completions", body)
        raw_body = data.encode() if isinstance(data, str) else None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url + path, raw_body, {"Content-Type": kind})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, raw = resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode("utf-8")
    if isinstance(body, (At, Sent)):
        if path == "/metrics" and status == 200:
            # Times differ, but whether there are any doesn't.
            raw = re.sub(r"(_seconds(?:_total)?) (?!0$)[-+.e\d]+$", r"\1 some", raw, flags=re.M)
        return {"status": status, **seen(path, raw)}
    if raw.startswith("data: ") or raw.startswith("error: "):
        lines = [line.split(": ", 1) for line in raw.split("\n") if line]
        events = [[k, clean(json.loads(v)) if v != "[DONE]" else v] for k, v in lines]
        return {"status": status, "events": coarse(by_reply(events)) if several(body) else events}
    try:
        reply = clean(json.loads(raw))
    except ValueError:
        return {"status": status, "text": raw}
    return {"status": status, "reply": coarse(reply) if several(body) else reply}


def close(a: Any, b: Any, tolerance: float) -> bool:
    """Whether two replies are equal except for small differences of numbers, also in base64."""
    if isinstance(a, float) and isinstance(b, (int, float)) or isinstance(b, float) and isinstance(a, int):
        return abs(a - b) <= tolerance
    if isinstance(a, list) and isinstance(b, list):
        if a and all(isinstance(x, float) for x in a):
            # Vectors needn't have the length 1.
            tolerance *= max(1.0, *map(abs, a))
        return len(a) == len(b) and all(close(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, str) and isinstance(b, str) and a != b and len(a) == len(b) > 99:
        x, y = (base64.b64decode(s) for s in (a, b))
        return close(*(list(struct.unpack(f"<{len(v) // 4}f", v)) for v in (x, y)), tolerance)
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(close(a[k], b[k], tolerance) for k in a)
    return a == b


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--dump", help="Write the replies here as the reference")
    p.add_argument("--ref", help="Compare the replies with these")
    p.add_argument("--set", choices=SETS, default="plain", help="The requests to send: formats and settings, chats with tools and thoughts, random samplers, several replies at once (needs 3 slots), prompt progress, or `verbose`")
    p.add_argument("--tolerance", type=float, default=0, help="How far numbers may be apart; 0 also compares their digits")
    p.add_argument("--timeout", type=float, default=120)
    args = p.parse_args()
    replies = []
    for body in SETS[args.set]:
        for stream in streams(args.set, body):
            request = streamed(body) if stream else body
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
        if json.dumps(want["got"]) != json.dumps(have["got"]) and not (args.tolerance and close(want["got"], have["got"], args.tolerance)):
            failed += 1
            print(json.dumps({"request": want["request"], "identical": False, "want": want["got"], "got": have["got"]}, ensure_ascii=False))
    print(json.dumps({"cases": len(ref), "identical": len(ref) - failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
