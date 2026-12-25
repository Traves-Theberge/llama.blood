# llama-blood-server

An HTTP server that answers the same requests as llama.cpp's `llama-server`.

```sh
./blood.sh build llama_blood_server.main --release -o "$HOME/llama-blood-server"
~/llama-blood-server -m models/SmolLM2-135M-Instruct-Q4_K_M.gguf --port 8080
```

It is ready when `GET /health` returns `{"status":"ok"}`. Then:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
    -d '{"messages": [{"role": "user", "content": "Hello!"}], "stream": true}'
```

> [!IMPORTANT]
> The server only listens on 127.0.0.1, without encryption or keys. To share it, put a proxy such as Caddy or nginx in front, and add a login there.

## Endpoints

| Endpoints | For |
| :--- | :--- |
| `/v1/chat/completions`, `/v1/completions`, `/v1/responses` | OpenAI clients |
| `/v1/messages` | Anthropic clients |
| `/completion`, `/infill`, `/tokenize`, `/detokenize`, `/apply-template` | llama.cpp clients |
| `/embeddings`, `/v1/embeddings`, `/rerank` | Search; start with `--embeddings` or `--reranking` |
| `/v1/audio/transcriptions` | Speech to text, with an audio model |
| `/v1/models`, `/props`, `/slots`, `/health`, `/metrics` | Monitoring; `/metrics` needs `--metrics` |

Errors are JSON: `{"error": {"code": 400, "message": "...", "type": "invalid_request_error"}}`. An endpoint that needs a flag returns 501, and the message names the flag.

## Options

| Option | Default (– is empty) | Meaning |
| :--- | :--- | :--- |
| `-m, --model` | required | Path to a GGUF model |
| `--mmproj` | – | Path to the vision or audio model that belongs to it (mmproj) |
| `--port` | `8080` | Port on 127.0.0.1; 0 picks a free one |
| `-c, --ctx` | `0` | Context size of each request in tokens, rounded up to a multiple of 256, and at most the model's own, which 0 uses |
| `--context-shift` | off | Drop old tokens when the context is full, instead of ending the reply |
| `-a, --alias` | – | Name of the model in replies; the file name if empty |
| `-t, --threads` | `0` | Threads that do the maths; 0 uses half of the CPUs, and some CPUs always stay free |
| `--gpu-layers` | `0` | Most layers to run on an NVIDIA GPU, which gives the same results; as many as fit, or 0 for none |
| `--model-draft` | – | smaller GGUF model that guesses the next tokens; the output stays the same |
| `--spec-draft-n-max` | `3` | max tokens that --model-draft or draft-mtp guesses at once |
| `--spec-type` | `none` | how to guess tokens: none, or any of these, separated by commas: ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache (all from repeats in the text), draft-mtp (with the last layers of the model itself, if it has some for that), or the draft-... type of the model in --model-draft, which implies it |
| `--spec-ngram-simple-size-n` | `12` | tokens that must match for ngram-simple |
| `--spec-ngram-simple-size-m` | `48` | max tokens that ngram-simple guesses at once |
| `--spec-ngram-map-k-size-n` | `12` | tokens that must match for ngram-map-k |
| `--spec-ngram-map-k-size-m` | `48` | max tokens that ngram-map-k guesses at once |
| `--spec-ngram-map-k-min-hits` | `1` | how often a match must come up before ngram-map-k guesses; llama.cpp reads it but doesn't use it, and neither does this |
| `--spec-ngram-map-k4v-size-n` | `12` | tokens that must match for ngram-map-k4v |
| `--spec-ngram-map-k4v-size-m` | `48` | max tokens that ngram-map-k4v guesses at once |
| `--spec-ngram-map-k4v-min-hits` | `1` | how often a match must come up before ngram-map-k4v guesses |
| `--spec-ngram-mod-n-match` | `24` | tokens that must match for ngram-mod |
| `--spec-ngram-mod-n-min` | `48` | fewest tokens that ngram-mod guesses at once |
| `--spec-ngram-mod-n-max` | `64` | max tokens that ngram-mod guesses at once |
| `--lookup-cache-static` | – | File with counts of what followed what in a large collection of texts, for ngram-cache |
| `--lookup-cache-dynamic` | – | File with such counts of earlier replies, for ngram-cache; the server adds to it when it stops |
| `--parallel` | `1` | How many requests to generate at once |
| `--cache-ram` | `8192` | Most memory in MiB for conversations whose slot another took; 0 keeps none, and -1 keeps as many tokens as one context |
| `--ctx-checkpoints` | `32` | How many places in a conversation to remember for each slot, so that a model whose layers keep a state, such as Mamba, can go back to one of them; 0 remembers none |
| `--checkpoint-min-step` | `8192` | How many tokens such places should be apart |
| `--slot-prompt-similarity` | `0.1` | How much of a prompt a slot must already have to be picked for that, from 0 to 1; 0 picks by age alone |
| `--slot-save-path` | – | Directory for conversations that clients save with POST /slots/ID?action=save; off if empty |
| `--metrics` | off | Tell at /metrics what the server has done, for Prometheus |
| `--embeddings` | off | Make embeddings at /embeddings; for models that were trained for that |
| `--reranking` | off | Rank documents by how well they fit a query at /rerank; for models that were trained for that |
| `--pooling` | – | Which token's state an embedding is: none for every token's own, mean, cls for the first, last, or rank; the model's choice if empty |
| `--embd-normalize` | `2` | How embeddings are normalized: -1 not at all, 0 to 16-bit numbers, 1 taxicab, 2 Euclidean, or a p-norm |
| `--queue` | `16` | How many more requests may wait |
| `--timeout` | `600` | Seconds until a request is given up |
| `--max-body` | `0` | Largest request body in bytes; 0 is 1 MiB, or 64 MiB with --mmproj |
| `--no-jinja` | off | Use one of llama.cpp's built-in chat formats instead of running the model's chat template; without tool calls |
| `--chat-template` | – | Chat template to use instead of the model's |
| `--chat-template-file` | – | File with a chat template to use instead of the model's |
| `--chat-template-kwargs` | – | JSON object with more variables for the chat template |
| `--reasoning-format` | `deepseek` | Where thoughts go: none leaves them in the text; auto, deepseek and deepseek-legacy put them in reasoning_content |
| `--reasoning` | `auto` | Whether the model may think: on, off, or auto to follow the template |
| `--reasoning-budget` | `-1` | Most tokens to think for; -1 is no limit |
| `--reasoning-budget-message` | – | What the model says when it has to stop thinking |
| `--no-prefill-assistant` | off | Always start a new message, also if the last one is the assistant's |

## Features

- **Replies:** streaming, tool calls, reasoning in `reasoning_content`, log probabilities, several replies at once, grammars and JSON schemas.
- **Many users:** `--parallel 4` generates four replies at once. Prompts reuse what the server has already read, and `--cache-ram` limits the memory for that.
- **Guessing ahead:** `--spec-type` or `--model-draft` can make replies faster without changing them. [How it works](../cli/README.md#guessing-ahead). A main model with an EAGLE-3, Gemma 4 Assistant or DFlash model, or with `draft-mtp`, runs on the CPU. Those guess nothing after a slot is restored from a file, or after a picture or sound.
- **Saved conversations:** `--slot-save-path DIR` lets clients save, restore and erase them.
- **Images and audio:** start with `--mmproj FILE`, then send PNG and JPEG images as `data:` URLs, and WAV, FLAC or MP3 as `input_audio`. The server never downloads images.
