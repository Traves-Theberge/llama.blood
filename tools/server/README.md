# llama-blood-server

HTTP server with OpenAI, Anthropic and llama.cpp compatible APIs.

**Features:**

- Chat completions, responses, embeddings, reranking and transcriptions
- Streaming, tool calls, reasoning and log probabilities
- GBNF grammars and JSON schemas
- Images and audio, with `--mmproj`
- Parallel requests, prompt caching and saved slots
- Prometheus metrics

## Usage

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
> The server only listens on 127.0.0.1, and has no TLS or API keys. To expose it, put a reverse proxy such as Caddy or nginx in front, with authentication.

## Endpoints

| Endpoint | Description |
| :--- | :--- |
| `/v1/chat/completions`, `/v1/completions`, `/v1/responses` | OpenAI clients |
| `/v1/messages` | Anthropic clients |
| `/completion`, `/infill`, `/tokenize`, `/detokenize`, `/apply-template` | llama.cpp clients |
| `/embeddings`, `/v1/embeddings`, `/rerank` | Search; start with `--embeddings` or `--reranking` |
| `/v1/audio/transcriptions` | Speech to text, with an audio model |
| `/v1/models`, `/props`, `/slots`, `/health`, `/metrics` | Monitoring; `/metrics` needs `--metrics` |

Errors are JSON: `{"error": {"code": 400, "message": "...", "type": "invalid_request_error"}}`. An endpoint that needs a flag returns 501, and the message names the flag.

## Options

| Argument | Default | Explanation |
| :--- | :--- | :--- |
| `-m, --model` | required | path to a GGUF model |
| `--mmproj` | – | path to a multimodal projector file (mmproj) |
| `--port` | `8080` | port to listen on, on 127.0.0.1 (0 = any free port) |
| `-c, --ctx` | `0` | size of the context of each request, rounded up to a multiple of 256, at most what the model was trained with (0 = loaded from model) |
| `--context-shift` | off | drop the oldest tokens when the context is full, instead of stopping |
| `-a, --alias` | – | model name used by the API (empty = file name) |
| `-t, --threads` | `0` | number of CPU threads (0 = half of the CPUs); some CPUs always stay free |
| `--gpu-layers` | `0` | maximum number of layers to run on an NVIDIA GPU; stops at what fits |
| `--model-draft` | – | path to a draft model for speculative decoding |
| `--spec-draft-n-max` | `3` | maximum number of tokens to draft with --model-draft or draft-mtp |
| `--spec-type` | `none` | comma-separated types of speculative decoding: none, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache, draft-mtp, or the draft-... type of --model-draft, which implies it |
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
| `--lookup-cache-static` | – | path to a static lookup cache for ngram-cache (not updated) |
| `--lookup-cache-dynamic` | – | path to a dynamic lookup cache for ngram-cache (updated when the server stops) |
| `--parallel` | `1` | number of server slots |
| `--cache-ram` | `8192` | maximum prompt cache size in MiB (0 = disabled, -1 = as many tokens as one context) |
| `--ctx-checkpoints` | `32` | maximum number of context checkpoints per slot, for recurrent models such as Mamba (0 = disabled) |
| `--checkpoint-min-step` | `8192` | minimum number of tokens between context checkpoints |
| `--slot-prompt-similarity` | `0.1` | how much of a prompt a slot must already hold to be reused, from 0 to 1 (0 = disabled) |
| `--slot-save-path` | – | directory for saved slots (empty = disabled) |
| `--metrics` | off | enable the Prometheus endpoint /metrics |
| `--embeddings` | off | enable the embedding endpoints; for embedding models |
| `--reranking` | off | enable the reranking endpoint; for reranking models |
| `--pooling` | – | pooling type for embeddings: none, mean, cls, last or rank (empty = loaded from model) |
| `--embd-normalize` | `2` | normalization for embeddings (-1 = none, 0 = max absolute int16, 1 = taxicab, 2 = Euclidean, >2 = p-norm) |
| `--queue` | `16` | number of requests that may wait for a slot |
| `--timeout` | `600` | request timeout in seconds |
| `--max-body` | `0` | maximum request body in bytes (0 = 1 MiB, or 64 MiB with --mmproj) |
| `--no-jinja` | off | use a built-in chat format instead of the model's Jinja template; disables tool calls |
| `--chat-template` | – | custom Jinja chat template |
| `--chat-template-file` | – | file containing a custom Jinja chat template |
| `--chat-template-kwargs` | – | additional chat template variables, as a JSON object |
| `--reasoning-format` | `deepseek` | none leaves thoughts in the text; auto, deepseek and deepseek-legacy put them in reasoning_content |
| `--reasoning` | `auto` | use reasoning: on, off, or auto (detect from template) |
| `--reasoning-budget` | `-1` | token budget for thinking (-1 = unlimited) |
| `--reasoning-budget-message` | – | message inserted when the budget runs out |
| `--no-prefill-assistant` | off | don't continue the last message if it is the assistant's |

## Images and audio

Start with `--mmproj FILE`. Send PNG or JPEG images as `data:` URLs, and WAV, FLAC or MP3 as `input_audio`. The server doesn't fetch image URLs.

## Speculative decoding

`--spec-type` and `--model-draft` can make replies faster without changing them. [How it works](../cli/README.md#guessing-ahead). EAGLE-3, Gemma 4 Assistant and DFlash models, and `draft-mtp`, need the main model on the CPU. They don't draft after a slot is restored from a file, or after an image or audio.
