# llama-blood-cli

Runs a GGUF model from the command line.

```sh
./blood.sh build llama_blood_cli.main --release -o "$HOME/llama-blood-cli"
~/llama-blood-cli -m model.gguf --chat -p "What is the capital of France?"
```

The reply goes to stdout and errors to stderr. The exit code is 0 for success, 1 for a failure and 2 for wrong arguments.

## Common tasks

| To do this | Add this |
| :--- | :--- |
| Continue a text | `-p "Once upon a time"` |
| Chat, with a system message | `--chat --system "Be brief." -p "Hello!"` |
| Write more (default 32 tokens) | `-n 500` |
| Always pick the likeliest token | `--temp 0` |
| Repeat a random result | `-s 42`; the same seed picks the same tokens as llama.cpp |
| Force JSON that follows a schema | `--json-schema '{"type": "object"}'` |
| Follow a GBNF grammar | `--grammar-file rules.gbnf` |
| Ask about a picture or a sound | `--mmproj mmproj.gguf --image photo.jpg`, or `--audio speech.wav` |
| Use an NVIDIA GPU | `--gpu-layers 99` |
| Choose the number of threads | `-t 8` (default: half of the CPUs) |
| Guess ahead from repeats in the text | `--spec-type ngram-simple` |
| Guess ahead with a second model | `--model-draft small.gguf` |
| Limit the context, to save memory | `-c 4096` |
| Keep writing when the context is full | `--context-shift` |

## Guessing ahead

With `--spec-type` or `--model-draft`, the program guesses several tokens and lets the model check them at once (speculative decoding). The text stays the same, down to the last bit of every logit, also with a seed. Only the time changes, and wrong guesses cost some.

- **`--spec-type ngram-simple`** needs no second model. It guesses what followed the same words earlier, so it helps when a reply repeats parts of the prompt, as in edited code or quotes. `--spec-ngram-simple-size-n` (12) sets how many tokens must match, and `--spec-ngram-simple-size-m` (48) the most to guess.
- **Four more ways to guess from repeats** work like llama.cpp's and make the same guesses:

| `--spec-type` | Guesses | Options |
| :--- | :--- | :--- |
| `ngram-map-k` | what followed the same tokens earlier, and only as much of it as was right the last time | `--spec-ngram-map-k-size-n` (12 tokens must match), `-size-m` (at most 48) |
| `ngram-map-k4v` | the same, but only what came up at least twice as often as everything else there | `--spec-ngram-map-k4v-size-n` (12), `-size-m` (48), `-min-hits` (1) |
| `ngram-mod` | token by token from a table of 16 MiB, which remembers earlier texts too | `--spec-ngram-mod-n-match` (24), `-n-min` (48), `-n-max` (64) |
| `ngram-cache` | up to 8 tokens, from counts of what followed the last 1 to 4 tokens | the [server](../server/README.md) can keep the counts in a file |

- **Several at once**, such as `--spec-type ngram-mod,draft-mtp`: each is asked in the order above until one has a guess, and the model for guesses comes last.
- **`--model-draft FILE`** takes a smaller model with the same vocabulary, or one made for the main model: EAGLE-3, Gemma 4 Assistant or DFlash. `--spec-draft-n-max` (3) sets the most to guess. The second model runs on the CPU, and with one of those three, so does the main model.
- **`--spec-type draft-mtp`** uses the last layers of the model itself, if its file has some for that (multi-token prediction). [Which architectures](../../docs/MODELS.md#limits). `--spec-draft-n-max` sets the most to guess, and the model runs on the CPU. How much faster it makes a full-size model hasn't been measured.

How much it helps depends on the model, the text and the threads. Time for 200 tokens, against no guessing (medians of 8 pairs, AMD Ryzen AI 7 350):

| Main model | Guesses from | 8 threads | 1 thread |
| :--- | :--- | :--- | :--- |
| stories110M Q8_0 | stories15M Q8_0 | 1.40 times as fast | 1.04 |
| Qwen3 0.6B Q8_0, repeating code | `ngram-simple`, 4 tokens must match | 1.09 | 1.02 |
| Llama 3.2 1B Q4_K_M, repeating code | `ngram-simple`, 4 tokens must match | 1.05 | 0.96 |

So use it with several threads, and try it on your own text first.

At the end, it tells on stderr how many guesses were right. `inkling2` and T5 models don't guess.

## Sampling

The defaults are llama.cpp's: `--temp 0.8`, `--top-k 40`, `--top-p 0.95` and `--min-p 0.05`. The same seed picks the same tokens as llama.cpp. There are also:

| Options | For |
| :--- | :--- |
| `--repeat-penalty`, `--frequency-penalty`, `--presence-penalty`, `--repeat-last-n` | Less repetition of tokens |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n` | Less repetition of sequences (DRY) |
| `--typical`, `--top-nsigma`, `--xtc-probability`, `--xtc-threshold` | Other ways to drop tokens |
| `--dynatemp-range`, `--dynatemp-exp` | A temperature that changes with the text |
| `--mirostat`, `--mirostat-ent`, `--mirostat-lr` | Mirostat 1 or 2, instead of the filters |

## Output for programs

| Option | Writes |
| :--- | :--- |
| `--tokens-out FILE` | JSON with `prompt_tokens` and `generated_tokens` |
| `--logits-out FILE` | Every step's logits, as little-endian F32 |

`--help` lists every option.

## Text diffusion

Models such as Dream and LLaDA fill in masked tokens instead of writing from left to right. They have their own program, with the settings of llama.cpp's `llama-diffusion-cli`:

```sh
./blood.sh build llama_blood_diffusion.main --release -o "$HOME/llama-blood-diffusion-cli"
~/llama-blood-diffusion-cli -m dream.gguf -p "Why is the sky blue?" --length 256 --diffusion-eps 0.001
~/llama-blood-diffusion-cli -m llada.gguf -p "Why is the sky blue?" --length 256 --diffusion-block-length 32
```

## In the browser

The same engine builds to WebAssembly, with a page that runs a model from your disk. Nothing is uploaded. It gives the same bits, but uses one thread and is much slower.

```sh
bash tools/web/build.sh
python3 -m http.server 8080 --bind 127.0.0.1 -d out/web    # then open http://127.0.0.1:8080
```
