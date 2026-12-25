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
| Limit the context, to save memory | `-c 4096` |
| Keep writing when the context is full | `--context-shift` |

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
