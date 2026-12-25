# llama-blood-cli

Run a GGUF model from the command line.

## Usage

```sh
./blood.sh build llama_blood_cli.main --release -o "$HOME/llama-blood-cli"
~/llama-blood-cli -m model.gguf --chat -p "What is the capital of France?"
```

The reply goes to stdout, errors to stderr. `--help` lists every option.

## Examples

| Task | Arguments |
| :--- | :--- |
| Continue a text | `-p "Once upon a time"` |
| Chat, with a system message | `--chat --system "Be brief." -p "Hello!"` |
| Generate up to 500 tokens (default: 32) | `-n 500` |
| Greedy decoding | `--temp 0` |
| Fixed seed | `-s 42` |
| JSON output that follows a schema | `--json-schema '{"type": "object"}'` |
| GBNF grammar | `--grammar-file rules.gbnf` |
| Image or audio input | `--mmproj mmproj.gguf --image photo.jpg`, or `--audio speech.wav` |
| NVIDIA GPU | `--gpu-layers 99` |
| CPU threads (default: half of the CPUs) | `-t 8` |
| Context size | `-c 4096` |
| Continue when the context is full | `--context-shift` |

## Sampling

The defaults are those of llama.cpp: `--temp 0.8`, `--top-k 40`, `--top-p 0.95`, `--min-p 0.05`.

| Arguments | Sampler |
| :--- | :--- |
| `--repeat-penalty`, `--frequency-penalty`, `--presence-penalty`, `--repeat-last-n` | Repetition penalties |
| `--dry-multiplier`, `--dry-base`, `--dry-allowed-length`, `--dry-penalty-last-n` | DRY |
| `--typical`, `--top-nsigma`, `--xtc-probability`, `--xtc-threshold` | Locally typical, top-n-sigma, XTC |
| `--dynatemp-range`, `--dynatemp-exp` | Dynamic temperature |
| `--mirostat`, `--mirostat-ent`, `--mirostat-lr` | Mirostat 1 and 2 |

## Writing tokens and logits

| Argument | Output |
| :--- | :--- |
| `--tokens-out FILE` | JSON with `prompt_tokens` and `generated_tokens` |
| `--logits-out FILE` | Every step's logits, as little-endian F32 |

## Text diffusion

Dream, LLaDA and similar models have their own program, with the options of `llama-diffusion-cli`:

```sh
./blood.sh build llama_blood_diffusion.main --release -o "$HOME/llama-blood-diffusion-cli"
~/llama-blood-diffusion-cli -m dream.gguf -p "Why is the sky blue?" --length 256 --diffusion-eps 0.001
~/llama-blood-diffusion-cli -m llada.gguf -p "Why is the sky blue?" --length 256 --diffusion-block-length 32
```

## In the browser

A WebAssembly build, with a page that runs a model from your disk. Nothing is uploaded. It uses one thread, so it is much slower.

```sh
bash tools/web/build.sh
python3 -m http.server 8080 --bind 127.0.0.1 -d out/web    # then open http://127.0.0.1:8080
```
