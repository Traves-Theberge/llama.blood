# llama-blood-convert

Turns a model from Hugging Face into a GGUF file, without Python. The file is meant to have the same bytes as one from llama.cpp's `convert_hf_to_gguf.py`; [what was checked](#what-works) is below.

## Usage

```sh
./blood.sh build llama_blood_convert.main --release -o "$HOME/llama-blood-convert"
~/llama-blood-convert path/to/SmolLM2-135M-Instruct --outfile model.gguf
```

The directory needs `config.json`, `tokenizer.model` or `tokenizer.json`, and the `model*.safetensors` files. `README.md`, `tokenizer_config.json` and `generation_config.json` are used if they are there. Keep the directory's name as it is on Hugging Face, because the model's name in the file comes from it.

| Option | What it does |
| :--- | :--- |
| `--outtype` | `f32`, `f16`, `bf16`, `q8_0`, or `auto` (default) for the model's own 16-bit format |
| `--outfile` | Where to write the file. `{ftype}` becomes the output type. The default is a name made from the model's, in its directory |
| `--model-name` | The model's name in the file |

## What works

So far, models with the architecture `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM` or `Qwen3ForCausalLM`, and either a SentencePiece vocabulary (`tokenizer.model`, or a `tokenizer.json` made from one) or a byte-level BPE vocabulary that llama.cpp knows. Everything else is refused with a message that says why.

| Model | Checked against | Result |
| :--- | :--- | :--- |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | llama.cpp's converter, in all five output types | The whole file has the same bytes |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | [ggml-org's files](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF) in `bf16`, `f16` and `q8_0` | All 311 tensors have the same bytes |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | [bartowski's file](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF) in `f16` | All 290 tensors have the same bytes |
| [Llama-160M-Chat-v1](https://huggingface.co/Felladrin/Llama-160M-Chat-v1), with `tokenizer.model` | [its author's files](https://huggingface.co/Felladrin/gguf-Llama-160M-Chat-v1) in `f16` and `f32` | All 111 tensors and the texts of all tokens are the same |
| [TinyMistral-248M](https://huggingface.co/Locutusque/TinyMistral-248M), without `tokenizer.model` | [afrideva's file](https://huggingface.co/afrideva/TinyMistral-248M-GGUF) in `f16` | All 111 tensors and the texts of all tokens are the same |

The published files come from older versions of llama.cpp's converter, so some settings differ: ours follow the version that llama.blood is compared with, which writes more about the model and gives special tokens other scores and kinds.

Not yet: other architectures, `pytorch_model.bin` files, weights that are quantized already, LoRA adapters, `mmproj` files, and smaller formats such as `Q4_K_M`.

## Safety

The files are downloaded, so nothing in them is trusted: sizes and places are checked before they are used, and damaged files give an error. The new file only gets its name when it is complete.
