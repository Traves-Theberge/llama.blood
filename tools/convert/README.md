# llama-blood-convert

Turns a model from Hugging Face into a GGUF file, without Python. The file has the same bytes as one from llama.cpp's `convert_hf_to_gguf.py`.

## Usage

```sh
./blood.sh build llama_blood_convert.main --release -o "$HOME/llama-blood-convert"
~/llama-blood-convert path/to/SmolLM2-135M-Instruct --outfile model.gguf
```

The directory needs `config.json`, `tokenizer.json` and the `model*.safetensors` files. `README.md`, `tokenizer_config.json` and `generation_config.json` are used if they are there. Keep the directory's name as it is on Hugging Face, because the model's name in the file comes from it.

| Option | What it does |
| :--- | :--- |
| `--outtype` | `f32`, `f16`, `bf16`, `q8_0`, or `auto` (default) for the model's own 16-bit format |
| `--outfile` | Where to write the file. `{ftype}` becomes the output type. The default is a name made from the model's, in its directory |
| `--model-name` | The model's name in the file |

## What works

So far, models with the architecture `LlamaForCausalLM` and a byte-level BPE vocabulary that llama.cpp knows. Everything else is refused with a message that says why.

Checked byte for byte: [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) in all five output types.

Not yet: other architectures, SentencePiece vocabularies (`tokenizer.model`), `pytorch_model.bin` files, weights that are quantized already, LoRA adapters, `mmproj` files, and smaller formats such as `Q4_K_M`.

## Safety

The files are downloaded, so nothing in them is trusted: sizes and places are checked before they are used, and damaged files give an error. The new file only gets its name when it is complete.
