# llama.blood vs Ollama

[Ollama](https://ollama.com) is an app that downloads, manages and runs models. It uses llama.cpp to run them.

`llama.blood` is only the engine: you give it a model file, and it runs it.

| | llama.blood | Ollama |
| :--- | :--- | :--- |
| **What it is** | An inference engine with a command line and a server | A model manager with a command line, a server and an app |
| **Engine** | Its own, written in Blood | llama.cpp |
| **Installation** | Build from source | One command, or an installer |
| **Systems** | Linux, Windows through WSL, browsers | macOS, Windows, Linux, Docker |
| **Getting models** | Download a GGUF file yourself | From its library, by name |
| **Settings** | On the command line, or in each request | In a Modelfile, or in each request |
| **GPUs** | NVIDIA | NVIDIA, AMD, Apple and others |
| **APIs** | OpenAI, Anthropic, llama.cpp | Its own, OpenAI, Anthropic |
| **Cloud** | None | Optional cloud models |
| **License** | MIT | MIT |

## Conclusion

- **Choose Ollama** if you want to be chatting in a few minutes, without thinking about files and formats.
- **Choose llama.blood** if you want to pick the exact model file and settings yourself, with an engine in a memory-safe language, and don't mind building it.

See also: [llama.blood vs llama.cpp](vs-llama-cpp.md), [llama.blood vs LM Studio](vs-lm-studio.md).
