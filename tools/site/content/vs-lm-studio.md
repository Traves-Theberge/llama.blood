# llama.blood vs LM Studio

[LM Studio](https://lmstudio.ai) is a desktop app for finding, downloading and chatting with models. It runs them with llama.cpp, or with MLX on Apple Silicon.

`llama.blood` has no windows or buttons. You use it from a terminal, or from your own programs.

| | llama.blood | LM Studio |
| :--- | :--- | :--- |
| **What it is** | An inference engine with a command line and a server | A desktop app, also available without the interface |
| **Engine** | Its own, written in Blood | llama.cpp or MLX |
| **Installation** | Build from source | An installer |
| **Systems** | Linux, Windows through WSL, browsers | macOS on Apple Silicon, Windows, Linux |
| **Getting models** | Download a GGUF file yourself | Search and download in the app |
| **Chat** | In the terminal, or with any OpenAI client | Built in, also with your documents |
| **Model formats** | GGUF | GGUF, and MLX on Apple Silicon |
| **APIs** | OpenAI, Anthropic, llama.cpp | Its own, OpenAI, Anthropic |
| **Source code** | Open, MIT License | The app is closed source |

## Conclusion

- **Choose LM Studio** if you want a finished app with a chat window and a model browser.
- **Choose llama.blood** if you work in a terminal, or want an open engine to build on.

See also: [llama.blood vs llama.cpp](vs-llama-cpp.md), [llama.blood vs Ollama](vs-ollama.md).
