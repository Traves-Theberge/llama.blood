// Calls the WebAssembly build of llama.blood. Runs in browsers, workers and Node.

const TEXT_BYTES = 65536
const MAX_FILE_BYTES = 2 ** 30
const decoder = new TextDecoder()

/** A problem to show the user. With a `cause`, the engine has crashed and must be dropped. */
export class EngineError extends Error {}

export class Engine {
  #wasm
  #file = { at: 0, size: 0, filled: 0 }
  #text = 0
  #handle = 0n

  static async create(wasmBytes) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {})
    const engine = new Engine()
    engine.#wasm = instance.exports
    engine.#wasm.__wasm_call_ctors?.()
    engine.#text = engine.#alloc(TEXT_BYTES + 4)
    return engine
  }

  get memoryBytes() { return this.#wasm.memory.buffer.byteLength }

  /** Makes room for a model file of `size` bytes, to be filled by `write`. An engine takes one file. */
  reserve(size) {
    if (this.#file.at) throw new EngineError('This engine already has a model')
    if (size === 0) throw new EngineError('The file is empty')
    if (size > MAX_FILE_BYTES) throw new EngineError('The file is larger than 1 GiB, too large for this page')
    this.#file = { at: this.#alloc(size), size, filled: 0 }
  }

  write(chunk) {
    const { at, size, filled } = this.#file
    if (filled + chunk.length > size) throw new EngineError('The file changed while it was being read')
    this.#bytes(at + filled, chunk.length).set(chunk)
    this.#file.filled += chunk.length
  }

  /** Checks the file and makes room for sequences of up to `ctx` tokens. */
  load(ctx) {
    const { at, size, filled } = this.#file
    if (filled !== size) throw new EngineError('The file changed while it was being read')
    this.#handle = this.#call('llama_blood_load', at, size, ctx, this.#text, TEXT_BYTES, this.#text + TEXT_BYTES)
    if (this.#handle === 0n) throw new EngineError(this.#message(this.#length()))
  }

  /**
   * Starts a new sequence of at most `maxTokens` new tokens. With `chat`, `prompt` is sent as a chat
   * message; otherwise it is continued. A `temp` of 0 always takes the likeliest token.
   */
  start(prompt, maxTokens, { chat = false, temp = 0, seed = 0 } = {}) {
    const bytes = new TextEncoder().encode(prompt)
    const now = new Date()
    const at = this.#alloc(Math.max(bytes.length, 1))
    this.#bytes(at, bytes.length).set(bytes)
    const failed = this.#call('llama_blood_start', this.#handle, at, bytes.length, maxTokens,
      chat ? 1 : 0, temp, seed, now / 1000, now.getTimezoneOffset() * -60, this.#text, TEXT_BYTES)
    this.#wasm.blood_free(at, Math.max(bytes.length, 1))
    if (failed) throw new EngineError(this.#message(failed))
  }

  /** Runs one token, or some of the prompt. `text` is empty until the whole prompt has been run. */
  step() {
    const { at, size } = this.#file
    const status = this.#call('llama_blood_step', this.#handle, at, size, this.#text, TEXT_BYTES, this.#text + TEXT_BYTES)
    const text = this.#message(this.#length())
    if (status < 0) throw new EngineError(text)
    return { done: status === 1, text }
  }

  /** The sequence so far, prompt included. */
  tokens() { return this.#array('llama_blood_tokens', Uint32Array) }

  /** The scores that chose the last token. */
  logits() { return this.#array('llama_blood_logits', Float32Array) }

  #array(name, Type) {
    const length = this.#call(name, this.#handle, 0, 0) >>> 0
    if (length === 0) return new Type(0)
    const at = this.#alloc(length * 4)
    this.#call(name, this.#handle, at, length)
    const copy = new Type(this.#wasm.memory.buffer, at, length).slice()
    this.#wasm.blood_free(at, length * 4)
    return copy
  }

  #alloc(size) {
    const at = this.#wasm.blood_alloc(size, 16) >>> 0
    if (at === 0) throw new EngineError('Not enough memory')
    return at
  }

  /** A fresh view every time, because growing the memory detaches old ones. */
  #bytes(at, length) { return new Uint8Array(this.#wasm.memory.buffer, at, length) }

  #length() { return new DataView(this.#wasm.memory.buffer).getUint32(this.#text + TEXT_BYTES, true) }

  #message(length) {
    if (length > TEXT_BYTES) throw new EngineError('The model produced a piece of text that is too long')
    return decoder.decode(this.#bytes(this.#text, length))
  }

  #call(name, ...args) {
    try {
      return this.#wasm[name](...args)
    } catch (error) {
      const at = this.#wasm.__blood_last_trap_ptr() >>> 0
      const code = new DataView(this.#wasm.memory.buffer).getUint32(at, true)
      throw new EngineError(`The engine stopped: ${error.message} (code ${code})`, { cause: error })
    }
  }
}
