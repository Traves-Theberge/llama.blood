// Owns the engine, so that the page stays responsive while it runs.
import { Engine } from './engine.js'

let engine
let stopping = false
const wake = new MessageChannel()

/** Lets waiting messages, such as `stop`, be handled. */
const breathe = () => new Promise(resolve => {
  wake.port1.onmessage = resolve
  wake.port2.postMessage(null)
})

/** Loads a `file` that the user chose, or the model at `url`, which must be `size` bytes long. */
async function load({ file, url, size = file?.size, ctx }) {
  const response = await fetch('llama.blood.wasm')
  if (!response.ok) throw new Error(`Cannot fetch llama.blood.wasm (${response.status})`)
  engine = await Engine.create(await response.arrayBuffer())
  engine.reserve(size)
  let stream = file?.stream()
  if (url) {
    const answer = await fetch(url)
    if (!answer.ok) throw new Error(`Cannot fetch the model (${answer.status})`)
    stream = answer.body
  }
  let read = 0
  for (const reader = stream.getReader(); ;) {
    const { done, value } = await reader.read()
    if (done) break
    engine.write(value)
    read += value.length
    postMessage({ type: 'loading', read, size })
  }
  engine.load(ctx)
  postMessage({ type: 'loaded', memory: engine.memoryBytes })
}

async function generate({ prompt, maxTokens, chat, temp }) {
  stopping = false
  try {
    engine.start(prompt, maxTokens, { chat, temp, seed: crypto.getRandomValues(new Uint32Array(1))[0] })
  } catch (error) {
    if (error.cause) throw error
    return postMessage({ type: 'refused', message: error.message })
  }
  const started = performance.now()
  const promptTokens = engine.tokens().length
  while (!stopping) {
    const { done, text } = engine.step()
    postMessage({ type: 'text', text, reading: engine.tokens().length === promptTokens, promptTokens })
    if (done) break
    await breathe()
  }
  const count = engine.tokens().length - promptTokens
  postMessage({ type: 'done', count, seconds: (performance.now() - started) / 1000, stopped: stopping })
}

const handlers = { load, generate, stop() { stopping = true } }

onmessage = async ({ data }) => {
  try {
    await handlers[data.type](data)
  } catch (error) {
    postMessage({ type: 'error', message: error.message })
  }
}
