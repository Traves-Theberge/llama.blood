// Runs the WebAssembly build without a browser and compares it with llama.cpp:
//   node tools/web/check.mjs out/web/llama.blood.wasm [MODEL REFERENCE_DIR]...
// REFERENCE_DIR holds the output of `parity/llama_blood_parity.py dump-ref` for MODEL. Always checks that
// every file in parity/fixtures/malformed is refused with a message.
import { openSync, readSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { Engine, EngineError } from './engine.js'

const [wasmPath, ...pairs] = process.argv.slice(2)
if (!wasmPath || pairs.length % 2) {
  console.error('usage: node check.mjs LLAMA_BLOOD_WASM [MODEL REFERENCE_DIR]...')
  process.exit(2)
}
const wasm = readFileSync(wasmPath)
let failures = 0

function report(ok, message) {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${message}`)
  if (!ok) failures++
}

async function open(path, ctx) {
  const engine = await Engine.create(wasm)
  engine.reserve(statSync(path).size)
  const fd = openSync(path), chunk = Buffer.alloc(1 << 20)
  for (let n; (n = readSync(fd, chunk)) > 0;) engine.write(chunk.subarray(0, n))
  engine.load(ctx)
  return engine
}

function run(engine, reference, scores) {
  const { prompt, prompt_tokens, generated_tokens } = reference
  let same = 0, total = 0, worst = 0, text = '', memory = 0
  engine.start(prompt, generated_tokens.length)
  for (;;) {
    const result = engine.step()
    text += result.text
    if (result.done) break
    // Each step after the prompt's last token adds one.
    const row = engine.tokens().length - prompt_tokens.length - 1
    if (row < 0) continue
    const logits = engine.logits(), bits = new Uint32Array(logits.buffer)
    if (row === 0) memory = engine.memoryBytes
    const from = row * logits.length
    const wanted = scores.subarray(from, from + logits.length), wantedBits = new Uint32Array(wanted.slice().buffer)
    for (let i = 0; i < logits.length; i++) {
      if (bits[i] === wantedBits[i]) same++
      else worst = Math.max(worst, Math.abs(logits[i] - wanted[i]) || Infinity)
    }
    total += logits.length
  }
  const all = [...prompt_tokens, ...generated_tokens].join()
  return { tokens: engine.tokens().join() === all, same, total, worst, text, grew: engine.memoryBytes - memory }
}

for (let i = 0; i < pairs.length; i += 2) {
  const [model, dir] = [pairs[i], pairs[i + 1]]
  const reference = JSON.parse(readFileSync(`${dir}/ref_golden.json`, 'utf8'))
  const raw = readFileSync(`${dir}/ref_logits.f32`)
  const scores = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length))
  const engine = await open(model, 256)
  console.log(`${model}, ${Math.round(engine.memoryBytes / 2 ** 20)} MiB`)
  // The second run must not depend on what the first left behind, or use more memory.
  for (const pass of ['first', 'second']) {
    const r = run(engine, reference, scores)
    report(r.tokens, `${pass} run: ${reference.generated_tokens.length} tokens match llama.cpp`)
    report(r.total === scores.length && r.same === r.total,
      `${pass} run: ${r.same} of ${scores.length} logits have the same bits (largest difference ${r.worst})`)
    report(r.grew === 0, `${pass} run: memory grew by ${r.grew} bytes while generating`)
    if (pass === 'first') console.log(`     ${JSON.stringify(r.text)}`)
  }
}

const bad = new URL('../../parity/fixtures/malformed/', import.meta.url)
for (const name of readdirSync(bad)) {
  try {
    await open(new URL(name, bad), 256)
    report(false, `${name} was accepted`)
  } catch (error) {
    report(error instanceof EngineError && !error.cause, `${name}: ${error.message}`)
  }
}

console.log(failures ? `${failures} checks failed` : 'All checks passed')
process.exit(failures ? 1 : 0)
