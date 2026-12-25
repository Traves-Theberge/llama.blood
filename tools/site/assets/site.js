// Shows what Blood computes: the blood on the landing page, the demo, and the search on the models page.
const $ = id => document.getElementById(id)
const calm = matchMedia('(prefers-reduced-motion: reduce)')

/** Runs the simulation in `drip.wasm` on `canvas`, but only while it can be seen. */
async function bleed(canvas) {
  const { instance } = await WebAssembly.instantiateStreaming(fetch(new URL('drip.wasm', import.meta.url)), {})
  const wasm = instance.exports, paint = canvas.getContext('2d')
  wasm.__wasm_call_ctors?.()
  const seed = crypto.getRandomValues(new Uint32Array(1))[0]
  let scene = 0n, at = 0, bytes = 0, cell = 1, seen = true, before = 0, frame = 0

  function draw(dt, steps) {
    wasm.llama_blood_drip_frame(scene, dt, steps, at, bytes)
    paint.putImageData(new ImageData(new Uint8ClampedArray(wasm.memory.buffer, at, bytes), canvas.width, canvas.height), 0, 0)
  }

  function fit() {
    const { width, height } = canvas.getBoundingClientRect()
    if (!width || !height) return
    // About 260,000 cells at most, whatever the screen.
    cell = Math.max(1.6, Math.sqrt(width * height / 260000))
    const w = Math.ceil(width / cell), h = Math.ceil(height / cell)
    if (w === canvas.width && h === canvas.height && scene) return
    if (scene) { wasm.llama_blood_drip_free(scene); wasm.blood_free(at, bytes) }
    canvas.width = w
    canvas.height = h
    bytes = w * h * 4
    at = wasm.blood_alloc(bytes, 16) >>> 0
    scene = wasm.llama_blood_drip_new(w, h, seed)
    // Start with blood that is already running.
    draw(1 / 30, 150)
  }

  function loop(now) {
    frame = 0
    if (!seen || document.hidden || calm.matches) return
    frame = requestAnimationFrame(loop)
    if (now - before < 30) return
    draw(Math.min((now - before) / 1000, 1 / 20), 1)
    before = now
  }
  const wake = () => { frame ||= requestAnimationFrame(loop) }

  fit()
  new ResizeObserver(() => { fit(); wake() }).observe(canvas)
  new IntersectionObserver(([entry]) => { seen = entry.isIntersecting; wake() }).observe(canvas)
  document.addEventListener('visibilitychange', wake)
  calm.addEventListener('change', wake)

  // The pointer flings blood by the distance it travels, so holding still makes no puddle.
  const hero = canvas.parentElement
  let last, gone = 0
  const place = event => {
    const box = canvas.getBoundingClientRect()
    return { x: (event.clientX - box.left) / cell, y: (event.clientY - box.top) / cell }
  }
  hero.addEventListener('pointermove', event => {
    const p = place(event)
    if (last) {
      const dx = p.x - last.x, dy = p.y - last.y
      gone += Math.hypot(dx, dy)
      if (gone > 34 && !calm.matches) {
        gone = 0
        wasm.llama_blood_drip_splat(scene, p.x, p.y, dx * .8, dy * .8, 3)
      }
    }
    last = p
  })
  hero.addEventListener('pointerleave', () => { last = undefined })
  hero.addEventListener('pointerdown', event => {
    const p = place(event)
    wasm.llama_blood_drip_splat(scene, p.x, p.y, 0, 0, 16)
    if (calm.matches) draw(0, 1)
  })
}

/** The demo: the engine from `run/`, given a rigged file or a small model that is fetched on the first click. */
function feed(form) {
  const MODEL = 'https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf', SIZE = 19077344
  const RIGGED = new URL('rigged.gguf', import.meta.url).href
  const state = $('state'), story = $('story'), bar = $('filling'), go = $('go'), stop = $('stop'), poison = $('poison')
  let worker
  const set = on => { go.disabled = poison.disabled = on }

  /** Starts an engine. `on` handles its messages, and `fail` gets the reason if it stops. */
  function start(on, fail) {
    const engine = new Worker(new URL('run/worker.js', import.meta.url), { type: 'module' })
    engine.onmessage = ({ data }) => on[data.type]?.(data)
    engine.onerror = event => fail(event.message || 'the engine could not start')
    return engine
  }

  poison.addEventListener('click', async () => {
    set(true)
    state.textContent = 'It is tasting the file…'
    let size
    try {
      size = (await (await fetch(RIGGED)).blob()).size
    } catch {
      state.textContent = 'The rigged file did not arrive. Try again.'
      return set(false)
    }
    const end = text => { engine.terminate(); state.textContent = text; set(false) }
    const engine = start({
      loaded() { end('It swallowed the file. That should never happen: please report it.') },
      // Only a message from the loader is a refusal. Anything else is a fault of ours.
      error({ message }) {
        end(message.startsWith('Cannot load the model')
          ? `It spat it out. The file claimed a size too large to be true. The engine's own words: "${message}"`
          : `Something else went wrong: ${message}.`)
      },
    }, message => end(`Something else went wrong: ${message}.`))
    engine.postMessage({ type: 'load', url: RIGGED, size, ctx: 256 })
  })

  const ask = () => {
    story.textContent = $('words').value
    story.hidden = stop.hidden = false
    worker.postMessage({ type: 'generate', prompt: $('words').value, maxTokens: 220, chat: false, temp: .8 })
  }
  const rest = text => { state.textContent = text; stop.hidden = true; set(false) }
  function drop(text) {
    worker?.terminate()
    worker = undefined
    bar.hidden = true
    rest(text)
  }
  const on = {
    loading({ read, size }) {
      bar.value = read / size
      state.textContent = read < size ? `Drinking: ${Math.round(read / 1e6)} of ${Math.round(size / 1e6)} MB` : 'Checking every part of it…'
    },
    loaded() { bar.hidden = true; ask() },
    text({ text }) { story.append(text); state.textContent = 'It is talking…' },
    done({ stopped }) { rest(stopped ? 'It went quiet.' : 'That is all it had to say. Wake it again and the story changes.') },
    refused({ message }) { rest(message) },
    error({ message }) { drop(`It died: ${message}. Try again.`) },
  }
  form.addEventListener('submit', event => {
    event.preventDefault()
    if (go.disabled) return
    set(true)
    if (worker) return ask()
    bar.value = 0
    bar.hidden = stop.hidden = false
    state.textContent = 'Fetching the engine…'
    worker = start(on, message => drop(`It died: ${message}. Try again.`))
    worker.postMessage({ type: 'load', url: MODEL, size: SIZE, ctx: 256 })
  })
  // Before the model is there, stopping means giving up the download.
  stop.addEventListener('click', () => { if (bar.hidden) worker.postMessage({ type: 'stop' }); else drop('It went quiet.') })
}

/** Filters the list of architectures while you type. */
function search(input) {
  const names = [...$('names').children]
  const plain = text => text.toLowerCase().replace(/[^a-z0-9]/g, '')
  input.addEventListener('input', () => {
    const wanted = plain(input.value)
    let count = 0
    for (const li of names) if (!(li.hidden = !plain(li.textContent).includes(wanted))) count++
    $('found').textContent = count ? `${count} architecture${count === 1 ? '' : 's'}` : 'Nothing by that name. Try a shorter one.'
  })
}

if ($('feed')) feed($('feed'))
if ($('find')) search($('find'))
if ($('blood')) bleed($('blood')).catch(error => console.warn('No blood today:', error))
