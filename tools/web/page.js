const $ = id => document.getElementById(id)
const form = $('form'), file = $('file'), prompt = $('prompt'), max = $('max')
const status = $('status'), bar = $('bar'), output = $('output'), go = $('go'), stop = $('stop')

const CONTEXT = 1024
let worker
let ready = false
let running = false

function show(message, isError = false) {
  status.textContent = message
  status.classList.toggle('error', isError)
}

function refresh() {
  go.disabled = !ready || running
  stop.disabled = !running
  file.disabled = running
}

/** Drops the engine: after an error its state is unknown, and only this returns its memory. */
function reset() {
  worker?.terminate()
  worker = undefined
  ready = running = false
  bar.hidden = true
}

function fail(message) {
  reset()
  file.value = ''
  show(`${message}. Choose a model to start again.`, true)
  refresh()
}

const handlers = {
  loading({ read, size }) {
    bar.value = read / size
    show(read < size ? `Reading the model: ${Math.round(100 * read / size)}%` : 'Checking the model…')
  },
  loaded({ memory }) {
    bar.hidden = true
    ready = true
    show(`Ready. Using ${Math.round(memory / 2 ** 20)} MiB of memory.`)
  },
  text({ text, run, promptTokens }) {
    output.append(text)
    show(run < promptTokens ? `Reading the prompt: ${run} of ${promptTokens} tokens` : 'Writing…')
  },
  done({ count, seconds, stopped }) {
    running = false
    show(`${stopped ? 'Stopped' : 'Done'}: ${count} tokens in ${seconds.toFixed(1)} s.`)
  },
  error({ message }) {
    // A refused prompt leaves the model usable; anything else does not.
    if (ready && output.dataset.started === 'no') {
      running = false
      show(message, true)
    } else fail(message)
  },
}

file.addEventListener('change', () => {
  reset()
  output.textContent = ''
  refresh()
  const chosen = file.files[0]
  if (!chosen) return show('Choose a model to begin.')
  bar.value = 0
  bar.hidden = false
  show('Reading the model…')
  worker = new Worker('worker.js', { type: 'module' })
  worker.onmessage = ({ data }) => {
    if (data.type === 'text') output.dataset.started = 'yes'
    handlers[data.type](data)
    refresh()
  }
  worker.onerror = event => fail(event.message || 'The engine could not start; serve this page over HTTP')
  worker.postMessage({ type: 'load', file: chosen, ctx: CONTEXT })
})

form.addEventListener('submit', event => {
  event.preventDefault()
  if (!ready || running) return
  running = true
  output.textContent = prompt.value
  output.dataset.started = 'no'
  show('Reading the prompt…')
  refresh()
  worker.postMessage({ type: 'generate', prompt: prompt.value, maxTokens: max.valueAsNumber })
})

stop.addEventListener('click', () => worker?.postMessage({ type: 'stop' }))

show('Choose a model to begin.')
refresh()
