// The demo, and the search on the models page.
const $ = id => document.getElementById(id)

/** The demo: the engine from `run/`, given a rigged file or a small model that is fetched on the first click. */
function feed(form) {
  const MODEL = 'https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf', SIZE = 19077344
  const RIGGED = new URL('rigged.gguf', import.meta.url).href
  const state = $('state'), story = $('story'), bar = $('filling'), go = $('go'), stop = $('stop'), rigged = $('rigged')
  let worker
  const set = on => { go.disabled = rigged.disabled = on }

  /** Starts an engine. `on` handles its messages, and `fail` gets the reason if it stops. */
  function start(on, fail) {
    const engine = new Worker(new URL('run/worker.js', import.meta.url), { type: 'module' })
    engine.onmessage = ({ data }) => on[data.type]?.(data)
    engine.onerror = event => fail(event.message || 'the engine could not start')
    return engine
  }

  rigged.addEventListener('click', async () => {
    set(true)
    state.textContent = 'Trying to load a file with false sizes…'
    let size
    try {
      size = (await (await fetch(RIGGED)).blob()).size
    } catch {
      state.textContent = 'The file did not arrive. Try again.'
      return set(false)
    }
    const end = text => { engine.terminate(); state.textContent = text; set(false) }
    const engine = start({
      loaded() { end('The file was not blocked. That is a bug: please report it.') },
      // Only a message from the loader is a refusal. Anything else is a fault of ours.
      error({ message }) {
        end(message.startsWith('Cannot load the model')
          ? 'It worked: llama.blood spotted the false sizes and blocked the file. Nothing was loaded.'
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
      state.textContent = read < size ? `Downloading: ${Math.round(read / 1e6)} of ${Math.round(size / 1e6)} MB` : 'Checking the model…'
    },
    loaded() { bar.hidden = true; ask() },
    text({ text }) { story.append(text); state.textContent = 'Generating…' },
    done({ count, seconds, stopped }) { rest(`${stopped ? 'Stopped' : 'Done'}: ${count} tokens in ${seconds.toFixed(1)} s.`) },
    refused({ message }) { rest(message) },
    error({ message }) { drop(`The engine stopped: ${message}. Try again.`) },
  }
  form.addEventListener('submit', event => {
    event.preventDefault()
    if (go.disabled) return
    set(true)
    if (worker) return ask()
    bar.value = 0
    bar.hidden = stop.hidden = false
    state.textContent = 'Fetching the engine…'
    worker = start(on, message => drop(`The engine stopped: ${message}. Try again.`))
    worker.postMessage({ type: 'load', url: MODEL, size: SIZE, ctx: 256 })
  })
  // Before the model is there, stopping means giving up the download.
  stop.addEventListener('click', () => { if (bar.hidden) worker.postMessage({ type: 'stop' }); else drop('Stopped.') })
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
