// The blood on the page. Blood simulates it, in `drip.wasm`; this file tells it where the text is, and lights it.
const calm = matchMedia('(prefers-reduced-motion: reduce)')
const root = new URL('.', import.meta.url)
const WAVES = [224, 96]

const VERTEX = `#version 300 es
in vec2 at;
void main() { gl_Position = vec4(at, 0, 1); }`

const FRAGMENT = `#version 300 es
precision highp float;
// Two numbers per cell: how far inside the outline it is plus 9 px, and how thick the blood is.
uniform sampler2D flow;
// The same for dry tracks, and how near text is.
uniform sampler2D still;
uniform sampler2D waves;
uniform vec2 grid, view;
uniform float cell, from, sharp, now;
// Per pool: where the floor starts, its height, whether it has a lip, and px per point of its waves.
uniform vec4 pools[2];
out vec4 color;

// A smooth curve through the cells (B-spline), so that they never show.
vec2 curve(sampler2D map, vec2 p, vec2 size) {
  p -= .5;
  vec2 i = floor(p), f = p - i, g = 1. - f;
  vec2 a = g * g * g / 6., d = f * f * f / 6., b = 2. / 3. - .5 * f * f * (2. - f), c = 1. - a - b - d;
  vec2 low = a + b, high = c + d, s = (i - .5 + b / low) / size, t = (i + 1.5 + d / high) / size;
  return low.y * (low.x * texture(map, s).rg + high.x * texture(map, vec2(t.x, s.y)).rg)
    + high.y * (low.x * texture(map, vec2(s.x, t.y)).rg + high.x * texture(map, t).rg);
}
float hash(vec2 p) { p = fract(p * vec2(.1031, .1130)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }
float noise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y);
}
vec3 encode(vec3 c) { return pow(max(c, 0.), vec3(1. / 2.2)); }
float panel(vec2 p, vec2 middle, vec2 half_, float soft) {
  vec2 d = abs(p - middle) - half_;
  return smoothstep(soft, -.25 * soft, d.x) * smoothstep(soft, -.25 * soft, d.y);
}
vec3 over(vec3 top, float a, vec3 under) { return top * a + under * (1. - a); }

// The height of the surface in px: round at the rim, and flat where the blood is wide.
float height(vec2 v) { return v.y * sqrt(1. - exp(-2. * max(v.x - 9., 0.) / max(v.y, .5))); }

// Wet blood at \`p\`, in cells, lit by a tall window up on the left.
vec3 wet(vec2 p, vec2 v, vec2 page, float quiet) {
  float e = .8, z = height(v);
  vec2 slope = vec2(height(curve(flow, p - vec2(e, 0), grid)) - height(curve(flow, p + vec2(e, 0), grid)),
    height(curve(flow, p - vec2(0, e), grid)) - height(curve(flow, p + vec2(0, e), grid))) / (2. * e * cell);
  float fresh = smoothstep(.8, 4.5, v.y);
  // Small waves run down with it, and break up the reflections.
  vec2 q = vec2(page.x / 6., (page.y - now * 34.) / 21.);
  slope += (vec2(noise(q), noise(q + 57.)) - .5) * .42 * fresh;
  // Wide runs have streaks.
  slope.x += (noise(vec2(page.x / 4.5, (page.y - now * 22.) / 120.)) - .5) * .5 * smoothstep(3., 9., v.x - 9.);
  vec3 n = normalize(vec3(slope, 1.));
  // Light is lost on its way through: thin blood is bright, and deep blood nearly black.
  float deep = 1. - exp(-z / 6.), day = max(dot(n, normalize(vec3(-.45, -.55, .7))) * .56 + .44, 0.);
  vec3 body = mix(vec3(.50, .004, .008), vec3(.17, .0008, .0022), deep) * day * day * day;
  // A drop gathers the light, and throws it onto its far side.
  body += vec3(.60, .008, .012) * pow(max(dot(n.xy, vec2(.52, .85)), 0.), 2.) * smoothstep(2., 9., v.y) * .7;
  float fresnel = .04 + .96 * pow(1. - n.z, 5.);
  float window = panel(slope, vec2(-.55, -.66), vec2(.2, .3), .16) * 15.;
  float strip = panel(slope, vec2(-.62, .1), vec2(.09, .55), .2) * 6. * smoothstep(.42, .68, noise(page / vec2(29., 47.) + 7.));
  float above = smoothstep(-.25, -1.3, slope.y) * 3.;
  vec3 light = vec3(1., .86, .82) * (window + strip) + vec3(1., .3, .26) * above + vec3(.5, .012, .02) * smoothstep(.5, 2.2, slope.x) * 1.2 + vec3(.06, .006, .008);
  body += light * fresnel * mix(.1, 1., fresh) * (1. - .92 * quiet);
  return body * (1. - .5 * quiet);
}

// The floor, seen from above: a mirror of blood that shows the wall upside down.
vec3 pool(vec4 it, int which, vec2 at, float quiet) {
  float a = from + at.y - it.x, z = a * 1700. / (a + 420.), wide = 1. + a / 420.;
  vec2 p = vec2((at.x - view.x * .5) / wide + view.x * .5, z) / it.w, size = vec2(${WAVES});
  float e = .7;
  vec2 l = curve(waves, p - vec2(e, 0), size), r = curve(waves, p + vec2(e, 0), size);
  vec2 u = curve(waves, p - vec2(0, e), size), d = curve(waves, p + vec2(0, e), size);
  vec2 slope = (which == 0 ? vec2(l.x - r.x, u.x - d.x) : vec2(l.y - r.y, u.y - d.y)) / (2. * e * it.w);
  vec2 swell = p * it.w / vec2(150., 95.);
  slope += (vec2(noise(swell + now * .11), noise(swell + 40. - now * .09)) - .5) * .05;
  // Seen at a low angle, it reflects more.
  float far = a / it.y, mirror = mix(.62, .10, smoothstep(0., .55, far));
  vec3 body = mix(vec3(.082, .0012, .0024), vec3(.020, .0004, .0008), smoothstep(0., .75, far));
  body *= clamp(1. + 5. * slope.y, .4, 2.);
  vec2 back = vec2(at.x, it.x - from - a) + slope * (26. + a * .9) * vec2(1.6, 2.4);
  float blur = 1.5 + a * .07, seen = smoothstep(-blur, blur, texture(flow, back / cell / grid).r - 9. - blur * .4);
  seen *= smoothstep(0., 60., back.y) * exp(-a / 150.);
  vec3 light = vec3(.42, .006, .010) * seen;
  // Waves that lean towards the window shine.
  light += vec3(.8, .32, .3) * smoothstep(.03, .24, slope.y) * .4;
  body += light * mirror * (1. - .8 * quiet);
  // At the lip the surface bends down, and catches the light all along.
  float lip = it.y - a - 3. - 3. * noise(vec2(at.x / 37., now * .3));
  if (it.z > 0.) body += vec3(.62, .13, .12) * exp(-lip * lip / 5.) * (.1 + 1.7 * smoothstep(.3, .8, noise(vec2(at.x / 85., now * .15))) * noise(vec2(at.x / 19., 3.)));
  return body;
}

void main() {
  vec2 at = vec2(gl_FragCoord.x, view.y * sharp - gl_FragCoord.y) / sharp, p = at / cell, page = vec2(at.x, from + at.y);
  float near = texture(flow, p / grid).r;
  vec2 dry = texture(still, p / grid).rg;
  int which = -1;
  for (int i = 0; i < 2; i++) if (page.y > pools[i].x - 1. && page.y < pools[i].x + pools[i].y) which = i;
  if (near <= 0. && dry.r <= 0. && which < 0) { color = vec4(0); return; }

  vec3 c = vec3(0); float a = 0.;
  float quiet = dry.g;
  if (which >= 0) {
    a = clamp((page.y - pools[which].x) * sharp + .5, 0., 1.);
    c = encode(pool(pools[which], which, at, quiet)) * a;
  } else if (dry.r > 5.) {
    // Dry blood: a flat stain, darkest and thickest along its edge.
    float in_ = curve(still, p, grid).r - 9. + (noise(page / 5.) - .5) * 1.8;
    float cover = smoothstep(-.7, .9, in_), ring = 1. - smoothstep(.4, 4., in_);
    vec3 crust = mix(vec3(.017, .0010, .0014), vec3(.034, .0014, .002), ring) * (.6 + .8 * noise(page / vec2(7., 17.)));
    a = cover * .8 * (1. - .5 * quiet);
    c = encode(crust) * a;
  }
  // Blood stands out from the wall, so it casts a shadow.
  float shadow = .7 * smoothstep(-7., 5., texture(flow, (p - vec2(2.6, 4.2) / cell) / grid).r - 9.);
  if (which < 0) { c *= 1. - shadow; a = max(a, shadow); }
  vec2 v = curve(flow, p, grid);
  float inside = v.x - 9., cover = clamp(inside * sharp + .5, 0., 1.);
  // The pool bends over its lip.
  if (which >= 0 && pools[which].z > 0.) cover *= smoothstep(-8., 1., page.y - pools[which].x - pools[which].y);
  if (cover > 0.) { c = over(encode(wet(p, v, page, quiet)), cover, c); a = max(a, cover); }
  color = vec4(c, a);
}`

/** Lights the blood on the graphics card. Returns nothing without WebGL 2. */
function lamp(canvas) {
  const gl = canvas.getContext('webgl2', { premultipliedAlpha: true, antialias: false, depth: false, powerPreference: 'low-power' })
  if (!gl) return
  const program = gl.createProgram()
  for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(kind)
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    gl.attachShader(program, shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || 'the light is broken')
  gl.useProgram(program)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
  gl.enableVertexAttribArray(0)
  gl.vertexAttribPointer(gl.getAttribLocation(program, 'at'), 2, gl.FLOAT, false, 0, 0)
  const names = ['flow', 'still', 'waves']
  const at = Object.fromEntries([...names, 'grid', 'view', 'cell', 'from', 'sharp', 'now', 'pools'].map(name => [name, gl.getUniformLocation(program, name)]))
  const sizes = names.map((name, unit) => {
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture())
    for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, key, value)
    gl.uniform1i(at[name], unit)
    return ''
  })
  return {
    /** Uploads one of the three maps: two numbers per point. */
    load(name, data, w, h) {
      const unit = names.indexOf(name)
      gl.activeTexture(gl.TEXTURE0 + unit)
      if (sizes[unit] === `${w} ${h}`) return gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RG, gl.FLOAT, data)
      sizes[unit] = `${w} ${h}`
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG16F, w, h, 0, gl.RG, gl.FLOAT, data)
    },
    draw(view, pools, now) {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.uniform2f(at.grid, view.cols, view.rows)
      gl.uniform2f(at.view, view.width, view.rows * view.cell)
      gl.uniform1f(at.cell, view.cell)
      gl.uniform1f(at.from, view.top)
      gl.uniform1f(at.sharp, view.sharp)
      gl.uniform1f(at.now, now)
      gl.uniform4fv(at.pools, pools)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    },
  }
}

const TEXT = 'h1:not(:has(img)), h2, h3, h4, p, li, summary, label, .scroll, h1 img, .icon, .button, textarea, input, progress, .top a, .chapters, #story, pre code'
const LEDGES = '.quick .cards > div, .systems > div, .tabs ul, blockquote, pre'

/** What the blood has to know about the page: five numbers per box, as `layout` in drip.blood explains. */
function survey(body) {
  const boxes = [], pools = [], range = document.createRange(), home = body.getBoundingClientRect()
  const add = (x, y, w, h, kind) => boxes.push(x - home.left, y - home.top, w, h, kind)
  for (const el of document.querySelectorAll(TEXT)) {
    const whole = el.getBoundingClientRect()
    if (!whole.width || !whole.height || whole.right < 0 || el.checkVisibility?.() === false) continue
    let { left, right, top, bottom } = whole
    // The text itself is often much narrower than its block.
    if (el.matches('h1, h2, h3, h4, p, li, summary, pre code') && !el.closest('.top')) {
      range.selectNodeContents(el)
      const inner = range.getBoundingClientRect()
      if (!inner.width) continue
      right = Math.min(inner.right, (el.closest('pre, .scroll') ?? document.body).getBoundingClientRect().right)
      if (el.matches('h1, h2, p, pre code')) left = inner.left
    }
    add(left, top, right - left, bottom - top, el.matches('img, .icon') ? 4 : 0)
  }
  for (const el of document.querySelectorAll(LEDGES)) {
    const r = el.getBoundingClientRect()
    if (r.width && r.height) add(r.left, r.top, r.width, r.height, 1)
  }
  for (const el of document.querySelectorAll('.flood, footer')) {
    const r = el.getBoundingClientRect(), floor = parseFloat(getComputedStyle(el, '::before').top)
    add(r.left, r.top + floor, r.width, r.height - floor, 2)
    pools.push(r.top + floor - home.top, r.height - floor)
  }
  // The longest drips of the wordmark let go of drops.
  const mark = document.querySelector('.hero h1 img')?.getBoundingClientRect()
  if (mark?.width) for (const [x, y] of [[.028, .95], [.325, .885], [.519, .82], [.798, .93], [.929, .78]]) add(mark.left + mark.width * x, mark.top + mark.height * y, 3.2 + mark.width / 700, 0, 3)
  return { boxes: new Float32Array(boxes), pools, width: home.width, height: home.height }
}

async function bleed(home) {
  const wasm = (await WebAssembly.instantiateStreaming(fetch(new URL('drip.wasm', root)), {})).instance.exports
  wasm.__wasm_call_ctors?.()
  const canvas = document.createElement('canvas')
  // Without WebGL 2, Blood paints the pixels itself.
  const light = lamp(canvas), plain = light ? undefined : canvas.getContext('2d')
  // The browser can take the graphics card away, for example after sleep. Then start over.
  let dead = false
  canvas.addEventListener('webglcontextlost', () => { dead = true; setTimeout(start, 1000) }, { once: true })
  const scene = wasm.llama_blood_drip_new(crypto.getRandomValues(new Uint32Array(1))[0])
  const view = { top: 0, cell: 3, cols: 0, rows: 0, width: 0, sharp: Math.min(devicePixelRatio, 2), most: 300000 }
  // Painting takes longer than lighting, so it gets half the frames.
  const beat = plain ? 30 : 15
  const pools = new Float32Array(8), sheet = WAVES[0] * WAVES[1] * 2
  let page, at = 0, size = 0, clock = 0, frame = 0, before = 0, slow = 0, stale = true
  const waves = wasm.blood_alloc(sheet * 4, 16) >>> 0
  const floats = (where, count) => new Float32Array(wasm.memory.buffer, where, count)

  /** Tells the simulation where everything is. */
  function measure() {
    stale = false
    page = survey(document.body)
    const boxes = wasm.blood_alloc(page.boxes.byteLength || 4, 16) >>> 0
    floats(boxes, page.boxes.length).set(page.boxes)
    if (!wasm.llama_blood_drip_layout(scene, page.width, page.height, boxes, page.boxes.length)) console.warn('The blood cannot find its way')
    wasm.blood_free(boxes, page.boxes.byteLength || 4)
    fit()
  }

  /** Chooses how much to simulate: the screen, and some more above and below, so that scrolling never shows an end. */
  function fit() {
    const spare = Math.max(240, Math.min(420, innerHeight * .4))
    const tall = Math.min(innerHeight + spare * 2, page.height)
    view.width = page.width
    view.cell = [2, 2.5, 3, 4, 5, 6].find(cell => page.width * tall / cell / cell < view.most) ?? 8
    view.cols = Math.ceil(page.width / view.cell)
    view.rows = Math.ceil(tall / view.cell / 16) * 16
    view.spare = spare
    const count = view.cols * view.rows * 2
    if (count !== size) {
      if (at) wasm.blood_free(at, size * 4)
      size = count
      at = wasm.blood_alloc(size * 4, 16) >>> 0
    }
    const [w, h] = light ? [Math.round(page.width * view.sharp), Math.round(view.rows * view.cell * view.sharp)] : [view.cols, view.rows]
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
    canvas.style.height = `${view.rows * view.cell}px`
    move(true)
  }

  /** Moves the canvas along when the page has scrolled far enough. It scrolls with the page in between. */
  function move(must) {
    const step = view.cell * 16, wanted = scrollY - view.spare
    if (!must && Math.abs(wanted - view.top) < view.spare * .5) return false
    view.top = Math.max(0, Math.round(Math.min(wanted, page.height - view.rows * view.cell + step) / step) * step)
    wasm.llama_blood_drip_window(scene, view.top, view.cell, view.cols, view.rows, at, size)
    light?.load('still', floats(at, size), view.cols, view.rows)
    canvas.style.transform = `translateY(${view.top}px)`
    return true
  }

  function draw(dt, steps) {
    if (plain) {
      wasm.llama_blood_drip_paint(scene, dt, steps, at, size * 2)
      return plain.putImageData(new ImageData(new Uint8ClampedArray(wasm.memory.buffer, at, size * 2), view.cols, view.rows), 0, 0)
    }
    wasm.llama_blood_drip_frame(scene, dt, steps, at, size)
    clock += dt * steps
    light.load('flow', floats(at, size), view.cols, view.rows)
    const px = wasm.llama_blood_drip_waves(scene, waves, sheet)
    if (px) light.load('waves', floats(waves, sheet), ...WAVES)
    pools.fill(0)
    for (let i = 0; i < 4; i += 2) if (page.pools[i + 1]) pools.set([page.pools[i], page.pools[i + 1], page.pools[i] + page.pools[i + 1] < page.height - 8 ? 1 : 0, px], i * 2)
    light.draw(view, pools, clock)
  }

  function loop(now) {
    frame = 0
    if (dead) return
    if (document.hidden) { before = 0; return }
    if (stale) measure()
    const moved = move(false)
    if (calm.matches) { before = 0; return draw(0, 0) }
    frame = requestAnimationFrame(loop)
    if (now - before < beat && !moved) return
    // On a slow computer, draw fewer pixels, and without a graphics card, also simulate fewer cells.
    slow = before && now - before > beat * 2.3 && now - before < 1000 ? slow + 1 : Math.max(0, slow - .5)
    if (slow > 12 && view.sharp > .4) { view.sharp *= .7; if (plain) view.most *= .6; slow = 0; fit() }
    draw(before ? Math.min((now - before) / 1000, 1 / 20) : 0, 1)
    before = now
  }
  const wake = () => { frame ||= requestAnimationFrame(loop) }

  measure()
  if (!calm.matches && scrollY < 200) wasm.llama_blood_drip_pour(scene)
  draw(1 / 30, calm.matches ? 60 : 1)
  home.replaceChildren(canvas)
  const change = () => { stale = true; wake() }
  new ResizeObserver(change).observe(document.body)
  document.fonts.ready.then(change)
  addEventListener('change', change)
  addEventListener('resize', change)
  addEventListener('scroll', wake, { passive: true })
  document.addEventListener('visibilitychange', wake)
  calm.addEventListener('change', wake)
  wake()
  const hero = document.querySelector('.hero')
  if (hero) fling(hero, (x, y, dx, dy, count) => { wasm.llama_blood_drip_splat(scene, x, y, dx, dy, count); wake() })
}

/** The pointer flings blood by the distance it travels, so holding still makes no puddle. */
function fling(hero, throw_) {
  let last, gone = 0
  hero.addEventListener('pointermove', event => {
    const x = event.pageX, y = event.pageY
    if (last && !calm.matches) {
      const dx = x - last.x, dy = y - last.y
      gone += Math.hypot(dx, dy)
      if (gone > 100) { gone = 0; throw_(x, y, dx * .8, dy * .8, 3) }
    }
    last = { x, y }
  })
  hero.addEventListener('pointerleave', () => { last = undefined })
  hero.addEventListener('pointerdown', event => throw_(event.pageX, event.pageY, 0, 0, 16))
}

const home = document.querySelector('.blood')
function start() {
  bleed(home).catch(error => {
    console.warn('No blood today:', error)
    // Show the drawing for browsers without JavaScript.
    for (const el of document.querySelectorAll('.blood noscript, .start > noscript')) el.outerHTML = el.textContent
  })
}
if (home) start()
