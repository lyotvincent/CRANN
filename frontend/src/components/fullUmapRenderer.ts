import type { FullUmapWeb } from '../api'

export type ViewBounds = { left: number; right: number; bottom: number; top: number }
export type UmapBuffers = { points: ArrayBuffer; types: ArrayBuffer; datasets: ArrayBuffer }

export async function loadUmapBuffer(url: string, expectedBytes: number, signal: AbortSignal, progress: (bytes: number) => void) {
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error(`Could not load UMAP coordinates (${response.status}).`)
  const reader = response.body?.getReader()
  if (!reader) {
    const buffer = await response.arrayBuffer()
    if (buffer.byteLength !== expectedBytes) throw new Error('Incomplete UMAP coordinates. Reload the view.')
    progress(buffer.byteLength)
    return buffer
  }
  const data = new Uint8Array(expectedBytes)
  let length = 0
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      if (length + value.byteLength > expectedBytes) {
        await reader.cancel()
        throw new Error('Unexpected UMAP buffer size. Reload the view.')
      }
      data.set(value, length)
      length += value.byteLength
      progress(length)
    }
  } finally {
    reader.releaseLock()
  }
  if (length !== expectedBytes) throw new Error('Incomplete UMAP coordinates. Reload the view.')
  return data.buffer
}

export function createUmapRenderer(canvas: HTMLCanvasElement, data: UmapBuffers, meta: FullUmapWeb,
  onView: (bounds: ViewBounds) => void, onError: (message: string) => void) {
  const n = meta.n_cells
  if (data.points.byteLength !== n * 8 || data.types.byteLength !== n * 2 || data.datasets.byteLength !== n) throw new Error('Incomplete UMAP coordinates. Reload the view.')
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' })
  if (!gl) throw new Error('This view requires WebGL 2. Enable hardware acceleration or open it in another browser.')
  function shader(kind: number, source: string) {
    const value = gl!.createShader(kind)!
    gl!.shaderSource(value, source); gl!.compileShader(value)
    if (!gl!.getShaderParameter(value, gl!.COMPILE_STATUS)) { const message = gl!.getShaderInfoLog(value); gl!.deleteShader(value); throw new Error(`UMAP shader error: ${message}`) }
    return value
  }
  const vertex = shader(gl.VERTEX_SHADER, `#version 300 es
    precision highp float;
    layout(location=0) in vec2 a_position;
    layout(location=1) in float a_type;
    layout(location=2) in float a_dataset;
    uniform vec2 u_center, u_half;
    uniform float u_size;
    uniform int u_mode;
    uniform sampler2D u_palette, u_visibility;
    out vec4 v_color;
    void main() {
      int t=int(a_type), d=int(a_dataset);
      bool visible=texelFetch(u_visibility,ivec2(t,0),0).r>0.5 && texelFetch(u_visibility,ivec2(d,1),0).r>0.5;
      gl_Position=visible ? vec4((a_position-u_center)/u_half,0.,1.) : vec4(3.,3.,0.,1.);
      gl_PointSize=u_size;
      v_color=texelFetch(u_palette,ivec2(u_mode==0?t:d,u_mode),0);
    }`)
  const fragment = shader(gl.FRAGMENT_SHADER, `#version 300 es
    precision highp float;
    in vec4 v_color;
    out vec4 outColor;
    void main() { if(distance(gl_PointCoord,vec2(.5))>.5) discard; outColor=vec4(v_color.rgb,.62); }`)
  const program = gl.createProgram()!; gl.attachShader(program, vertex); gl.attachShader(program, fragment); gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`UMAP program error: ${gl.getProgramInfoLog(program)}`)
  gl.useProgram(program)
  const vao = gl.createVertexArray()!; gl.bindVertexArray(vao)
  const buffers: WebGLBuffer[] = []
  function attribute(location: number, value: ArrayBufferView, components: number, kind: number) {
    const buffer = gl!.createBuffer()!; buffers.push(buffer); gl!.bindBuffer(gl!.ARRAY_BUFFER, buffer)
    gl!.bufferData(gl!.ARRAY_BUFFER, value, gl!.STATIC_DRAW); gl!.enableVertexAttribArray(location); gl!.vertexAttribPointer(location, components, kind, false, 0, 0)
  }
  attribute(0, new Float32Array(data.points), 2, gl.FLOAT)
  attribute(1, new Uint16Array(data.types), 1, gl.UNSIGNED_SHORT)
  attribute(2, new Uint8Array(data.datasets), 1, gl.UNSIGNED_BYTE)
  const width = Math.max(meta.types.length, meta.datasets.length)
  const palette = new Uint8Array(width * 2 * 4); const visible = new Uint8Array(width * 2 * 4).fill(255)
  for (const [row, labels] of [meta.types, meta.datasets].entries()) for (const label of labels) {
    const offset = (row * width + label.id) * 4
    const color = label.color.replace('#', '')
    palette[offset] = parseInt(color.slice(0, 2), 16); palette[offset + 1] = parseInt(color.slice(2, 4), 16); palette[offset + 2] = parseInt(color.slice(4, 6), 16); palette[offset + 3] = 255
  }
  function texture(unit: number, bytes: Uint8Array) {
    const value = gl!.createTexture()!; gl!.activeTexture(gl!.TEXTURE0 + unit); gl!.bindTexture(gl!.TEXTURE_2D, value)
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MIN_FILTER, gl!.NEAREST); gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MAG_FILTER, gl!.NEAREST)
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE); gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE)
    gl!.texImage2D(gl!.TEXTURE_2D, 0, gl!.RGBA, width, 2, 0, gl!.RGBA, gl!.UNSIGNED_BYTE, bytes)
    return value
  }
  const colors = texture(0, palette); const visibility = texture(1, visible)
  gl.uniform1i(gl.getUniformLocation(program, 'u_palette'), 0); gl.uniform1i(gl.getUniformLocation(program, 'u_visibility'), 1)
  const centerLocation = gl.getUniformLocation(program, 'u_center'), halfLocation = gl.getUniformLocation(program, 'u_half'), sizeLocation = gl.getUniformLocation(program, 'u_size'), modeLocation = gl.getUniformLocation(program, 'u_mode')
  const [xmin, xmax, ymin, ymax] = meta.bounds
  let cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2, zoom = 1, mode = 0, frame = 0, disposed = false
  function half() {
    const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight)
    const x = Math.max((xmax - xmin) / 2, (ymax - ymin) / 2 * aspect) * 1.055 / zoom
    return [x, x / aspect]
  }
  function draw() {
    frame = 0; if (disposed || gl!.isContextLost()) return
    const ratio = Math.min(window.devicePixelRatio || 1, 2)
    const w = Math.max(1, Math.round(canvas.clientWidth * ratio)), h = Math.max(1, Math.round(canvas.clientHeight * ratio))
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h }
    const [hx, hy] = half()
    gl!.viewport(0, 0, w, h); gl!.clearColor(1, 1, 1, 1); gl!.clear(gl!.COLOR_BUFFER_BIT)
    gl!.useProgram(program); gl!.bindVertexArray(vao); gl!.enable(gl!.BLEND); gl!.blendFunc(gl!.SRC_ALPHA, gl!.ONE_MINUS_SRC_ALPHA)
    gl!.uniform2f(centerLocation, cx, cy); gl!.uniform2f(halfLocation, hx, hy); gl!.uniform1i(modeLocation, mode)
    gl!.uniform1f(sizeLocation, Math.min(4, Math.max(1.1, Math.sqrt(zoom))) * ratio)
    gl!.drawArrays(gl!.POINTS, 0, n)
    onView({ left: cx - hx, right: cx + hx, bottom: cy - hy, top: cy + hy })
  }
  function schedule() { if (!frame && !disposed) frame = requestAnimationFrame(draw) }
  function zoomAt(factor: number, x: number, y: number) {
    const [hx, hy] = half(), nx = x / canvas.clientWidth * 2 - 1, ny = 1 - y / canvas.clientHeight * 2
    const wx = cx + nx * hx, wy = cy + ny * hy
    zoom = Math.min(100, Math.max(.5, zoom * factor))
    const [nextX, nextY] = half(); cx = wx - nx * nextX; cy = wy - ny * nextY; schedule()
  }
  let drag: { id: number; x: number; y: number; cx: number; cy: number } | null = null
  const down = (e: PointerEvent) => { if (e.button !== 0) return; drag = { id: e.pointerId, x: e.clientX, y: e.clientY, cx, cy }; canvas.setPointerCapture(e.pointerId); canvas.style.cursor = 'grabbing' }
  const move = (e: PointerEvent) => { if (!drag || drag.id !== e.pointerId) return; const [hx, hy] = half(); cx = drag.cx - (e.clientX - drag.x) / canvas.clientWidth * 2 * hx; cy = drag.cy + (e.clientY - drag.y) / canvas.clientHeight * 2 * hy; schedule() }
  const up = () => { drag = null; canvas.style.cursor = 'grab' }
  const wheel = (e: WheelEvent) => { e.preventDefault(); const box = canvas.getBoundingClientRect(); zoomAt(Math.exp(-Math.max(-150, Math.min(150, e.deltaY)) * .006), e.clientX - box.left, e.clientY - box.top) }
  const lost = (e: Event) => { e.preventDefault(); onError('The graphics context was interrupted. Reload the view to restore all cells.') }
  canvas.addEventListener('pointerdown', down); canvas.addEventListener('pointermove', move); canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up); canvas.addEventListener('wheel', wheel, { passive: false }); canvas.addEventListener('webglcontextlost', lost)
  const resize = new ResizeObserver(schedule); resize.observe(canvas); schedule()
  return {
    setColor(value: 'cell-types' | 'atlases') { mode = value === 'cell-types' ? 0 : 1; schedule() },
    setVisible(types: Set<number>, datasets: Set<number>) {
      visible.fill(255)
      for (const type of meta.types) visible[type.id * 4] = types.has(type.id) ? 255 : 0
      for (const dataset of meta.datasets) visible[(width + dataset.id) * 4] = datasets.has(dataset.id) ? 255 : 0
      gl!.activeTexture(gl!.TEXTURE1); gl!.bindTexture(gl!.TEXTURE_2D, visibility); gl!.texSubImage2D(gl!.TEXTURE_2D, 0, 0, 0, width, 2, gl!.RGBA, gl!.UNSIGNED_BYTE, visible); schedule()
    },
    dispose() {
      disposed = true; cancelAnimationFrame(frame); resize.disconnect()
      canvas.removeEventListener('pointerdown', down); canvas.removeEventListener('pointermove', move); canvas.removeEventListener('pointerup', up); canvas.removeEventListener('pointercancel', up); canvas.removeEventListener('wheel', wheel); canvas.removeEventListener('webglcontextlost', lost)
      for (const buffer of buffers) gl!.deleteBuffer(buffer)
      gl!.deleteTexture(colors); gl!.deleteTexture(visibility); gl!.deleteVertexArray(vao); gl!.deleteProgram(program); gl!.deleteShader(vertex); gl!.deleteShader(fragment)
    },
  }
}
