import { useEffect, useRef, type PointerEvent } from 'react'

type Axis = { range: [number, number]; _offset: number; _length: number; p2d: (pixel: number) => number }
export type UmapPlot = HTMLElement & { _fullLayout?: { xaxis?: Axis; yaxis?: Axis } }
type Pixel = [number, number]

export default function UmapLasso({ plot, onSelect }: {
  plot: { current: UmapPlot | null }
  onSelect: (polygon: { x: number[]; y: number[] }) => void
}) {
  const outline = useRef<SVGPolygonElement>(null)
  const stroke = useRef<{ id: number; points: Pixel[]; axes: [Axis, Axis] } | null>(null)

  const surface = useRef<SVGSVGElement>(null)
  useEffect(() => {
    const element = surface.current
    if (!element) return
    function zoom(event: WheelEvent) {
      const dragger = plot.current?.querySelector('.nsewdrag')
      if (!dragger) return
      event.preventDefault()
      event.stopPropagation()
      if (stroke.current) return
      dragger.dispatchEvent(new WheelEvent('wheel', {
        bubbles: true, cancelable: true,
        clientX: event.clientX, clientY: event.clientY,
        deltaX: event.deltaX, deltaY: event.deltaY, deltaMode: event.deltaMode,
        ctrlKey: event.ctrlKey, shiftKey: event.shiftKey,
      }))
    }
    element.addEventListener('wheel', zoom, { passive: false })
    return () => element.removeEventListener('wheel', zoom)
  }, [plot])

  function append(event: PointerEvent<SVGSVGElement>) {
    const current = stroke.current
    const chart = plot.current
    if (!current || current.id !== event.pointerId || !chart) return
    const bounds = chart.getBoundingClientRect()
    const [xAxis, yAxis] = current.axes
    const x = ((event.clientX - bounds.left) * chart.clientWidth / bounds.width) - xAxis._offset
    const y = ((event.clientY - bounds.top) * chart.clientHeight / bounds.height) - yAxis._offset
    const point: Pixel = [
      Math.max(0, Math.min(x, xAxis._length)) + xAxis._offset,
      Math.max(0, Math.min(y, yAxis._length)) + yAxis._offset,
    ]
    const last = current.points.at(-1)
    if (!last || Math.hypot(point[0] - last[0], point[1] - last[1]) >= 2) {
      current.points.push(point)
      outline.current?.setAttribute('points', current.points.map(p => p.join(',')).join(' '))
    }
  }

  function reset() {
    stroke.current = null
    outline.current?.removeAttribute('points')
  }

  return <svg ref={surface} className="workspace-umap-lasso" aria-label="Draw a lasso around cells"
    onPointerDown={event => {
      if (event.button !== 0 || stroke.current) return
      const { xaxis, yaxis } = plot.current?._fullLayout || {}
      if (!xaxis?.p2d || !yaxis?.p2d) return
      event.preventDefault()
      event.currentTarget.setPointerCapture(event.pointerId)
      stroke.current = { id: event.pointerId, points: [], axes: [xaxis, yaxis] }
      append(event)
    }}
    onPointerMove={append}
    onPointerUp={event => {
      const current = stroke.current
      if (!current || current.id !== event.pointerId) return
      append(event)
      reset()
      if (current.points.length < 3) return
      const [xAxis, yAxis] = current.axes
      const x = current.points.map(point => xAxis.p2d(point[0] - xAxis._offset))
      const y = current.points.map(point => yAxis.p2d(point[1] - yAxis._offset))
      if (x.every(Number.isFinite) && y.every(Number.isFinite)) onSelect({ x, y })
    }}
    onPointerCancel={reset} onLostPointerCapture={reset}>
    <rect width="100%" height="100%" fill="transparent" />
    <polygon ref={outline} />
  </svg>
}
