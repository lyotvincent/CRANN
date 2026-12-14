import { useEffect, useRef, useState } from 'react'

export const MARKER_HEATMAP_GENE_LIMIT = 40

export function markerHeatmapHeight(width: number, columns: number, rows: number, margins: { l: number; r: number; t: number; b: number }) {
  const plotWidth = Math.max(1, width - margins.l - margins.r)
  return Math.max(170, Math.min(980, Math.ceil(plotWidth * rows / Math.max(columns, 1)) + margins.t + margins.b))
}

export function useMarkerHeatmapSize(columns: number, rows: number, margins: { l: number; r: number; t: number; b: number }) {
  const frame = useRef<HTMLDivElement>(null)
  const [bounds, setBounds] = useState<{ width: number; height: number | null }>({ width: 600, height: null })
  useEffect(() => {
    const element = frame.current
    if (!element) return
    const resize = () => {
      if (!element.clientWidth) return
      const width = element.clientWidth
      const height = getComputedStyle(element).getPropertyValue('--marker-heatmap-fit').trim() === '1'
        ? Math.max(1, element.clientHeight)
        : null
      setBounds(current => current.width === width && current.height === height ? current : { width, height })
    }
    const observer = new ResizeObserver(resize)
    observer.observe(element)
    resize()
    return () => observer.disconnect()
  }, [columns, rows])
  const { width } = bounds
  const height = Math.min(bounds.height ?? Infinity, markerHeatmapHeight(width, columns, rows, margins))
  const cell = Math.min(
    Math.max(1, width - margins.l - margins.r) / Math.max(columns, 1),
    Math.max(1, height - margins.t - margins.b) / Math.max(rows, 1),
  )
  const stride = Math.max(1, Math.ceil(12 / cell))
  const ticks = Array.from({ length: Math.ceil(rows / stride) }, (_, index) => index * stride)
  return { frame, height, ticks }
}
