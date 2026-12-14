import { useCallback, useLayoutEffect, useState } from 'react'

export function useUmapPlotSize() {
  const [frame, setFrame] = useState<HTMLDivElement | null>(null)
  const [size, setSize] = useState<{ width: number; height: number }>()
  const ref = useCallback((element: HTMLDivElement | null) => setFrame(element), [])

  useLayoutEffect(() => {
    if (!frame) return
    let pending = 0
    const measure = () => {
      const { clientWidth: width, clientHeight: height } = frame
      if (!width || !height || !frame.getClientRects().length) return
      setSize(previous => previous?.width === width && previous.height === height ? previous : { width, height })
    }
    const schedule = () => {
      cancelAnimationFrame(pending)
      pending = requestAnimationFrame(measure)
    }
    const observer = new ResizeObserver(schedule)
    observer.observe(frame)
    window.addEventListener('pageshow', schedule)
    schedule()
    return () => {
      cancelAnimationFrame(pending)
      observer.disconnect()
      window.removeEventListener('pageshow', schedule)
    }
  }, [frame])

  return { ref, size, layoutRevision: size ? `${size.width}:${size.height}` : '' }
}
