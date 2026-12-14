import { useEffect, useState } from 'react'

function estimatedFill(startedAt: number) {
  const elapsed = Math.min(1, (performance.now() - startedAt) / 14_000)
  return 90 * (1 - (1 - elapsed) ** 2)
}

export default function GeneCalculationProgress({ label, startedAt }: { label: string; startedAt: number }) {
  const [fill, setFill] = useState(() => estimatedFill(startedAt))
  useEffect(() => {
    let timer: number | undefined
    function update() {
      const next = estimatedFill(startedAt)
      setFill(next)
      if (next < 90) timer = window.setTimeout(update, 100)
    }
    update()
    return () => window.clearTimeout(timer)
  }, [startedAt])

  return <div className="marker-progress">
    <span role="status">Comparing expression…</span>
    <div className="marker-progress-track" role="progressbar" aria-label={label}>
      <span style={{ width: `${fill}%` }} />
    </div>
  </div>
}
