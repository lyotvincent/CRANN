import { useEffect, useRef, useState, type ComponentProps } from 'react'
import Plot from 'react-plotly.js'
import type { Data } from 'plotly.js'
import type { MarkersMeans } from '../api'

const chartLabels = {
  heatmap: 'Heatmap',
  scores: 'Gene scores',
  volcano: 'Volcano plot',
  means: 'Mean expression',
}
export type MarkerChart = keyof typeof chartLabels

export function MarkerChartPicker({ value, charts, onChange }: {
  value: MarkerChart | undefined
  charts: MarkerChart[]
  onChange: (chart: MarkerChart) => void
}) {
  if (charts.length < 2) return null
  return <div className="ann-tabs marker-chart-picker" role="group" aria-label="Gene visualization">
    {charts.map(chart => <button key={chart} type="button" aria-pressed={value === chart}
      className={value === chart ? 'active' : undefined}
      onClick={() => onChange(chart)}>{chartLabels[chart]}</button>)}
  </div>
}

export function MarkerPlot({ layout, ...props }: ComponentProps<typeof Plot>) {
  const frame = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState<{ width: number; height: number }>()
  useEffect(() => {
    const element = frame.current
    if (!element) return
    const measure = () => {
      const { clientWidth: width, clientHeight: height } = element
      if (width && height) {
        setSize(current => current?.width === width && current.height === height ? current : { width, height })
      }
    }
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    measure()
    return () => observer.disconnect()
  }, [])

  return <div ref={frame} className="marker-plot-frame">
    {size && <Plot {...props} layout={{ ...layout, ...size, autosize: false }} />}
  </div>
}

export function MarkerMeanExpression({ means, datasetId }: { means: MarkersMeans; datasetId?: string }) {
  const labels = means.genes.slice(0, 15)
  const data: Data[] = [
    { type: 'bar', name: 'Selected', x: labels, y: means.selected.slice(0, 15), marker: { color: '#c45c26' } },
    { type: 'bar', name: 'Background', x: labels, y: means.background.slice(0, 15), marker: { color: '#8aa39e' } },
  ]
  return <div className="sm-markers-card">
    <h3>Mean expression</h3>
    <p className="muted viz-hint">Selected vs background (top {labels.length})</p>
    <MarkerPlot data={data}
      layout={{
        autosize: true,
        margin: { l: 48, r: 16, t: 16, b: 80 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { family: 'Arial, sans-serif', color: '#1c2b2a', size: 11 },
        barmode: 'group',
        legend: { orientation: 'h', y: 1.12 },
        xaxis: { tickangle: -40, tickfont: { size: 10 } },
        yaxis: { title: { text: 'mean log-norm' } },
      }}
      config={{ displayModeBar: true, responsive: true, displaylogo: false,
        toImageButtonOptions: { format: 'svg', filename: datasetId ? 'CRANN-mean-expression-' + datasetId : 'CRANN-mean-expression' } }}
    />
  </div>
}
