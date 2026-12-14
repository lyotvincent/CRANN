import { useUmapPlotSize } from './useUmapPlotSize'
import { useMemo } from 'react'
import Plot from 'react-plotly.js'
import { formatNumber } from '../api'
import { cellTypeTint, distinctCellTypeTints, umapPointSize, umapViewerLayout } from './umapViewerLayout'

export type SourceComparison = {
  title: string
  x: number[]
  y: number[]
  ids?: number[]
  cellIds?: string[]
  labels?: string[] | null
  selected: number[]
}

export default function SourceComparisonUmap({ source, id, hidden }: { source: SourceComparison; id: string; hidden: boolean }) {
  const { ref: plotFrame, size: plotSize, layoutRevision } = useUmapPlotSize()
  const points = useMemo(() => {
    const selected = new Set(source.selected)
    const indices: number[] = []
    for (let index = 0; index < source.x.length; index++) {
      if (selected.has(source.ids?.[index] ?? index)) indices.push(index)
    }
    return indices
  }, [source.ids, source.selected, source.x])
  const colors = useMemo(() => {
    if (!source.labels) return '#217b70'
    if (!source.cellIds) return source.labels.map(cellTypeTint)
    const counts = new Map<string, number>()
    for (const label of source.labels) counts.set(label, (counts.get(label) ?? 0) + 1)
    const tints = distinctCellTypeTints([...counts].sort((a, b) => b[1] - a[1]).map(([label]) => label))
    return source.labels.map(label => tints.get(label) ?? cellTypeTint(null))
  }, [source.labels, source.cellIds])
  const size = umapPointSize(source.x.length)
  return <section id={id} hidden={hidden} className="umap-compare-panel" aria-label="Source UMAP comparison">
    <h5 className="umap-compare-caption">Source · {source.title}<small>{formatNumber(points.length)} query cells</small></h5>
    <div ref={plotFrame} className="atlas-compare-map umap-measured-frame">
      {plotSize && <Plot data={[
        {
          type: 'scattergl', mode: 'markers', x: source.x, y: source.y,
          marker: { color: colors, size, opacity: 1 }, hoverinfo: 'skip', showlegend: false,
        },
        {
          type: 'scattergl', mode: 'markers', x: points.map(index => source.x[index]), y: points.map(index => source.y[index]),
          text: points.map(index => source.labels?.[index] || 'Query cell'),
          marker: { color: '#56c9ee', size: size + 4, opacity: 1, line: { color: '#14282b', width: 1.2 } },
          hovertemplate: '%{text}<extra></extra>', showlegend: false,
        },
      ]} layout={{ ...umapViewerLayout, ...plotSize, autosize: false, dragmode: 'pan', hovermode: 'closest', uirevision: `${source.title}:${layoutRevision}` }}
        config={{ responsive: false, scrollZoom: true, displayModeBar: false }}
        style={{ width: '100%', height: '100%' }} />}
    </div>
  </section>
}
