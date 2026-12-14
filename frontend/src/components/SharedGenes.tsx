import GeneDownloadMenu from './GeneDownloadMenu'
import GeneCalculationProgress from './GeneCalculationProgress'
import { useState } from 'react'
import { MarkerPlot } from './MarkerCharts'
import type { Data } from 'plotly.js'
import { formatNumber, runSharedGenes, type SearchResult, type SharedGeneResult } from '../api'
import type { SavedQuery } from './SearchResults'

function SharedGenePlot({ result, points }: { result: SharedGeneResult; points: SharedGeneResult['points'] }) {
  const maximum = Math.max(...points.map(point => Math.max(point.query_mean, point.returned_mean)), .1) * 1.08
  const highlighted = points.slice(0, 8)
  const data: Data[] = [
    {
      type: 'scatter', mode: 'markers', x: points.map(point => point.query_mean),
      y: points.map(point => point.returned_mean), text: points.map(point => point.gene),
      marker: { size: 7, color: '#27ae60', opacity: .75 },
      hovertemplate: '%{text}<br>Query %{x:.3f}<br>Returned %{y:.3f}<extra></extra>',
    },
    {
      type: 'scatter', mode: 'text+markers', x: highlighted.map(point => point.query_mean),
      y: highlighted.map(point => point.returned_mean), text: highlighted.map(point => point.gene),
      textposition: 'top right',
      marker: { size: 11, symbol: 'circle-open', color: '#566963' },
      textfont: { size: 11 }, hoverinfo: 'skip',
    },
  ]
  return <MarkerPlot data={data} className="shared-gene-plot"
    layout={{
      margin: { l: 62, r: 18, t: 32, b: 44 },
      title: { text: 'Mean expression of shared DEGs', font: { size: 16 } },
      paper_bgcolor: '#fff', plot_bgcolor: '#fff',
      font: { family: 'Arial, sans-serif', color: '#243d39' }, showlegend: false,
      xaxis: { title: { text: 'Query cells · mean log-normalized expression' }, range: [0, maximum], zeroline: false },
      yaxis: { title: { text: 'Returned cells · mean log-normalized expression' }, range: [0, maximum], zeroline: false, scaleanchor: 'x' },
      shapes: [{ type: 'line', x0: 0, x1: maximum, y0: 0, y1: maximum, line: { color: '#71817d', dash: 'dash', width: 1 }, layer: 'below' }],
      annotations: [{
        xref: 'paper', yref: 'paper', x: .04, y: .96, xanchor: 'left', yanchor: 'top', showarrow: false,
        text: result.pearson_r == null ? 'R² unavailable' : `R² = ${(result.pearson_r ** 2).toFixed(3)}`,
      }],
    }}
    config={{
      responsive: false, displaylogo: false,
      toImageButtonOptions: { format: 'svg', filename: 'CRANN-shared-genes' },
    }}
  />
}

function SharedGeneResults({ result }: { result: SharedGeneResult }) {
  if (!result.points.length) return <p className="muted">No genes were significantly upregulated in both groups.</p>
  const points = [...result.points].sort((a, b) =>
    Math.min(b.query_mean, b.returned_mean) - Math.min(a.query_mean, a.returned_mean))
  return <div className="shared-gene-results">
    <SharedGenePlot result={result} points={points} />
    <section className="sm-markers-card marker-gene-list" aria-labelledby="shared-gene-list-title">
      <div className="marker-gene-list-heading">
        <div>
          <h3 id="shared-gene-list-title">Shared genes</h3>
          <small>{formatNumber(points.length)} genes</small>
        </div>
        <GeneDownloadMenu filename="CRANN-shared-genes" rows={points}
          fields={['id', 'gene', 'query_mean', 'returned_mean']}
          geneName={point => point.gene || point.id} />
      </div>
      <div className="marker-gene-table" tabIndex={0} role="region" aria-label="Scrollable shared gene list">
        <table className="result-table rich" aria-label="Mean log-normalized expression by gene">
          <thead>
            <tr>
              <th scope="col">Rank</th>
              <th scope="col">Gene</th>
              <th scope="col">Query mean</th>
              <th scope="col">Returned mean</th>
            </tr>
          </thead>
          <tbody>
            {points.map((point, index) => <tr key={point.id}>
              <td className="marker-gene-rank">{index + 1}</td>
              <th scope="row">
                <strong>{point.gene || point.id}</strong>
                {point.gene && point.gene !== point.id && <small>{point.id}</small>}
              </th>
              <td>{point.query_mean.toFixed(3)}</td>
              <td>{point.returned_mean.toFixed(3)}</td>
            </tr>)}
          </tbody>
        </table>
      </div>
    </section>
  </div>
}

export default function SharedGenes({ result, groupId, request }: {
  result: SearchResult
  groupId?: number | null
  request: SavedQuery | null
}) {
  const group = result.subgroups?.find(item => item.id === groupId)
  const returned = new Map<string, { title: string; ids: Set<number> }>()
  for (const hit of group?.neighbors ?? result.neighbors) {
    if (!hit.dataset_id) continue
    const pool = returned.get(hit.dataset_id) ?? { title: hit.dataset_title || hit.dataset_id, ids: new Set<number>() }
    pool.ids.add(hit.local_id ?? hit.id)
    returned.set(hit.dataset_id, pool)
  }
  const available = [...returned].filter(([, atlas]) => atlas.ids.size >= 3)
  const [atlasId, setAtlasId] = useState('')
  const [analysis, setAnalysis] = useState<SharedGeneResult | null>(null)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const busy = startedAt !== null
  const [error, setError] = useState('')
  const selected = available.find(([id]) => id === atlasId) ?? available[0]
  const source = result.selection
  const sourceIds = group?.local_ids ?? source?.local_ids ?? []
  const jobId = request?.body.job_id
  const reportIndex = group?.report_index ?? request?.body.query_index
  const privateQuery = typeof jobId === 'string' && typeof reportIndex === 'number'
    && request?.body.kind === 'expression' ? { jobId, index: reportIndex } : undefined
  const queryCount = privateQuery ? (group?.member_cell_ids?.length ?? result.query.member_cell_ids?.length ?? 0) : sourceIds.length
  const unavailable = !source && !privateQuery ? 'This result has no query expression available.'
    : queryCount < 3 ? 'Select at least 3 query cells.'
    : !selected ? 'At least 3 returned cells in one atlas are needed.' : ''

  async function calculate() {
    if (!selected || unavailable || busy) return
    setStartedAt(performance.now())
    setError('')
    setAnalysis(null)
    try {
      const [datasetId, atlas] = selected
      const value = privateQuery
        ? await runSharedGenes({ atlas_id: datasetId }, privateQuery)
        : await runSharedGenes({ query: { dataset_id: source!.dataset_id, local_ids: sourceIds },
          returned: { dataset_id: datasetId, local_ids: [...atlas.ids] } })
      setAnalysis(value)
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error))
    } finally {
      setStartedAt(null)
    }
  }

  return <section className="panel marker-controls shared-gene-panel">
    <h3>Shared upregulated genes</h3>
    <p className="muted">Compare query and returned cells against the same sampled background from the selected reference atlas. The plot shows genes upregulated in both comparisons (FDR &lt; 0.05, log₂ fold change &gt; 0.25).</p>
    <fieldset className="shared-gene-controls" aria-label="Shared gene calculation settings" disabled={busy}>
      <select aria-label="Returned atlas" value={selected?.[0] ?? ''} disabled={!available.length}
        onChange={event => { setAtlasId(event.target.value); setAnalysis(null); setError('') }}>
        {!available.length && <option value="">No eligible atlas</option>}
        {available.map(([id, atlas]) => <option key={id} value={id}>{atlas.title} ({formatNumber(atlas.ids.size)} cells)</option>)}
      </select>
      <button type="button" className="action-primary" onClick={() => void calculate()} disabled={!!unavailable}>
        {busy ? 'Comparing expression…' : 'Find shared genes'}
      </button>
    </fieldset>
    {startedAt !== null && <GeneCalculationProgress label="Shared gene calculation" startedAt={startedAt} />}
    {unavailable && <p className="ann-footnote">{unavailable}</p>}
    {error && <p className="error-banner" role="alert">{error}</p>}
    {analysis && <SharedGeneResults result={analysis} />}
  </section>
}

