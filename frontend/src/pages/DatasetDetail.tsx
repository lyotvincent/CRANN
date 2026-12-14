import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import Plot from 'react-plotly.js'
import { fetchDataset, fetchUmap, formatBytes, formatNumber } from '../api'
import type { DatasetMeta, UmapPayload } from '../api'

const UMAP_COLORS = ['#1f6f6a', '#c45c26', '#3d6bb3', '#8a5a2b', '#6b3d9a', '#2d7a3e', '#a33d5c', '#4a6a7a', '#729b59', '#d09f4c', '#6a88be', '#ad6d92']

function DistributionBars({
  title,
  items,
}: {
  title: string
  items: { label: string; count: number }[]
}) {
  const top = items.filter((d) => d.label !== '__other__').slice(0, 15)
  const max = Math.max(...top.map((d) => d.count), 1)
  return (
    <div className="dist-panel">
      <h3>{title}</h3>
      <ul className="dist-bars">
        {top.map((item) => (
          <li key={item.label}>
            <span className="dist-label" title={item.label}>
              {item.label}
            </span>
            <span className="dist-track">
              <span className="dist-fill" style={{ width: `${(item.count / max) * 100}%` }} />
            </span>
            <span className="dist-count">{formatNumber(item.count)}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

export default function DatasetDetail() {
  const { id = '' } = useParams()
  const [meta, setMeta] = useState<DatasetMeta | null>(null)
  const [umap, setUmap] = useState<UmapPayload | null>(null)
  const [distribution,setDistribution]=useState('cell_type')
  const [color, setColor] = useState<string>('')
  const [error, setError] = useState<string | null>(null)
  const [umapLoading, setUmapLoading] = useState(false)
  const [umapError, setUmapError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [umapAttempt, setUmapAttempt] = useState(0)

  useEffect(() => {
    let cancelled = false
    setMeta(null)
    setUmap(null)
    setError(null)
    setUmapError('')
    fetchDataset(id)
      .then((data) => {
        if (cancelled) return
        setMeta(data)
        const initial = data.color_fields[0] || ''
        setColor(initial)
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message)
      })
    return () => {
      cancelled = true
    }
  }, [id, attempt])

  useEffect(() => {
    if (!meta?.has_umap) return
    let cancelled = false
    setUmapLoading(true)
    setUmapError('')
    fetchUmap(id, color || undefined)
      .then((data) => {
        if (!cancelled) setUmap(data)
      })
      .catch((err: Error) => {
        if (!cancelled) setUmapError(err.message)
      })
      .finally(() => {
        if (!cancelled) setUmapLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [id, meta, color, umapAttempt])

  const plotData = useMemo(() => {
    if (!umap) return []
    const labels = umap.colors || []
    const allLabels = Array.from(new Set(labels))
    const shown = new Set(allLabels.slice(0, 39))
    const groups = labels.map((label) => allLabels.length > 40 && !shown.has(label) ? 'Other annotations' : label)
    const unique = Array.from(new Set(groups))
    if (!labels.length) {
      return [
        {
          type: 'scattergl' as const,
          mode: 'markers' as const,
          x: umap.umap_1,
          y: umap.umap_2,
          marker: { size: 3, opacity: 0.55, color: '#1f6f6a' },
          hoverinfo: 'skip' as const,
        },
      ]
    }
    return unique.map((label, index) => {
      const xs: number[] = []
      const ys: number[] = []
      for (let i = 0; i < labels.length; i++) {
        if (groups[i] === label) {
          xs.push(umap.umap_1[i])
          ys.push(umap.umap_2[i])
        }
      }
      return {
        type: 'scattergl' as const,
        mode: 'markers' as const,
        name: label,
        x: xs,
        y: ys,
        marker: { size: 3, opacity: 0.65, color: UMAP_COLORS[index % UMAP_COLORS.length] },
        hoverinfo: 'name' as const,
      }
    })
  }, [umap])

  const distributionNames:Record<string,string>={cell_type:'Cell type',tissue:'Tissue',assay:'Assay',disease:'Disease annotation'}
  const distributionFields=Object.keys(distributionNames).filter(field=>meta?.distributions[field]?.length)
  const activeDistribution=distributionFields.includes(distribution)?distribution:distributionFields[0]
  if (error && !meta) {
    return (
      <section className="page">
        <p className="error-banner" role="alert">{error}</p>
        <button className="action-secondary" onClick={() => setAttempt((n) => n + 1)}>Try again</button>{' '}
        <Link to="/atlases">Back to datasets</Link>
      </section>
    )
  }

  if (!meta) {
    return (
      <section className="page">
        <p className="muted">Loading dataset…</p>
      </section>
    )
  }

  return (
    <section className="page detail-page">
      <Link to="/atlases" className="back-link">
        ← Datasets
      </Link>
      <header className="detail-header">
        <h1>{meta.title}</h1>
        <p className="meta-line">
          <span>{meta.organism || 'Unknown organism'}</span>
          <span className="dot">·</span>
          <span>{meta.file}</span>
          <span className="dot">·</span>
          <span>{formatBytes(meta.size_bytes)}</span>
        </p>
        {meta.citation && <details className="citation"><summary>Source & citation</summary><p>{meta.citation}</p><div className="action-row">{Array.from(new Set(meta.citation.match(/https?:\/\/[^\s]+/g) || [])).map((url, i) => <a key={url} className="text-link" href={url} target="_blank" rel="noreferrer">Source {i + 1} ↗</a>)}</div></details>}
        <div className="action-row">{meta.search_compatible!==false?<Link className="action-secondary" to={`/search/results?dataset=${encodeURIComponent(id)}`}>Search this atlas →</Link>:<span className="ann-footnote">Archived data · not compatible with the active reference gene panel</span>}<Link className="text-link" to="/guide#browse">How to explore an atlas</Link></div>
      </header>

      <dl className="stat-row detail-stats">
        <div>
          <dt>Cells</dt>
          <dd>{formatNumber(meta.n_cells)}</dd>
        </div>
        <div>
          <dt>Genes</dt>
          <dd>{formatNumber(meta.n_genes)}</dd>
        </div>
        <div>
          <dt>Variable genes</dt>
          <dd>{formatNumber(meta.n_hvg)}</dd>
        </div>
        <div>
          <dt>UMAP sample</dt>
          <dd>{formatNumber(meta.umap_n)}</dd>
        </div>
      </dl>

      <div className="detail-grid">
        <div className="panel umap-panel">
          <div className="panel-head">
            <h2>UMAP</h2>
            {meta.color_fields.length > 0 && (
              <label className="color-select">
                Color by
                <select value={color} onChange={(e) => setColor(e.target.value)}>
                  {meta.color_fields.map((field) => (
                    <option key={field} value={field}>
                      {field}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </div>
          {!meta.has_umap && <p className="muted">No UMAP embedding in this catalog entry.</p>}
          {umapError && <div className="error-banner" role="alert">Could not load the embedding: {umapError} <button className="btn-text" onClick={() => setUmapAttempt((n) => n + 1)}>Retry</button></div>}
          {meta.has_umap && umapLoading && <p className="muted">Loading embedding…</p>}
          {meta.has_umap && umap && !umapLoading && !umapError && (
            <Plot
              data={plotData}
              layout={{
                autosize: true,
                height: 480,
                margin: { l: 40, r: 20, t: 20, b: 40 },
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(245,248,247,0.55)',
                font: { family: 'Arial, sans-serif', color: '#1c2b2a', size: 11 },
                showlegend: false,
                xaxis: { title: { text: 'UMAP 1' }, zeroline: false, gridcolor: 'rgba(28,43,42,0.08)' },
                yaxis: { title: { text: 'UMAP 2' }, zeroline: false, gridcolor: 'rgba(28,43,42,0.08)' },
                legend: { orientation: 'v', x: 1.02, y: 1, font: { size: 10 } },
              }}
              config={{ displayModeBar: false, responsive: true }}
              style={{ width: '100%', height: 480 }}
              useResizeHandler
            />
          )}
          {umap && !umapLoading && !umapError && plotData.some((trace) => 'name' in trace) && <details className="umap-legend"><summary>View annotation legend ({plotData.length})</summary><ul>{plotData.map((trace, i) => 'name' in trace && <li key={i}><span style={{ background: trace.marker.color }} aria-hidden="true" />{trace.name}</li>)}</ul></details>}
          {umap && !umapError && <p className="muted plot-caption">Showing {formatNumber(umap.n)} sampled cells out of {formatNumber(meta.n_cells)}. Zoom or pan to explore; this view is a sample of the full atlas.</p>}
        </div>

        <div className="panel side-panels annotation-summary"><h2>Annotation summary</h2>{activeDistribution?<><label>Show annotation<select value={activeDistribution} onChange={e=>setDistribution(e.target.value)}>{distributionFields.map(field=><option key={field} value={field}>{distributionNames[field]}</option>)}</select></label><DistributionBars title={distributionNames[activeDistribution]} items={meta.distributions[activeDistribution]}/><p className="ann-footnote">Top 15 categories from the catalog summary; counts describe the full atlas, not just the displayed UMAP sample.</p></>:<p className="muted">No annotation summaries are available.</p>}</div>
      </div>
      <details className="panel preprocess-panel compact-details"><summary>Processing & quality</summary>
        <p className="muted">Review the preprocessing settings and quality-control summaries recorded for this dataset.</p>
        {Object.keys(meta.preprocess || {}).length ? <dl className="processing-grid">{Object.entries(meta.preprocess).map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{typeof value === 'object' ? JSON.stringify(value) : String(value)}</dd></div>)}</dl> : <p className="muted">No preprocessing metadata is available.</p>}
        {Object.keys(meta.qc).length > 0 && (
          <>
            <h3>QC summary</h3>
            <div className="table-scroll"><table className="qc-table"><thead><tr><th>Metric</th><th>Median</th><th>Mean</th><th>5th percentile</th><th>95th percentile</th></tr></thead><tbody>{Object.entries(meta.qc).map(([key, v]) => <tr key={key}><th scope="row">{key.replaceAll('_', ' ')}</th>{[v.median, v.mean, v.p05, v.p95].map((n, i) => <td key={i}>{Number.isFinite(n) ? n.toLocaleString('en-US', { maximumFractionDigits: 2 }) : '—'}</td>)}</tr>)}</tbody></table></div>
          </>
        )}
        <details className="technical-details"><summary>View original metadata</summary><pre>{JSON.stringify({ preprocess: meta.preprocess, qc: meta.qc }, null, 2)}</pre></details>
      </details>
    </section>
  )
}




