import { useEffect, useMemo, useRef, useState } from 'react'
import { fetchFullReferenceUmap, formatNumber, type FullReferenceUmapInfo } from '../api'
import { createUmapRenderer, loadUmapBuffer, type ViewBounds } from './fullUmapRenderer'

export default function FullReferenceUmap() {
  const [info, setInfo] = useState<FullReferenceUmapInfo | null>(null)
  const [color, setColor] = useState<'cell-types' | 'atlases'>('cell-types')
  const [error, setError] = useState(''), [attempt, setAttempt] = useState(0)
  const [interactiveRequested, setInteractiveRequested] = useState(false)
  const [loadedPreview, setLoadedPreview] = useState('')
  const [ready, setReady] = useState(false), [bytes, setBytes] = useState(0)
  const [selectedTypes, setTypes] = useState<Set<number>>(new Set()), [selectedDatasets, setDatasets] = useState<Set<number>>(new Set())
  const [query, setQuery] = useState(''), [bounds, setBounds] = useState<ViewBounds | null>(null)
  const canvas = useRef<HTMLCanvasElement>(null), renderer = useRef<ReturnType<typeof createUmapRenderer> | null>(null)
  useEffect(() => {
    let cancelled = false; setError(''); setReady(false); setBytes(0); setInfo(null)
    fetchFullReferenceUmap().then(data => {
      if (cancelled) return
      if (!data.web || data.web.sampled) throw new Error('The full-cell coordinate buffers are not ready.')
      setTypes(new Set(data.web.types.map(label => label.id))); setDatasets(new Set(data.web.datasets.map(label => label.id))); setInfo(data)
    }).catch((e: Error) => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [attempt])
  useEffect(() => {
    if (!interactiveRequested || !info?.web || !canvas.current) return
    const count = info.web.n_cells
    const controller = new AbortController(), sizes = [0, 0, 0]; let last = 0
    const progress = (index: number) => (n: number) => { sizes[index] = n; const now = performance.now(); if (now - last > 100) { last = now; setBytes(sizes.reduce((sum, count) => sum + count, 0)) } }
    Promise.all([
      loadUmapBuffer(info.urls.points, count * 8, controller.signal, progress(0)),
      loadUmapBuffer(info.urls.types, count * 2, controller.signal, progress(1)),
      loadUmapBuffer(info.urls['dataset-codes'], count, controller.signal, progress(2)),
    ]).then(([points, types, datasets]) => {
      if (controller.signal.aborted || !canvas.current) return
      renderer.current = createUmapRenderer(canvas.current, { points, types, datasets }, info.web!, setBounds, setError)
      setBytes(info.web!.bytes); setReady(true)
    }).catch((e: Error) => { if (!controller.signal.aborted) setError(e.message) })
    return () => { controller.abort(); renderer.current?.dispose(); renderer.current = null }
  }, [info, interactiveRequested])
  useEffect(() => { renderer.current?.setColor(color) }, [color, ready])
  useEffect(() => { renderer.current?.setVisible(selectedTypes, selectedDatasets) }, [selectedTypes, selectedDatasets, ready])
  const visible = useMemo(() => {
    if (!info?.web) return 0
    let count = 0
    for (const dataset of selectedDatasets) for (const type of selectedTypes) count += info.web.counts_by_dataset_type[dataset]?.[type] || 0
    return count
  }, [info, selectedTypes, selectedDatasets])
  const previewUrl = info ? `/assets/umap-preview-${info.version}-${color}.webp` : ''
  const showingPreview = !!previewUrl && loadedPreview === previewUrl
  const labels = (color === 'cell-types' ? info?.web?.types : info?.web?.datasets) || []
  const listed = labels.filter(label => label.label.toLowerCase().includes(query.toLowerCase())).sort((a, b) => b.count - a.count)
  const selected = color === 'cell-types' ? selectedTypes : selectedDatasets
  function toggle(id: number) {
    const update = (old: Set<number>) => { const next = new Set(old); if (next.has(id)) next.delete(id); else next.add(id); return next }
    if (color === 'cell-types') setTypes(update); else setDatasets(update)
  }
  return <section className="panel full-reference-umap" aria-label="All-cell reference UMAP">
    <div className="full-umap-heading"><div><p className="section-kicker">{ready ? 'WHOLE REFERENCE' : 'REFERENCE UMAP'}</p><h2>{info && !info.current ? 'Reference UMAP snapshot' : 'All-cell UMAP'}</h2>
      {info && <p className="full-umap-count">{formatNumber(info.n_cells)} cells <span>·</span> {info.n_atlases} atlases <span>·</span> {info.cell_types} cell types</p>}
      {info?.landmark_cells && <p className="ann-footnote">Layout fitted on {formatNumber(info.landmark_cells)} landmark cells, with the remaining cells projected into the same map.</p>}</div>
      <div className="full-umap-colors" role="group" aria-label="Color full UMAP"><button type="button" aria-pressed={color === 'cell-types'} onClick={() => { setColor('cell-types'); setQuery('') }}>Cell type</button><button type="button" aria-pressed={color === 'atlases'} onClick={() => { setColor('atlases'); setQuery('') }}>Dataset</button></div>
    </div>
    {error && <p className="error-banner" role="alert">{error} <button className="btn-text" onClick={() => setAttempt(n => n + 1)}>Reload view</button></p>}
    {!info && !error && <p role="status">Loading the full-reference UMAP…</p>}
    {info && <>
      {!info.current && <p className="notice" role="status">This layout contains {formatNumber(info.n_cells)} cells; the current index contains {formatNumber(info.indexed_cells)}. Atlas coverage changed after this layout was generated.</p>}
      {interactiveRequested && <div className="native-umap-toolbar">
        <p role="status">{ready ? `${formatNumber(visible)} / ${formatNumber(info.n_cells)} cells in this map`
          : `Loading every cell… ${Math.min(100, Math.round(bytes / (info.web?.bytes || 1) * 100))}%`}</p>
      </div>}
      <div className="native-umap-layout"><div className="native-umap-plot">
        {interactiveRequested && <canvas ref={canvas} className="native-umap-canvas" aria-label={`Native UMAP of all ${formatNumber(info.n_cells)} cells; drag to pan, scroll to zoom.`} role="img" />}
        {!ready && previewUrl && <img className="native-umap-preview" key={previewUrl}
          src={previewUrl} alt="Sampled UMAP preview" onLoad={() => setLoadedPreview(previewUrl)}
          onError={event => { event.currentTarget.hidden = true }} />}
        <span className="native-axis-name native-axis-x">UMAP 1</span><span className="native-axis-name native-axis-y">UMAP 2</span>
        {bounds && <><div className="native-ticks-x">{[0, .25, .5, .75, 1].map(t => <span key={t} style={{ left: `${t * 100}%` }}>{(bounds.left + (bounds.right - bounds.left) * t).toFixed(1)}</span>)}</div><div className="native-ticks-y">{[0, .25, .5, .75, 1].map(t => <span key={t} style={{ bottom: `${t * 100}%` }}>{(bounds.bottom + (bounds.top - bounds.bottom) * t).toFixed(1)}</span>)}</div></>}
        {interactiveRequested && !ready && !error && <div className={`native-umap-loading${showingPreview ? ' has-preview' : ''}`} role="status"><strong>{showingPreview ? 'Sampled preview · loading all cells' : 'Preparing the complete cell map'}</strong><progress max={info.web?.bytes || 1} value={bytes} /><span>{(bytes / 1e6).toFixed(1)} / {((info.web?.bytes || 0) / 1e6).toFixed(1)} MB</span></div>}
      </div><aside className="native-umap-legend" aria-label="UMAP color legend"><label className="native-legend-search">{color === 'cell-types' ? 'Cell types' : 'Datasets'}<input type="search" placeholder={color === 'cell-types' ? 'Find a cell type' : 'Find a dataset'} value={query} onChange={e => setQuery(e.target.value)} /></label>
        <div className="native-legend-tools"><span>{listed.length} shown</span><button type="button" className="btn-text" disabled={!ready} onClick={() => color === 'cell-types' ? setTypes(new Set()) : setDatasets(new Set())}>Hide all</button></div>
        <div className="native-legend-list">{listed.map(label => <label key={label.id}><input type="checkbox" disabled={!ready} checked={selected.has(label.id)} onChange={() => toggle(label.id)} /><i style={{ backgroundColor: label.color }} /><span>{label.label}<small>{formatNumber(label.count)} cells</small></span></label>)}{!listed.length && <p>No matching annotations.</p>}</div>
      </aside></div>
      <div className="full-umap-footer"><p>{ready ? 'Drag to pan · scroll to zoom · use the legend to show or hide groups.' : 'Load the interactive UMAP to pan, zoom, and filter cells.'}</p>{!interactiveRequested && <button type="button" className="btn-primary" onClick={() => setInteractiveRequested(true)}>Load interactive UMAP</button>}</div>
    </>}
  </section>
}
