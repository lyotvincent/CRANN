import { useUmapPlotSize } from './useUmapPlotSize'
import SourceComparisonUmap, { type SourceComparison } from './SourceComparisonUmap'
import { useEffect, useId, useMemo, useState, type ReactNode } from 'react'
import Plot from 'react-plotly.js'
import { cellTypeTint, umapPointSize, umapViewerLayout, WORKSPACE_UMAP_SAMPLE_SIZE } from './umapViewerLayout'
import { medianDistance, rankReferenceAtlases, referenceCellKey } from './referenceAtlasResults'
import { fetchAtlasUmap, fetchDatasets, formatNumber, type SearchHit, type SearchResult, type VizPoint } from '../api'

type Sample = Awaited<ReturnType<typeof fetchAtlasUmap>>
type Props = {
  showInterpretation?: boolean
  customViewerStyle?: boolean
  groupId?: number | null
  onGroupChange?: (id: number | null) => void
  sourceComparison?: SourceComparison
  result: SearchResult
  initialCell?: { atlasId: string; key: string }
  highlightedKey?: string | null
  onInspect: (id: string) => void
  onHighlight?: (key: string | null) => void
}
type MapPoint = { xy: number[]; label: string; local: number | null; key: string }
type MapEvent = { points: { customdata?: unknown }[] }
function eventCellKey(event: MapEvent) {
  const data = event.points[0]?.customdata
  return Array.isArray(data) && typeof data[0] === 'string' ? data[0] : null
}
const palette = ['#216e69', '#c77637', '#557cbb', '#9764a5', '#b7506f', '#7c8b3e', '#478a9b', '#95684d']
function pct(n: number, total: number) { return total ? `${(100 * n / total).toFixed(1)}%` : '—' }
function countsOf(labels: string[]) { const counts = new Map<string, number>(); labels.forEach(label => counts.set(label, (counts.get(label) || 0) + 1)); return [...counts].sort((a, b) => b[1] - a[1]) }

function AtlasMap({ id, title, source, hits, queries, focus, onFocus, onInspect, onHighlight, highlightedKey, initialPinnedKey, getColor: tint, totalNeighbors, atlasLimit, customViewerStyle, groupControl, groupId, sourceComparison, sourceExpanded = true, onToggleSource }: {
  id: string; title: string; source?: boolean; hits: SearchHit[]; queries: VizPoint[]; focus: string | null
  onFocus: (label: string) => void; onInspect: () => void; onHighlight: Props['onHighlight']; highlightedKey?: string | null; initialPinnedKey?: string; getColor: (label: string) => string; totalNeighbors: number; atlasLimit?: number; customViewerStyle?: boolean; groupControl?: ReactNode; groupId?: number | null; sourceComparison?: SourceComparison
  sourceExpanded?: boolean; onToggleSource?: () => void
}) {
  const sourcePanelId = useId()
  const { ref: plotFrame, size: plotSize, layoutRevision } = useUmapPlotSize()
  const [sample, setSample] = useState<Sample | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [zoom, setZoom] = useState(false)
  const [pinnedKey, setPinnedKey] = useState<string | null>(initialPinnedKey ?? null)
  useEffect(() => setPinnedKey(initialPinnedKey ?? null), [initialPinnedKey, groupId])
  useEffect(() => {
    let disposed = false
    setLoading(true); setSample(null); setError('')
    fetchAtlasUmap(id, customViewerStyle ? WORKSPACE_UMAP_SAMPLE_SIZE : 3000).then(data => { if (!disposed) setSample(data) }).catch(err => { if (!disposed) setError(err instanceof Error ? err.message : String(err)) }).finally(() => { if (!disposed) setLoading(false) })
    return () => { disposed = true }
  }, [id, attempt, customViewerStyle])
  const positions = new Map(sample?.ids.map((local, i) => [local, [sample.umap_1[i], sample.umap_2[i]]]) || [])
  const points: MapPoint[] = source ? queries.flatMap(q => {
    const { umap_1: x, umap_2: y } = q
    return x != null && y != null && Number.isFinite(x) && Number.isFinite(y)
      ? [{ xy: [x, y], label: q.cell_type || 'Unannotated', local: q.id, key: referenceCellKey(q) }]
      : []
  }) : hits.flatMap(h => {
    const local = h.local_id ?? h.id
    const xy = h.umap_1 != null && h.umap_2 != null && Number.isFinite(h.umap_1) && Number.isFinite(h.umap_2)
      ? [h.umap_1, h.umap_2] : positions.get(local)
    return xy?.every(Number.isFinite)
      ? [{ xy, label: h.cell_type || 'Unannotated', local, key: referenceCellKey(h) }]
      : []
  })
  const types = countsOf(source ? queries.map(q => q.cell_type || 'Unannotated') : hits.map(h => h.cell_type || 'Unannotated'))
  const emphasized = points.filter(point => !focus || point.label === focus)
  const muted = focus ? points.filter(point => point.label !== focus) : []
  const activePoint = points.find(point => point.key === (pinnedKey || highlightedKey))
  const pointIds = new Set(points.map(point => point.local))
  const background = sample?.ids.flatMap((local, index) => {
    if (pointIds.has(local)) return []
    const type = sample.cell_types?.[index]
    return [{
      x: sample.umap_1[index], y: sample.umap_2[index], type: type || 'Unannotated',
      color: customViewerStyle ? cellTypeTint(type) : tint(type || 'Unannotated'),
    }]
  }) || []
  const matchCounts = new Map(types)
  const displayedTypes = customViewerStyle
    ? new Map(countsOf([...background.map(point => point.type), ...points.map(point => point.label)]))
    : new Map<string, number>()
  const legendTypes = [...new Set([...matchCounts.keys(), ...displayedTypes.keys()])]
  const backgroundColors = new Map(background.map(({ type, color }) => [type, color]))
  const symbol = source ? 'diamond' : 'circle'
  const markerSize = focus ? 13 : 10
  function markers(cells: MapPoint[], marker: object, zorder: number) {
    return {
      type: 'scatter', mode: 'markers', zorder, x: cells.map(cell => cell.xy[0]), y: cells.map(cell => cell.xy[1]),
      text: cells.map(cell => cell.label), customdata: cells.map(cell => [cell.key, cell.local]),
      marker: { symbol, ...marker }, showlegend: false,
      hovertemplate: '<b>%{text}</b><br>Cell #%{customdata[1]}<extra></extra>',
    }
  }
  function range(axis: number) {
    if (!zoom || !emphasized.length) return undefined
    const values = emphasized.map(p => p.xy[axis]), low = Math.min(...values), high = Math.max(...values), pad = Math.max((high - low) * .3, .6)
    return [low - pad, high + pad]
  }
  return <article className={`atlas-compare-card ${source ? 'query-map-card' : ''}${customViewerStyle ? ' workspace-result-umap' : ''}`} aria-label={`${source ? 'Query' : 'Reference'} map: ${title}`}>
    <div className="atlas-card-heading"><div>{!customViewerStyle && <span className="section-kicker">{source ? 'QUERY CONTEXT / NOT A RETURNED REFERENCE' : 'RETURNED REFERENCE CELLS'}</span>}<h4>{title}</h4></div>{!customViewerStyle && <span className="atlas-card-count">{source ? queries.length : hits.length}<small>{source ? 'queries, not neighbors' : <>of {atlasLimit ?? totalNeighbors} neighbors</>}</small></span>}{groupControl}</div>
    <div className={customViewerStyle ? "result-map-layout source-umap-map--with-legend" : "result-map-layout"}>
      <div className="result-map-main">
        {(!customViewerStyle || (error && points.length > 0)) && <div className="atlas-map-controls">
          {!customViewerStyle && <span>Drag to pan · Scroll to zoom</span>}
          {error && points.length > 0 && <button type="button" className="btn-text" onClick={() => setAttempt(n => n + 1)}>Retry background</button>}
          {!customViewerStyle && <button type="button" className="btn-text" aria-pressed={zoom} disabled={!zoom && !emphasized.length} onClick={() => setZoom(value => !value)}>{zoom ? 'Show full atlas' : 'Zoom to matches'}</button>}
        </div>}
        <div className={sourceComparison ? "umap-compare-pair" : "umap-compare-single"}>
          {sourceComparison && <SourceComparisonUmap source={sourceComparison} id={sourcePanelId} hidden={!sourceExpanded} />}
          <section className={sourceComparison ? "umap-compare-panel" : "umap-compare-single"} aria-label="Result map">
            {sourceComparison && <div className="umap-compare-caption umap-result-caption">
              <h5>Result · {title}</h5>
              <button type="button" className="btn-text" aria-expanded={sourceExpanded} aria-controls={sourcePanelId}
                onClick={onToggleSource}>{sourceExpanded ? 'Hide source UMAP' : 'Show source UMAP'}</button>
            </div>}
            <div ref={plotFrame} className="atlas-compare-map umap-measured-frame" aria-busy={loading}>
      {loading ? <div className="atlas-map-placeholder" role="status">Loading atlas map…</div> : error && !points.length ? <div className="atlas-map-placeholder"><p>Map unavailable. The label summary is still available.</p><details><summary>Error details</summary>{error}</details><button className="btn-text" onClick={() => setAttempt(n => n + 1)}>Retry map</button></div> : sample?.n || points.length ? plotSize && <Plot data={[
        {
          type: 'scatter', mode: 'markers', zorder: 0, x: background.map(point => point.x), y: background.map(point => point.y),
          marker: { color: background.map(point => point.color), size: umapPointSize(sample?.n || 0), opacity: customViewerStyle ? 1 : focus ? .22 : .62 },
          hoverinfo: 'skip', showlegend: false,
        },
        ...(muted.length ? [markers(muted, { size: 5, color: '#607271', opacity: .38 }, 1)] : []),
        ...(emphasized.length ? [{
          ...markers(emphasized, { size: markerSize + 4, color: '#fff' }, 2), hoverinfo: 'skip', hovertemplate: undefined,
        }, markers(emphasized, {
          size: markerSize, color: source ? '#56c9ee' : '#ffd04d', line: { color: '#222b31', width: 1.8 },
        }, 3)] : []),
        ...(activePoint ? [{
          ...markers([activePoint], { size: 25, color: '#fff', line: { color: '#222b31', width: 2 } }, 4),
          hoverinfo: 'skip', hovertemplate: undefined,
        }, markers([activePoint], { size: 16, color: '#e74731', line: { color: '#222b31', width: 2 } }, 5)] : []),
      ] as never} layout={{
        ...(customViewerStyle ? umapViewerLayout : {
          autosize: true, margin: { l: 10, r: 10, t: 10, b: 10 },
          font: { family: umapViewerLayout.font.family },
          paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: '#fbfcfe',
        }),
        ...plotSize, autosize: false,
        xaxis: { ...(customViewerStyle ? umapViewerLayout.xaxis : { visible: false }), range: range(0), constrain: 'range' },
        yaxis: { ...(customViewerStyle ? umapViewerLayout.yaxis : { visible: false }), range: range(1), scaleanchor: 'x', scaleratio: 1, constrain: 'range' },
        dragmode: 'pan', hovermode: 'closest', uirevision: `${id}:${zoom}:${zoom ? focus : ''}:${layoutRevision}`,
      }} config={{ responsive: false, displayModeBar: customViewerStyle ? 'hover' : true, displaylogo: false, scrollZoom: true,
        modeBarButtonsToRemove: ['select2d', 'lasso2d', 'zoom2d', 'autoScale2d'],
        toImageButtonOptions: { format: 'svg', filename: `CRANN-umap-${id}${source ? '-query' : ''}`, scale: 2 } }} style={{ width: '100%', height: '100%' }}
        onHover={event => { if (!source) onHighlight?.(eventCellKey(event as MapEvent)) }}
        onUnhover={() => onHighlight?.(null)}
        onClick={event => {
          const key = eventCellKey(event as MapEvent)
          if (key) setPinnedKey(current => current === key ? null : key)
        }} /> : <div className="atlas-map-placeholder">No UMAP available for this atlas.</div>}
            </div>
          </section>
        </div>
      </div>
      {customViewerStyle ? <aside className="source-umap-legend result-umap-legend" aria-label="Result UMAP cell types">
        <h4>Cell types</h4>
        <p>{source ? 'Background cells are downsampled, and blue diamonds mark query cells.' : 'Background cells are downsampled, and gold points mark retrieved cells.'}</p>
        {activePoint && <p>Cell #{activePoint.local ?? '—'} · {activePoint.label}</p>}
        <ul>
          {legendTypes.map(label => {
            const matches = matchCounts.get(label)
            const swatch = backgroundColors.get(label) ?? cellTypeTint(label === 'Unannotated' ? null : label)
            const row = <>
              <span className="source-umap-legend-swatch" aria-hidden="true" style={{ backgroundColor: swatch }} />
              <span>{label}{!!matches && <small>{formatNumber(matches)} {source ? 'query' : 'matched'}</small>}</span>
              <span className="source-umap-legend-count" title="Cells shown">{formatNumber(displayedTypes.get(label) || 0)}</span>
            </>
            return <li key={label}>{matches
              ? <button type="button" className={source ? undefined : "result-umap-legend-match"} aria-pressed={focus === label} onClick={() => onFocus(label)}>{row}</button>
              : <div className="result-umap-legend-row">{row}</div>}
            </li>
          })}
        </ul>
        {!source && <div className="result-umap-legend-footer">
          <button type="button" className="btn-text" disabled={!hits.length} onClick={onInspect}>View cells →</button>
        </div>}
      </aside> : <aside className="result-map-summary" aria-label="Cell type summary">
        <h5>{source ? 'Query cell types' : 'Retrieved cell types'}</h5>
        <p>{source ? 'Blue diamonds mark query cells.' : 'Gold points mark retrieved cells.'} Click a label to highlight its matches.</p>
        {focus && <p role="status">{emphasized.length} highlighted · {focus}</p>}
        {activePoint && <p>Cell #{activePoint.local ?? '—'} · {activePoint.label}</p>}
    <div className="atlas-card-labels">{types.length ? types.map(([label, count]) => <button key={label} type="button" aria-pressed={focus === label} onClick={() => onFocus(label)} className={focus && focus !== label ? 'dimmed' : ''}><i style={{ background: tint(label) }} /><span>{label}</span><strong>{count}<small>{pct(count, source ? queries.length : hits.length)}</small></strong><span className="atlas-label-bar" style={{ width: `${100 * count / (source ? queries.length : hits.length)}%`, background: tint(label) }} /></button>) : <p className="muted">No cells in the final pooled report for this atlas.</p>}</div>
    <div className="atlas-card-footer"><span>{points.length}/{source ? queries.length : hits.length} cells mapped · {formatNumber(background.length)} background cells</span>{!source && <button className="btn-text" disabled={!hits.length} onClick={onInspect}>View cells →</button>}</div>
      </aside>}
    </div>
  </article>
}

export default function CrossDatasetResults({ result, onInspect, onHighlight, initialCell, highlightedKey, showInterpretation = true, customViewerStyle, groupId, onGroupChange, sourceComparison }: Props) {
  const [sourceExpanded, setSourceExpanded] = useState(true)
  const [activeAtlas, setActiveAtlas] = useState(initialCell?.atlasId || '')
  const [focus, setFocus] = useState<string | null>(null)
  const [groupHelp, setGroupHelp] = useState(false)
  const groupControlId = useId()
  const [names, setNames] = useState<Record<string, string>>({})
  useEffect(() => { let disposed = false; fetchDatasets().then(data => { if (!disposed) setNames(Object.fromEntries(data.datasets.map(d => [d.id, d.title]))) }).catch(() => {}); return () => { disposed = true } }, [])
  const selectedGroup = result.subgroups?.find(group => group.id === groupId)
  const atlasResult = useMemo(() => selectedGroup ? { ...result, neighbors: selectedGroup.neighbors } : result, [result, selectedGroup])
  const atlases = useMemo(() => rankReferenceAtlases(atlasResult), [atlasResult])
  const groupControl = (result.subgroups?.length && onGroupChange) ? (
    <div className="result-group-control" onKeyDown={event => { if (event.key === 'Escape') setGroupHelp(false) }}>
      <label htmlFor={groupControlId}>Query group</label>
      <select id={groupControlId} value={selectedGroup?.id ?? ''} onChange={event => {
        const value = event.target.value
        onGroupChange(value === '' ? null : Number(value))
        setFocus(null)
        onHighlight?.(null)
      }}>
        <option value="">All groups</option>
        {result.subgroups?.map(group => <option key={group.id} value={group.id}>Group {group.id} · {formatNumber(group.n_cells)} cells</option>)}
      </select>
      <button type="button" className="workspace-mode-help-button parameter-help-button" aria-label="About query groups"
        aria-expanded={groupHelp} aria-controls={groupControlId + '-help'} onClick={() => setGroupHelp(value => !value)}>?</button>
      <p className="workspace-mode-help" id={groupControlId + '-help'} hidden={!groupHelp} role="status">
        Cells with similar expression profiles are grouped so each group can be searched around its own center. Choose a group to view its matches.
        Choose All groups to view the combined result.
      </p>
    </div>
  ) : null
  const matchedAtlases = atlases.filter(a => a.hits.length)
  const emptyAtlases = atlases.filter(a => !a.hits.length)
  const queries = (result.viz?.umap || []).filter(p => p.role === 'query' && p.dataset_id === result.query.dataset_id)
  // Assign distinct colors within the completed report; a hash/palette modulo
  // can otherwise make unrelated query and reference labels look identical.
  const colorLabels = [...new Set([...queries.map(q => q.cell_type || 'Unannotated'), ...result.neighbors.map(h => h.cell_type || 'Unannotated'), ...(result.evidence?.per_query || []).flatMap(q => [q.cell_type || 'Unannotated query', q.dominant_type || (q.n_neighbors ? 'Unannotated' : 'No neighbors returned')])])].sort()
  const tint = (label: string) => { const index = colorLabels.indexOf(label); return index < 0 ? `hsl(${Array.from(label).reduce((hash, char) => (hash * 31 + char.charCodeAt(0)) >>> 0, 0) % 360} 52% 48%)` : palette[index] || `hsl(${(index * 137.508) % 360} 48% 43%)` }
  const transitions = new Map<string, { source: string; targets: Map<string, number>; n: number }>()
  result.evidence?.per_query.forEach(q => {
    const source = q.cell_type || 'Unannotated query', target = q.dominant_type || (q.n_neighbors ? 'Unannotated' : 'No neighbors returned')
    const row = transitions.get(source) || { source, targets: new Map<string, number>(), n: 0 }
    row.n++; row.targets.set(target, (row.targets.get(target) || 0) + 1); transitions.set(source, row)
  })
  const robust = result.query.mode === 'robust_groups'
  const external = result.query.mode === 'vector' && !result.query.dataset_id
  const types = countsOf(result.neighbors.map(h => h.cell_type || 'Unannotated'))
  const median = medianDistance(result.neighbors)
  const requested = result.query.k * (result.query.per_atlas ? atlases.length : 1)
  const queryAtlas = !external && !robust && queries.length ? result.query.dataset_id : null
  const activeReference = matchedAtlases.find(atlas => atlas.id === activeAtlas) || matchedAtlases[0]
  const showQuery = !!queryAtlas && (activeAtlas === 'query' || !activeReference)
  function selectAtlas(id: string) {
    setActiveAtlas(id)
    setFocus(null)
    onHighlight?.(null)
  }
  const matched = result.evidence?.matched_queries ?? 0
  function toggle(label: string) { setFocus(current => current === label ? null : label) }
  return <section className="cross-results cross-visual" aria-label="Cross-dataset comparison">
    {showInterpretation && <div className="compare-map-heading">
      <div><h3>Retrieved reference cells  {result.neighbors.length} / {requested}</h3>{result.query.per_atlas && <p>{result.query.k} per atlas  Atlases ranked by median L22 distance (lower is closer)</p>}</div>
    </div>}
    <div className={customViewerStyle ? "result-atlas-tabs workspace-view-controls" : "result-atlas-tabs"} role="group" aria-label="Switch atlas map">
      {matchedAtlases.map(atlas => (
        <button type="button" key={atlas.id} aria-pressed={activeReference?.id === atlas.id && !showQuery}
          onClick={() => selectAtlas(atlas.id)} title={atlas.hits[0]?.dataset_title || names[atlas.id] || atlas.id}>
          {atlas.hits[0]?.dataset_title || names[atlas.id] || atlas.id} <small>{result.query.per_atlas ? `${atlas.hits.length}/${result.query.k}  L22 ${atlas.distance?.toFixed(3) ?? ''}` : atlas.hits.length}</small>
        </button>
      ))}
      {queryAtlas && <button type="button" aria-pressed={showQuery} onClick={() => selectAtlas('query')}>Query source</button>}
    </div>
    {showQuery && queryAtlas ? (
      <AtlasMap key={`query:${queryAtlas}`} id={queryAtlas} title={result.query.dataset_title || names[queryAtlas] || queryAtlas}
        source queries={queries} hits={[]} groupControl={groupControl} focus={focus} onFocus={toggle} onInspect={() => {}}
        onHighlight={onHighlight} highlightedKey={highlightedKey} getColor={tint} customViewerStyle={customViewerStyle} totalNeighbors={result.neighbors.length} atlasLimit={result.query.per_atlas ? result.query.k : undefined} />
    ) : activeReference ? (
      <AtlasMap key={activeReference.id} id={activeReference.id} title={activeReference.hits[0]?.dataset_title || names[activeReference.id] || activeReference.id}
        hits={activeReference.hits} queries={[]} groupControl={groupControl} groupId={selectedGroup?.id} sourceComparison={sourceComparison} sourceExpanded={sourceExpanded}
        onToggleSource={() => setSourceExpanded(expanded => !expanded)} focus={focus} onFocus={toggle} onInspect={() => onInspect(activeReference.id)}
        initialPinnedKey={activeReference.id === initialCell?.atlasId ? initialCell.key : undefined}
        onHighlight={onHighlight} highlightedKey={highlightedKey} getColor={tint} customViewerStyle={customViewerStyle} totalNeighbors={result.neighbors.length} atlasLimit={result.query.per_atlas ? result.query.k : undefined} />
    ) : <div className="atlas-card-heading"><p className="muted">No reference cells returned.</p>{groupControl}</div>}
    {result.query.per_atlas && atlases.some(atlas => atlas.hits.length < result.query.k) && (
      <p className="ann-footnote">Below the per-atlas target: {atlases.filter(atlas => atlas.hits.length < result.query.k).map(atlas => `${names[atlas.id] || atlas.id} (${atlas.hits.length}/${result.query.k})`).join(', ')}.</p>
    )}
    {showInterpretation && <>
    {!result.query.per_atlas && !!emptyAtlases.length && <details className="unreturned-atlases compact-details"><summary>{emptyAtlases.length} selected reference atlases have no cells in the final top-{result.query.k} report</summary><p className="ann-footnote">The search included these references. Other cells ranked ahead of them in the pooled report; this does not establish biological absence.</p><ul>{emptyAtlases.map(a => <li key={a.id}>{names[a.id] || a.id} <span>0 returned cells</span></li>)}</ul></details>}
    {external || robust ? <div className="panel external-vector-summary"><p className="section-kicker">{robust ? 'POOLED SUBGROUP-CENTER NEIGHBORHOOD' : 'YOUR VECTOR → REFERENCE NEIGHBORHOOD'}</p><h3>Which reference cells are closest?</h3><p className="muted">Existing labels of the retrieved cells suggest biological context for {robust ? 'the subgroup centers' : 'your new vector'}. These shares are neighbor composition, not annotation confidence.</p><dl className="ann-metrics"><div><dt>Returned cells</dt><dd>{result.neighbors.length} <small>/ {result.query.k}</small></dd></div><div><dt>Atlases with matches</dt><dd>{matchedAtlases.length} <small>/ {atlases.length} searched</small></dd></div><div><dt>Annotated neighbors</dt><dd>{pct(result.evidence?.annotated_neighbors || 0, result.neighbors.length)}</dd></div><div><dt>Median distance · L2²</dt><dd>{median == null ? '—' : median.toFixed(3)}</dd></div></dl><ul className="ann-type-bars">{types.slice(0,8).map(([label,count]) => <li key={label}><button type="button" aria-pressed={focus === label} onClick={() => toggle(label)}>{label}</button><span className="ann-bar-track"><span style={{width: `${100*count/result.neighbors.length}%`, background:tint(label)}} /></span><strong>{count}/{result.neighbors.length} · {pct(count,result.neighbors.length)}</strong></li>)}</ul><p className="ann-footnote">Click a type to highlight it on the reference maps. Distances measure proximity in the declared model; they are not probabilities. {robust ? 'Synthetic subgroup centers' : 'The input vector'} {robust ? 'have' : 'has'} no measured location on these UMAPs.</p></div> : <><div className="match-story"><div><span className="section-kicker">WHERE DO THE QUERY CELLS MATCH?</span><h3>{result.query.cohort_cell_type || result.query.cell_type || 'Selected query cells'} <span aria-hidden="true">→</span> reference cell types</h3><p>Follow the label correspondence, then compare the highlighted cells in each atlas above.</p></div><div className="match-totals"><strong>{result.query.n_query_cells || 1}<small>query cells</small></strong><span>→</span><strong>{result.neighbors.length}<small>unique neighbors</small></strong></div></div>
    {!!transitions.size && <div className="label-flow" aria-label="Query label correspondence">{[...transitions.values()].map(row => <div key={row.source} className="label-flow-row"><div className="flow-source"><i style={{ background: tint(row.source) }} /><strong>{row.source}</strong><span>{row.n} query cells</span></div><span className="flow-arrow" aria-hidden="true">→</span><div className="flow-targets">{[...row.targets].sort((a, b) => b[1] - a[1]).map(([label, count]) => <button key={label} type="button" aria-pressed={focus === label} onClick={() => toggle(label)} className={focus && focus !== label ? 'dimmed' : ''}><span className="flow-target-label"><i style={{ background: tint(label) }} />{label}</span><strong>{count}<small> / {row.n} queries · {pct(count, row.n)}</small></strong><span className="flow-track"><span style={{ width: `${100 * count / row.n}%`, background: tint(label) }} /></span></button>)}</div></div>)}<p className="ann-footnote">Each query contributes one leading label. {matched}/{result.query.n_query_cells || 1} queries returned neighbors. These counts pool the selected references; they are not annotation accuracy. Unannotated means cells were retrieved without usable cell-type labels.</p></div>}
    </>}
    <p className="ann-footnote compare-limits">Each map has its own UMAP coordinates; compare labels and neighborhood patterns, not absolute positions. Reference counts describe the {result.query.per_atlas ? `top ${result.query.k} per atlas` : `pooled top-${result.query.k} report`}. Zero hits do not establish biological absence. {external ? 'Vector origin is user-declared; reference labels provide context rather than a validated cell-type assignment.' : result.evidence?.alignment_validated ? 'See the interpretation limits for model and sampling scope.' : 'The representations are not validated for biological transfer across these atlases.'}</p>
    </>}
  </section>
}



