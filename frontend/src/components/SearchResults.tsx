import RobustGroupResults from './RobustGroupResults'
import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import NeighborhoodMarkers from './NeighborhoodMarkers'
import SharedGenes from './SharedGenes'
import ActionMenu from './ActionMenu'
import CrossDatasetResults from './CrossDatasetResults'
import { medianDistance, rankReferenceAtlases, referenceCellKey } from './referenceAtlasResults'
import { fetchCellProfile, formatNumber, type ContextCount, type QueryFileOptions, type SearchHit, type SearchResult } from '../api'

export type SavedQuery = { endpoint: 'cell' | 'population' | 'selection' | 'vector'; body: Record<string, unknown> }
function saveFile(name: string, body: string, type: string) {
  const url = URL.createObjectURL(new Blob([body], { type }))
  const link = document.createElement('a')
  link.href = url; link.download = name; link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
function csvValue(value: unknown) {
  let text = value == null ? '' : String(value)
  if (/^[=+@-]/.test(text) && typeof value !== 'number') text = `'${text}`
  return `"${text.replaceAll('"', '""')}"`
}
function csv(neighbors: SearchHit[]) {
  const fields: (keyof SearchHit)[] = ['rank', 'dataset_id', 'dataset_title', 'local_id', 'global_id', 'distance', 'mean_matched_distance', 'matched_query_count', 'query_support_fraction', 'cell_type', 'subclass', 'disease', 'tissue', 'donor', 'assay', 'sex', 'age', 'region', 'sample', 'study', 'development_stage', 'cell_type_ontology_term_id']
  return '\uFEFF' + [fields.join(','), ...neighbors.map((hit) => fields.map((field) => csvValue(hit[field])).join(','))].join('\r\n')
}
function pct(value: number | null | undefined) { return value == null ? '—' : `${(value * 100).toFixed(1)}%` }
function Context({ title, items, limit = 8 }: { title: string; items: ContextCount[]; limit?: number }) {
  return <div className="ann-context"><h3>{title}</h3>{items.length ? <ul>{items.slice(0, limit).map((item) => <li key={item.label}><span title={item.label}>{item.label}</span><strong>{item.count} <small>({pct(item.fraction)})</small></strong></li>)}</ul> : <p className="muted">No neighbors returned.</p>}{items.length > limit && <p className="muted">Showing the top {limit} of {items.length} annotations; all cells remain in the table and exports.</p>}</div>
}

const metadataColumns = [
  ['tissue', 'Tissue'], ['subclass', 'Subclass'], ['sex', 'Sex'], ['age', 'Age as reported'],
  ['region', 'Region'], ['sample', 'Sample'], ['study', 'Study'], ['assay', 'Assay'],
  ['development_stage', 'Development stage'],
] as const

type Props = {
  showMaps?: boolean; showReportDetails?: boolean; atlasInspection?: { id: string; token: number; groupId?: number | null }
  result: SearchResult; request: SavedQuery | null
  onReuse: (hit: SearchHit) => void; onHighlight: (key: string | null) => void
  onMarkers: () => void; markersLoading: boolean
  onLocate?: (hit: SearchHit, groupId: number | null) => void
  markerGroupId?: number | null
  onWorkspaceGroupChange?: (id: number | null) => void
  markerAtlases?: QueryFileOptions['datasets']
}
export default function SearchResults({ result, request, onReuse, onHighlight, showMaps = true, showReportDetails = true, atlasInspection, onLocate, markerGroupId, onWorkspaceGroupChange, markerAtlases }: Props) {
  const compact = !showMaps && !!result.query.per_atlas
  const atlases = useMemo(() => rankReferenceAtlases(result), [result])
  const defaultAtlas = compact ? atlases[0]?.id || '' : ''
  const [tab, setTab] = useState<'overview' | 'queries' | 'neighbors' | 'markers' | 'shared-genes'>(compact ? 'neighbors' : 'overview')
  const [filter, setFilter] = useState('')
  const [atlasFilter, setAtlasFilter] = useState(atlasInspection?.id || defaultAtlas)
  const [selected, setSelected] = useState<SearchHit | null>(null)
  const [hoveredNeighbor, setHoveredNeighbor] = useState<string | null>(null)
  function highlightNeighbor(key: string | null) {
    setHoveredNeighbor(key)
    onHighlight(key)
  }
  useEffect(() => {
    if (atlasInspection) {
      setAtlasFilter(atlasInspection.id)
      setFilter('')
      setSelected(null)
      if (!onWorkspaceGroupChange) setLocalSubgroup(atlasInspection.groupId ?? null)
      setTab('neighbors')
    }
  }, [atlasInspection])
  const [localSubgroup, setLocalSubgroup] = useState<number | null>(null)
  const subgroupFilter = onWorkspaceGroupChange ? markerGroupId ?? null : localSubgroup
  const setSubgroupFilter = onWorkspaceGroupChange ?? setLocalSubgroup
  const robust = result.query.mode === 'robust_groups'
  const tableNeighbors = subgroupFilter == null ? result.neighbors : result.subgroups?.find(group => group.id === subgroupFilter)?.neighbors || []
  const requested = result.query.k * (result.query.per_atlas ? result.filter_dataset_ids?.length || 1 : 1)
  const [sort, setSort] = useState(compact ? 'distance' : 'rank')
  const [columns, setColumns] = useState<string[]>(() => {
    if (!showReportDetails) return ['tissue', 'sex', 'assay', 'development_stage']
    return compact ? [] : ['tissue', 'sex', 'assay']
  })
  const [extra, setExtra] = useState<Record<string, unknown> | null>(null)
  const [metadataLoading, setMetadataLoading] = useState(false)
  const [metadataError, setMetadataError] = useState('')
  useEffect(() => {
    let cancelled = false
    setExtra(null); setMetadataError('')
    if (tab !== 'neighbors' || !selected?.dataset_id) { setMetadataLoading(false); return }
    setMetadataLoading(true)
    fetchCellProfile(selected.dataset_id, selected.local_id ?? selected.id)
      .then(data => { if (!cancelled) setExtra(data as unknown as Record<string, unknown>) })
      .catch(() => { if (!cancelled) setMetadataError('Additional metadata could not be loaded. Showing the saved report fields.') })
      .finally(() => { if (!cancelled) setMetadataLoading(false) })
    return () => { cancelled = true }
  }, [selected, tab])
  const selectedKey = selected ? referenceCellKey(selected) : null
  const canLocate = onLocate && selected && tableNeighbors.some(hit =>
    referenceCellKey(hit) === selectedKey && !!hit.dataset_id && Number.isFinite(hit.umap_1) && Number.isFinite(hit.umap_2))
  const detail: Record<string, unknown> | null = selected ? { ...selected, ...extra } : null
  const e = result.evidence
  const p = result.provenance
  const atlasNeighbors = useMemo(() => tableNeighbors.filter(hit => !atlasFilter || hit.dataset_id === atlasFilter), [tableNeighbors, atlasFilter])
  const filtered = useMemo(() => atlasNeighbors.filter(h =>
    [h.cell_type, h.disease, h.donor, h.local_id, h.dataset_id, h.dataset_title, ...metadataColumns.map(([key]) => h[key])]
      .join(' ').toLowerCase().includes(filter.toLowerCase().trim()))
    .sort((a, b) => sort === 'distance' ? a.distance - b.distance : (a.rank || 0) - (b.rank || 0)),
  [atlasNeighbors, filter, sort])
  const atlasMedian = compact ? medianDistance(atlasNeighbors) : null
  const availableAtlases = compact && subgroupFilter == null ? atlases : rankReferenceAtlases({
    ...result, neighbors: tableNeighbors, filter_dataset_ids: null,
  })
  const external = result.query.mode === 'vector' && !result.query.dataset_id
  const group = subgroupFilter == null && ((result.query.n_query_cells || 1) > 1 || robust)
  const showNeighborMetric = showReportDetails || !(group && !compact && robust)
  const columnControls = metadataColumns.map(([key,label]) => <label key={key} className="ann-check"><input type="checkbox" checked={columns.includes(key)} onChange={event => setColumns(current => event.target.checked ? [...current,key] : current.filter(value => value !== key))} />{label}</label>)
  const crossDataset = result.neighbors.some(h => h.dataset_id !== result.query.dataset_id) || (result.filter_dataset_ids || []).some(id => id !== result.query.dataset_id)
  const PooledContext = showReportDetails ? 'details' : 'div'
  return <section className={showReportDetails ? "ann-results" : "ann-results workspace-metadata"} aria-label="Search results">
    {showMaps && <CrossDatasetResults result={result} highlightedKey={hoveredNeighbor ?? selectedKey} onHighlight={onHighlight} onInspect={(id) => { setAtlasFilter(id); setFilter(''); setTab('neighbors') }} />}
    {showMaps && <div className="section-heading">
      <div>
        <p className="section-kicker">RETRIEVAL REPORT</p>
        <h2>{robust ? 'Subgroup robust-center matches' : external ? 'External vector matches' : crossDataset ? 'Cross-dataset matches' : 'What does this neighborhood show?'}</h2>
      </div>
      <ActionMenu label="Export report">
        <button className="action-secondary" onClick={() => saveFile('CRANN-neighbors.csv', csv(result.neighbors), 'text/csv;charset=utf-8')}>Export all neighbors</button>
        <button className="action-secondary" onClick={() => saveFile('CRANN-report.json', JSON.stringify({ request, result }, null, 2), 'application/json')}>Save reproducible report</button>
      </ActionMenu>
    </div>}
    {!compact && <>
    {result.neighbors.length < requested && <p className="notice" role="status">Fewer matches than requested. {p?.shortfall_reason || `The current filters returned ${result.neighbors.length} unique reference neighbors. Check the reference scope and filters.`}</p>}
    {showReportDetails && <details className="completed-search-summary compact-details" open={!crossDataset}><summary>Search summary &amp; annotation coverage</summary><div className={`ann-conclusion ${e?.alignment_validated ? '' : 'experimental'}`}><span className="ann-assessment">{e?.assessment || 'Neighborhood annotations'}</span><h3>{e?.conclusion || 'Inspect the returned cells and their annotations.'}</h3><p>{result.query.input_id ? 'Reference atlas' : 'Source'}: {result.query.dataset_title || 'User-supplied vector'}{result.query.cohort_cell_type || result.query.cell_type ? ` · population: ${result.query.cohort_cell_type || result.query.cell_type}` : ''}{result.query.cohort_size ? ` · ${formatNumber(result.query.cohort_size)} source cells meet the query filters` : ''}{result.query.cohort_disease || result.query.disease ? ` · query condition: ${result.query.cohort_disease || result.query.disease}` : ''} · {result.query.n_query_cells || 1} query {robust ? 'robust centers' : group ? 'representatives' : 'cell/vector'} · Reference: {result.filter_dataset_ids?.join(', ') || 'all atlases'}{p?.target_disease ? ` · condition: ${p.target_disease}` : ''}{p?.target_tissue ? ` · tissue: ${p.target_tissue}` : ''}</p><p className="ann-report-time">{p ? new Date(p.timestamp).toLocaleString() : ''} · These conclusions describe this completed search, not subsequent changes to the query form.</p></div>
    <dl className="ann-metrics"><div><dt>Returned neighbors</dt><dd>{result.neighbors.length} <small>/ {requested}</small></dd></div><div><dt>Dominant label among annotated cells</dt><dd>{pct(e?.dominant_fraction)}</dd></div><div><dt>Cell-type annotation coverage</dt><dd>{pct(e?.annotation_coverage)}</dd></div><div><dt>Reported donors</dt><dd>{e?.unique_donors ?? '—'} <small>{pct(e?.donor_annotation_coverage)} coverage</small></dd></div></dl></details>}

    </>}
    <div className={showReportDetails ? "ann-tabs" : "workspace-view-controls metadata-tabs"} role="tablist" aria-label="Result views">{([['overview', compact ? 'Pooled context' : 'Biological context'], ['queries', 'Per-query evidence'], ['neighbors', 'Neighbor cells'], ['markers', 'Marker genes'], ['shared-genes', 'Shared genes']] as const).filter(([id]) => (id !== 'queries' || (showReportDetails && !external && !robust)) && (id !== 'shared-genes' || !showReportDetails)).map(([id, label]) => <button key={id} id={`ann-tab-${id}`} role="tab" aria-selected={tab === id} aria-controls={`ann-panel-${id}`} className={tab === id ? 'active' : ''} onClick={() => setTab(id)}>{label}</button>)}</div>
    {tab === 'overview' && <div role="tabpanel" id="ann-panel-overview" aria-labelledby="ann-tab-overview">
      {robust && <RobustGroupResults result={result} showMethod={showReportDetails} onInspect={id => {setSubgroupFilter(id);setAtlasFilter('');setFilter('');setSelected(null);setTab('neighbors')}}/>}

      <PooledContext className={showReportDetails ? "pooled-context compact-details" : "pooled-context"} open={showReportDetails ? !crossDataset : undefined}>
        {showReportDetails && <summary>Pooled composition &amp; reference background</summary>}<div className="ann-evidence-grid"><div className="panel"><h3>Cell-type composition</h3><p className="muted">Existing labels of the returned cells. Click a label to inspect the matching neighbors.</p><ul className="ann-type-bars">{e?.type_composition.map((item) => <li key={item.label}><button onClick={() => { setFilter(item.label); setTab('neighbors') }} title={item.label}>{item.label}</button><span className="ann-bar-track"><span style={{ width: `${item.fraction * 100}%` }} /></span><strong>{item.count} · {pct(item.fraction)}</strong></li>)}</ul>{e && e.annotated_neighbors < result.neighbors.length && <p className="muted">Unannotated: {result.neighbors.length - e.annotated_neighbors} cells.</p>}{!e?.type_composition.length && <p className="muted">No usable cell-type labels are available.</p>}</div>
      <div className="panel"><h3>Reference context</h3>{showReportDetails && <p className="muted">Compared with {formatNumber(e?.reference_cells || 0)} eligible reference cells after filters and exclusions.</p>}<div className="table-scroll"><table className="ann-table"><thead><tr><th>Type</th><th>Returned</th><th>Reference</th><th>Frequency ratio</th></tr></thead><tbody>{e?.type_composition.slice(0, 8).map((item) => <tr key={item.label}><th scope="row">{item.label}</th><td>{pct(item.fraction)}</td><td>{pct(item.reference_fraction)}</td><td>{item.frequency_ratio == null ? '—' : `${item.frequency_ratio.toFixed(2)}×`}</td></tr>)}</tbody></table></div>{showReportDetails && <p className="ann-footnote">A frequency ratio is descriptive. It is not a p-value, a disease association, or a test of enrichment. Exact label strings are compared; annotation vocabularies can differ across atlases.</p>}</div></div>
      {e && <div className="panel ann-context-grid"><Context title="Condition annotations" items={e.disease_composition} /><Context title="Tissue context" items={e.tissue_composition} limit={showReportDetails ? undefined : 5} /><Context title="Donor contribution" items={e.donor_composition} limit={showReportDetails ? undefined : 3} /><Context title="Assay context" items={e.assay_composition} /></div>}
      </PooledContext>
    </div>}
    <div hidden={tab !== 'markers'} role="tabpanel" id="ann-panel-markers" aria-labelledby="ann-tab-markers"><NeighborhoodMarkers key={markerGroupId ?? "pooled"} result={result} groupId={markerGroupId} referenceAtlases={markerAtlases} /></div>
    <div hidden={tab !== 'shared-genes'} role="tabpanel" id="ann-panel-shared-genes" aria-labelledby="ann-tab-shared-genes">
      <SharedGenes key={markerGroupId ?? 'pooled'} result={result} groupId={markerGroupId} request={request} />
    </div>
    {showReportDetails && tab === 'queries'  && <div className="panel" role="tabpanel" id="ann-panel-queries" aria-labelledby="ann-tab-queries"><h3>{group ? 'Do the representative cells agree?' : 'Evidence for the query cell'}</h3><p className="muted">Each representative is searched separately. Divergent nearest-neighbor labels can flag group heterogeneity or weak matches. Cells from the same donor are not independent replicates.</p><div className="table-scroll"><table className="ann-table"><thead><tr><th>Query cell</th><th>Source label</th><th>Donor</th><th>Matches</th><th>Most frequent neighbor label</th><th>Annotated-label share</th></tr></thead><tbody>{e?.per_query.map((q, i) => <tr key={q.local_id ?? i}><td>{q.local_id == null ? (result.query.input_id || 'Vector') : `#${q.local_id}`}</td><td>{q.cell_type || 'Unannotated'}</td><td>{q.donor || 'Unreported'}</td><td>{q.n_neighbors}</td><td>{q.dominant_type || 'No annotation'}</td><td>{pct(q.dominant_fraction)}</td></tr>)}</tbody></table></div></div>}
    {tab === 'neighbors' && <div role="tabpanel" id="ann-panel-neighbors" aria-labelledby="ann-tab-neighbors"><div className="panel ann-neighbor-panel">
        {compact && <div className="result-atlas-tabs" role="group" aria-label="Reference atlas">
          {availableAtlases.map(atlas => {
            const title = atlas.hits[0]?.dataset_title || atlas.id
            return <button key={atlas.id} type="button" title={title} aria-pressed={atlasFilter === atlas.id}
              onClick={() => { setAtlasFilter(atlas.id); setSelected(null) }}>
              {title} <small>{atlas.hits.length}/{result.query.k}</small>
            </button>
          })}
          {availableAtlases.length > 1 && <button type="button" aria-pressed={!atlasFilter}
            onClick={() => { setAtlasFilter(''); setSelected(null) }}>All atlases</button>}
        </div>}
<div className="ann-neighbor-filters">
      {robust && <label className="neighbor-scope-field">Neighborhood<select value={subgroupFilter ?? ''} onChange={event => {const id=event.target.value === '' ? null : Number(event.target.value);setSubgroupFilter(id);setAtlasFilter('');setFilter('');setSelected(null)}}><option value="">{result.query.per_atlas ? `Top ${result.query.k} per atlas` : `Pooled top-${result.query.k}`}</option>{result.subgroups?.map(group=><option key={group.id} value={group.id}>Group {group.id} · {group.n_cells} selected cells</option>)}</select></label>}{showReportDetails && <label>Find cells<input type="search" placeholder="Type, tissue, sample, donor, assay or cell ID" value={filter} onChange={(event) => setFilter(event.target.value)} /></label>}
      {!showReportDetails && filter && <button type="button" className="action-secondary" onClick={() => setFilter('')}>Clear cell-type filter</button>}{!compact && <label>Atlas<select value={atlasFilter} onChange={event => { setAtlasFilter(event.target.value); setSelected(null) }}>
      <option value="">All atlases</option>
      {availableAtlases.map(atlas => <option key={atlas.id} value={atlas.id}>{atlas.hits[0]?.dataset_title || atlas.id}</option>)}
    </select></label>}{!compact && <label>Sort<select value={sort} onChange={(event) => setSort(event.target.value)}><option value="rank">ANN report rank</option><option value="distance">Minimum distance</option></select></label>}<button className="action-secondary" onClick={() => saveFile('CRANN-filtered-neighbors.csv', csv(filtered), 'text/csv;charset=utf-8')}>Export this view</button></div>
      {showReportDetails
        ? <details className="compact-details"><summary>Metadata columns</summary><div className="action-row">{columnControls}</div></details>
        : <div className="neighbor-column-picker" role="group" aria-label="Metadata columns">{columnControls}</div>}
      {showReportDetails && (compact ? <p className="ann-footnote">{formatNumber(filtered.length)} of {formatNumber(atlasNeighbors.length)} cells{atlasFilter && subgroupFilter == null ? `  ${result.query.k} requested` : ''}{atlasMedian == null ? '' : `  Median L22 distance ${atlasMedian.toFixed(3)}`}</p> : <p className="ann-footnote">{filtered.length} of {tableNeighbors.length} returned cells. {result.query.per_atlas && subgroupFilter == null ? 'Results are ranked by minimum squared distance in the reference model. Lower is closer.' : robust && subgroupFilter == null ? 'Pooled rank interleaves distance-ranked subgroup neighborhoods in proportion to subgroup size and removes duplicate cells. Inspect each group separately to retain smaller populations.' : group ? 'Rank prioritizes the number of query cells retrieving a neighbor, then its minimum matched distance. Support is retrieval overlap, not biological confidence.' : 'Rank follows squared Euclidean distance; lower is closer in the indexed representation.'}</p>)}
      <div className={showReportDetails ? "table-scroll" : "table-scroll neighbor-table-scroll"}
        tabIndex={showReportDetails ? undefined : 0} role={showReportDetails ? undefined : "region"}
        aria-label={showReportDetails ? undefined : "Returned cells"}><table className="ann-table ann-neighbor-table"><thead><tr><th>Rank</th><th data-column="cell-id">{!showReportDetails || (compact && atlasFilter) ? 'Cell ID' : 'Cell / atlas'}</th>{!showReportDetails && <th>Atlas</th>}<th>Cell type</th>{!compact && <><th>Condition</th><th>Donor</th></>}{metadataColumns.filter(([key]) => columns.includes(key)).map(([key,label]) => <th key={key} data-column={key}>{label}</th>)}{showNeighborMetric && <th>{group && !compact ? (robust ? 'Center matches' : 'Query matches') : 'Distance (L2²)'}</th>}{showReportDetails && <th>Details</th>}</tr></thead><tbody>{filtered.map((h, index) => <tr key={h.global_id} className={selectedKey === referenceCellKey(h) ? 'selected' : ''} onMouseEnter={() => highlightNeighbor(referenceCellKey(h))} onMouseLeave={() => highlightNeighbor(null)}><td>{compact ? index + 1 : h.rank}</td><td data-column="cell-id">#{h.local_id ?? h.id}{showReportDetails && (!compact || !atlasFilter) && <small>{h.dataset_id}</small>}</td>{!showReportDetails && <td>{h.dataset_title || h.dataset_id || 'Unreported'}</td>}<td>{h.cell_type || 'Unannotated'}</td>{!compact && <><td>{h.disease || 'Unreported'}</td><td>{h.donor || 'Unreported'}</td></>}{metadataColumns.filter(([key]) => columns.includes(key)).map(([key]) => <td key={key} data-column={key}>{h[key] || 'Unreported'}</td>)}{showNeighborMetric && <td>{group && !compact ? `${h.matched_query_count}/${result.query.n_query_cells}` : h.distance.toFixed(3)}</td>}{showReportDetails && <td><button className="btn-text" onClick={() => { setSelected(h); onHighlight(referenceCellKey(h)) }}>Inspect</button></td>}</tr>)}</tbody></table></div>{!filtered.length && <div className="empty-state"><h3>No matching returned cells</h3>{(!compact || filter) && <button className="action-secondary" onClick={() => { setFilter(''); if (!compact) setAtlasFilter('') }}>Clear result filters</button>}</div>}</div>
      {showReportDetails && selected && <div className="panel ann-cell-detail"><div><p className="section-kicker">SELECTED NEIGHBOR · #{selected.local_id}</p><h3>{selected.cell_type || 'Unannotated cell'}</h3><p>{selected.dataset_title}</p><p className="ann-footnote">Available source annotations; age units and terminology follow the source atlas.</p>{metadataLoading && <p role="status">Loading cell metadata…</p>}{metadataError && <p role="alert">{metadataError}</p>}<dl className="processing-grid">{[['Atlas', selected.dataset_title || selected.dataset_id], ['Local cell ID', selected.local_id ?? selected.id], ['Global cell ID', selected.global_id], ['Cell type', selected.cell_type], ['Condition', detail?.disease], ['Donor', detail?.donor], ...metadataColumns.map(([key,label]) => [label, detail?.[key]]), ['Cell type ontology ID', detail?.cell_type_ontology_term_id], ['Minimum L2² distance', selected.distance.toFixed(4)]].map(([label, value]) => <div key={String(label)}><dt>{String(label)}</dt><dd>{value == null || value === '' ? 'Unreported' : String(value)}</dd></div>)}</dl></div><div className="action-row"><button type="button" className="btn-text" onClick={() => { setSelected(null); onHighlight(null) }}>Hide details</button>{canLocate && <button type="button" className="action-secondary" onClick={() => onLocate(selected, subgroupFilter)}>Show on UMAP</button>}<button className="action-primary" onClick={() => onReuse(selected)}>Use this cell as a query →</button><Link className="action-secondary" to={`/atlases/${encodeURIComponent(selected.dataset_id || '')}`}>Open source atlas</Link></div></div>}
    </div>}
    {showReportDetails && !compact && <details className="technical-details panel"><summary>Search method & reproducibility</summary>{e && <section className="interpretation-notes"><h3>Interpretation notes</h3><p>{e.interpretation_note}</p><ul>{e.warnings.map(warning => <li key={warning}>{warning}</li>)}</ul></section>}<p>Model: {p?.model_id || 'Not reported'}</p><p>Representation: {result.rep} · Dimension: {p?.dim} · Metric: {p?.metric} · Ranking: {p?.ranking}</p><p>Requested neighbors: {result.query.k}{result.query.per_atlas ? ' per atlas' : ''} · Requested search effort: {result.query.ef} · Effective effort: {p?.effective_ef} · Candidates inspected per query: {p?.candidate_count_per_query} / {p?.candidate_limit}</p><p>Search execution: {p?.search_method || 'ANN'}. {!!p?.filtered_exact_fallback_queries && `${p.filtered_exact_fallback_queries} query cells used exact search over all ${formatNumber(p.filtered_exact_reference_cells || 0)} eligible reference cells after the ANN shortlist was exhausted.`}</p><p>Query cells excluded: {p?.query_cells_excluded ? 'yes' : 'no'} · Query donors excluded: {p?.exclude_same_donor ? 'yes' : 'no'} · Random seed: {p?.seed}</p><p>{p?.batch_total_ms ? 'Shared batch ANN stage time' : 'Total response time'}: {p ? `${(p.total_ms / 1000).toFixed(2)} s` : '—'}. First search may include loading the graph and annotation caches.</p><p>{p?.batch_total_ms ? `Complete batch processing: ${(p.batch_total_ms / 1000).toFixed(2)} s.` : ''}</p><p>Save the JSON report to retain the submitted request, representative cell IDs, returned neighbors, exclusions and index signature.</p></details>}
  </section>
}


