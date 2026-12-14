import { MAX_QUERY_CELLS } from '../queryLimits'
import FilePicker from '../components/FilePicker'
import { parseVectorInput } from '../vectorInput'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  fetchAtlasUmap, fetchCellProfile, fetchQueryOptions, fetchSearchStatus, formatNumber,
  runCohortSearch, runMarkers, runSearch, runSearchFromCells, sampleCell,
  type CellProfile, type MarkersResult, type QueryOptions, type ReferenceOptions,
  type SearchHit, type SearchResult, type SearchableDataset,
} from '../api'
import SearchViz, { type AtlasSample } from '../components/SearchViz'
import SearchResults, { type SavedQuery } from '../components/SearchResults'
import MarkersPanel from '../components/MarkersPanel'
import AnalysisWorkspace from '../components/AnalysisWorkspace'
import WorkspaceViews from '../components/WorkspaceViews'

type Mode = 'population' | 'cell' | 'selection' | 'vector'
type Scope = 'within' | 'all' | 'cross' | 'custom'
const MODES: { id: Mode; label: string; description: string }[] = [
  { id: 'population', label: 'Cell population', description: 'Choose an annotated population; query representative cells separately.' },
  { id: 'cell', label: 'Single cell', description: 'Select a cell on the map, enter its ID, or choose a reproducible example.' },
  { id: 'selection', label: 'Selected cells', description: 'Draw a box on the UMAP, or paste local cell IDs from this atlas.' },
  { id: 'vector', label: 'External vector', description: 'Search your own embedding against existing reference cells; no source atlas is required.' },
]
const DEPTHS = { quick: { k: 15, ef: 64 }, balanced: { k: 100, ef: 128 }, deep: { k: 250, ef: 256 } }

export default function Search() {
  const [datasets, setDatasets] = useState<SearchableDataset[]>([])
  const [source, setSource] = useState('')
  const [nTotal, setNTotal] = useState<number | null>(null)
  const [ready, setReady] = useState(false)
  const [statusLoading, setStatusLoading] = useState(true)
  const [statusAttempt, setStatusAttempt] = useState(0)
  const [statusError, setStatusError] = useState('')
  const [options, setOptions] = useState<QueryOptions | null>(null)
  const [optionsError, setOptionsError] = useState('')
  const [optionsAttempt, setOptionsAttempt] = useState(0)
  const [mode, setMode] = useState<Mode>(() => new URLSearchParams(window.location.search).get('mode') === 'selection' ? 'selection' : 'population')
  const [cellType, setCellType] = useState('')
  const [typeSearch, setTypeSearch] = useState('')
  const [sourceDisease, setSourceDisease] = useState('')
  const [sourceTissue, setSourceTissue] = useState('')
  const [scope, setScope] = useState<Scope>(() => new URLSearchParams(window.location.search).get('scope') === 'within' ? 'within' : 'all')
  const [references, setReferences] = useState<string[]>([])
  const [targetDisease, setTargetDisease] = useState('')
  const [targetTissue, setTargetTissue] = useState('')
  const [excludeDonor, setExcludeDonor] = useState(false)
  const [representatives, setRepresentatives] = useState(16)
  const [seed, setSeed] = useState(0)
  const [k, setK] = useState(100)
  const [ef, setEf] = useState(128)
  const [cellId, setCellId] = useState('')
  const [idsText, setIdsText] = useState('')
  const [selectionMethod, setSelectionMethod] = useState<'robust_groups' | 'representatives'>('robust_groups')
  const [groupCount, setGroupCount] = useState(0)
  const [vector, setVector] = useState('')
  const [vectorModel, setVectorModel] = useState('')
  const [vectorScope, setVectorScope] = useState<'all' | 'custom'>('all')
  const [vectorFile, setVectorFile] = useState('')
  const effectiveScope = mode === 'vector' ? vectorScope : scope
  const [profile, setProfile] = useState<CellProfile | null>(null)
  const [view, setView] = useState<'results' | 'source' | 'markers'>(() =>
    new URLSearchParams(window.location.search).get('mode') === 'selection' ? 'source' : 'results')
  const [atlas, setAtlas] = useState<AtlasSample | null>(null)
  const [atlasLoading, setAtlasLoading] = useState(false)
  const [atlasError, setAtlasError] = useState('')
  const [selectedIds, setSelectedIds] = useState<number[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<SearchResult | null>(null)
  const [savedRequest, setSavedRequest] = useState<SavedQuery | null>(null)
  const [highlighted, setHighlighted] = useState<string | null>(null)
  const [markers, setMarkers] = useState<MarkersResult | null>(null)
  const [markersLoading, setMarkersLoading] = useState(false)
  const [markersError, setMarkersError] = useState('')
  const activeView = (mode === 'vector' && view === 'source') ||
    (view === 'markers' && (mode === 'vector' || !(markersLoading || markersError || markers))) ? 'results' : view
  const showMap = activeView === 'source'
  const markerVersion = useRef(0)
  const requestVersion = useRef(0)
  const urlQueryApplied = useRef(false)
  const autoStarted = useRef(false)
  const formSignature = JSON.stringify([source, mode, effectiveScope, references, k, ef, targetDisease, targetTissue, excludeDonor, seed, representatives, mode === 'population' ? [cellType,sourceDisease,sourceTissue] : mode === 'cell' ? cellId : mode === 'vector' ? [vector,vectorModel] : [idsText, idsText.trim() ? [] : selectedIds, selectionMethod, groupCount]])
  useEffect(() => {setResult(null); setSavedRequest(null); setHighlighted(null)}, [formSignature])
  const sourceAtlas = datasets.find((d) => d.id === source)
  const vectorReference = datasets[0]
  let vectorCount: number | null = null
  try { vectorCount = parseVectorInput(vector).vector.length } catch { /* Show validation on submission. */ }

  useEffect(() => {
    let cancelled = false
    setStatusLoading(true); setStatusError('')
    fetchSearchStatus().then((data) => {
      if (cancelled) return
      const usable = data.datasets.filter((d) => d.ready)
      setDatasets(usable); setReady(data.ann_ready); setNTotal(data.n_total ?? null)
      if (!data.ann_ready) setStatusError(data.detail || 'The search index is not ready.')
      const requested = new URLSearchParams(window.location.search).get('dataset')
      if (requested && !usable.some(d=>d.id===requested)) {
        setSource('');setStatusError('This atlas is not compatible with the active reference model. Its archived data remain available; choose an indexed source atlas below.')
      } else setSource((current) => usable.some((d) => d.id === current) ? current : (usable.find((d) => d.id === requested)?.id || usable[0]?.id || ''))
      const requestedReference = new URLSearchParams(window.location.search).get('reference')
      if (!urlQueryApplied.current && requestedReference && usable.some(d=>d.id===requestedReference)) {setScope('custom');setReferences([requestedReference])}
      const requestedCell = new URLSearchParams(window.location.search).get('cell')
      if (!urlQueryApplied.current && requestedCell && /^\d+$/.test(requestedCell) && usable.some(d => d.id === requested)) {
        setMode('cell'); setCellId(requestedCell); urlQueryApplied.current = true
      }
    }).catch((err: Error) => { if (!cancelled) { setStatusError(err.message); setReady(false) } })
      .finally(() => { if (!cancelled) setStatusLoading(false) })
    return () => { cancelled = true }
  }, [statusAttempt])

  useEffect(() => {
    if (!source) return
    let cancelled = false
    setOptions(null); setOptionsError('')
    fetchQueryOptions(source).then((data) => {
      if (cancelled) return
      setOptions(data)
      setCellType((current) => data.cell_types.some((t) => t.label === current) ? current : (data.cell_types.find(t=>t.label===new URLSearchParams(window.location.search).get('cell_type'))?.label || data.cell_types.find((t) => t.label === 'microglial cell')?.label || data.cell_types[0]?.label || ''))
    }).catch((err: Error) => { if (!cancelled) setOptionsError(err.message) })
    return () => { cancelled = true }
  }, [source, optionsAttempt])

  useEffect(() => {
    if (!source || !showMap || mode === 'vector') return
    let cancelled = false
    setAtlas(null); setAtlasError(''); setAtlasLoading(true)
    fetchAtlasUmap(source, 12000).then((data) => { if (!cancelled) setAtlas(data) })
      .catch((err: Error) => { if (!cancelled) setAtlasError(err.message) })
      .finally(() => { if (!cancelled) setAtlasLoading(false) })
    return () => { cancelled = true }
  }, [source, showMap, mode])

  function changeSource(id: string) {
    setStatusError('')
    markerVersion.current += 1
    requestVersion.current += 1
    setView('source'); setSource(id); setCellType(''); setTypeSearch(''); setSourceDisease(''); setSourceTissue('')
    setTargetDisease(''); setTargetTissue(''); setExcludeDonor(false); setReferences([]); setScope('all')
    setCellId(''); setIdsText(''); setSelectedIds([]); setProfile(null); setResult(null)
    setMarkers(null); setMarkersError(''); setMarkersLoading(false); setError(''); setHighlighted(null)
  }
  const onSelection = useCallback((ids: number[]) => { markerVersion.current += 1; setSelectedIds(ids); setMarkers(null); setMarkersError(''); setMarkersLoading(false) }, [])
  async function chooseCell(id: number, datasetId = source) {
    if (busy) return
    if (datasetId !== source) changeSource(datasetId)
    setMode('cell'); setCellId(String(id)); setProfile(null); setError('')
    const version = ++requestVersion.current
    try {
      const data = await fetchCellProfile(datasetId, id)
    if (version === requestVersion.current) {setProfile(data);setCellType(data.cell_type || '')}
    } catch (err) { if (version === requestVersion.current) setError(err instanceof Error ? err.message : String(err)) }
  }
  function reuseCell(hit: SearchHit) {
    if (busy) return
    void chooseCell(hit.local_id ?? hit.id, hit.dataset_id || source)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }
  async function exampleCell() {
    if (!source || busy) return
    const version = ++requestVersion.current
    markerVersion.current += 1; setBusy(true); setError('')
    try {
      const data = await sampleCell(source, cellType || undefined, seed)
      if (version !== requestVersion.current) return
      setMode('cell'); setCellId(String(data.local_id ?? data.id)); setProfile(data)
    } catch (err) { if (version === requestVersion.current) setError(err instanceof Error ? err.message : String(err)) }
    finally { if (version === requestVersion.current) setBusy(false) }
  }
  async function execute(query: SavedQuery) {
    const version = ++requestVersion.current
    markerVersion.current += 1; setBusy(true); setError(''); setMarkers(null); setMarkersError(''); setMarkersLoading(false)
    try {
      let data: SearchResult
      if (query.endpoint === 'population') data = await runCohortSearch(query.body as Parameters<typeof runCohortSearch>[0])
      else if (query.endpoint === 'selection') data = await runSearchFromCells(query.body as Parameters<typeof runSearchFromCells>[0])
      else data = await runSearch(query.body as Parameters<typeof runSearch>[0])
      if (version !== requestVersion.current) return
      setResult(data); setSavedRequest(query); setHighlighted(null)
      setView('results')
    } catch (err) { if (version === requestVersion.current) setError(err instanceof Error ? err.message : String(err)) }
    finally { if (version === requestVersion.current) setBusy(false) }
  }
  async function search(queryMode = mode, mapOnly = false) {
    try {
      if (!ready || (queryMode !== 'vector' && !source)) throw new Error('Choose an available source atlas or use an external vector.')
      if (!Number.isInteger(k) || k < 1 || k > 500 || !Number.isInteger(ef) || ef < 1 || ef > 2000) throw new Error('Use 1–500 neighbors per atlas and search effort between 1 and 2,000.')
      if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647 || !Number.isInteger(representatives) || representatives < 1 || representatives > 32) throw new Error('Use a nonnegative integer seed and 1–32 representatives.')
      const activeScope = queryMode === 'vector' ? vectorScope : scope
      const targetIds = activeScope === 'within' ? [source] : activeScope === 'all' ? datasets.map(d => d.id) : activeScope === 'cross' ? datasets.filter(d => d.id !== source).map(d => d.id) : references
      if (!targetIds.length) throw new Error('Select at least one reference atlas.')
      const common: ReferenceOptions = { per_atlas: true, reference_scope: activeScope, filter_dataset_ids: targetIds, target_disease: targetDisease.trim() || undefined, target_tissue: targetTissue.trim() || undefined, exclude_same_donor: queryMode === 'vector' ? false : excludeDonor, k, ef }
      let query: SavedQuery
      if (queryMode === 'population') {
        if (!cellType) throw new Error('Select an annotated cell type.')
        query = { endpoint: 'population', body: { ...common, dataset_id: source, cell_type: cellType, disease: sourceDisease || undefined, tissue: sourceTissue || undefined, representative_n: representatives, seed } }
      } else if (queryMode === 'cell') {
        if (!/^\d+$/.test(cellId.trim())) throw new Error('Enter a nonnegative integer local cell ID.')
        const actual = await fetchCellProfile(source, Number(cellId))
        setProfile(actual); setCellType(actual.cell_type || '')
        query = { endpoint: 'cell', body: { ...common, dataset_id: source, query_id: Number(cellId) } }
      } else if (queryMode === 'selection') {
        const parts = !mapOnly && idsText.trim() ? idsText.trim().split(/[\s,;]+/) : []
        if (parts.some((part) => !/^\d+$/.test(part))) throw new Error('Cell IDs must be nonnegative integers separated by commas or spaces.')
        const ids = parts.length ? [...new Set(parts.map(Number))] : selectedIds
        if (!ids.length || ids.length > MAX_QUERY_CELLS) throw new Error('Select or enter between 1 and ' + formatNumber(MAX_QUERY_CELLS) + ' cells. A UMAP selection uses sampled points only.')
        query = { endpoint: 'selection', body: { ...common, dataset_id: source, local_ids: ids, selection_method: selectionMethod, group_count: groupCount, representative_n: representatives, seed, exclude_query_cells: true } }
      } else {
        const parsed = parseVectorInput(vector)
        const values = parsed.vector
        const declaredModel = parsed.modelId || vectorModel.trim()
        if (values.length !== (vectorReference?.dim || 50)) throw new Error(`Supply exactly ${vectorReference?.dim || 50} values; received ${values.length}.`)
        if (parsed.modelId && vectorModel.trim() && parsed.modelId !== vectorModel.trim()) throw new Error('The JSON model_id conflicts with the declared model ID.')
        if (!declaredModel || declaredModel !== vectorReference?.model_id) throw new Error('Declare the active model ID used to generate your vector. For raw expression, use Workspace for automatic projection.')
        query = { endpoint: 'vector', body: { ...common, vector: values, model_id: declaredModel } }
      }
      await execute(query)
    } catch (err) { setError(err instanceof Error ? err.message : String(err)) }
  }
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    if (params.get('autorun') !== '1' || autoStarted.current || !ready || !options || !source) return
    if (options.dataset_id !== source || source !== params.get('dataset')) return
    const requestedType = params.get('cell_type')
    if (!options.cell_types.some(t => t.label === requestedType)) {
      autoStarted.current = true
      setError('This cell type is unavailable in the source atlas. Please select another.')
      return
    }
    if (cellType !== requestedType) return
    autoStarted.current = true
    void search('population')
  }, [ready, options, source, cellType])

  async function selectionMarkers() {
    if (selectedIds.length < 3 || markersLoading || busy) return
    const ids = [...new Set(selectedIds)]
    const version = ++markerVersion.current
    setView('markers'); setMarkersLoading(true); setMarkersError(''); setMarkers(null)
    try {
      // The selected source cells are the foreground; ANN hits are never used here.
      const data = await runMarkers({ dataset_id: source, local_ids: ids, n_genes:40, background_n:800, seed })
      if (version === markerVersion.current) setMarkers(data)
    } catch (err) { if (version === markerVersion.current) setMarkersError(err instanceof Error ? err.message : String(err)) }
    finally { if (version === markerVersion.current) setMarkersLoading(false) }
  }
  const visibleTypes = (options?.cell_types || []).filter((t) => t.label.toLowerCase().includes(typeSearch.toLowerCase()))
  const currentTypeHidden = cellType && !visibleTypes.some((t) => t.label === cellType)
  const referenceIds = effectiveScope === 'within' ? [source] : effectiveScope === 'all' ? datasets.map(d => d.id) : effectiveScope === 'cross' ? datasets.filter(d => d.id !== source).map(d => d.id) : references
  const basisAtlas = mode === 'vector' ? vectorReference : sourceAtlas
  const sharedScope = !!basisAtlas?.representation_group && referenceIds.length > 0 && referenceIds.every(id => datasets.find(d => d.id === id)?.representation_group === basisAtlas.representation_group)
  const crossScope = !sharedScope && referenceIds.some(id => id !== source)
  const resultPanel = <div className="ann-result-anchor">{result ? <SearchResults key={result.provenance?.timestamp || 'result'} result={result} request={savedRequest} onReuse={reuseCell} onHighlight={setHighlighted} onMarkers={() => void selectionMarkers()} markersLoading={markersLoading || busy} /> : <div className="empty-state ann-before-search"><p className="section-kicker">FROM MATCHES TO EVIDENCE</p><h2>Your neighborhood report appears here</h2><p>See the leading cell-type labels, reference background frequencies, donor and condition context, and evidence for every representative query.</p><p className="ann-footnote">No results are pre-filled. Define a query above to retrieve real reference cells.</p></div>}</div>
  return <section className="page ann-workspace">

    <div className="page-heading"><div><p className="section-kicker">ANN RETRIEVAL · {nTotal == null ? 'REFERENCE INDEX' : `${formatNumber(nTotal)} INDEXED CELLS`}</p><h1 className="section-title">Cell search results</h1><p className="hero-lead">{cellType || "Define a query to explore similar cells"}</p></div><div className="action-row"><Link className="text-link" to="/">← New search</Link><Link className="text-link" to="/guide#search">Interpret results →</Link></div></div>
    {statusLoading && <p role="status" className="notice">Connecting to the search index…</p>}
    {statusError && <div role="alert" className="error-banner">{statusError} <button className="btn-text" onClick={() => setStatusAttempt((v) => v + 1)}>Retry index status</button></div>}
    <AnalysisWorkspace parameters={
    <form className="ann-query-form" onSubmit={(event) => { event.preventDefault(); void search() }}>
      <fieldset disabled={busy || !ready}>
        <div className="ann-query-grid">
          <section className="panel ann-source-panel"><p className="section-kicker">01 / DEFINE YOUR QUERY</p><h2>{mode === 'vector' ? 'Bring your own vector' : 'Choose the cells to investigate'}</h2>

            <div className="ann-query-modes" aria-label="Query method">{MODES.map((m) => <button key={m.id} type="button" className={mode === m.id ? 'active' : ''} aria-pressed={mode === m.id} onClick={() => { setMode(m.id); if (m.id === 'selection') setView('source') }}>{m.label}</button>)}</div><p className="ann-footnote">{MODES.find((m) => m.id === mode)?.description}</p>
            {mode !== 'vector' && <><label>Source atlas<select value={source} onChange={(event) => changeSource(event.target.value)}><option value="" disabled>Choose a compatible source atlas</option>{datasets.map((d) => <option key={d.id} value={d.id}>{d.title} ({formatNumber(d.n_cells || 0)} cells)</option>)}</select></label></>}
            {mode !== 'vector' && !options && !optionsError && <p className="muted" role="status">Loading source annotations…</p>}
            {mode !== 'vector' && optionsError && <p className="error-banner" role="alert">{optionsError} <button type="button" className="btn-text" onClick={() => setOptionsAttempt((v) => v + 1)}>Retry annotations</button></p>}
            {(mode === 'population' || mode === 'cell') && <><label>Find a cell type<input type="search" value={typeSearch} placeholder="Search source cell-type annotations" onChange={(event) => setTypeSearch(event.target.value)} /></label><label>Source cell type<select value={cellType} onChange={(event) => {setCellType(event.target.value);if(mode==='cell'){setCellId('');setProfile(null)}}}><option value="">{mode === 'cell' ? 'Any type (example sampling)' : 'Choose a cell type'}</option>{currentTypeHidden && <option value={cellType}>{cellType} (current selection)</option>}{visibleTypes.map((t) => <option key={t.label} value={t.label}>{t.label} · {formatNumber(t.count)}</option>)}</select></label>{typeSearch && !visibleTypes.length && <p className="muted">No source labels match this search.</p>}</>}
            {mode === 'population' && <details className="compact-details"><summary>Source condition & tissue{sourceDisease || sourceTissue ? ' · filters applied' : ''}</summary><div className="ann-field-grid"><label>Source condition<select value={sourceDisease} onChange={(event) => setSourceDisease(event.target.value)}><option value="">All reported conditions</option>{options?.diseases.map((d) => <option key={d.label} value={d.label}>{d.label} · {formatNumber(d.count)}</option>)}</select></label><label>Source tissue<select value={sourceTissue} onChange={(event) => setSourceTissue(event.target.value)}><option value="">All tissues</option>{options?.tissues.map((d) => <option key={d.label} value={d.label}>{d.label} · {formatNumber(d.count)}</option>)}</select></label></div><p className="ann-footnote">Cell and condition counts above describe the entire source atlas. The search verifies their intersection and samples representatives across reported donors when available.</p></details>}
            {mode === 'cell' && <><label>Local cell ID<input type="text" inputMode="numeric" value={cellId} placeholder={`0–${Math.max((sourceAtlas?.n_cells || 1) - 1, 0)}`} onChange={(event) => { setCellId(event.target.value); setProfile(null) }} /></label><div className="action-row"><button type="button" className="action-secondary" onClick={() => void exampleCell()}>Choose example cell</button><button type="button" className="btn-text" disabled={!/^\d+$/.test(cellId)} onClick={() => void chooseCell(Number(cellId))}>Inspect this cell</button></div>{profile && <div className="ann-query-preview"><strong>#{profile.local_id ?? profile.id} · {profile.cell_type || 'Unannotated'}</strong><p>{profile.disease || 'Condition unreported'} · {profile.tissue || 'Tissue unreported'} · Donor: {profile.donor || 'unreported'}</p></div>}</>}
            {mode === 'selection' && <><label>Selection query method<select value={selectionMethod} onChange={e => setSelectionMethod(e.target.value as 'robust_groups' | 'representatives')}><option value="robust_groups">Subgroup robust centers · all selected cells</option><option value="representatives">Sampled cells · individual queries</option></select></label>{selectionMethod === 'robust_groups' && <><label>Subgroups<select value={groupCount} onChange={e => setGroupCount(Number(e.target.value))}><option value={0}>Automatic · up to 6 groups</option>{[1,2,3,4,5,6].map(n => <option key={n} value={n}>{n === 1 ? '1 · one robust center' : `${n} groups`}</option>)}</select></label><p className="ann-footnote">Every selected cell contributes. Expression-based subgroups use geometric-median centers to reduce the influence of distant cells. Automatic groups are exploratory; inspect rare states with a chosen group count.</p></>}<p className="notice">{selectedIds.length ? `${selectedIds.length} cells selected from the sampled UMAP.` : 'Draw a box in the atlas map below, or paste local cell IDs.'}</p><details className="compact-details"><summary>Enter cell IDs instead</summary><label>Local cell IDs (override map selection)<textarea rows={3} value={idsText} onChange={(event) => setIdsText(event.target.value)} placeholder="e.g. 103, 284, 901" /></label></details></>}
            {mode === 'vector' && <>
              <FilePicker label="Import vector file" accept=".txt,.csv,.json" filename={vectorFile} onFile={async file => {
                try {
                  if (file.size > 1024 * 1024) throw new Error('Use a single vector file smaller than 1 MB. For matrices, open Workspace.')
                  const text = await file.text(); const parsed = parseVectorInput(text)
                  if (parsed.vector.length !== (vectorReference?.dim || 50)) throw new Error(`Expected ${vectorReference?.dim || 50} values; received ${parsed.vector.length}.`)
                  setVector(text); setVectorModel(parsed.modelId || ''); setVectorFile(file.name); setError('')
                } catch (err) { setError(err instanceof Error ? err.message : String(err)) }
              }} />
              <label>{vectorReference?.dim || 50}-dimensional reference vector<textarea rows={5} value={vector} onChange={event => { setVector(event.target.value); setVectorFile('') }} placeholder="Paste numbers, a JSON array, or {&quot;model_id&quot;: &quot;…&quot;, &quot;vector&quot;: […]}" /></label>
              <p className="ann-footnote" role="status">{vectorCount == null ? 'TXT / CSV: numbers separated by commas, spaces or newlines. JSON: one numeric array or a vector object.' : `${vectorCount} / ${vectorReference?.dim || 50} numeric values`}</p>
              <label>Embedding model ID<input value={vectorModel} onChange={event => setVectorModel(event.target.value)} placeholder="Declare the model used to generate this vector" /></label>
              <details className="compact-details"><summary>Which vectors can I use?</summary><p className="ann-footnote">Use a new cell or sample projected with the frozen reference model. Matching dimension alone does not make independently fitted PCA vectors compatible.</p><p className="ann-footnote">Active model: {vectorReference?.model_id}</p><a className="text-link" href="/api/representation/model" target="_blank" rel="noreferrer">Model specification →</a></details>
              <Link className="text-link" to="/workspace">Raw gene expression or multiple vectors? Open Workspace →</Link>
            </>}
          </section>
          <section className="panel ann-reference-panel"><p className="section-kicker">02 / CHOOSE THE REFERENCE</p><h2>Define where to look</h2><label>Reference scope<select value={effectiveScope} onChange={(event) => { if (mode === 'vector') setVectorScope(event.target.value as 'all' | 'custom'); else setScope(event.target.value as Scope); setTargetDisease(''); setTargetTissue('') }}>{mode !== 'vector' && <option value="within">Source atlas only</option>}<option value="all">All atlases</option>{mode !== 'vector' && <option value="cross">All other atlases</option>}<option value="custom">Custom atlases</option></select></label>
            {effectiveScope === 'custom' && <div className="ann-reference-list">{datasets.map((d) => <label key={d.id}><input type="checkbox" checked={references.includes(d.id)} onChange={(event) => setReferences((ids) => event.target.checked ? [...ids, d.id] : ids.filter((id) => id !== d.id))} /><span>{d.title}</span></label>)}</div>}
            {sharedScope && <details className="compact-details"><summary>Unified representation</summary><p className="ann-footnote">{basisAtlas?.representation_kind==='harmony_symphony'?'All selected atlases use a frozen Harmony reference; new data are mapped with Symphony. Source UMAPs retain their original atlas coordinates.':'All selected atlases share one frozen gene panel and PCA model. Batch effects are not corrected.'}</p><p className="ann-footnote">Model: {basisAtlas?.model_id || basisAtlas?.representation_group}</p></details>}
            {crossScope && <details className="compact-details"><summary>Representation notes</summary><p className="ann-footnote">Cross-atlas exploration: the current index contains independently computed PCA coordinates. Matches require an aligned representation before they can be treated as cross-atlas biological validation.</p></details>}
            <details className="compact-details"><summary>{mode === 'vector' ? 'Reference filters' : 'Reference filters & donor exclusion'}{targetDisease || targetTissue || excludeDonor ? ' · active' : ''}</summary><div className="ann-field-grid"><label>Reference condition<input value={targetDisease} onChange={(event) => setTargetDisease(event.target.value)} list="ann-conditions" placeholder="All conditions; e.g. normal" /><datalist id="ann-conditions">{options?.diseases.map((d) => <option key={d.label} value={d.label} />)}</datalist></label><label>Reference tissue<input value={targetTissue} onChange={(event) => setTargetTissue(event.target.value)} list="ann-tissues" placeholder="All tissues" /><datalist id="ann-tissues">{options?.tissues.map((d) => <option key={d.label} value={d.label} />)}</datalist></label></div><p className="ann-footnote">Reference filters match exact annotation text. Normal-only matches describe similarity to normal-labeled cells; they do not test a disease effect.</p>
            {mode !== 'vector' && <><label className="ann-check"><input type="checkbox" checked={excludeDonor} disabled={!options?.donor_available} onChange={(event) => setExcludeDonor(event.target.checked)} /><span>Exclude the query's reported donors</span></label><p className="ann-footnote">Query cells are always excluded. Donor exclusion checks retrieval outside the sampled query donors; it does not create an independent annotation benchmark.</p></>}</details>
            <h3 className="ann-depth-title">Search depth</h3><div className="ann-depth-presets">{(Object.entries(DEPTHS) as [keyof typeof DEPTHS, { k: number; ef: number }][]).map(([name, value]) => <button type="button" key={name} aria-pressed={k === value.k && ef === value.ef} className={k === value.k && ef === value.ef ? 'active' : ''} onClick={() => { setK(value.k); setEf(value.ef) }}>{name}<small>{value.k} per atlas</small></button>)}</div>
            <details className="technical-details"><summary>{mode === 'selection' && selectionMethod === 'robust_groups' ? 'Search settings' : 'Sampling & search settings'}</summary><div className="ann-field-grid"><label>Neighbors per atlas (k)<input type="number" required min={1} max={500} value={k} onChange={(event) => setK(Number(event.target.value))} /></label><label>Search effort (ef)<input type="number" required min={1} max={2000} value={ef} onChange={(event) => setEf(Number(event.target.value))} /></label>{mode !== 'vector' && !(mode === 'selection' && selectionMethod === 'robust_groups') && <><label>Representative cells<input type="number" required min={1} max={32} value={representatives} onChange={(event) => setRepresentatives(Number(event.target.value))} /></label><label>Random seed<input type="number" required min={0} max={2147483647} value={seed} onChange={(event) => setSeed(Number(event.target.value))} /></label></>}</div><p className="ann-footnote">{mode === 'selection' && selectionMethod === 'robust_groups' ? 'All selected cells contribute to subgroup centers. Each center retrieves up to k neighbors per atlas. The combined report balances subgroup size within each atlas and removes duplicates.' : 'Groups query up to this many representatives. Each representative retrieves up to k neighbors per atlas. Query overlap helps select each atlass results, which are displayed by minimum distance.'} More search effort can improve ANN recall but does not calibrate biological confidence.</p></details>
          </section>
        </div>
        {(mode !== 'selection' || idsText.trim()) && <div className="ann-run-bar"><p>{mode === 'selection' && selectionMethod === 'robust_groups' ? 'All selected cells · subgroup robust centers · source-cell exclusion' : mode === 'vector' ? 'External vector · existing reference cells' : mode === 'population' || mode === 'selection' ? 'Per-cell ANN · representative queries · source-cell exclusion' : 'ANN neighborhood · source-cell exclusion'}<small>First use can take longer while the graph and annotations load.</small></p><button type="submit" className="action-primary" disabled={mode === 'population' && !cellType}>{busy ? 'Retrieving neighborhood…' : 'Run ANN search →'}</button></div>}
      </fieldset>
    </form>
    }>
    {busy && <div className="notice" role="status" aria-live="polite">Retrieving reference neighbors and their annotations. The current request settings are fixed while the search runs.</div>}
    {error && <div className="error-banner" role="alert">{error}</div>}
    <WorkspaceViews active={activeView} onChange={setView} views={[
      { id: 'results', label: 'Results', content: resultPanel },
      ...(mode !== 'vector' ? [
        { id: 'source' as const, label: 'Source UMAP', content: <>
          <p className="ann-footnote">Selections use a reproducible sample of up to 12,000 cells.</p>
    {showMap && <div className="selection-toolbar"><div><strong>{selectedIds.length ? `${selectedIds.length} selected cells` : 'Select cells on the UMAP'}</strong><small>Marker analysis uses your selected cells directly.</small></div></div>}
    <div id="atlas-map" className={`ann-map-area ${busy ? 'is-loading' : ''}`}>{atlasError && <p className="error-banner" role="alert">{atlasError} You can still search a cell population or use cell IDs.</p>}<SearchViz key={source} result={result} atlas={atlas} atlasLoading={atlasLoading} datasets={datasets} datasetId={source} highlightedKey={highlighted} onPickAtlasCell={(id) => void chooseCell(id)} onSelectNeighbor={reuseCell} onHoverNeighbor={setHighlighted} onSelectionChange={onSelection} selectionCount={selectedIds.length} onMarkersSelection={() => void selectionMarkers()} onSearchSelection={() => {setMode('selection'); setIdsText(''); void search('selection', true)}} selectionBusy={busy || markersLoading} /></div>
        </> },
        ...(markersLoading || markersError || markers ? [{ id: 'markers' as const, label: 'Selection markers', content:
    <div className="ann-selection-markers">
      {markersLoading && <p className="notice" role="status">Computing marker genes for the selected UMAP cells…</p>}
      {markersError && <p className="error-banner" role="alert">{markersError} Try a smaller selection.</p>}
      {markers && <><p className="section-kicker">UMAP SELECTION / {markers.dataset_id}</p><h2>Marker genes of your selected cells</h2><p className="notice">Foreground: {markers.n_requested??markers.n_selected} submitted cells from your UMAP selection; {markers.n_selected} analyzed after sampling. Background: {markers.n_background} other cells from the same atlas. This analysis uses selected source cells directly and does not require ANN retrieval. UMAP shows a sampled atlas, so cells absent from the map are not included.</p><MarkersPanel markers={markers} formatNumber={formatNumber}/></>}
    </div>
        }] : []),
      ] : []),
    ]} />
    </AnalysisWorkspace>
  </section>
}













