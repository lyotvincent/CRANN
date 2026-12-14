import { MAX_QUERY_CELLS, MAX_QUERY_MB } from '../queryLimits'
import { lazy, Suspense, useEffect, useEffectEvent, useMemo, useRef, useState, type ReactNode } from 'react'
import FilePicker from '../components/FilePicker'
import { builtInSourceAtlases, customH5adDemos, DIRECT_QUERY_ACCEPT, isDirectQueryFile, modes, type ExpressionScale, type Mode } from '../searchModes'
import { WORKSPACE_UMAP_SAMPLE_SIZE } from '../components/umapViewerLayout'
import { useLocation, useNavigate } from 'react-router-dom'
import { fetchAtlasUmap, fetchSearchStatus, runSearchFromCells, type SearchableDataset, fetchQueryFileJob, fetchQueryFileOptions, fetchQueryFileReport, fetchQueryFileResults, formatNumber, runMarkers, uploadQueryFile, type QueryFileJob, type QueryFileOptions, type QueryFileParams, type QueryFileResults, type SearchResult, type MarkersResult } from '../api'
import SearchResults, { type SavedQuery } from '../components/SearchResults'
import SearchViz, { type AtlasSample } from '../components/SearchViz'
import type { SourceComparison } from '../components/SourceComparisonUmap'
import CrossDatasetResults from '../components/CrossDatasetResults'
import { referenceCellKey } from '../components/referenceAtlasResults'
import type { SearchHit } from '../api'
import AnalysisWorkspace from '../components/AnalysisWorkspace'
import WorkspaceViews from '../components/WorkspaceViews'
import MarkersPanel from '../components/MarkersPanel'
import type { CustomH5adHandle } from '../components/CustomH5adSearch'

const CustomH5adSearch = lazy(() => import('../components/CustomH5adSearch'))
type QueryMode = 'file' | 'selection' | 'custom'
type ReturnMode = 'cross' | 'pooled' | 'per-atlas'
const DEFAULT_SEARCH_EFFORT = 128
const DEFAULT_NEIGHBORS = 100
const QUERY_FORM_ID = 'workspace-query-form'
const CUSTOM_COMPARISON_KEY = 'crann.custom-comparison'

type DirectScale = ExpressionScale | 'auto'

function directInputScale(scale: DirectScale) {
  if (scale === 'auto') return 'auto'
  return scale === 'log1p' ? 'log1p_total_1e4' : 'counts'
}

const directScaleLabels = {
  counts: 'Raw counts',
  linear: 'Linear normalized (no log)',
  log1p: 'Log1p normalized',
} satisfies Record<ExpressionScale, string>

type CustomComparison = { jobId: string; source: SourceComparison }

function storedCustomComparison(jobId: string | null): CustomComparison | undefined {
  if (!jobId) return
  try {
    const saved = JSON.parse(sessionStorage.getItem(CUSTOM_COMPARISON_KEY) || 'null') as CustomComparison | null
    if (saved?.jobId === jobId) return saved
  } catch { /* The current page can still show its in-memory comparison. */ }
}

function ParameterField({ id, label, help, children }: { id: string; label: string; help: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  return <div className="query-field">
    <div className="parameter-field-heading">
      <label htmlFor={id}>{label}</label>
      <button type="button" className="workspace-mode-help-button parameter-help-button"
        aria-label={`About ${label}`} aria-expanded={open} aria-controls={`${id}-help`}
        onClick={() => setOpen(current => !current)}
        onKeyDown={event => { if (event.key === 'Escape') setOpen(false) }}>?</button>
    </div>
    <p id={`${id}-help`} className="parameter-help-text" hidden={!open}>{help}</p>
    {children}
  </div>
}

export default function QueryUpload({ activePage }: { activePage: boolean }) {
  const navigate=useNavigate()
  const location=useLocation()
  const searchParams = new URLSearchParams(location.search)
  const bookmarkedJob = searchParams.get('job')
  const fromBuiltIn = searchParams.get('mode') === 'selection'
  const fromCustomJob = searchParams.get('mode') === 'custom'
  const initialAtlas = searchParams.get('atlas')
  const incomingFile=location.state?.queryFile instanceof File ? location.state.queryFile as File : null
  const incomingH5ad = location.state?.customH5ad instanceof File ? location.state.customH5ad as File : null
  const requestedDemo = location.state?.customDemo
  const incomingDemo = customH5adDemos.find(demo => demo.id === (requestedDemo === true ? 'pbmc3k' : requestedDemo))
  const fromCustom = Boolean(incomingH5ad || incomingDemo)
  const incomingJob = location.state?.queryJob as QueryFileJob | undefined
  const [options,setOptions]=useState<QueryFileOptions|null>(null),[attempt,setAttempt]=useState(0)
  const [uploadedReturnMode, setUploadedReturnMode] = useState<Exclude<ReturnMode, 'cross'>>(
    incomingJob?.options.per_atlas ? 'per-atlas' : 'pooled',
  )
  const [sourceReturnMode, setSourceReturnMode] = useState<ReturnMode>('cross')
  const [referencePickerOpen, setReferencePickerOpen] = useState(false)
  const referencePicker = useRef<HTMLDivElement>(null)
  const referencePickerButton = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (!referencePickerOpen) return
    function closeOutside(event: PointerEvent) {
      if (event.target instanceof Node && !referencePicker.current?.contains(event.target)) {
        setReferencePickerOpen(false)
      }
    }
    document.addEventListener('pointerdown', closeOutside)
    return () => document.removeEventListener('pointerdown', closeOutside)
  }, [referencePickerOpen])
  const [scope, setScope] = useState<'all' | 'custom'>(incomingJob?.options.filter_dataset_ids?.length ||
    (incomingJob && incomingJob.options.dataset_id !== 'union') ? 'custom' : 'all')
  const [referenceIds, setReferenceIds] = useState<string[]>(incomingJob?.options.filter_dataset_ids ??
    (incomingJob && incomingJob.options.dataset_id !== 'union' ? [incomingJob.options.dataset_id] : []))
  const [file, setFile] = useState<File | null>(incomingFile)
  const [directScaleOverride, setDirectScaleOverride] = useState<DirectScale | null>(null)
  const [pendingDirectFile, setPendingDirectFile] = useState<File | null>(
    !bookmarkedJob && !incomingJob ? incomingFile : null,
  )
  const lastAutoFile = useRef<File | null>(null)
  const [k,setK]=useState(incomingJob?.options.k ?? DEFAULT_NEIGHBORS)
  const [error,setError]=useState(''),[uploading,setUploading]=useState(false),[job,setJob]=useState<QueryFileJob|null>(incomingJob || null)
  const detectedDirectScale = job?.expression_detection
  const directScale = directScaleOverride ?? detectedDirectScale?.scale ??
    (job?.options.expression_scale === 'log1p_total_1e4' ? 'log1p'
      : job?.options.expression_scale === 'counts' ? 'counts' : 'auto')
  const showDirectScaleReminder = directScaleOverride === 'auto' ||
    (directScaleOverride === null && (directScale === 'auto' || Boolean(detectedDirectScale)))
  const [result,setResult]=useState<QueryFileResults|null>(null),[report,setReport]=useState<SearchResult|null>(null)
  const [selected,setSelected]=useState<number|null>(null),[reportLoading,setReportLoading]=useState(false),[reportError,setReportError]=useState('')
  const [markers,setMarkers]=useState<MarkersResult|null>(null),[markerBusy,setMarkerBusy]=useState(false),[markerError,setMarkerError]=useState('')
  const [mapSelection, setMapSelection] = useState<{ report: SearchResult; atlasId: string; key: string; token: number }>()
  const [atlasInspection,setAtlasInspection]=useState<{id:string;token:number;groupId?:number|null}|undefined>()
  const [mapGroupId, setMapGroupId] = useState<number | null>(null)
  const [pollAttempt,setPollAttempt]=useState(0)
  const request=useRef(0)
  const initialMode: QueryMode = fromBuiltIn ? 'selection'
    : fromCustomJob || incomingJob?.options.query_source === 'custom_umap' ? 'custom'
    : bookmarkedJob || incomingJob ? 'file'
    : fromCustom ? 'custom'
    : incomingFile ? 'file' : 'selection'
  const [view, setView] = useState<'source' | 'map' | 'report'>(initialMode === 'file' || (initialMode === 'custom' && bookmarkedJob) ? 'map' : 'source')
  const currentMode = useRef<QueryMode>(initialMode)
  const pendingResultJob = useRef<string | null>(null)
  const [queryMode, setQueryMode] = useState<QueryMode>(initialMode)
  const [source, setSource] = useState('')
  const [atlases, setAtlases] = useState<SearchableDataset[]>([])
  const [atlas, setAtlas] = useState<AtlasSample | null>(null)
  const [atlasLoading, setAtlasLoading] = useState(false)
  const [atlasError, setAtlasError] = useState('')
  const [atlasAttempt, setAtlasAttempt] = useState(0)
  const [selectedIds, setSelectedIds] = useState<number[]>([])
  const [selectionBusy, setSelectionBusy] = useState(false)
  const [selectionReport, setSelectionReport] = useState<SearchResult | null>(null)
  const [builtInComparison, setBuiltInComparison] = useState<SourceComparison>()
  const [customComparison, setCustomComparison] = useState(() => storedCustomComparison(bookmarkedJob))
  const [selectionRequest, setSelectionRequest] = useState<SavedQuery | null>(null)
  const [customFile, setCustomFile] = useState<File | null>(incomingH5ad)
  const [customDemo, setCustomDemo] = useState(incomingDemo)
  const [customScale, setCustomScale] = useState<ExpressionScale | ''>(incomingDemo?.scale ?? '')
  const [customVersion, setCustomVersion] = useState(0)
  const [customCount, setCustomCount] = useState(0)
  const [preparingCustom, setPreparingCustom] = useState(false)
  const customViewer = useRef<CustomH5adHandle>(null)
  const isSelection = queryMode === 'selection'
  const isCustom = queryMode === 'custom'
  const customLimit = options?.max_custom_cells ?? MAX_QUERY_CELLS
  const returnMode = isSelection ? sourceReturnMode : uploadedReturnMode
  const excludeSource = returnMode === 'cross'
  const perAtlas = returnMode === 'per-atlas'

  function changeReturnMode(value: string) {
    if (isSelection && value === 'cross') setSourceReturnMode(value)
    else if (value === 'pooled' || value === 'per-atlas') {
      if (isSelection) setSourceReturnMode(value)
      else setUploadedReturnMode(value)
    }
  }

  const referenceOptions = options?.datasets.filter(item => item.id !== 'union' &&
    (!excludeSource || item.id !== source) &&
    (isSelection || item.expression_available)) || []
  const chosenIds = scope === 'custom' ? referenceOptions.filter(item => referenceIds.includes(item.id)).map(item => item.id) : []
  const wantsAll = !!options?.unified && scope === 'all'
  const useUnion = (wantsAll && (!excludeSource || referenceOptions.length > 0)) || chosenIds.length > 1
  const dataset = useUnion ? 'union' : chosenIds[0] ||
    (!options?.unified && scope === 'all' ? referenceOptions[0]?.id || '' : '')
  const filterDatasetIds = dataset === 'union' && scope === 'custom' ? chosenIds : undefined

  function toggleReference(id: string) {
    setReferenceIds(current => current.includes(id) ? current.filter(value => value !== id) :
      options?.unified ? [...current, id] : [id])
  }

  const carriedFile = isCustom
    ? (customFile === incomingH5ad ? incomingH5ad : null)
    : queryMode === 'file' && file === incomingFile ? incomingFile : null
  const needsCustomExpressionScale = isCustom && Boolean(customFile) && !customDemo && !customScale
  const fileJobActive = job?.status === 'queued' || job?.status === 'running'
  const submitting = selectionBusy || preparingCustom || uploading
  const active = submitting || fileJobActive
  const directSearchPending = queryMode === 'file' && !error && Boolean(
    pendingDirectFile || uploading || fileJobActive || (job?.status === 'done' && !result) ||
    (result && selected != null && !report && !reportError),
  )
  const customSearchStatus = submitting ? 'Working…' : fileJobActive ? 'Searching…' : null

  useEffect(() => {
    if (!isSelection || atlases.length) return
    let cancelled = false
    setAtlasError('')
    setAtlasLoading(true)
    fetchSearchStatus().then(status => {
      if (cancelled) return
      const available = builtInSourceAtlases(status.datasets)
      setAtlases(available)
      if (available.length) setSource(current => current || available.find(item => item.id === initialAtlas)?.id || available[0].id)
      else setAtlasError('No source atlas with UMAP is available.')
    }).catch(err => { if (!cancelled) setAtlasError(String(err.message || err)) })
      .finally(() => { if (!cancelled) setAtlasLoading(false) })
    return () => { cancelled = true }
  }, [isSelection, atlases.length, atlasAttempt, initialAtlas])

  useEffect(() => {
    if (!source) return
    let cancelled = false
    setAtlas(null)
    setAtlasError('')
    setAtlasLoading(true)
    fetchAtlasUmap(source, WORKSPACE_UMAP_SAMPLE_SIZE).then(sample => { if (!cancelled) setAtlas(sample) })
      .catch(err => { if (!cancelled) setAtlasError(String(err.message || err)) })
      .finally(() => { if (!cancelled) setAtlasLoading(false) })
    return () => { cancelled = true }
  }, [source, atlasAttempt])

  const [helpMode, setHelpMode] = useState<Mode | null>(null)
  function switchMode(mode: QueryMode) {
    setHelpMode(null)
    currentMode.current = mode
    setQueryMode(mode)
    setError('')
    setAtlasInspection(undefined)
    if (mode !== 'custom') setCustomCount(0)
    setView(mode === 'file' ? 'map' : 'source')
  }

  async function submitSelection() {
    if (active || !source || !dataset) return
    if (!selectedIds.length || selectedIds.length > MAX_QUERY_CELLS) {
      setError('Select between 1 and ' + formatNumber(MAX_QUERY_CELLS) + ' cells on the source UMAP.')
      return
    }
    if (!Number.isInteger(k) || k < 1 || k > 500) {
      setError('Enter a neighbor count between 1 and 500.')
      return
    }
    const body = {
      dataset_id: source,
      local_ids: selectedIds,
      reference_scope: wantsAll ? (excludeSource ? 'cross' as const : 'all' as const) : 'custom' as const,
      filter_dataset_ids: wantsAll ? undefined : filterDatasetIds || [dataset],
      selection_method: 'robust_groups' as const,
      per_atlas: perAtlas, k, ef: DEFAULT_SEARCH_EFFORT,
    }
    setSelectionBusy(true)
    setError('')
    setAtlasInspection(undefined)
    try {
      const comparison = atlas?.dataset_id === source ? {
        title: atlases.find(item => item.id === source)?.title || source,
        x: atlas.umap_1, y: atlas.umap_2, ids: atlas.ids, labels: atlas.cell_types, selected: body.local_ids,
      } : undefined
      setSelectionReport(await runSearchFromCells(body))
      setBuiltInComparison(comparison)
      setMapGroupId(null)
      setSelectionRequest({ endpoint: 'selection', body })
      setView('map')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSelectionBusy(false)
    }
  }

  useEffect(()=>{
    let cancelled=false;setError('')
    fetchQueryFileOptions().then(data=>{if(cancelled)return;setOptions(data)}).catch((e:Error)=>{if(!cancelled)setError(e.message)})
    return()=>{cancelled=true}
  },[attempt])
  const [pendingJobRoute, setPendingJobRoute] = useState<{ id: string; custom: boolean } | null>(null)
  useEffect(() => {
    if (!activePage || !pendingJobRoute) return
    setPendingJobRoute(null)
    navigate(`/workspace?job=${pendingJobRoute.id}${pendingJobRoute.custom ? '&mode=custom' : ''}`, {
      replace: true, state: pendingJobRoute.custom ? location.state : undefined,
    })
  }, [activePage, pendingJobRoute, navigate, location.state])

  const visibleJobId = pendingJobRoute?.id || bookmarkedJob || job?.id
  useEffect(()=>{
    if(!visibleJobId)return
    let cancelled=false;let timer:number|undefined
    async function poll(id:string){
      try{
        const data=await fetchQueryFileJob(id);if(cancelled)return;setJob(data.job);setError('')
        if(data.job.status==='done'){
          const completed=await fetchQueryFileResults(id);if(cancelled)return
          const firstResult = completed.rows.find(row => row.status === 'done')
          pendingResultJob.current = firstResult ? id : null
          setResult(completed)
          const custom = completed.options.query_source === 'custom_umap'
          const grouped = custom || completed.n_groups != null
          setSelected(firstResult ? (grouped ? -1 : firstResult.index) : null)
          setMapGroupId(null)
          if (custom) {
            if (currentMode.current === 'file' && !incomingFile && bookmarkedJob === id) {
              currentMode.current = 'custom'
              setQueryMode('custom')
            }
          }
        } else if (data.job.status === 'queued' || data.job.status === 'running') {
          timer = window.setTimeout(() => void poll(id), 1500)
        }
      }catch(e){
        if(cancelled)return
        const message=e instanceof Error?e.message:String(e)
        if(message==='Unknown query job.'){
          setJob(null);setResult(null);setSelected(null)
          setError('This query job is unavailable in this browser. Open the link in the browser that submitted it.')
        }else{
          setError(`${message} The job may still be running; retry status below.`)
        }
      }
    }
    void poll(visibleJobId);return()=>{cancelled=true;window.clearTimeout(timer)}
  },[visibleJobId,pollAttempt])
  useEffect(()=>{
    request.current+=1;const version=request.current
    setReport(null);setMarkers(null);setMarkerBusy(false);setMarkerError('');setReportError('')
    if(!result||selected==null){setReportLoading(false);return}
    setReportLoading(true)
    fetchQueryFileReport(result.job_id,selected).then(data=>{
      if(version!==request.current)return
      setReport(data)
      if(pendingResultJob.current===result.job_id){
        pendingResultJob.current=null
        if(currentMode.current!=='selection')setView('map')
      }
    }).catch((e:Error)=>{if(version===request.current)setReportError(e.message)}).finally(()=>{if(version===request.current)setReportLoading(false)})
  },[result,selected])
  async function runUploadedSearch(input: File, settings: Pick<QueryFileParams,
    'dataset_id' | 'filter_dataset_ids' | 'per_atlas' | 'k' | 'expression_scale'>,
    localComparison?: SourceComparison) {
    if (!options || !settings.dataset_id) { setError('Choose an available reference atlas.'); return }
    setError('')
    if (settings.expression_scale === 'auto') setDirectScaleOverride(null)
    setUploading(true)
    try {
      if (input.size > options.max_mb * 1024 * 1024) throw new Error('File exceeds ' + options.max_mb + ' MB.')
      const { job: nextJob } = await uploadQueryFile(input, {
        ...settings, query_source: isCustom ? 'custom_umap' : undefined,
        kind: 'expression', basis_confirmed: false, model_id: options.model_id, ef: DEFAULT_SEARCH_EFFORT,
      })
      if (localComparison) {
        const comparison = { jobId: nextJob.id, source: localComparison }
        setCustomComparison(comparison)
        try { sessionStorage.setItem(CUSTOM_COMPARISON_KEY, JSON.stringify(comparison)) }
        catch { /* Comparison remains available in the current page. */ }
      }
      setMapGroupId(null)
      setMapSelection(undefined)
      setAtlasInspection(undefined)
      request.current += 1
      setResult(null); setReport(null); setSelected(null); setMarkers(null); setMarkerError(''); setJob(nextJob)
      if (!isCustom) setView('map')
      setPendingJobRoute({ id: nextJob.id, custom: isCustom })
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error))
    } finally {
      setUploading(false)
    }
  }

  function chooseDirectFile(next: File | null) {
    if (next && !isDirectQueryFile(next.name)) { setError('Choose a CSV, TSV, CSV.GZ, TSV.GZ or ZIP file.'); return }
    setError('')
    setFile(next)
    lastAutoFile.current = null
    setPendingDirectFile(next)
  }

  const searchDirectWithDefaults = useEffectEvent((input: File, reference: QueryFileOptions, scale: DirectScale) => {
    setScope('all')
    setReferenceIds([])
    setUploadedReturnMode('pooled')
    setK(DEFAULT_NEIGHBORS)
    const first = reference.datasets.find(atlas => atlas.id !== 'union' && atlas.expression_available)
    void runUploadedSearch(input, {
      dataset_id: reference.unified ? 'union' : first?.id ?? '',
      per_atlas: false, k: DEFAULT_NEIGHBORS, expression_scale: directInputScale(scale),
    })
  })
  useEffect(() => {
    if (queryMode !== 'file' || !pendingDirectFile || !options || submitting ||
        lastAutoFile.current === pendingDirectFile) return
    lastAutoFile.current = pendingDirectFile
    setPendingDirectFile(null)
    searchDirectWithDefaults(pendingDirectFile, options, directScaleOverride ?? 'auto')
  }, [options, pendingDirectFile, directScaleOverride, queryMode, submitting])

  async function submit(event: React.FormEvent) {
    event.preventDefault()
    if (submitting) return
    if (isSelection) return submitSelection()
    try {
      const scale = isCustom ? customScale : directScale
      if (!scale) throw new Error('Choose the expression scale for this query file.')
      if (isCustom) { setPreparingCustom(true); setError('') }
      const input = isCustom && customScale ? await customViewer.current?.exportSelection(customScale) : file
      if (!input) throw new Error(isCustom ? 'Select cells in the custom UMAP first.' : 'Choose a query file first.')
      await runUploadedSearch(input, {
        per_atlas: perAtlas, dataset_id: dataset, filter_dataset_ids: filterDatasetIds, k,
        expression_scale: isCustom ? 'counts' : directInputScale(scale),
      }, isCustom ? customViewer.current?.comparisonSource() : undefined)
    } catch (error) {
      setError(error instanceof Error ? error.message : String(error))
    } finally {
      if (isCustom) setPreparingCustom(false)
    }
  }
  async function inspectMarkers(){
    if(!report||markerBusy)return
    const version=request.current;setMarkerBusy(true);setMarkerError('')
    try{const data=await runMarkers({dataset_id:report.neighbors[0]?.dataset_id||result!.options.dataset_id,local_ids:report.neighbors.map(h=>h.local_id??h.id),n_genes:40,background_n:800,seed:0});if(version===request.current)setMarkers(data)}catch(e){if(version===request.current)setMarkerError(e instanceof Error?e.message:String(e))}finally{if(version===request.current)setMarkerBusy(false)}
  }
  const customSource = isCustom && customComparison?.jobId === result?.job_id ? customComparison?.source : undefined
  const customReport = useMemo(() => {
    if (!isCustom || !report?.subgroups || !customSource?.cellIds) return report
    const labels = new Map(customSource.cellIds.map((cell, index) => [cell, customSource.labels?.[index]]))
    return { ...report, subgroups: report.subgroups.map(group => {
      const counts = new Map<string, number>()
      for (const cell of group.member_cell_ids ?? []) {
        const label = labels.get(cell) || 'Unannotated'
        counts.set(label, (counts.get(label) ?? 0) + 1)
      }
      return { ...group, source_types: [...counts].sort((a, b) => b[1] - a[1]).map(([label, count]) => ({ label, count })) }
    }) }
  }, [report, isCustom, customSource])
  const displayedReport = isSelection ? selectionReport : isCustom ? customReport : report
  const hasGroups = !!displayedReport?.subgroups?.length
  const activeGroup = displayedReport?.subgroups?.find(group => group.id === mapGroupId)
  const comparisonSource = useMemo(() => {
    if (isSelection && builtInComparison) {
      return { ...builtInComparison, selected: activeGroup?.local_ids ?? builtInComparison.selected }
    }
    if (!customSource) return undefined
    const memberIds = activeGroup?.member_cell_ids ?? report?.query.member_cell_ids
    if (!memberIds || !customSource.cellIds) return customSource
    const membership = new Set(memberIds)
    return { ...customSource, selected: customSource.cellIds.flatMap((cell, index) =>
      membership.has(cell) ? [customSource.ids?.[index] ?? index] : []) }
  }, [isSelection, builtInComparison, customSource, activeGroup, report])
  function changeDisplayedGroup(groupId: number | null) {
    setMapGroupId(groupId)
    setMapSelection(undefined)
    setAtlasInspection(undefined)
  }
  const initialCell = mapSelection && mapSelection.report === displayedReport ? mapSelection : undefined
  function locateOnMap(hit: SearchHit, groupId: number | null = null) {
    if (!displayedReport || !hit.dataset_id) return
    setMapGroupId(groupId)
    setMapSelection({ report: displayedReport, atlasId: hit.dataset_id, key: referenceCellKey(hit), token: performance.now() })
    setView('map')
  }
  const reportKey = isSelection ? selectionReport?.provenance?.timestamp : `${result?.job_id}-${selected}`
  const savedRequest: SavedQuery | null = isSelection ? selectionRequest : result
    ? { endpoint: 'vector', body: { job_id: result.job_id, query_index: selected, ...result.options } }
    : null
  const inspectAtlas = (id: string) => {
    setAtlasInspection({ id, token: Date.now(), groupId: hasGroups ? mapGroupId : null })
    setView('report')
  }

  return <section className="page query-upload-page">

    {error&&<div className="error-banner" role="alert">{error} {(!options||error.includes('job may still be running'))&&<button type="button" className="btn-text" onClick={()=>job||bookmarkedJob?setPollAttempt(v=>v+1):setAttempt(v=>v+1)}>Retry {job?'job status':'connection'}</button>}</div>}
    {!isSelection && !uploading && job?.status === 'failed' && <p className="error-banner" role="alert">{job.error || job.message}</p>}
    {!options&&!error&&<p role="status">Loading available reference atlases…</p>}
    <AnalysisWorkspace defaultOpen title="Query settings" parameters={
    <form id={QUERY_FORM_ID} onSubmit={event=>void submit(event)}><fieldset disabled={submitting || (isSelection && fileJobActive) || !options}>
      <div className="query-upload-grid"><div className="panel"><h2 className="query-step"><span aria-hidden="true">1</span>{isSelection ? 'Select source cells' : isCustom ? (carriedFile ? 'Input settings' : 'Select H5AD cells') : 'Choose a query file'}</h2>
        {isCustom && carriedFile && <p className="query-carried-file" title={carriedFile.name}>{carriedFile.name}</p>}
        {isSelection && <>
          <ParameterField id="query-source-atlas" label="Source atlas" help="Choose the atlas that supplies the cells you will circle on the Source UMAP.">
          <select id="query-source-atlas" value={source} onChange={event => {
            setSelectedIds([])
            setSource(event.target.value)
            setView('source')
          }}>
            {!atlases.length && <option value="">Loading source atlases</option>}
            {atlases.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
          </select></ParameterField>
          {selectedIds.length > 0 && <p className="ann-footnote">{formatNumber(selectedIds.length)} selected cells</p>}
          {view !== 'source' && <button type="button" className="btn-text" onClick={() => setView('source')}>Open source UMAP</button>}
        </>}
        {isCustom && <>
          {!carriedFile && <FilePicker compact label="Choose H5AD file" accept=".h5ad" filename={customFile?.name} onFile={next => {
            setCustomFile(next); setCustomDemo(undefined); setCustomCount(0); setCustomScale(''); setError('')
            setCustomVersion(value => value + 1); setView('source')
          }} />}
          {carriedFile && <p className="ann-footnote">Select cells on the UMAP. {formatNumber(customCount)} selected.</p>}
        </>}
        {!isSelection && !isCustom && <>
          <FilePicker compact label="Choose query file" accept={DIRECT_QUERY_ACCEPT} filename={file?.name} onFile={chooseDirectFile} />
          <p className="ann-footnote">Up to {formatNumber(options?.max_cells ?? MAX_QUERY_CELLS)} cells and {options?.max_mb ?? MAX_QUERY_MB} MB after decompression.</p>
        </>}
        {!isSelection && <ParameterField id={isCustom ? 'custom-expression-scale' : 'direct-expression-scale'} label="Expression scale"
          help={isCustom
            ? 'Choose the scale saved in your H5AD. Raw counts uses a counts layer or raw.X when available. Both normalized options use X.'
            : 'Direct Mode detects the scale when possible and uses Raw counts if the format is unclear. Choose a known scale before uploading, or change it and search again.'}>
          <select id={isCustom ? 'custom-expression-scale' : 'direct-expression-scale'} value={isCustom ? customScale : directScale}
            required disabled={isCustom && (!customFile || Boolean(customDemo))}
            className={needsCustomExpressionScale ? 'query-scale-pending' : undefined}
            aria-describedby={isCustom
              ? (needsCustomExpressionScale ? 'custom-expression-scale-reminder' : undefined)
              : (showDirectScaleReminder ? 'direct-expression-scale-reminder' : undefined)}
            onChange={event => {
              if (isCustom) setCustomScale(event.target.value as ExpressionScale)
              else setDirectScaleOverride(event.target.value as DirectScale)
              setError('')
            }}>
            {isCustom ? <option value="" disabled hidden>Choose expression scale</option>
              : <option value="auto">Auto-detect</option>}
            <option value="counts">Raw counts</option>
            <option value="linear">Linear normalized (no log)</option>
            <option value="log1p">Log1p normalized</option>
          </select>
          {needsCustomExpressionScale && <p id="custom-expression-scale-reminder" className="query-scale-reminder" role="status">
            Select an expression scale to run the search.
          </p>}
          {!isCustom && showDirectScaleReminder && <p id="direct-expression-scale-reminder" className="query-scale-reminder">
            {directScaleOverride === null && detectedDirectScale
              ? (detectedDirectScale.method === 'fallback'
                ? 'The expression scale could not be determined. This search uses Raw counts.'
                : `Detected expression scale: ${directScaleLabels[detectedDirectScale.scale]}.`)
              : 'Direct Mode detects the expression scale automatically and uses Raw counts if the format is unclear.'}
            {' '}You can change the scale and run the search again.
          </p>}
        </ParameterField>}
      </div><div className="panel"><h2 className="query-step"><span aria-hidden="true">2</span>Select a reference</h2>
        <ParameterField id="query-return-mode" label="Return mode" help={isSelection
          ? "Return up to N in total across the selected atlases, optionally excluding the source atlas, or up to N from each selected atlas."
          : "Return up to N in total or up to N per selected atlas. Excluding the source atlas requires cells from a built-in atlas."}>
          <select id="query-return-mode" value={returnMode} onChange={event => changeReturnMode(event.target.value)}>
          <option value="cross" disabled={!isSelection}>N total excluding the source atlas</option>
          <option value="pooled">N total across selected atlases</option>
          <option value="per-atlas">N per selected atlas</option>
        </select></ParameterField>
        <ParameterField id="query-reference-scope" label="Reference scope" help="Search all compatible reference atlases, or choose which atlases to include.">
          <select id="query-reference-scope" value={options?.unified ? scope : 'custom'} onChange={event => {
            const next = event.target.value as 'all' | 'custom'
            setScope(next)
            setReferencePickerOpen(next === 'custom')
          }}>
          {options?.unified && <option value="all">{excludeSource ? "All other atlases" : "All atlases"}</option>}
          <option value="custom">Choose atlases</option>
        </select></ParameterField>
        {(scope === 'custom' || (options && !options.unified)) && (
          <div className="query-reference-picker" ref={referencePicker}
            onBlur={event => {
              if (event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) {
                setReferencePickerOpen(false)
              }
            }}
            onKeyDown={event => {
              if (event.key !== 'Escape' || !referencePickerOpen) return
              event.preventDefault()
              event.stopPropagation()
              setReferencePickerOpen(false)
              referencePickerButton.current?.focus()
            }}>
            <button type="button" className="action-secondary" ref={referencePickerButton}
              aria-controls="query-reference-atlas-list" aria-expanded={referencePickerOpen}
              onClick={() => setReferencePickerOpen(open => !open)}>
              {chosenIds.length === 0 ? 'Choose reference atlases' :
                chosenIds.length === 1 ? '1 atlas selected' : formatNumber(chosenIds.length) + ' atlases selected'}
              <span aria-hidden="true">{referencePickerOpen ? '▴' : '▾'}</span>
            </button>
            <div className="query-reference-options" id="query-reference-atlas-list"
              hidden={!referencePickerOpen} role="group" aria-label="Choose reference atlases">
              {options?.unified && referenceOptions.length > 0 && <div className="query-reference-actions">
                <button type="button" className="btn-text"
                  aria-disabled={chosenIds.length === referenceOptions.length}
                  onClick={() => {
                    if (chosenIds.length < referenceOptions.length) setReferenceIds(referenceOptions.map(item => item.id))
                  }}>Select all</button>
                <button type="button" className="btn-text" aria-disabled={referenceIds.length === 0}
                  onClick={() => setReferenceIds([])}>Clear</button>
              </div>}
              <div className="query-reference-checklist">
              {referenceOptions.map(item => <label className="ann-check" key={item.id}>
                <input type={options?.unified ? 'checkbox' : 'radio'} name={options?.unified ? undefined : 'referenceAtlas'}
                  checked={options?.unified ? referenceIds.includes(item.id) : dataset === item.id}
                  onChange={() => { setScope('custom'); toggleReference(item.id) }} />
                <span>{item.title}</span>
              </label>)}
                {!referenceOptions.length && <p className="ann-footnote">No reference atlases are available.</p>}
              </div>
            </div>
          </div>
        )}
        <ParameterField id="query-neighbors" label={perAtlas ? 'Neighbors per atlas (N)' : 'Total neighbors (N)'}
          help={perAtlas ? 'The maximum number of similar cells to return from each selected reference atlas.' : 'The maximum number of similar cells to return across all selected reference atlases combined.'}>
          <input id="query-neighbors" type="number" required min={1} max={500} step={1} value={k || ''} onChange={e => setK(Number(e.target.value))} />
        </ParameterField>
      </div><div className="panel"><h2 className="query-step"><span aria-hidden="true">3</span>Run search</h2>
        {!isSelection && fileJobActive && <p className="ann-footnote" role="status">Searching…</p>}
        <button className="action-primary query-submit" type="submit"
          disabled={isSelection ? !selectedIds.length || selectedIds.length > MAX_QUERY_CELLS || !dataset : isCustom ? !customScale || !customCount || customCount > customLimit || !dataset : !file || !dataset}>
          {isSelection ? (selectionBusy ? 'Searching' : 'Search selected cells') : (uploading ? 'Uploading' : preparingCustom ? 'Preparing cells…' : fileJobActive ? 'Replace running query' : 'Search selected cells')}
        </button>
      </div></div>
    </fieldset></form>
    }>
    {parameterToggle => <WorkspaceViews active={view} onChange={setView}
      controls={<div className="workspace-query-controls" onKeyDown={event => {
        if (event.key === 'Escape' && helpMode) { setHelpMode(null); event.stopPropagation() }
      }}>
        <div className="workspace-view-controls" role="group" aria-label="Search mode">
          {([['built-in', 'selection'], ['direct', 'file'], ['custom', 'custom']] as const).map(([id, inputMode]) =>
            <div className="workspace-mode-option" key={id}>
              <button type="button" className="workspace-mode-label" disabled={Boolean(active)}
                aria-pressed={queryMode === inputMode} onClick={() => switchMode(inputMode)}>{modes[id].label}</button>
              <button type="button" className="workspace-mode-help-button" aria-label={`About ${modes[id].label}`}
                aria-controls="workspace-mode-help" aria-expanded={helpMode === id}
                onClick={() => setHelpMode(current => current === id ? null : id)}>?</button>
            </div>
          )}
        </div>
        {!isSelection && !isCustom && result && result.n_groups == null && (view === 'map' || view === 'report') && (
      <label className="query-field">Query cell<select value={selected ?? ''} onChange={event => { setAtlasInspection(undefined); setSelected(Number(event.target.value)) }} disabled={!result.n_usable}>
        {!result.n_usable && <option value="">No usable queries</option>}
        {result.rows.filter(row => row.status === 'done').map(row => <option key={row.index} value={row.index}>{row.query_id}{row.n_cells == null ? '' : ' (' + formatNumber(row.n_cells) + (row.n_cells === 1 ? ' cell)' : ' cells)')}</option>)}
      </select></label>
        )}
        {parameterToggle}
        <p id="workspace-mode-help" className="workspace-mode-help" hidden={!helpMode} role="status">
          {helpMode && modes[helpMode].help}
        </p>
      </div>}
      views={[
        ...(isSelection ? [{ id: 'source' as const, label: 'Source UMAP', content: <>
          {atlasError && <div className="error-banner" role="alert">{atlasError} <button type="button" className="btn-text" onClick={() => setAtlasAttempt(n => n + 1)}>Retry map</button></div>}
          {atlasLoading && <p role="status">Loading source UMAP</p>}
          {source && <SearchViz key={source} datasetId={source} datasets={atlases} initialTool="pan" allowRectangleSelection={false} customViewerStyle
            atlas={atlas?.dataset_id === source ? atlas : null} atlasLoading={atlasLoading}
            result={null} onSelectionChange={setSelectedIds} selectionCount={selectedIds.length} selectionLimit={MAX_QUERY_CELLS}
            onSearchSelection={() => void submitSelection()} selectionBusy={Boolean(active)} />}
        </> }] : []),
        ...(isCustom ? [{ id: 'source' as const, label: 'Source UMAP', content:
          customFile || customDemo ? <Suspense fallback={<div className="atlas-map-placeholder" role="status">Loading UMAP…</div>}>
            {carriedFile && <p className="query-parameter-tip">Select cells on the UMAP, then choose the expression scale and confirm the reference settings before searching.</p>}
            <CustomH5adSearch key={customVersion} file={customFile} demo={customDemo} ref={customViewer}
              onCountChange={setCustomCount} disabled={submitting} searchDisabled={!options || !dataset || !customScale}
              searchFormId={QUERY_FORM_ID} maxCells={customLimit} searchStatus={customSearchStatus} />
          </Suspense> : <div className="empty-state"><h2>Open an H5AD file</h2><p>Choose an H5AD file with UMAP coordinates in the parameter panel.</p></div>
        }] : []),
        { id: 'map', label: 'Result UMAP', content: <>
          {directSearchPending && !displayedReport && (
            <div className="empty-state" role="status"><h2>Searching for similar cells…</h2></div>
          )}
          {!isSelection && !directSearchPending && !job && !result && <div className="empty-state"><h2>Query results</h2>
            <p>{!isCustom ? (!file ? 'Choose a CSV, TSV, gzip or ZIP file in the parameter panel to start a search.' : 'Use the parameter panel to run the search.') : 'Choose an H5AD file and select cells on the source UMAP.'}</p></div>}
          {!isSelection && !directSearchPending && reportLoading && <p role="status">Loading the selected cell's UMAP</p>}
          {!isSelection && reportError && <p role="alert" className="error-banner">{reportError}</p>}
          {isSelection && !selectionReport && <p className="muted">Select cells on the source UMAP and run a search.</p>}
          {displayedReport && <CrossDatasetResults showInterpretation={false} customViewerStyle key={`${reportKey}-${initialCell?.token ?? ''}`}
            result={displayedReport} initialCell={initialCell} onInspect={inspectAtlas}
            sourceComparison={comparisonSource}
            groupId={hasGroups ? mapGroupId : null}
            onGroupChange={hasGroups ? changeDisplayedGroup : undefined} />}
        </> },
        ...((isSelection ? selectionReport : result) ? [{ id: 'report' as const, label: 'Metadata', content: <>
          {!isSelection && reportLoading && <p role="status">Loading the selected cell's neighborhood</p>}
          {!isSelection && reportError && <p role="alert" className="error-banner">{reportError}</p>}
          {displayedReport && <SearchResults showMaps={false} showReportDetails={false} atlasInspection={atlasInspection} key={reportKey}
            result={displayedReport} request={savedRequest}
            markerGroupId={hasGroups ? mapGroupId : null}
            onWorkspaceGroupChange={hasGroups ? changeDisplayedGroup : undefined}
            markerAtlases={options?.datasets}
            onReuse={hit=>navigate(`/search/results?dataset=${encodeURIComponent(hit.dataset_id||'')}&cell=${hit.local_id??hit.id}`)}
            onLocate={locateOnMap} onHighlight={() => {}} onMarkers={() => { if (!isSelection) void inspectMarkers() }}
            markersLoading={!isSelection && markerBusy} />}
          {!isSelection && markerError && <p role="alert" className="error-banner">{markerError}</p>}
          {!isSelection && markers && <MarkersPanel markers={markers} formatNumber={formatNumber}/>}
        </> }] : []),
      ]}
    />}
    </AnalysisWorkspace>
  </section>
}







