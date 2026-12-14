import { useEffect, useRef, useState } from 'react'
import { Link, Navigate, useNavigate } from 'react-router-dom'
import { fetchDatasets, fetchSearchStatus, formatNumber, type DatasetSummary, type SearchStatus } from '../api'
import { prefetchCustomDemos } from '../customDemoCache'
import Icon, { type IconName } from '../components/Icon'
import AtlasStatistics from '../components/AtlasStatistics'
import { builtInSourceAtlases, customH5adDemos, DIRECT_QUERY_ACCEPT, isDirectQueryFile, modes, type Mode } from '../searchModes'
import './SearchLanding.css'

type Validation = {
  model_id: string
  ann_recall_at_30?: number
  ann_exact_checks?: unknown[]
}
const directExamples = [
  { label: 'Human blood pDC', file: 'human_blood_pDC_expression_ENSG.csv.gz', accession: 'GSE164378', scale: 'Raw counts' },
  { label: 'Young breast cancer Tex cells', file: 'Tex_YBC_GSE161529.csv.gz', accession: 'GSE161529', scale: 'Log1p normalized' },
]

const entryPoints: { title: string; summary: string; to: string; icon: IconName }[] = [
  { title: 'Browse atlases', summary: 'Inspect datasets, cell annotations and UMAPs.', to: '/atlases', icon: 'grid' },
  { title: 'Workspace', summary: 'Select cells and configure searches.', to: '/workspace', icon: 'options' },
  { title: 'Marker genes', summary: 'Compare marker expression in retrieved cell neighborhoods.', to: '/guide#markers', icon: 'list' },
]

export default function SearchLanding() {
  const navigate = useNavigate()
  const picker = useRef<HTMLInputElement>(null)
  const [mode, setMode] = useState<Mode>('built-in')
  useEffect(() => {
    if (window.location.search) return
    const warmCache = () => void prefetchCustomDemos()
    if (mode === 'custom') {
      warmCache()
      return
    }
    if (typeof window.requestIdleCallback !== 'function') {
      const timer = window.setTimeout(warmCache, 250)
      return () => window.clearTimeout(timer)
    }
    const idle = window.requestIdleCallback(warmCache)
    return () => window.cancelIdleCallback(idle)
  }, [mode])
  const [modeMenuOpen, setModeMenuOpen] = useState(false)
  const [helpMode, setHelpMode] = useState<Mode | null>(null)
  const modeMenu = useRef<HTMLDivElement>(null)
  const modeTrigger = useRef<HTMLButtonElement>(null)

  function closeModeMenu() {
    setModeMenuOpen(false)
    setHelpMode(null)
  }

  function toggleModeMenu() {
    if (modeMenuOpen) closeModeMenu()
    else setModeMenuOpen(true)
  }

  useEffect(() => {
    if (!modeMenuOpen) return
    const dismiss = (event: PointerEvent) => {
      if (!modeMenu.current?.contains(event.target as Node)) closeModeMenu()
    }
    document.addEventListener('pointerdown', dismiss)
    return () => document.removeEventListener('pointerdown', dismiss)
  }, [modeMenuOpen])
  const [atlas, setAtlas] = useState('')
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)
  const [status, setStatus] = useState<SearchStatus | null>(null)
  const [datasets, setDatasets] = useState<DatasetSummary[] | null>(null)
  const [cellTypeCount, setCellTypeCount] = useState<number | null>(null)
  const [validation, setValidation] = useState<Validation | null>(null)
  useEffect(() => {
    if (window.location.search) return
    let cancelled = false
    fetchSearchStatus().then(data => { if (!cancelled) setStatus(data) }).catch(() => {})
    fetchDatasets().then(({ datasets }) => { if (!cancelled) setDatasets(datasets) }).catch(() => {})
    fetch('/api/representation/validation').then(response => response.ok ? response.json() : null)
      .then((data: Validation | null) => { if (!cancelled) setValidation(data) }).catch(() => {})
    return () => { cancelled = true }
  }, [])
  const atlases = builtInSourceAtlases(status?.datasets ?? [])
  const source = atlas || atlases[0]?.id || ''
  const model = status?.datasets.find(item => item.ready)?.model_id
  const metrics = validation && validation.model_id === model ? validation : null
  const recall = metrics?.ann_recall_at_30

  function chooseFile(value: File | null) {
    if (!value) return
    const supported = mode === 'custom' ? /\.h5ad$/i.test(value.name) : isDirectQueryFile(value.name)
    if (!supported) {
      setError(mode === 'custom' ? 'Choose an H5AD file.' : 'Choose a CSV, TSV, CSV.GZ, TSV.GZ or ZIP file.')
      return
    }
    const state = mode === 'custom' ? { customH5ad: value } : { queryFile: value }
    navigate('/workspace', { state })
  }

  function browse() {
    if (mode === 'built-in') {
      if (source) navigate('/workspace?mode=selection&atlas=' + encodeURIComponent(source))
      return
    }
    picker.current?.click()
  }

  if (window.location.search) return <Navigate to={'/search/results' + window.location.search + window.location.hash} replace />
  return <section className="cell-search-home">
    <div className="cell-portal-hero">
      <div className="cell-search-intro">
        <h1>A Cell Retrieval Web Server for Large-scale Single-cell Data</h1>
        <span>CRANN is powered by a long-tail-aware ANN cell retrieval system, with curated cell atlases accessible through an interactive website. Users can upload their own single-cell datasets, search for similar cells in public datasets, and compare marker genes across studies.</span>
      </div>
      <form className="cell-search-form" onSubmit={event => { event.preventDefault(); browse() }}>
        <fieldset className="cell-upload-fields">
          <div className="cell-mode-bar">
            <div className="cell-mode-choice" ref={modeMenu} onKeyDown={event => {
              if (event.key === 'Escape' && modeMenuOpen) {
                closeModeMenu()
                modeTrigger.current?.focus()
                event.stopPropagation()
              }
            }} onBlur={event => {
              if (!event.currentTarget.contains(event.relatedTarget)) closeModeMenu()
            }}>
              <button type="button" className="cell-mode-trigger" ref={modeTrigger}
                aria-label={`Search mode: ${modes[mode].label}`} aria-expanded={modeMenuOpen}
                aria-controls="cell-search-modes" onClick={toggleModeMenu}>
                {modes[mode].label}
              </button>
              <button type="button" className="cell-mode-help-button" aria-label={`About ${modes[mode].label}`}
                aria-expanded={modeMenuOpen && helpMode === mode} onClick={() => {
                  if (modeMenuOpen && helpMode === mode) closeModeMenu()
                  else { setHelpMode(mode); setModeMenuOpen(true) }
                }}>?</button>
              <button type="button" className="cell-mode-arrow" aria-label="Toggle search modes"
                aria-expanded={modeMenuOpen} aria-controls="cell-search-modes" onClick={toggleModeMenu} />
              <div id="cell-search-modes" className="cell-mode-options" role="group" aria-label="Search modes" hidden={!modeMenuOpen}>
                {(Object.keys(modes) as Mode[]).map(id => <div key={id}>
                  <div className="cell-mode-option">
                    <button type="button" className="cell-mode-option-label" aria-pressed={mode === id} onClick={() => {
                      setMode(id); setError(''); setDragging(false)
                      closeModeMenu()
                      modeTrigger.current?.focus()
                    }}>{modes[id].label}</button>
                    <button type="button" className="cell-mode-help-button" aria-label={`About ${modes[id].label}`}
                      aria-expanded={helpMode === id} aria-controls={`cell-mode-help-${id}`}
                      onClick={() => setHelpMode(current => current === id ? null : id)}>?</button>
                  </div>
                  <p id={`cell-mode-help-${id}`} className="cell-mode-explanation" hidden={helpMode !== id}>{modes[id].help}</p>
                </div>)}
              </div>
            </div>
            {mode === 'built-in' ? <select aria-label="Source atlas" value={source} onChange={event => setAtlas(event.target.value)}>
              {!atlases.length && <option value="">No browsable atlas available</option>}
              {atlases.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
            </select> : <div className={'cell-upload-box' + (dragging ? ' is-dragging' : '')}
              onDragOver={event => { event.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={event => {
                event.preventDefault(); setDragging(false)
                if (event.dataTransfer.files.length !== 1) { setError('Choose one file.'); return }
                chooseFile(event.dataTransfer.files[0])
              }}>
              <input ref={picker} className="cell-upload-input" aria-label="Choose query file" type="file"
                accept={mode === 'custom' ? '.h5ad' : DIRECT_QUERY_ACCEPT}
                onChange={event => { chooseFile(event.target.files?.[0] || null); event.target.value = '' }} />
              <button type="button" className="cell-upload-choose" onClick={() => picker.current?.click()}>
                <span>{mode === 'custom' ? 'Choose or drop an H5AD file' : 'Choose or drop a CSV, TSV, gzip or ZIP file'}</span>
              </button>
            </div>}
            <button type="submit" className="cell-upload-submit" disabled={mode === 'built-in' && !source}>Browse</button>
          </div>
          <p className="cell-upload-hint">{modes[mode].hint}</p>
          {mode === 'direct' && <>
            {directExamples.map(example => <p key={example.accession} className="cell-mode-note">
              <a className="text-link" href={`/assets/${example.file}`} download>Download {example.label} CSV (.gz)</a>
              {' · '}<a className="text-link" href={`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=${example.accession}`}>{example.accession}</a>
              {' · '}{example.scale}
            </p>)}
            <details className="cell-upload-examples">
              <summary>Expression matrix example</summary>
              <div className="panel">
                <pre>{'cell_id,ENSG00000141510,ENSG00000146648,...\ncell_1,12,0,...'}</pre>
                <p>Use Ensembl gene IDs. Recognized gene symbols are accepted when they map unambiguously to the model.</p>
                {status?.rep === 'X_unified' && <a className="text-link" download href="/api/query-search/template?dataset_id=union&amp;kind=expression">Download the complete CSV header</a>}
              </div>
            </details>
          </>}
          {mode === 'custom' && <p className="cell-mode-note">
            Scanpy can save datasets as H5AD files using <code>adata.write_h5ad()</code>. Include a precomputed UMAP embedding (<code>X_umap</code>) to select cells.
            {' '}<a className="text-link" href="/assets/CRANN-example.h5ad" download>See an example H5AD</a>
            {customH5adDemos.map(demo => <span key={demo.id}>{' · '}
              <button type="button" className="btn-text"
                onClick={() => navigate('/workspace', { state: { customDemo: demo.id } })}>Open the {demo.name} demo</button>
            </span>)}
          </p>}
        </fieldset>
        {error && <p role="alert" className="cell-search-error">{error}</p>}
      </form>
    </div>
    <div className="cell-home-overview">
      <section aria-labelledby="cell-reference-title">
        <header className="cell-home-section-heading">
          <h2 id="cell-reference-title">Statistics</h2>
        </header>
        {status?.ann_ready ? <dl className="cell-home-metrics">
          {status.n_total != null && <div><dt>Indexed cells</dt><dd>{formatNumber(status.n_total)}</dd></div>}
          <div><dt>Searchable atlases</dt><dd>{status.datasets.filter(item => item.ready).length}</dd></div>
          {status.dim != null && <div><dt>Reference dimensions</dt><dd>{status.dim}</dd></div>}
          {recall != null && <div title={(metrics?.ann_exact_checks?.length || 0) + ' exact-search test queries'}>
            <dt>Sampled ANN recall@30</dt><dd>{(100 * recall).toFixed(1)}%</dd>
          </div>}
          <div><dt>Cell types</dt><dd>{cellTypeCount == null ? "—" : formatNumber(cellTypeCount)}</dd></div>
        </dl> : <p className="cell-home-unavailable">Index statistics unavailable.</p>}
      </section>
      <section aria-labelledby="cell-modules-title">
        <header className="cell-home-section-heading">
          <h2 id="cell-modules-title">Modules</h2>
          <Link className="text-link" to="/guide">Guide</Link>
        </header>
        <ul className="cell-home-modules">
          {entryPoints.map(entry => <li key={entry.to}>
            <Link to={entry.to}>
              <span><Icon name={entry.icon} />{entry.title}</span>
              <small>{entry.summary}</small>
            </Link>
          </li>)}
        </ul>
      </section>
    </div>
    {datasets && <div className="cell-home-atlas-statistics"><AtlasStatistics datasets={datasets} compact onCellTypeCount={setCellTypeCount} /></div>}
  </section>
}
