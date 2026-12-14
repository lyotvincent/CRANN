import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  fetchUploadJob,
  fetchUploadJobs,
  formatNumber,
  uploadDataset,
  type UploadJob,
} from '../api'

const STAGES = [
  { id: 'queued', label: 'Queued' },
  { id: 'preprocessing', label: 'Preprocess' },
  { id: 'shard', label: 'Shard' },
  { id: 'ingest', label: 'Union ingest' },
  { id: 'catalog', label: 'Catalog' },
  { id: 'reload', label: 'Reload' },
  { id: 'done', label: 'Done' },
]

function stageIndex(stage: string) {
  if (stage === 'failed') return -1
  const i = STAGES.findIndex((s) => s.id === stage)
  return i >= 0 ? i : 0
}

export default function Upload() {
  const [file, setFile] = useState<File | null>(null)
  const [title, setTitle] = useState('')
  const [maxCells, setMaxCells] = useState('')
  const [advanced, setAdvanced] = useState(false)
  const [minGenes, setMinGenes] = useState(200)
  const [maxMito, setMaxMito] = useState(20)
  const [expressionScale, setExpressionScale] = useState('counts')
  const [batchKey,setBatchKey] = useState('')
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [activeJob, setActiveJob] = useState<UploadJob | null>(null)
  const [jobs, setJobs] = useState<UploadJob[]>([])
  const [jobsError, setJobsError] = useState('')
  const [jobsLoading, setJobsLoading] = useState(true)
  const inputRef = useRef<HTMLInputElement>(null)

  const refreshJobs = useCallback(async () => {
    setJobsLoading(true)
    setJobsError('')
    try {
      const data = await fetchUploadJobs()
      setJobs(data.jobs)
    } catch (err) {
      setJobsError(err instanceof Error ? err.message : String(err))
    } finally {
      setJobsLoading(false)
    }
  }, [])

  useEffect(() => {
    void refreshJobs()
  }, [refreshJobs])

  useEffect(() => {
    if (!activeJobId) return
    let cancelled = false
    let timer: number | undefined
    const tick = async () => {
      try {
        const job = await fetchUploadJob(activeJobId)
        if (cancelled) return
        setActiveJob(job)
        if (job.status === 'done' || job.status === 'failed') {
          void refreshJobs()
          return
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err))
      }
      if (!cancelled) timer = window.setTimeout(() => void tick(), 2000)
    }
    void tick()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [activeJobId, refreshJobs])

  function onPick(f: File | null) {
    if (!f) return
    if (!f.name.toLowerCase().endsWith('.h5ad')) {
      setError('Only .h5ad files are accepted')
      return
    }
    setError(null)
    setFile(f)
    if (!title) setTitle(f.name.replace(/\.h5ad$/i, ''))
  }

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (!file) {
      setError('Choose an .h5ad file')
      return
    }
    setUploading(true)
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      if (title.trim()) form.append('title', title.trim())
      if (maxCells.trim()) form.append('max_cells', maxCells.trim())
      form.append('min_genes', String(minGenes))
      form.append('max_mito', String(maxMito))
      form.append('expression_scale', expressionScale)
      form.append('batch_key', batchKey.trim())
      form.append('n_pcs', '50')
      const { job } = await uploadDataset(form)
      setActiveJobId(job.id)
      setActiveJob(job)
      setFile(null)
      if (inputRef.current) inputRef.current.value = ''
      void refreshJobs()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setUploading(false)
    }
  }

  const si = activeJob ? stageIndex(activeJob.stage) : -1

  return (
    <section className="page upload-page">
      <p className="notice">To retrieve neighbors for uploaded cells without adding a reference atlas, <Link to="/workspace">upload a query file here →</Link></p>
      <div className="hero hero-compact">
        <p className="section-kicker">
          YOUR DATA
        </p>
        <h1 className="section-title">Upload reference atlas</h1>
        <p className="hero-lead">
          Bring an AnnData <code>.h5ad</code> file into your workspace. Follow its progress from processing to the atlas library and cell search.
        </p>
      </div>

      {error && <p className="error-banner" role="alert">{error}</p>}
      <p className="notice">Before you begin: use a unique filename and check that your expression matrix contains suitable input data. <Link className="text-link" to="/guide#upload">Read the upload guide →</Link></p>

      <div className="upload-layout">
        <form className="panel upload-form" onSubmit={onSubmit}>
          <div
            className={`upload-drop ${dragging ? 'dragging' : ''} ${file ? 'has-file' : ''}`}
            onDragEnter={(e) => {
              e.preventDefault()
              setDragging(true)
            }}
            onDragOver={(e) => e.preventDefault()}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragging(false)
              onPick(e.dataTransfer.files?.[0] ?? null)
            }}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); inputRef.current?.click() }
            }}
          >
            <input
              ref={inputRef}
              type="file"
              accept=".h5ad,application/x-hdf5"
              hidden
              onChange={(e) => onPick(e.target.files?.[0] ?? null)}
            />
            {file ? (
              <>
                <strong>{file.name}</strong>
                <span className="muted">
                  {(file.size / 1024 ** 3).toFixed(2)} GiB · click to change
                </span>
              </>
            ) : (
              <>
                <strong>Drop .h5ad here</strong>
                <span className="muted">or click to browse · full gene expression in X</span>
              </>
            )}
          </div>

          <label>
            Display title
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. My new lung atlas"
            />
          </label>

          <label>Expression in X<select value={expressionScale} onChange={event=>setExpressionScale(event.target.value)}><option value="counts">Raw counts</option><option value="log1p_total_1e4">Log1p normalized expression</option></select></label>
          <label>Technical batch column (optional)<input value={batchKey} onChange={event=>setBatchKey(event.target.value)} placeholder="h5ad obs column, e.g. library_id"/></label>
          <p className="muted">With a Harmony reference, new atlases are mapped using Symphony. Leave blank to treat the upload as one technical batch; use sample or library IDs rather than disease or cell type.</p>
          <p className="ann-footnote">New atlases use the frozen reference gene panel and model. Existing PCA vectors are replaced by the unified projection; at least 98% of model genes must be present.</p>
          <label>
            Optional subsample (max cells)
            <input
              type="number"
              min={1000}
              value={maxCells}
              onChange={(e) => setMaxCells(e.target.value)}
              placeholder="Leave empty to keep all cells"
            />
          </label>

          <button type="button" className="btn-text" onClick={() => setAdvanced((v) => !v)}>
            {advanced ? 'Hide' : 'Show'} preprocess options
          </button>

          {advanced && (
            <div className="form-grid compact">
              <label>
                min genes / cell
                <input
                  type="number"
                  value={minGenes}
                  onChange={(e) => setMinGenes(Number(e.target.value))}
                />
              </label>
              <label>
                max % mito
                <input
                  type="number"
                  step={0.1}
                  value={maxMito}
                  onChange={(e) => setMaxMito(Number(e.target.value))}
                />
              </label>
            </div>
          )}

          <p className="muted upload-note">
            Dataset id is derived from the filename (e.g. <code>MyAtlas.h5ad</code> →{' '}
            <code>myatlas</code>). It must be unique in the Union. Every atlas uses the same
            versioned reference model and 50-dimensional search space.
          </p>

          <div className="form-actions">
            <button type="submit" className="btn-primary" disabled={!file || uploading}>
              {uploading ? 'Uploading…' : 'Upload atlas'}
            </button>
          </div>
        </form>

        <div className="upload-side">
          {activeJob && (
            <div className="panel upload-job">
              <div className="panel-head">
                <h2>Current job</h2>
                <span className={`job-status job-${activeJob.status}`}>{activeJob.status}</span>
              </div>
              <p className="muted">
                {activeJob.filename}
                {activeJob.dataset_id && <> · id <code>{activeJob.dataset_id}</code></>}
              </p>
              <div className="upload-progress">
                <div className="upload-progress-bar" style={{ width: `${activeJob.progress * 100}%` }} />
              </div>
              <p className="upload-msg">{activeJob.message}</p>

              <ol className="upload-stages">
                {STAGES.map((s, i) => {
                  const failed = activeJob.stage === 'failed'
                  const done = !failed && si > i
                  const current = !failed && si === i
                  return (
                    <li
                      key={s.id}
                      className={
                        failed && i === Math.max(si, 0)
                          ? 'failed'
                          : done
                            ? 'done'
                            : current
                              ? 'current'
                              : ''
                      }
                    >
                      {s.label}
                    </li>
                  )
                })}
              </ol>

              {activeJob.status === 'done' && (
                <div className="upload-done-actions">
                  <Link className="btn-primary" to={`/atlases/${activeJob.dataset_id}`}>
                    Open dataset
                  </Link>
                  <Link className="btn-secondary" to="/">
                    Search
                  </Link>
                  {activeJob.result?.union?.n_total != null && (
                    <span className="muted">
                      Union: {formatNumber(activeJob.result.union.n_total as number)} cells
                    </span>
                  )}
                </div>
              )}

              {activeJob.error && <p className="error-banner">{activeJob.error}</p>}

              {!!activeJob.log?.length && (
                <details className="upload-log">
                  <summary>Log</summary>
                  <pre>{activeJob.log.join('\n')}</pre>
                </details>
              )}
            </div>
          )}

          <div className="panel">
            <h2>Recent jobs</h2>
            {jobsLoading && <p className="muted" role="status">Loading recent uploads…</p>}
            {jobsError && <p className="error-banner" role="alert">Could not load recent uploads: {jobsError} <button className="btn-text" onClick={() => void refreshJobs()}>Retry</button></p>}
            {!jobsLoading && !jobsError && !jobs.length && <p className="muted">No uploads yet. Your processing jobs will appear here.</p>}
            <ul className="upload-job-list">
              {jobs.map((j) => (
                <li key={j.id}>
                  <button
                    type="button"
                    onClick={() => {
                      setActiveJobId(j.id)
                      setActiveJob(j)
                    }}
                  >
                    <strong>
                      {j.title || j.filename}{' '}
                      <span className={`job-status job-${j.status}`}>{j.status}</span>
                    </strong>
                    <span className="muted">
                      {j.dataset_id || '—'} · {j.message}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </section>
  )
}

