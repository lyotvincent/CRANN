import GeneCalculationProgress from './GeneCalculationProgress'
import { useEffect, useMemo, useState } from 'react'
import {
  fetchQueryFileOptions, formatNumber, runMarkerComparison,
  type MarkerCohort, type MarkersResult, type QueryFileOptions, type SearchResult,
} from '../api'
import MarkersPanel from './MarkersPanel'

type Pool = {
  id: string
  label: string
  atlasTitle: string
  cohort: Extract<MarkerCohort, { kind: 'atlas_cells' }>
}
type Props = {
  result: SearchResult
  groupId?: number | null
  referenceAtlases?: QueryFileOptions['datasets']
}

function poolsFor(result: SearchResult, groupId?: number | null): Pool[] {
  const group = result.subgroups?.find(item => item.id === groupId)
  const returned = new Map<string, { title: string; ids: Set<number> }>()
  for (const hit of group?.neighbors ?? result.neighbors) {
    if (!hit.dataset_id) continue
    let atlas = returned.get(hit.dataset_id)
    if (!atlas) {
      atlas = { title: hit.dataset_title || hit.dataset_id, ids: new Set<number>() }
      returned.set(hit.dataset_id, atlas)
    }
    atlas.ids.add(hit.local_id ?? hit.id)
  }

  const pools: Pool[] = []
  const source = result.selection
  if (source?.local_ids.length) {
    pools.push({
      id: 'source',
      label: 'Selected cells',
      atlasTitle: result.query.dataset_title || source.dataset_id,
      cohort: {
        kind: 'atlas_cells',
        dataset_id: source.dataset_id,
        local_ids: [...new Set(group?.local_ids ?? source.local_ids)],
      },
    })
  }
  for (const [id, atlas] of returned) {
    pools.push({
      id: 'returned:' + id,
      label: 'Returned cells',
      atlasTitle: atlas.title,
      cohort: { kind: 'atlas_cells', dataset_id: id, local_ids: [...atlas.ids] },
    })
  }
  return pools
}

export default function NeighborhoodMarkers({ result, groupId, referenceAtlases }: Props) {
  const pools = useMemo(() => poolsFor(result, groupId), [result, groupId])
  const [targetId, setTargetId] = useState('')
  const [top, setTop] = useState(40)
  const [sampleSize, setSampleSize] = useState('2000')
  const [catalog, setCatalog] = useState<QueryFileOptions['datasets']>()
  const [catalogError, setCatalogError] = useState(false)
  const [display, setDisplay] = useState<MarkersResult | null>(null)
  const [startedAt, setStartedAt] = useState<number | null>(null)
  const busy = startedAt !== null
  const [error, setError] = useState('')

  useEffect(() => {
    if (referenceAtlases) return
    let cancelled = false
    fetchQueryFileOptions()
      .then(options => { if (!cancelled) setCatalog(options.datasets) })
      .catch(() => { if (!cancelled) setCatalogError(true) })
    return () => { cancelled = true }
  }, [referenceAtlases])

  const atlases = referenceAtlases ?? catalog
  const byId = new Map(atlases?.map(atlas => [atlas.id, atlas]))
  const target = pools.find(pool => pool.id === targetId)
    ?? pools.find(pool => pool.id !== 'source' && pool.cohort.local_ids.length >= 3
      && byId.get(pool.cohort.dataset_id)?.expression_available)
    ?? pools.find(pool => pool.id !== 'source')
    ?? pools[0]
  const atlas = target && byId.get(target.cohort.dataset_id)
  const atlasTitle = atlas?.title ?? target?.atlasTitle ?? ''
  const samples = Number(sampleSize)
  const validSize = Number.isInteger(samples) && samples >= 2 && samples <= 12000
  const invalidReason = !target ? 'No reference cells are available for comparison.'
    : target.cohort.local_ids.length < 3 ? 'Select at least 3 calculation cells.'
    : !validSize ? 'Enter a sample size from 2 to 12,000.'
    : !atlases ? (catalogError ? 'Reference atlas information could not be loaded.' : 'Loading reference atlas information…')
    : !atlas?.expression_available ? 'Expression data are unavailable for this atlas.'
    : atlas.n_cells - target.cohort.local_ids.length < 2 ? 'At least 2 background cells must remain in this atlas.'
    : ''

  function clearResult() {
    setDisplay(null)
    setError('')
  }

  async function calculate() {
    if (!target || invalidReason || busy) return
    setStartedAt(performance.now())
    clearResult()
    try {
      const analysis = await runMarkerComparison({
        target: target.cohort,
        background: { kind: 'atlas_sample', dataset_id: target.cohort.dataset_id, sample_n: samples },
        n_genes: top,
        seed: result.provenance?.seed ?? 0,
      })
      if (analysis.cross_atlas) throw new Error('The marker comparison must use the same atlas for both groups.')
      setDisplay(analysis)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setStartedAt(null)
    }
  }

  return <div className="marker-workspace">
    <div className="panel marker-controls">
      <h3>Compare marker genes</h3>
      <fieldset disabled={busy}>
        <label>Calculation cells<select value={target?.id ?? ''} onChange={event => {
          setTargetId(event.target.value)
          clearResult()
        }}>
          {!pools.length && <option value="">No reference cells</option>}
          {pools.map(pool => <option key={pool.id} value={pool.id}>
            {pool.label} · {byId.get(pool.cohort.dataset_id)?.title ?? pool.atlasTitle} ({formatNumber(pool.cohort.local_ids.length)})
          </option>)}
        </select></label>
        <label>Background atlas<input className="marker-background-atlas" value={atlasTitle}
          title={atlasTitle} readOnly /></label>
        <label>Sample size<input type="number" min={2} max={12000} step={1} required
          value={sampleSize} onChange={event => { setSampleSize(event.target.value); clearResult() }} /></label>
        <label>Top genes<select value={top} onChange={event => { setTop(Number(event.target.value)); clearResult() }}>
          {[20, 40, 50, 80, 100].map(n => <option key={n}>{n}</option>)}
        </select></label>
        <button type="button" className="action-primary" disabled={!!invalidReason} onClick={() => void calculate()}>
          {busy ? 'Computing…' : display ? 'Recalculate markers' : 'Calculate marker genes'}
        </button>
      </fieldset>
      {invalidReason && <p className="ann-footnote">{invalidReason}</p>}
      {startedAt !== null && <GeneCalculationProgress label="Marker gene calculation" startedAt={startedAt} />}
      {error && <div className="error-banner" role="alert">{error}</div>}
    </div>
    {display && <MarkersPanel markers={display} formatNumber={formatNumber} compact />}
  </div>
}
