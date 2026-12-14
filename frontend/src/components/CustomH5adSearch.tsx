import { useUmapPlotSize } from './useUmapPlotSize'
import { MAX_CUSTOM_H5AD_MB } from '../queryLimits'
import { useEffect, useImperativeHandle, useMemo, useRef, useState, type Ref } from 'react'
import Plot from 'react-plotly.js'
import { formatNumber } from '../api'
import { cellTypeTint, distinctCellTypeTints, umapPointSize, umapViewerLayout, WORKSPACE_UMAP_SAMPLE_SIZE } from './umapViewerLayout'
import type { CustomH5adPreview } from '../customH5ad'
import { createCustomH5adReader } from '../customH5adClient'
import { loadCustomDemo } from '../customDemoCache'
import type { CustomH5adDemo, ExpressionScale } from '../searchModes'
import Icon from './Icon'
import UmapLasso, { type UmapPlot } from './UmapLasso'
import { inPolygon } from './selection'
import type { SourceComparison } from './SourceComparisonUmap'

export type CustomH5adHandle = { exportSelection: (scale: ExpressionScale) => Promise<File>; comparisonSource: () => SourceComparison | undefined }

export default function CustomH5adSearch({ file, demo, onCountChange, disabled, searchDisabled, searchFormId, maxCells, searchStatus, ref }: {
  file: File | null
  demo?: CustomH5adDemo
  onCountChange: (count: number) => void
  disabled: boolean
  searchDisabled: boolean
  searchFormId: string
  maxCells: number
  searchStatus: string | null
  ref: Ref<CustomH5adHandle>
}) {
  const [atlas, setAtlas] = useState<CustomH5adPreview | null>(null)
  const reader = useRef<ReturnType<typeof createCustomH5adReader> | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState<number[]>([])
  const [lasso, setLasso] = useState(false)
  const plot = useRef<UmapPlot | null>(null)
  const [plotReady, setPlotReady] = useState(false)
  const { ref: plotFrame, size: plotSize, layoutRevision } = useUmapPlotSize()
  const [viewport, setViewport] = useState<{ x: [number, number]; y: [number, number] }>()
  const title = demo ? `${demo.name} demo` : file?.name ?? 'Custom H5AD' 

  useEffect(() => {
    let cancelled = false
    let session: ReturnType<typeof createCustomH5adReader> | null = null
    async function open() {
      const source = demo ? await loadCustomDemo(demo) : file
      if (!source) return
      if (source.size > MAX_CUSTOM_H5AD_MB * 1024 * 1024) throw new Error('Choose an H5AD file up to ' + MAX_CUSTOM_H5AD_MB + ' MB.')
      if (cancelled) return
      session = createCustomH5adReader()
      const preview = await session.open(source)
      if (cancelled) return
      reader.current = session
      setAtlas(preview)
    }
    open().catch(err => {
      session?.close()
      if (!cancelled) setError(err instanceof Error ? err.message : String(err))
    })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => {
      cancelled = true
      session?.close()
      if (reader.current === session) reader.current = null
    }
  }, [file, demo])

  useEffect(() => { onCountChange(selected.length) }, [selected.length, onCountChange])
  useImperativeHandle(ref, () => ({
    comparisonSource() {
      if (!atlas) return undefined
      const indices = new Set(selected)
      const step = Math.max(1, Math.ceil(atlas.x.length / WORKSPACE_UMAP_SAMPLE_SIZE))
      for (let index = 0; index < atlas.x.length; index += step) indices.add(index)
      const ids = [...indices].sort((a, b) => a - b)
      return {
        title, ids, selected,
        x: ids.map(index => atlas.x[index]),
        y: ids.map(index => atlas.y[index]),
        cellIds: ids.map(index => atlas.cells[index]),
        labels: atlas.cellTypes ? ids.map(index => atlas.cellTypes?.[index] ?? '') : undefined,
      }
    },
    async exportSelection(scale) {
      if (!reader.current) throw new Error('Choose an H5AD file and select cells.')
      const csv = await reader.current.exportSelection(selected, scale, maxCells)
      return new File([csv], (file?.name.replace(/\.h5ad$/i, '') || (demo ? `CRANN-${demo.name}` : 'H5AD')) + '-selection.csv', { type: 'text/csv' })
    },
  }), [atlas, demo, file, maxCells, selected, title])

  function selectCells(indices: number[]) {
    const axes = plot.current?._fullLayout
    if (axes?.xaxis?.range && axes.yaxis?.range) {
      setViewport({ x: [...axes.xaxis.range], y: [...axes.yaxis.range] })
    }
    setSelected(indices)
  }

  const selectedIds = useMemo(() => new Set(selected), [selected])
  const cellTypeGroups = useMemo(() => {
    const groups = new Map<string | null, number[]>()
    atlas?.cellTypes?.forEach((label, index) => {
      const indices = groups.get(label)
      if (indices) indices.push(index)
      else groups.set(label, [index])
    })
    return [...groups].sort(([, a], [, b]) => b.length - a.length)
  }, [atlas])
  const typeTints = useMemo(() => distinctCellTypeTints(cellTypeGroups.map(([label]) => label)), [cellTypeGroups])
  const colors = useMemo(() => atlas?.cellTypes?.map(label => typeTints.get(label) ?? cellTypeTint(label)) ?? cellTypeTint(null), [atlas, typeTints])
  const pointSize = umapPointSize(atlas?.x.length || 0)
  return <div className="viz-stack">
    <section className="viz-card viz-card-hero" aria-label="Custom UMAP">
      <div className="viz-card-head source-umap-heading">
        <h3>{title}</h3>
        {atlas && <>
          <div className="source-umap-actions">
            <button type="button" className="map-icon-button map-tool-with-label map-tool-lasso"
              aria-label="Freehand lasso selection" aria-pressed={lasso} disabled={disabled || !plotReady}
              title="Toggle lasso selection. Turn it off to pan." onClick={() => setLasso(active => !active)}>
              <Icon name="lasso" />Lasso
            </button>
            {!!selected.length && <div className="umap-select-actions">
              <button type="submit" form={searchFormId} className="btn-primary"
                disabled={disabled || Boolean(searchStatus) || searchDisabled || selected.length > maxCells}>
                <span aria-live="polite">{searchStatus ?? 'Search selected cells'}</span>
              </button>
            </div>}
          </div>
          <p className="source-umap-hint">{selected.length > maxCells
            ? `Search supports up to ${formatNumber(maxCells)} cells. Use Lasso to select a smaller group.`
            : atlas.cellTypes ? 'Use Lasso or click a cell type to select cells.' : 'Use Lasso to select cells.'}</p>
        </>}
      </div>
      {loading && <div className="atlas-map-placeholder" role="status">Loading UMAP…</div>}
      {error && <p role="alert" className="error-banner">{error}</p>}
      {atlas && <>
        <div className="source-umap-map source-umap-map--with-legend">
          <div className="umap-pane">
            <div ref={plotFrame} className="workspace-umap-plot custom-h5ad-plot umap-measured-frame">
              {plotSize && <Plot data={[{
                type: 'scattergl', mode: 'markers', x: atlas.x, y: atlas.y,
                marker: { color: colors, size: selected.length ? atlas.x.map((_, i) => selectedIds.has(i) ? pointSize + 4 : pointSize) : pointSize, opacity: 1 },
                ...{ unselected: { marker: { opacity: 1 } } },
                hoverinfo: 'skip',
                selectedpoints: selected.length ? selected : undefined,
              }]} layout={{
                ...umapViewerLayout, ...plotSize, autosize: false,
                dragmode: 'pan', uirevision: `local-h5ad:${layoutRevision}`,
                xaxis: { ...umapViewerLayout.xaxis, range: viewport?.x },
                yaxis: { ...umapViewerLayout.yaxis, range: viewport?.y },
              }} config={{ displayModeBar: true, scrollZoom: true, displaylogo: false, responsive: false,
                modeBarButtonsToRemove: ['select2d', 'lasso2d'],
                toImageButtonOptions: { format: 'svg', filename: 'CRANN-custom-umap' } }}
                style={{ width: '100%', height: '100%' }}
                onInitialized={(_, graph) => { plot.current = graph as UmapPlot; setPlotReady(true) }}
              />}
              {lasso && plotReady && !disabled && <UmapLasso plot={plot} onSelect={polygon => {
                const indices = atlas.x.flatMap((x, index) =>
                  inPolygon(x, atlas.y[index], polygon.x, polygon.y) ? [index] : [])
                selectCells(indices)
              }} />}
            </div>
          </div>
          <aside className="source-umap-legend custom-h5ad-legend" aria-label="Source UMAP cell types">
            <h4>Cell types</h4>
            {cellTypeGroups.length ? <ul>{cellTypeGroups.map(([label, indices]) => {
              const active = selected.length === indices.length && indices.every(index => selectedIds.has(index))
              return <li key={label === null ? 'missing' : 'label:' + label}>
                <button type="button" aria-pressed={active} disabled={disabled}
                  onClick={() => selectCells(active ? [] : indices)}>
                  <span className="source-umap-legend-swatch" aria-hidden="true" style={{ backgroundColor: typeTints.get(label) }} />
                  <span>{label ?? 'Unannotated'}</span>
                  <span className="source-umap-legend-count">{formatNumber(indices.length)}</span>
                </button>
              </li>
            })}</ul> : <p>No cell-type annotations found in this H5AD.</p>}
          </aside>
        </div>
      </>}
    </section>
  </div>
}
