import { useUmapPlotSize } from './useUmapPlotSize'
import { useEffect, useMemo, useRef, useState } from 'react'
import Plot, { type PlotSelectionEvent } from 'react-plotly.js'
import type { Config, Layout } from 'plotly.js'
import { cellTypeTint, umapPointSize, umapViewerLayout } from './umapViewerLayout'
import Icon from './Icon'
import UmapLasso, { type UmapPlot } from './UmapLasso'
import { referenceCellKey as hitKey } from './referenceAtlasResults'
import { combineSelection, inPolygon, type SelectionOperation } from './selection'
import { formatNumber, type SearchHit, type SearchResult, type SearchableDataset } from '../api'

export type AtlasSample = {
  dataset_id: string
  n: number
  umap_1: number[]
  umap_2: number[]
  cell_types: string[] | null
  ids: number[]
}

type Props = {
  result: SearchResult | null
  atlas: AtlasSample | null
  atlasLoading?: boolean
  datasets: SearchableDataset[]
  datasetId: string
  /** Click a background atlas cell → set as query and search */
  onPickAtlasCell?: (localId: number, cellType?: string | null) => void
  /** Click a neighbor (map/bar) → hop / reuse as query */
  onSelectNeighbor?: (hit: SearchHit) => void
  onHoverNeighbor?: (key: string | null) => void
  highlightedKey?: string | null
  /** Local ids currently inside the UMAP selection box (from atlas sample) */
  onSelectionChange?: (localIds: number[]) => void
  selectionCount?: number
  selectionLimit?: number
  onSearchSelection?: () => void
  onMarkersSelection?: () => void
  selectionBusy?: boolean
  initialTool?: 'select' | 'pan'
  allowRectangleSelection?: boolean
  customViewerStyle?: boolean
}

const DS_COLORS = [
  '#1f6f6a',
  '#c45c26',
  '#3d6bb3',
  '#8a5a2b',
  '#6b3d9a',
  '#2d7a3e',
  '#a33d5c',
  '#4a6a7a',
]

function datasetColor(id: string | undefined | null, datasets: SearchableDataset[]) {
  if (!id) return '#8aa39e'
  const i = datasets.findIndex((d) => d.id === id)
  return DS_COLORS[(i >= 0 ? i : 0) % DS_COLORS.length]
}

type SelectionTool = 'select' | 'lasso' | 'pan'

type UmapBox = { x0: number; x1: number; y0: number; y1: number }

function readBox(
  event: { range?: { x?: number[]; y?: number[] } } | null | undefined,
): UmapBox | null {
  const xs = event?.range?.x
  const ys = event?.range?.y
  if (!xs || !ys || xs.length < 2 || ys.length < 2) return null
  const x0 = Math.min(Number(xs[0]), Number(xs[1]))
  const x1 = Math.max(Number(xs[0]), Number(xs[1]))
  const y0 = Math.min(Number(ys[0]), Number(ys[1]))
  const y1 = Math.max(Number(ys[0]), Number(ys[1]))
  if (![x0, x1, y0, y1].every(Number.isFinite)) return null
  if (x1 === x0 || y1 === y0) return null
  return { x0, x1, y0, y1 }
}

function insideBox(x: number, y: number, box: UmapBox) {
  return x >= box.x0 && x <= box.x1 && y >= box.y0 && y <= box.y1
}

const layoutBase = {
  autosize: true as const,
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: '#f7faf8',
  font: { family: 'Arial, sans-serif', color: '#3d524f', size: 11 },
  margin: { l: 44, r: 16, t: 28, b: 40 },
  legend: { orientation: 'h' as const, y: 1.14, font: { size: 10 } },
}

function umapAxes(extra: Record<string, unknown> = {}) {
  return {
    title: { text: '' },
    zeroline: false,
    showgrid: false,
    showline: false,
    ticks: '' as const,
    showticklabels: false,
    color: '#8aa39e',
    ...extra,
  }
}

function boxAroundPoints(
  points: { umap_1?: number | null; umap_2?: number | null }[],
  span: { dx: number; dy: number } | null,
): UmapBox | null {
  const xs: number[] = []
  const ys: number[] = []
  for (const p of points) {
    if (p.umap_1 == null || p.umap_2 == null) continue
    if (!Number.isFinite(p.umap_1) || !Number.isFinite(p.umap_2)) continue
    xs.push(p.umap_1)
    ys.push(p.umap_2)
  }
  if (!xs.length) return null
  let x0 = Math.min(...xs)
  let x1 = Math.max(...xs)
  let y0 = Math.min(...ys)
  let y1 = Math.max(...ys)
  const padX = Math.max((x1 - x0) * 0.25, (span?.dx ?? 1) * 0.04, 0.8)
  const padY = Math.max((y1 - y0) * 0.25, (span?.dy ?? 1) * 0.04, 0.8)
  return { x0: x0 - padX, x1: x1 + padX, y0: y0 - padY, y1: y1 + padY }
}

/** Bright overlays for query + same-atlas neighbors (drawn above atlas sample). */
function highlightTraces(
  points: {
    id?: number | null
    global_id?: number | null
    dataset_id?: string | null
    role: string
    umap_1?: number
    umap_2?: number
    cell_type?: string | null
    distance?: number | null
    similarity?: number | null
  }[],
  highlightedKey: string | null | undefined,
  opts?: { requireBox?: UmapBox | null },
): object[] {
  const box = opts?.requireBox
  const neighbors = points.filter(
    (p) =>
      p.role === 'neighbor' &&
      p.umap_1 != null &&
      p.umap_2 != null &&
      (!box || insideBox(p.umap_1, p.umap_2, box)),
  )
  const query = points.find((p) => p.role === 'query')
  const traces: object[] = []

  if (neighbors.length) {
    traces.push({
      type: 'scatter',
      mode: 'markers',
      name: 'Neighbors',
      x: neighbors.map((p) => p.umap_1),
      y: neighbors.map((p) => p.umap_2),
      text: neighbors.map((p) => p.cell_type || ''),
      customdata: neighbors.map((p) => [
        p.id,
        p.global_id,
        p.dataset_id,
        p.distance,
        p.similarity,
        'neighbor',
      ]),
      marker: {
        size: neighbors.map((p) => (hitKey(p) === highlightedKey ? 16 : 12)),
        color: neighbors.map((p) => (hitKey(p) === highlightedKey ? '#c45c26' : '#ffb703')),
        line: { width: 2.2, color: '#0f3f3c' },
        symbol: 'circle',
        opacity: 1,
      },
      hovertemplate:
        '<b>Neighbor</b> #%{customdata[0]}<br>%{text}<br>L2² %{customdata[3]:.3f}<extra>inspect or reuse</extra>',
    })
  }

  if (
    query &&
    query.umap_1 != null &&
    query.umap_2 != null &&
    (!box || insideBox(query.umap_1, query.umap_2, box))
  ) {
    traces.push({
      type: 'scatter',
      mode: 'markers',
      name: 'Query halo',
      x: [query.umap_1],
      y: [query.umap_2],
      marker: {
        size: 28,
        symbol: 'circle',
        color: 'rgba(196, 92, 38, 0.28)',
        line: { width: 0 },
      },
      hoverinfo: 'skip',
      showlegend: false,
    })
    traces.push({
      type: 'scatter',
      mode: 'markers',
      name: 'Query',
      x: [query.umap_1],
      y: [query.umap_2],
      text: [query.cell_type || 'query'],
      customdata: [[query.id, query.global_id, query.dataset_id, null, null, 'query']],
      marker: {
        size: 15,
        symbol: 'diamond',
        color: '#c45c26',
        line: { width: 2, color: '#fff' },
      },
      hovertemplate: '<b>Query</b> #%{customdata[0]}<br>%{text}<extra></extra>',
      showlegend: false,
    })
  }

  return traces
}

export default function SearchViz({
  result,
  atlas,
  atlasLoading,
  datasets,
  datasetId,
  onPickAtlasCell,
  onSelectNeighbor,
  onHoverNeighbor,
  highlightedKey,
  onSelectionChange,
  selectionCount = 0,
  selectionLimit = Infinity,
  onSearchSelection,
  onMarkersSelection,
  selectionBusy,
  initialTool = 'select',
  allowRectangleSelection = true,
  customViewerStyle = false,
}: Props) {
  const [inspectRegion, setInspectRegion] = useState(false)
  const [basePlotHeight,setBasePlotHeight]=useState(()=>Math.round(Math.max(260,Math.min(540,window.innerHeight*.6,window.innerWidth<640?window.innerWidth*.9:540))))
  useEffect(()=>{
    const resize=()=>setBasePlotHeight(Math.round(Math.max(260,Math.min(540,window.innerHeight*.6,window.innerWidth<640?window.innerWidth*.9:540))))
    window.addEventListener('resize',resize)
    return()=>window.removeEventListener('resize',resize)
  },[])
  const { ref: plotFrame, size: fittedPlotSize, layoutRevision } = useUmapPlotSize()
  const plotHeight = customViewerStyle ? fittedPlotSize?.height ?? basePlotHeight : basePlotHeight
  const [secondaryOpen,setSecondaryOpen]=useState(false)
  const toolMenuRef=useRef<HTMLDetailsElement>(null)
  useEffect(()=>{
    const close=(event:PointerEvent)=>{if(toolMenuRef.current&&!toolMenuRef.current.contains(event.target as Node))toolMenuRef.current.open=false}
    document.addEventListener('pointerdown',close)
    return()=>document.removeEventListener('pointerdown',close)
  },[])
  const viz = result?.viz
  const [selectionTool,setSelectionTool]=useState<SelectionTool>(initialTool)
  const sourcePlot = useRef<UmapPlot | null>(null)
  const [sourcePlotReady, setSourcePlotReady] = useState(false)
  const [selectionView, setSelectionView] = useState<{ x: [number, number]; y: [number, number] } | null>(null)
  function capturePlot(_: unknown, graphDiv: HTMLElement) {
    sourcePlot.current = graphDiv as UmapPlot
    setSourcePlotReady(true)
  }
  const [selectionOperation,setSelectionOperation]=useState<SelectionOperation>('replace')
  const [selectedIds,setSelectedIds]=useState<number[]>([])
  const [undo,setUndo]=useState<number[][]>([])
  const [selectionLabel,setSelectionLabel]=useState('')
  const [box, setBox] = useState<UmapBox | null>(null)
  const [boxSource, setBoxSource] = useState<'user' | 'auto'>('user')
  const [boxForDataset, setBoxForDataset] = useState(datasetId)
  if (boxForDataset !== datasetId) {
    setBoxForDataset(datasetId)
    setBox(null)
    setBoxSource('user')
    setSelectedIds([]); setUndo([]); setSelectionLabel('')
  }

  const span = useMemo(() => {
    if (!atlas?.umap_1.length) return null
    let xmin = Infinity
    let xmax = -Infinity
    let ymin = Infinity
    let ymax = -Infinity
    for (let i = 0; i < atlas.umap_1.length; i++) {
      const x = atlas.umap_1[i]
      const y = atlas.umap_2[i]
      if (x < xmin) xmin = x
      if (x > xmax) xmax = x
      if (y < ymin) ymin = y
      if (y > ymax) ymax = y
    }
    if (!Number.isFinite(xmin)) return null
    return { dx: Math.max(xmax - xmin, 1e-6), dy: Math.max(ymax - ymin, 1e-6) }
  }, [atlas])

  function applySelection(incoming: number[], operation = selectionOperation) {
    const next=combineSelection(selectedIds,incoming,operation)
    if(next.length===selectedIds.length&&next.every((id,i)=>id===selectedIds[i]))return
    setUndo(history=>[...history,selectedIds].slice(-20));setSelectedIds(next);setBoxSource('user')
    frameSelection(next)
  }
  function frameSelection(ids:number[]){
    const lookup=new Set(ids),points=atlas?.ids.flatMap((id,i)=>lookup.has(id)?[{umap_1:atlas.umap_1[i],umap_2:atlas.umap_2[i]}]:[])||[]
    setBox(boxAroundPoints(points,span))
  }
  function clearSelection(){setUndo(history=>[...history,selectedIds].slice(-20));setSelectedIds([]);setBox(null);setBoxSource('user')}
  function undoSelection(){const previous=undo[undo.length-1];if(!previous)return;setUndo(history=>history.slice(0,-1));setSelectedIds(previous);setBoxSource('user');frameSelection(previous)}
  function handleSelection(event?: PlotSelectionEvent) {
    if (!atlas || !event || selectionBusy) return
    const polygon=event.lassoPoints,rectangle=allowRectangleSelection ? readBox(event) : null
    if(!polygon&&!rectangle)return
    const ids=atlas.ids.filter((_,i)=>polygon?inPolygon(atlas.umap_1[i],atlas.umap_2[i],polygon.x,polygon.y):insideBox(atlas.umap_1[i],atlas.umap_2[i],rectangle!))
    applySelection(ids)
  }
  const selectedSet=useMemo(()=>new Set(selectedIds),[selectedIds])
  const cellTypeGroups = useMemo(() => {
    const groups = new Map<string, number[]>()
    atlas?.ids.forEach((id, index) => {
      const label = atlas.cell_types?.[index]
      if (!label) return
      const ids = groups.get(label)
      if (ids) ids.push(id)
      else groups.set(label, [id])
    })
    return new Map([...groups].sort(([, a], [, b]) => b.length - a.length))
  }, [atlas])
  useEffect(() => {
    onSelectionChange?.(selectedIds)
  }, [selectedIds, onSelectionChange])

  // After search, frame query + same-atlas neighbors so Zoom shows the hits.
  useEffect(() => {
    const pts = viz?.umap
    if (!pts?.length) return
    const next = boxAroundPoints(pts, span)
    if (next) {
      setBox(next)
      setBoxSource('auto')
    }
  }, [viz, span])

  const sameAtlasHits = useMemo(
    () => (viz?.umap || []).filter((p) => p.role === 'neighbor' || p.role === 'query'),
    [viz],
  )

  const atlasPlot = useMemo(() => {
    if (!atlas) return null
    const traces: object[] = []
    const hasHits = sameAtlasHits.length > 0
    const bgOpacity = customViewerStyle ? 1 : hasHits ? .28 : .65
    const bgSize = customViewerStyle ? umapPointSize(atlas.n) : hasHits ? 3.2 : 4.2
    const selectionStyle = customViewerStyle ? { unselected: { marker: { opacity: 1 } } } : {}

    if (box) {
      const inX: number[] = []
      const inY: number[] = []
      const inC: string[] = []
      const outX: number[] = []
      const outY: number[] = []
      const outC: string[] = []
      for (let i = 0; i < atlas.umap_1.length; i++) {
        const x = atlas.umap_1[i]
        const y = atlas.umap_2[i]
        const c = cellTypeTint(atlas.cell_types?.[i] ?? '')
        if (selectedIds.length ? selectedSet.has(atlas.ids[i]) : boxSource === 'auto' && insideBox(x, y, box)) {
          inX.push(x)
          inY.push(y)
          inC.push(c)
        } else {
          outX.push(x)
          outY.push(y)
          outC.push(c)
        }
      }
      traces.push({
        type: 'scattergl',
        mode: 'markers',
        name: 'Outside',
        ...selectionStyle,
        x: outX,
        y: outY,
        marker: { size: customViewerStyle ? bgSize : 2.8, opacity: customViewerStyle ? 1 : .12, color: outC, line: { width: 0 } },
        hoverinfo: 'skip',
        showlegend: false,
      })
      traces.push({
        type: 'scattergl',
        mode: 'markers',
        name: 'In box',
        ...selectionStyle,
        x: inX,
        y: inY,
        marker: {
          size: customViewerStyle ? bgSize + 4 : hasHits ? 4 : 5.5,
          opacity: customViewerStyle ? 1 : hasHits ? .45 : .88,
          color: inC,
          line: customViewerStyle ? { width: 1.2, color: '#14282b' } : { width: 0 },
        },
        hoverinfo: 'skip',
        showlegend: false,
      })
    } else {
      const colors = (atlas.cell_types || []).map((t) => cellTypeTint(t))
      traces.push({
        type: 'scattergl',
        mode: 'markers',
        name: 'Atlas',
        ...selectionStyle,
        x: atlas.umap_1,
        y: atlas.umap_2,
        marker: {
          size: bgSize,
          opacity: bgOpacity,
          color: colors.length ? colors : '#7a9590',
          line: { width: 0 },
        },
        hoverinfo: 'skip',
        showlegend: false,
      })
    }

    traces.push(...highlightTraces(viz?.umap || [], highlightedKey))
    return traces
  }, [atlas, viz, highlightedKey, box, boxSource, selectedSet, selectedIds.length, sameAtlasHits.length, customViewerStyle])

  const zoomPlot = useMemo(() => {
    if (!atlas || !box) return null
    const xs: number[] = []
    const ys: number[] = []
    const ids: number[] = []
    const labels: string[] = []
    const colors: string[] = []
    for (let i = 0; i < atlas.umap_1.length; i++) {
      const x = atlas.umap_1[i]
      const y = atlas.umap_2[i]
      if (!insideBox(x, y, box)) continue
      xs.push(x)
      ys.push(y)
      ids.push(atlas.ids[i])
      const label = atlas.cell_types?.[i] ?? ''
      labels.push(label)
      colors.push(cellTypeTint(label))
    }

    const density = xs.length / Math.max((box.x1 - box.x0) * (box.y1 - box.y0), 1e-6)
    const compactSize = umapPointSize(xs.length)
    const baseSize = density > 80 ? 7 : density > 30 ? 8.5 : 10.5
    const hasHits = (viz?.umap || []).some((p) => p.role === 'neighbor' || p.role === 'query')

    const traces: object[] = [
      {
        type: 'scattergl',
        mode: 'markers',
        name: 'In box',
        x: xs,
        y: ys,
        text: labels,
        customdata: ids.map((id, i) => [id, labels[i] || null, 'atlas']),
        marker: {
          size: customViewerStyle ? ids.map(id => compactSize + (selectedSet.has(id) ? 4 : 0)) : baseSize,
          opacity: customViewerStyle ? 1 : ids.map(id => selectedIds.length ? (selectedSet.has(id) ? 0.9 : 0.12) : (hasHits ? 0.45 : 0.88)),
          color: colors,
          line: customViewerStyle ? { width: 0 } : { width: .4, color: 'rgba(255,255,255,0.65)' },
        },
        showlegend: false,
        hovertemplate: labels.some(Boolean)
          ? '<b>%{text}</b><br>#%{customdata[0]}<extra>choose query cell</extra>'
          : '#%{customdata[0]}<extra>choose query cell</extra>',
      },
    ]

    // Show all same-atlas hits in zoom (range already framed around them after search)
    traces.push(...highlightTraces(viz?.umap || [], highlightedKey))

    const padX = Math.max((box.x1 - box.x0) * 0.08, 0.2)
    const padY = Math.max((box.y1 - box.y0) * 0.08, 0.2)
    return {
      traces,
      n: xs.length,
      x0: box.x0 - padX,
      x1: box.x1 + padX,
      y0: box.y0 - padY,
      y1: box.y1 + padY,
      hitCount: (viz?.umap || []).filter((p) => p.role === 'neighbor').length,
    }
  }, [atlas, box, viz, highlightedKey, selectedSet, selectedIds.length, customViewerStyle])

  const localPlot = useMemo(() => {
    if (!viz?.local?.length) return null
    const neighbors = viz.local.filter((p) => p.role === 'neighbor')
    const query = viz.local.find((p) => p.role === 'query')
    const traces: object[] = []
    if (neighbors.length) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: 'Neighbors',
        x: neighbors.map((p) => p.x),
        y: neighbors.map((p) => p.y),
        text: neighbors.map((p) => `${p.dataset_id || ''} · ${p.cell_type || ''}`),
        customdata: neighbors.map((p) => [
          p.id,
          p.global_id,
          p.dataset_id,
          p.distance,
          p.similarity,
          'neighbor',
        ]),
        marker: {
          size: neighbors.map((p) => (hitKey(p) === highlightedKey ? 14 : 10)),
          color: neighbors.map((p) =>
            hitKey(p) === highlightedKey ? '#c45c26' : datasetColor(p.dataset_id, datasets),
          ),
          line: { width: 0.5, color: '#0f3f3c' },
        },
        hovertemplate:
          '%{customdata[2]} #%{customdata[0]}<br>%{text}<br>L2² %{customdata[3]:.3f}<extra>inspect or reuse</extra>',
      })
    }
    if (query) {
      traces.push({
        type: 'scatter',
        mode: 'markers',
        name: result?.query.mode === 'group' ? 'Group display centroid' : 'Query',
        x: [query.x],
        y: [query.y],
        marker: { size: 16, symbol: 'star', color: '#c45c26', line: { width: 1, color: '#fff' } },
        hovertemplate: result?.query.mode === 'group' ? 'Group display centroid (visualization only)<extra></extra>' : `Query ${query.dataset_id || ''} #%{customdata}<extra></extra>`,
        customdata: [query.id],
      })
    }
    return traces
  }, [viz, highlightedKey, datasets, result?.query.mode])

  const compositionPlot = useMemo(() => {
    if (!result) return null
    const dsComp = result.summary.dataset_composition
    if (dsComp?.length) {
      return [
        {
          type: 'pie',
          labels: dsComp.map((c) => c.dataset_id),
          values: dsComp.map((c) => c.count),
          hole: 0.45,
          textinfo: 'label+percent',
          hovertemplate: '%{label}<br>%{value} cells (%{percent})<extra></extra>',
          marker: {
            colors: dsComp.map((c) => datasetColor(c.dataset_id, datasets)),
          },
        },
      ]
    }
    const comp = result.summary.composition.slice(0, 10)
    return [
      {
        type: 'pie',
        labels: comp.map((c) => c.label),
        values: comp.map((c) => c.count),
        hole: 0.45,
        textinfo: 'percent',
        hovertemplate: '%{label}<br>%{value} cells (%{percent})<extra></extra>',
        marker: {
          colors: [
            '#1f6f6a',
            '#3d9a8f',
            '#6bb3a8',
            '#c45c26',
            '#8aa39e',
            '#0f3f3c',
            '#a3c1bc',
            '#d4a373',
            '#52796f',
            '#84a98c',
          ],
        },
      },
    ]
  }, [result, datasets])

  const distancePlot = useMemo(() => {
    if (!result) return null
    return [
      {
        type: 'bar',
        name: 'L2²',
        x: result.neighbors.map((_, i) => i + 1),
        y: result.neighbors.map((h) => h.distance),
        customdata: result.neighbors.map((h) => [
          h.local_id ?? h.id,
          h.global_id,
          h.dataset_id,
          h.cell_type,
          null,
          'neighbor',
        ]),
        marker: {
          color: result.neighbors.map((h) =>
            hitKey(h) === highlightedKey ? '#c45c26' : datasetColor(h.dataset_id, datasets),
          ),
        },
        hovertemplate:
          'rank %{x}<br>%{customdata[2]} #%{customdata[0]}<br>%{customdata[3]}<br>L2² %{y:.3f}<extra></extra>',
      },
    ]
  }, [result, highlightedKey, datasets])

  function parsePoint(e: { points?: { customdata?: unknown; curveNumber?: number }[] }) {
    const pt = e.points?.[0]
    if (!pt) return null
    const cd = pt.customdata
    if (typeof cd === 'number') {
      return { localId: cd, role: 'atlas' as const }
    }
    if (!Array.isArray(cd)) return null
    const localId = typeof cd[0] === 'number' ? cd[0] : null
    const globalId = typeof cd[1] === 'number' ? cd[1] : null
    const dataset = typeof cd[2] === 'string' ? cd[2] : null
    const role = typeof cd[5] === 'string' ? cd[5] : typeof cd[2] === 'string' && cd[2] === 'atlas' ? 'atlas' : 'neighbor'
    // atlas customdata: [id, cellType, 'atlas']
    if (cd[2] === 'atlas' || role === 'atlas') {
      return {
        localId,
        cellType: typeof cd[1] === 'string' ? cd[1] : null,
        role: 'atlas' as const,
      }
    }
    return { localId, globalId, dataset, role: role === 'query' ? ('query' as const) : ('neighbor' as const) }
  }

  function handleClick(e: { points?: { customdata?: unknown }[] }) {
    const parsed = parsePoint(e)
    if (!parsed || parsed.localId == null) return

    if (parsed.role === 'atlas') {
      onPickAtlasCell?.(parsed.localId, parsed.cellType)
      return
    }
    if (parsed.role === 'query' || !result) return

    const hit =
      (parsed.globalId != null &&
        result.neighbors.find((h) => h.global_id === parsed.globalId)) ||
      result.neighbors.find(
        (h) =>
          (h.local_id ?? h.id) === parsed.localId &&
          (parsed.dataset == null || h.dataset_id === parsed.dataset),
      )
    if (hit) onSelectNeighbor?.(hit)
  }

  function handleHover(e: { points?: { customdata?: unknown }[] }) {
    if (!onHoverNeighbor || !result) return
    const parsed = parsePoint(e)
    if (!parsed || parsed.role !== 'neighbor' || parsed.localId == null) {
      onHoverNeighbor(null)
      return
    }
    const hit =
      (parsed.globalId != null &&
        result.neighbors.find((h) => h.global_id === parsed.globalId)) ||
      result.neighbors.find(
        (h) =>
          (h.local_id ?? h.id) === parsed.localId &&
          (parsed.dataset == null || h.dataset_id === parsed.dataset),
      )
    onHoverNeighbor(hit ? hitKey(hit) : null)
  }

  const region = inspectRegion ? zoomPlot : null
  const lassoActive = customViewerStyle && sourcePlotReady && !region && selectionTool === 'lasso'
  const atlasTitle = datasets.find((d) => d.id === datasetId)?.title || datasetId

  const dragMode = region || customViewerStyle ? 'pan' : selectionTool
  const scrollZoom = customViewerStyle || !!region || selectionTool === 'pan'
  const automaticBox = boxSource === 'auto' ? box : null
  const mainPlotLayout = useMemo<Partial<Layout>>(() => ({
    ...layoutBase,
    ...(customViewerStyle ? umapViewerLayout : {}),
    height: plotHeight,
    ...(customViewerStyle && fittedPlotSize ? { autosize: false, width: fittedPlotSize.width } : {}),
    margin: customViewerStyle ? umapViewerLayout.margin : { l: 12, r: 12, t: 10, b: 12 },
    showlegend: false,
    dragmode: dragMode,
    uirevision: initialTool === 'pan' ? `${datasetId}:${Boolean(region)}:${layoutRevision}` : undefined,
    selectdirection: 'any',
    hovermode: region || sameAtlasHits.length ? 'closest' : false,
    shapes: automaticBox
      ? [
          {
            type: 'rect',
            xref: 'x',
            yref: 'y',
            x0: automaticBox.x0,
            x1: automaticBox.x1,
            y0: automaticBox.y0,
            y1: automaticBox.y1,
            line: { color: '#1f6f6a', width: 2, dash: 'solid' },
            fillcolor: 'rgba(31, 111, 106, 0.08)',
          },
        ]
      : [],
    xaxis: { ...(customViewerStyle ? umapViewerLayout.xaxis : umapAxes()), range: region ? [region.x0, region.x1] : selectionView?.x },
    yaxis: { ...(customViewerStyle ? umapViewerLayout.yaxis : umapAxes()), scaleanchor: 'x', scaleratio: 1, range: region ? [region.y0, region.y1] : selectionView?.y },
  }), [customViewerStyle, fittedPlotSize, plotHeight, dragMode, initialTool, datasetId, layoutRevision, region, sameAtlasHits.length, automaticBox, selectionView])
  const mainPlotConfig = useMemo<Partial<Config>>(() => ({
    displayModeBar: !customViewerStyle,
    modeBarButtonsToRemove: ['zoom2d', 'pan2d', 'select2d', 'lasso2d', 'autoScale2d',
      ...(initialTool === 'pan' ? [] : ['zoomIn2d', 'zoomOut2d', 'resetScale2d'] as const)],
    toImageButtonOptions: { format: 'svg', filename: `CRANN-umap-${datasetId}-source`, scale: 2 },
    displaylogo: false,
    responsive: !customViewerStyle,
    doubleClick: false,
    scrollZoom,
  }), [customViewerStyle, initialTool, datasetId, scrollZoom])

  function preserveSelectionView() {
    const axes = sourcePlot.current?._fullLayout
    if (axes?.xaxis?.range && axes.yaxis?.range) {
      setSelectionView({ x: [...axes.xaxis.range], y: [...axes.yaxis.range] })
    }
  }

  function selectLassoCells(lassoPoints: NonNullable<PlotSelectionEvent['lassoPoints']>) {
    preserveSelectionView()
    handleSelection({ lassoPoints })
  }

  const overSelectionLimit = (selectionCount || selectedIds.length) > selectionLimit
  const selectionActions = (onSearchSelection || onMarkersSelection) && (selectionCount > 0 || selectedIds.length > 0) && (
    <div className="umap-select-actions">
      <button
        type="button"
        className="btn-primary"
        disabled={selectionBusy || overSelectionLimit || (selectionCount || selectedIds.length) < 1}
        onClick={() => onSearchSelection?.()}
      >
        {selectionBusy ? 'Working…' : 'Search selected cells'}
      </button>
      {onMarkersSelection && <button
        type="button"
        className="btn-secondary"
        disabled={selectionBusy || (selectionCount || selectedIds.length) < 3}
        onClick={() => onMarkersSelection?.()}
        title="Needs at least 3 cells"
      >
        Marker genes
      </button>}
    </div>
  )

  return (
    <div className="viz-stack">
      <div className="viz-card viz-card-hero">
        <div className={customViewerStyle ? 'viz-card-head source-umap-heading' : 'viz-card-head'}>
          <h3>{shortAtlas(atlasTitle)}</h3>
          {customViewerStyle && !atlasLoading && atlasPlot && <div className="source-umap-actions">
            <button type="button" className="map-icon-button map-tool-with-label map-tool-lasso"
              aria-label="Freehand lasso selection" aria-pressed={lassoActive} disabled={selectionBusy || !sourcePlotReady}
              title="Toggle lasso selection. Turn it off to pan."
              onClick={() => { setInspectRegion(false); setSelectionTool(tool => tool === 'lasso' ? 'pan' : 'lasso') }}>
              <Icon name="lasso" />Lasso
            </button>
            {selectionActions}
          </div>}
          {customViewerStyle && !atlasLoading && atlasPlot && <p className="source-umap-hint">{overSelectionLimit
            ? `Search supports up to ${formatNumber(selectionLimit)} cells. Use Lasso to select a smaller group.`
            : 'Use Lasso or click a cell type to select cells.'}</p>}
          {!customViewerStyle && <span className="muted viz-hint-inline">
            Tools in the overview corner · amber = neighbors · orange = query
          </span>}
        </div>
        {atlasLoading && (
          <div className="viz-skeleton" aria-hidden>
            <div className="viz-skeleton-shimmer" />
          </div>
        )}
        {!atlasLoading && atlasPlot ? (
          <div className={customViewerStyle ? "source-umap-map source-umap-map--with-legend" : "source-umap-map"}>
            <div className="umap-pane">
              {!customViewerStyle && <div className="umap-pane-label">
                <div className="map-caption">
                  <strong>Overview</strong>
                  {selectionOperation !== 'replace' && <span className="map-operation-badge" title={`Selection operation: ${selectionOperation}`}>
                    {selectionOperation === 'add' ? 'Add' : selectionOperation === 'remove' ? 'Remove' : 'Overlap'}
                  </span>}
                </div>
                <div className="map-icon-toolbar" role="group" aria-label="Map selection tools">
                  {([['select','rectangle','Rectangle selection'],['lasso','lasso','Freehand lasso selection'],['pan','pan','Pan and zoom']] as const).filter(([tool]) => allowRectangleSelection || tool !== 'select').map(([tool,icon,label])=><button type="button" key={tool} className="map-icon-button" aria-label={label} title={label} aria-pressed={selectionTool===tool} disabled={atlasLoading||selectionBusy||!atlas} onClick={()=>{setInspectRegion(false);setSelectionTool(tool)}}><Icon name={icon}/></button>)}
                  <button type="button" className="map-icon-button" aria-label="Undo selection" title="Undo selection" disabled={!undo.length||selectionBusy} onClick={undoSelection}><Icon name="undo"/></button>
                  <details ref={toolMenuRef} className="map-tool-menu" onKeyDown={e=>{if(e.key==='Escape'){e.currentTarget.open=false;e.currentTarget.querySelector('summary')?.focus();e.preventDefault()}}}>
                    <summary className="map-icon-button" aria-label="Selection options" title="Selection options"><Icon name="options"/></summary>
                    <div className="map-tool-popover"><h4>Selection options</h4><label>Selection operation<select value={selectionOperation} disabled={selectionBusy} onChange={e=>setSelectionOperation(e.target.value as SelectionOperation)}><option value="replace">Replace selection</option><option value="add">Add another region</option><option value="remove">Remove from selection</option><option value="intersect">Keep overlap only</option></select></label>          <div className="selection-by-label"><label>Select by cell type</label><div className="map-type-actions"><select aria-label="Cell type from map" value={selectionLabel} onChange={e=>setSelectionLabel(e.target.value)}><option value="">Choose a sampled cell type</option>{[...cellTypeGroups].map(([label,ids])=><option key={label} value={label}>{label} · {ids.length}</option>)}</select><button className="action-secondary" disabled={!selectionLabel||selectionBusy} onClick={()=>applySelection(cellTypeGroups.get(selectionLabel) ?? [])}>Apply selection</button><button className="action-secondary" disabled={!selectedIds.length} onClick={()=>{const url=URL.createObjectURL(new Blob([['dataset_id,local_id',...selectedIds.map(id=>`"${datasetId.replaceAll('"','""')}",${id}`)].join('\n')],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='CRANN-selected-cells.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}}>Export selected IDs</button></div></div>                    <button type="button" className="btn-text" disabled={!selectedIds.length&&!box||selectionBusy} onClick={clearSelection}>Clear selection</button><p className="ann-footnote">Only displayed atlas sample cells are selected. Add regions, remove unwanted cells, or keep the overlap. Undo retains 20 changes.</p></div>
                  </details>
                </div>
              </div>}
              {!customViewerStyle && selectionActions}
              {!customViewerStyle && zoomPlot && <button type="button" className="btn-text" aria-pressed={inspectRegion} onClick={() => { setSelectionView(null); setInspectRegion(value => !value) }}>
                {inspectRegion ? 'Show full atlas' : 'Zoom to selected region'}
              </button>}
              <div ref={customViewerStyle ? plotFrame : undefined}
                className={customViewerStyle ? 'workspace-umap-plot workspace-umap-plot--fitted' : 'workspace-umap-plot'}
                style={customViewerStyle ? { height: basePlotHeight } : undefined}>
              {(!customViewerStyle || fittedPlotSize) && <Plot
                data={(region?.traces || atlasPlot) as object[]}
                layout={mainPlotLayout}
                config={mainPlotConfig}
                style={{ width: '100%', height: customViewerStyle ? '100%' : plotHeight, borderRadius: 10, overflow: 'hidden' }}
                useResizeHandler={!customViewerStyle}
                onClick={region ? handleClick as never : undefined}
                onHover={region ? handleHover as never : undefined}
                onUnhover={region ? () => onHoverNeighbor?.(null) : undefined}
                onSelected={customViewerStyle ? undefined : handleSelection}
                onInitialized={customViewerStyle ? capturePlot : undefined}
              />}
              {lassoActive && !selectionBusy && <UmapLasso plot={sourcePlot}
                onSelect={selectLassoCells} />}
              </div>
            </div>
            {customViewerStyle && <aside className="source-umap-legend" style={{ maxHeight: plotHeight }} aria-label="Source UMAP cell types">
              <h4>Cell types</h4>
              <p>This UMAP shows a downsampled set of atlas cells.</p>
              {cellTypeGroups.size ? <ul>
                {[...cellTypeGroups].map(([label, ids]) => {
                  const active = selectedIds.length === ids.length && ids.every(id => selectedSet.has(id))
                  return <li key={label}>
                    <button type="button" aria-pressed={active} disabled={selectionBusy} onClick={() => {
                      preserveSelectionView()
                      applySelection(active ? [] : ids, 'replace')
                    }}>
                      <span className="source-umap-legend-swatch" aria-hidden="true" style={{ backgroundColor: cellTypeTint(label) }} />
                      <span>{label}</span>
                      <span className="source-umap-legend-count" title="Cells shown">{formatNumber(ids.length)}</span>
                    </button>
                  </li>
                })}
              </ul> : <p>No cell-type annotations.</p>}
            </aside>}
          </div>
        ) : (
          !atlasLoading && (
            <p className="muted viz-empty">
              No UMAP for this atlas. Open Query tools or try another atlas.
            </p>
          )
        )}
      </div>

      {result && (
        <details className="neighbor-plot-details compact-details" open={secondaryOpen} onToggle={e=>setSecondaryOpen(e.currentTarget.open)}><summary>Neighbor projections & distance charts</summary>{secondaryOpen&&<div className="viz-grid viz-grid-secondary">
          <div className="viz-card">
            <h3>Local neighbor projection</h3>
            <p className="muted viz-hint">A local 2D view of retrieved vectors. Interpret matches using the reported representation and model scope; the group centroid is shown only for context.</p>
            {localPlot ? (
              <Plot
                data={localPlot as never}
                layout={{
                  ...layoutBase,
                  height: 280,
                  margin: { l: 40, r: 12, t: 8, b: 36 },
                  title: undefined,
                  xaxis: { title: { text: 'PC1' }, zeroline: false, gridcolor: 'rgba(28,43,42,0.06)' },
                  yaxis: { title: { text: 'PC2' }, zeroline: false, gridcolor: 'rgba(28,43,42,0.06)' },
                  showlegend: false,
                }}
                config={{ displayModeBar: false, responsive: true }}
                style={{ width: '100%' }}
                useResizeHandler
                onClick={handleClick as never}
                onHover={handleHover as never}
                onUnhover={() => onHoverNeighbor?.(null)}
              />
            ) : (
              <p className="muted">No local view.</p>
            )}
          </div>

          <div className="viz-card">
            <h3>Atlas mix</h3>
            {compositionPlot && (
              <Plot
                data={compositionPlot as never}
                layout={{
                  ...layoutBase,
                  height: 280,
                  margin: { l: 8, r: 8, t: 8, b: 8 },
                  showlegend: true,
                  legend: { orientation: 'v', x: 1.02, y: 1, font: { size: 10 } },
                }}
                config={{ displayModeBar: false, responsive: true }}
                style={{ width: '100%' }}
                useResizeHandler
              />
            )}
          </div>

          <div className="viz-card viz-card-wide">
            <h3>Distance by rank</h3>
            {distancePlot && (
              <Plot
                data={distancePlot as never}
                layout={{
                  ...layoutBase,
                  height: 220,
                  margin: { l: 44, r: 12, t: 8, b: 36 },
                  title: undefined,
                  xaxis: { title: { text: 'Rank' }, dtick: 1 },
                  yaxis: { title: { text: 'L2²' }, gridcolor: 'rgba(28,43,42,0.06)' },
                  showlegend: false,
                }}
                config={{ displayModeBar: false, responsive: true }}
                style={{ width: '100%' }}
                useResizeHandler
                onClick={handleClick as never}
                onHover={handleHover as never}
                onUnhover={() => onHoverNeighbor?.(null)}
              />
            )}
          </div>
        </div>}</details>
      )}
    </div>
  )
}

function shortAtlas(title: string) {
  return title.replace(/\s*\([^)]*\)\s*/g, '').trim() || title
}
