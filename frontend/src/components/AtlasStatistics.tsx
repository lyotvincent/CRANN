import { useEffect, useMemo, useState } from 'react'
import { fetchDatasetCellTypes, formatNumber, type DatasetMeta, type DatasetSummary } from '../api'

import { summarizeAtlasTypes } from '../atlasStatistics'

export default function AtlasStatistics({ datasets, compact = false, onCellTypeCount }: {
  datasets: DatasetSummary[]
  compact?: boolean
  onCellTypeCount?: (count: number | null) => void
}) {
  const [metadata, setMetadata] = useState<Pick<DatasetMeta, 'id' | 'n_cells' | 'distributions'>[]>([])
  const [failed, setFailed] = useState<string[]>([])
  const [loading, setLoading] = useState(true)
  const [attempt, setAttempt] = useState(0)
  const [scope, setScope] = useState('')
  const [typeFilter, setTypeFilter] = useState('')
  const [barScale, setBarScale] = useState<'linear' | 'log'>('linear')
  useEffect(() => {
    let cancelled = false
    setLoading(true)
    Promise.allSettled(datasets.map(d => fetchDatasetCellTypes(d.id))).then(results => {
      if (cancelled) return
      setMetadata(results.flatMap(r => r.status === 'fulfilled' ? [r.value] : []))
      setFailed(results.flatMap((r, i) => r.status === 'rejected' ? [datasets[i].title] : []))
      setLoading(false)
    })
    return () => { cancelled = true }
  }, [datasets, attempt])
  const allTotal = datasets.reduce((sum, d) => sum + d.n_cells, 0)
  const allStats = useMemo(() => summarizeAtlasTypes(metadata, '', allTotal), [metadata, allTotal])
  const total = scope ? datasets.find(d => d.id === scope)?.n_cells ?? 0 : allTotal
  const stats = useMemo(() => scope ? summarizeAtlasTypes(metadata, scope, total) : allStats,
    [allStats, metadata, scope, total])
  useEffect(() => {
    onCellTypeCount?.(loading || failed.length ? null : allStats.types)
  }, [allStats.types, failed.length, loading, onCellTypeCount])
  const [active, setActive] = useState<string | null>(null)
  const activeItem = stats.items.find(item => item.label === active)
  const visible = stats.items.filter(item => item.label.toLowerCase().includes(typeFilter.trim().toLowerCase()))
  const shareText = (count: number) => { const pct = count / total * 100; return pct > 0 && pct < .01 ? '<0.01%' : `${pct.toFixed(2)}%` }
  let offset = 0
  const max = Math.max(1, ...stats.items.map(d => d.count))
  const plotHeight = compact ? 118 : 300
  const baseline = 50 + plotHeight
  const chartHeight = baseline + (compact ? 124 : 210)
  const chartLabelLimit = compact ? 18 : 27
  const barHeight = (n: number) => (barScale === 'log' ? Math.log1p(n) / Math.log1p(max) : n / max) * plotHeight
  const chartWidth = Math.max(1040, visible.length * 76 + 110)
  const step = (chartWidth - 110) / Math.max(visible.length, 1)
  return <section id="atlas-statistics" className="atlas-statistics" aria-label="Atlas statistics">
    <div className="section-heading"><div>{!compact && <p className="section-kicker">LIBRARY OVERVIEW</p>}<h2>All-atlas statistics</h2>{!compact && <p className="muted">All registered datasets, including archived references. Catalog filters do not change these statistics.</p>}</div><label className="atlas-statistics-scope"><span>Statistics scope</span><select value={scope} onChange={e => { setScope(e.target.value); setActive(null); setTypeFilter('') }}><option value="">All datasets</option>{datasets.map(d => <option key={d.id} value={d.id}>{d.title}</option>)}</select></label></div>
    {loading ? <p role="status">Loading cell-type statistics for all datasets…</p> : <>
      {failed.length > 0 && <p className="error-banner" role="alert">Statistics unavailable for {failed.join(', ')}. <button className="btn-text" onClick={() => setAttempt(n => n + 1)}>Retry</button></p>}
      <div className="atlas-chart-layout">
      {total > 0 ? <div className="atlas-stat-charts"><div className="panel atlas-composition-panel"><h3>Cell-type composition</h3>{!compact && <p className="muted">Share of {formatNumber(total)} cells</p>}<div className="atlas-donut-wrap"><svg viewBox="0 0 240 240" role="img" aria-label="Cell-type composition donut chart; exact counts and percentages are listed alongside"><circle cx="120" cy="120" r="88" fill="none" stroke="#edf2ef" strokeWidth="32" />{stats.items.filter(d => d.count > 0).map(item => {
        const share = item.count / total * 100
        const start = offset
        offset += share
        return <circle key={item.label} cx="120" cy="120" r="88" fill="none" stroke={item.color} strokeWidth={active === item.label ? 38 : 32} opacity={active && active !== item.label ? .35 : 1} onMouseEnter={() => setActive(item.label)} onMouseLeave={() => setActive(null)} pathLength="100" strokeDasharray={`${share} ${100 - share}`} strokeDashoffset={-start} transform="rotate(-90 120 120)"><title>{item.label}: {formatNumber(item.count)} ({shareText(item.count)})</title></circle>
      })}<text x="120" y="116" textAnchor="middle" className="atlas-donut-value">{formatNumber(stats.types)}</text><text x="120" y="140" textAnchor="middle" className="atlas-donut-caption">named labels</text></svg></div><p className="atlas-donut-selection" aria-live="polite">{activeItem ? <><strong>{activeItem.label}</strong><span>{formatNumber(activeItem.count)} cells · {shareText(activeItem.count)}</span></> : <span>Hover over the ring or a bar to compare cell types.</span>}</p><p className="ann-footnote">The curated atlases comprise over 5.5 million cells with a long-tail distribution: 66.8% of cell types collectively account for only 5% of total cells.</p></div>
      <div className="panel atlas-type-legend-panel"><h3>All cell types</h3><input type="search" aria-label="Search cell types" value={typeFilter} onChange={e => { setTypeFilter(e.target.value); setActive(null) }} placeholder="Search cell types" /><ul className="atlas-type-legend">{visible.map(item => <li key={item.label}><button type="button" aria-pressed={active === item.label} onClick={() => setActive(active === item.label ? null : item.label)}><i style={{background:item.color}}/><span>{item.label}</span><strong>{formatNumber(item.count)}<small>{shareText(item.count)}</small></strong></button></li>)}</ul>{!visible.length && <p className="muted">No cell types match your search.</p>}</div></div> : <p className="empty-state">No cells available for statistics.</p>}
      {total > 0 && <div className="panel atlas-full-bar-panel"><div className="section-heading"><div><h3>Cell-type count bar chart</h3></div><label>Bar scale<select value={barScale} onChange={e => setBarScale(e.target.value as 'linear' | 'log')}><option value="linear">Linear · compare cell counts</option><option value="log">Log · inspect rare types</option></select></label></div><div className="atlas-full-bar-scroll" tabIndex={0} aria-label="Horizontally scrollable cell-type count bar chart"><svg viewBox={`0 0 ${chartWidth} ${chartHeight}`} style={{height:chartHeight,width:chartWidth}} role="img" aria-label={`Column chart for ${visible.length} cell-type labels along the horizontal axis, ${barScale} count scale`}><text x="78" y="20" className="atlas-axis-title">Cell count{barScale === 'log' ? ' · log(1 + count) scale' : ''}</text>{[0,.25,.5,.75,1].map(tick => <g key={tick}><line x1="78" x2={chartWidth-20} y1={baseline-tick*plotHeight} y2={baseline-tick*plotHeight} stroke="#dce6e0"/><text x="68" y={baseline+4-tick*plotHeight} textAnchor="end" className="atlas-axis-label">{formatNumber(Math.round(barScale === 'log' ? Math.expm1(tick*Math.log1p(max)) : tick*max))}</text></g>)}{visible.map((item,index) => {
        const x = 78 + step*(index+.5), height = Math.max(.8,barHeight(item.count))
        return <g key={item.label} opacity={active && active !== item.label ? .4 : 1} onMouseEnter={() => setActive(item.label)} onMouseLeave={() => setActive(null)}><title>{item.label}: {formatNumber(item.count)} cells ({shareText(item.count)})</title><rect x={x-20} y={baseline-height} width="40" height={height} rx="3" fill={item.color}/><text x={x} y={baseline-8-height} textAnchor="middle" className="atlas-bar-value">{formatNumber(item.count)}</text><text x={x-4} y={baseline+20} transform={`rotate(55 ${x-4} ${baseline+20})`} className="atlas-bar-label">{item.label.length > chartLabelLimit ? `${item.label.slice(0, chartLabelLimit - 3)}…` : item.label}</text></g>
      })}</svg></div>{!visible.length && <p className="muted">No cell types match your search.</p>}</div>}
      </div>
      {!!stats.normalizations.length && <details className="compact-details atlas-name-normalizations"><summary>Name normalization · {stats.normalizations.length} groups</summary><p className="ann-footnote">Display names only; the original dataset annotations and search filters are unchanged.</p><ul>{stats.normalizations.map(group => <li key={group.label}><strong>{group.label}</strong> ← {group.variants.map(item => `${item.name} (${formatNumber(item.count)})`).join(' + ')}</li>)}</ul></details>}
    </>}
  </section>
}
