import { useState } from 'react'
import GeneDownloadMenu from './GeneDownloadMenu'
import { MarkerChartPicker, MarkerMeanExpression, MarkerPlot, type MarkerChart } from './MarkerCharts'
import Plot from 'react-plotly.js'
import { MARKER_HEATMAP_GENE_LIMIT, useMarkerHeatmapSize } from './useMarkerHeatmapSize'
import type { Data } from 'plotly.js'
import type { MarkersResult } from '../api'

type Props = {
  markers: MarkersResult
  formatNumber: (n: number) => string
  compact?: boolean
  initialChart?: MarkerChart
}

export default function MarkersPanel({ markers, formatNumber, compact, initialChart = 'heatmap' }: Props) {
  const paired = markers.method === 'paired_pseudobulk_t_bh'
  const effectLabel = paired ? 'Paired log₂ CPM difference' : 'Mean log-expression difference'
  const [filter,setFilter]=useState(''),[positive,setPositive]=useState(false),[detection,setDetection]=useState(0),[chart, setChart] = useState<MarkerChart>(initialChart)
  const genes = markers.genes.filter(g=>(!positive||(g.logfoldchange??0)>0)&&(g.pct_selected??0)>=detection&&`${g.symbol} ${g.gene}`.toLowerCase().includes(filter.toLowerCase().trim()))
  function exportReport(){const url=URL.createObjectURL(new Blob([JSON.stringify(markers,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=`CRANN-marker-report-${markers.dataset_id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
  const heat = markers.heatmap
  const means = markers.means

  const scoreGenes = genes.slice(0, 20).reverse()
  const scores = scoreGenes.map(gene => gene.score)
  const scoreBar: Data = {
    type: 'bar',
    orientation: 'h',
    y: scoreGenes.map(gene => gene.symbol || gene.gene),
    x: scores,
    marker: {
      color: scores,
      colorscale: [
        [0, '#8aa39e'],
        [0.5, '#1f6f6a'],
        [1, '#c45c26'],
      ],
      line: { width: 0 },
    },
    hovertemplate: '%{y}<br>t = %{x:.2f}<extra></extra>',
  }

  const volcano = {
    type: 'scatter' as const,
    mode: 'markers' as const,
    x: genes.map((g) => g.logfoldchange ?? 0),
    y: genes.map((g) => -Math.log10(Math.max(g.pval_adj, 1e-300))),
    text: genes.map((g) => g.symbol || g.gene),
    marker: {
      size: 9,
      color: genes.map(g => g.pval_adj < .05 ? ((g.logfoldchange ?? 0) > 0 ? '#bc394d' : '#3266a8') : '#a8afb7'),
      colorscale: 'Tealgrn',
      line: { width: 0.5, color: '#0f3f3c' },
    },
    hovertemplate: '<b>%{text}</b><br>' + effectLabel + ' %{x:.2f}<br>-log10 BH adjusted p %{y:.2f}<extra></extra>',
  }

  // Heatmap rows arrive in the same ranked order as the gene list.
  const selectedColumns = heat?.groups.flatMap((g, i) => g === 'selected' ? [i] : []) || []
  const backgroundColumns = heat?.groups.flatMap((g, i) => g === 'background' ? [i] : []) || []
  const rows = heat?.genes.slice(0, MARKER_HEATMAP_GENE_LIMIT).map((gene, i) => ({
    gene: gene || markers.genes[i]?.gene || '',
    values: heat.z[i],
  })) ?? []
  const columns = [...selectedColumns, ...backgroundColumns]
  const heatMargin = { l: 85, r: 62, t: 36, b: 34 }
  const heatSize = useMarkerHeatmapSize(columns.length, rows.length, heatMargin)
  const heatmapTrace: (Data & { zmid: number }) | null = heat && rows.length ? {
    type: 'heatmap', z: rows.map(row => columns.map(i => row.values[i])),
    y: rows.map((_, index) => index), x: columns.map((_, i) => i),
    text: rows.map(row => columns.map(i => row.gene + ' · ' + `${heat.groups[i] === 'selected' ? 'Selected' : 'Background'} cell ${i + 1}`)) as unknown as string[],
    colorscale: [[0, '#3266a8'], [.5, '#fafafa'], [1, '#bc394d']],
    zmin: -2.5, zmax: 2.5, zmid: 0,
    hovertemplate: '%{text}<br>Expression z-score: %{z:.2f}<extra></extra>',
    colorbar: { title: { text: 'Gene z-score', side: 'right' }, thickness: 12, len: .8 },
  } : null

  const charts: MarkerChart[] = heatmapTrace ? ['heatmap', 'scores', 'volcano'] : ['scores', 'volcano']
  if (means?.genes.length) charts.push('means')
  const view = charts.includes(chart) ? chart : charts[0]

  const layoutBase = {
    autosize: true as const,
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Arial, sans-serif', color: '#1c2b2a', size: 11 },
    margin: { l: 88, r: 24, t: 28, b: 48 },
  }

  return (
    <div className={compact ? "sm-markers" : "panel sm-markers"}>
      {!compact && <>
        <div className="panel-head">
          <h2>Marker genes</h2>
          <span className="muted">
            {formatNumber(markers.n_selected)} selected vs {formatNumber(markers.n_background)} atlas subsample
          </span>
        </div>

        <p className="notice">Exploratory Welch-style gene ranking. Expression differences are differences of mean log-normalized values. Two-sided Welch p-values are corrected across all tested genes using Benjamini–Hochberg. These cell-level tests do not account for donor replication or expression-based neighborhood selection.</p>
        <div className="marker-summary"><span><strong>{formatNumber(markers.n_genes_tested)}</strong> genes tested</span><span><strong>{markers.n_selected}</strong> calculation cells</span><span><strong>{markers.n_background}</strong> background cells</span><span>Seed <strong>{markers.seed??0}</strong></span></div>
      </>}
      {!compact && <div className="marker-toolbar"><label>Find gene<input type="search" placeholder="Symbol or Ensembl ID" value={filter} onChange={e=>setFilter(e.target.value)}/></label><label>Detected in calculation cells<select value={detection} onChange={e=>setDetection(Number(e.target.value))}><option value={0}>Any detection</option><option value={10}>At least 10%</option><option value={25}>At least 25%</option><option value={50}>At least 50%</option></select></label><label className="ann-check"><input type="checkbox" checked={positive} onChange={e=>setPositive(e.target.checked)}/>Higher in calculation cells only</label><button type="button" className="action-secondary" onClick={exportReport}>Save marker report</button></div>}
      {!compact && <p className="ann-footnote">{genes.length} / {markers.genes.length} returned genes shown. Filters apply to the ranked output; correction still uses all {formatNumber(markers.n_genes_tested)} tested genes. Negative scores describe genes lower in calculation cells.</p>}
      <MarkerChartPicker value={view} charts={charts} onChange={setChart} />
      <div className="marker-result-layout marker-flat-layout marker-fit-layout">
      <div className="sm-markers-viz">
        {heatmapTrace && (
          <div className="sm-markers-card sm-markers-heat" hidden={view !== 'heatmap'}>
            <h3>Expression heatmap</h3>
            {!compact && <p className="muted viz-hint">
              Top ranked genes (unfiltered) × subsample ({heat!.n_selected_shown} selected + {heat!.n_background_shown}{' '}
              background). Each column is one cell; rows follow the ranking in Gene results. Both groups share the same gene-wise z-score and color scale (−2.5 to 2.5).
            </p>}
            <div ref={heatSize.frame} className="marker-heatmap-frame">
            <Plot
              data={[heatmapTrace]}
              layout={{
                ...layoutBase,
                height: heatSize.height,
                margin: heatMargin,
                plot_bgcolor: 'rgba(0,0,0,0)',
                shapes: [{ type: 'line', xref: 'x', yref: 'paper', x0: selectedColumns.length - .5, x1: selectedColumns.length - .5, y0: 0, y1: 1, line: { color: '#fff', width: 5 } }],
                annotations: [
                  { xref: 'x', yref: 'paper', x: (selectedColumns.length - 1) / 2, y: 1.08, text: `Selected · ${selectedColumns.length} cells`, showarrow: false, font: { color: '#bc394d' } },
                  { xref: 'x', yref: 'paper', x: selectedColumns.length + (backgroundColumns.length - 1) / 2, y: 1.08, text: `Background · ${backgroundColumns.length} cells`, showarrow: false, font: { color: '#3266a8' } },
                ],
                xaxis: {
                  constrain: 'domain',
                  title: { text: 'Individual cells · sampled separately within each group' },
                  tickfont: { size: 8 },
                  showticklabels: false,
                },
                yaxis: { scaleanchor: 'x', scaleratio: 1, constrain: 'domain', autorange: 'reversed',
                  tickmode: 'array', tickvals: heatSize.ticks, ticktext: heatSize.ticks.map(index => rows[index].gene), tickfont: { size: 10 } },
              }}
              config={{ displayModeBar: true, displaylogo: false, responsive: true,
              toImageButtonOptions: { format: 'svg', filename: `CRANN-expression-heatmap-${markers.dataset_id}` } }}
              style={{ width: '100%' }}
              useResizeHandler
            />
            </div>
          </div>
        )}

        {view === 'scores' && <div className="sm-markers-card">
          <h3>Gene score</h3>
          <p className="muted viz-hint">{paired ? 'Paired pseudobulk t-statistic' : 'Welch t-stat (selected − background)'}</p>
          <MarkerPlot
            data={[scoreBar]}
            layout={{
              ...layoutBase,
              margin: { l: 110, r: 16, t: 16, b: 40 },
              xaxis: { title: { text: 't-stat' }, zeroline: true },
              yaxis: { automargin: true },
              showlegend: false,
            }}
            config={{ displayModeBar: true, displaylogo: false, responsive: true,
              toImageButtonOptions: { format: 'svg', filename: `CRANN-neighborhood-gene-score-${markers.dataset_id}` } }}
          />
        </div>}

        {view === 'volcano' && <div className="sm-markers-card">
          <h3>Volcano plot</h3>
          <p className="muted viz-hint">Selected vs background · red: higher, blue: lower (BH q &lt; 0.05), gray: nonsignificant. Displays returned ranked genes only, not all tested genes.</p>
          <MarkerPlot
            data={[volcano]}
            layout={{
              ...layoutBase,
              margin: { l: 52, r: 16, t: 16, b: 48 },
              xaxis: { title: { text: effectLabel }, zeroline: true },
              yaxis: { title: { text: '−log10 BH adjusted p' } }, shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: -Math.log10(.05), y1: -Math.log10(.05), line: { color: '#84909a', dash: 'dash', width: 1 } }],
              showlegend: false,
            }}
            config={{ displayModeBar: true, displaylogo: false, responsive: true,
              toImageButtonOptions: { format: 'svg', filename: `CRANN-volcano-plot-${markers.dataset_id}` } }}
          />
        </div>}

        {view === 'means' && means && <MarkerMeanExpression means={means} datasetId={markers.dataset_id} />}
      </div>

      <section className="sm-markers-card marker-gene-list" aria-label="Gene results">
        {!genes.length && <p className="empty-state">No returned genes meet these filters. Reduce detection or clear the gene search.</p>}
        <div className="marker-gene-list-heading">
          <h3>Gene results</h3>
          <GeneDownloadMenu filename={'CRANN-markers-' + markers.dataset_id} rows={genes}
            fields={['gene', 'symbol', 'score', 'logfoldchange', 'pval', 'pval_adj',
              'mean_selected', 'mean_background', 'pct_selected', 'pct_background']}
            geneName={gene => gene.symbol || gene.gene} />
        </div>
      <div className="table-wrap sm-markers-table marker-gene-table" tabIndex={0} role="region" aria-label="Scrollable gene results">
        <table className="result-table rich">
          <thead>
            <tr>
              <th scope="col">Rank</th>
              <th>Gene</th>
              <th>Score</th>
              <th className="marker-effect-column" aria-label={effectLabel} title={effectLabel}>Δ Expr.</th>
              <th>Calc. %</th>
              <th>Bg. %</th>
              <th title="Benjamini–Hochberg adjusted p-value">BH p</th>
            </tr>
          </thead>
          <tbody>
            {genes.map((g, i) => (
              <tr key={g.gene}>
                <td className="marker-gene-rank">{i + 1}</td>
                <th scope="row">
                  <strong>{g.symbol || g.gene}</strong>
                  {g.gene !== g.symbol && <small title={g.gene}>{g.gene}</small>}
                </th>
                <td>{g.score.toFixed(2)}</td>
                <td>{g.logfoldchange == null ? '—' : g.logfoldchange.toFixed(2)}</td>
                <td>{g.pct_selected != null ? `${g.pct_selected.toFixed(0)}%` : '—'}</td>
                <td>{g.pct_background != null ? `${g.pct_background.toFixed(0)}%` : '—'}</td>
                <td>{g.pval_adj < 0.001 ? g.pval_adj.toExponential(2) : g.pval_adj.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      </section>
      </div>
    </div>
  )
}







