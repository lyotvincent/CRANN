import { useId, useState } from 'react'
import {formatNumber, type SearchResult} from '../api'

export default function RobustGroupResults({result,onInspect,showMethod=true}:{result:SearchResult;onInspect:(id:number)=>void;showMethod?:boolean}) {
  const groups=result.subgroups || []
  const [showGroupingHelp, setShowGroupingHelp] = useState(false)
  const groupingHelpId = useId()

  return <div className="panel robust-group-results">
    {showMethod && <p className="section-kicker">ALL SELECTED CELLS → SUBGROUPS → ROBUST CENTERS</p>}
    <div className="subgroup-heading" onKeyDown={event => { if (event.key === 'Escape') setShowGroupingHelp(false) }}>
      <h3>Subgroup composition and reference matches</h3>
      {!showMethod && <button type="button" className="parameter-help-button workspace-mode-help-button"
        aria-label="Why are selected cells grouped?" aria-expanded={showGroupingHelp} aria-controls={groupingHelpId}
        onClick={() => setShowGroupingHelp(value => !value)}>?</button>}
      {!showMethod && <p className="workspace-mode-help" id={groupingHelpId} hidden={!showGroupingHelp} role="status">
        A selection can contain cells with different expression profiles. CRANN groups cells with similar profiles
        and searches around each group’s center separately, so smaller populations can have their own matches.
        If the profiles do not separate clearly, CRANN keeps one group.
      </p>}
    </div>
    <p className="subgroup-summary">{formatNumber(result.query.n_selected_cells || 0)} selected cells contributed to {groups.length} {result.mode === 'file-query' ? 'group centroids' : 'geometric-median centers'}. Each center retrieves up to {result.query.k} neighbors independently.</p><div className="table-scroll"><table className="ann-table"><thead><tr><th>Subgroup</th><th>Selected cells</th><th>Source annotations</th><th>Reference neighborhood</th><th>Inspect</th></tr></thead><tbody>{groups.map(group=>{
    const counts=new Map<string,number>()
    group.neighbors.forEach(hit=>{const label=hit.cell_type || 'Unannotated';counts.set(label,(counts.get(label)||0)+1)})
    const types=[...counts].sort((a,b)=>b[1]-a[1])
    return <tr key={group.id}><th scope="row">Group {group.id}</th><td>{formatNumber(group.n_cells)}<small>{(group.fraction*100).toFixed(1)}% of selection</small></td><td>{group.source_types.length ? group.source_types.slice(0,3).map(type=><div key={type.label}>{type.label} <small>({type.count})</small></div>) : 'Unannotated'}</td><td>{types.slice(0,3).map(([label,count])=><div key={label}>{label} <small>{count}/{group.neighbors.length}</small></div>)}{!types.length && 'No neighbors returned'}</td><td><button className="btn-text" onClick={()=>onInspect(group.id)}>View group {group.id} neighbors →</button></td></tr>
  })}</tbody></table></div>{showMethod && <details className="compact-details"><summary>Grouping method & interpretation</summary><p>{result.query.grouping?.note}</p><p>Grouping: {result.query.grouping?.method}. {result.query.grouping?.requested_groups ? `${result.query.grouping.requested_groups} groups requested.` : 'Automatic mode favors separated groups and retains one group when separation is weak.'} All selected cells remain assigned; no outlier cells are removed.</p><ul>{groups.map(group=><li key={group.id}>Group {group.id}: median radius {group.median_radius?.toFixed(3) ?? '—'}, 90th-percentile radius {group.p90_radius?.toFixed(3) ?? '—'} in reference PCA space.</li>)}</ul><p>Source annotations describe the selected cells; they do not determine the grouping. Neighbor counts describe matches to each synthetic center, not per-cell annotation accuracy. The pooled top-k interleaves subgroup neighborhoods in proportion to subgroup size and removes duplicate neighbors; use each subgroup view to inspect smaller populations.</p></details>}</div>
}
