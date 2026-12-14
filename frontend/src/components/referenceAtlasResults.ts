import type { SearchHit, SearchResult, VizPoint } from '../api'

export function referenceCellKey(cell: Partial<Pick<VizPoint, 'id' | 'global_id' | 'dataset_id'>> & { local_id?: number }) {
  return cell.global_id == null ? `${cell.dataset_id || ''}:${cell.local_id ?? cell.id ?? ''}` : `g${cell.global_id}`
}

export function medianDistance(hits: SearchHit[]) {
  const distances = hits.map(hit => hit.distance).filter(Number.isFinite).sort((a, b) => a - b)
  if (!distances.length) return null
  return (distances[Math.floor((distances.length - 1) / 2)] + distances[Math.floor(distances.length / 2)]) / 2
}

export function rankReferenceAtlases(result: SearchResult) {
  const grouped = new Map((result.filter_dataset_ids || []).map(id => [id, [] as SearchHit[]]))
  for (const hit of result.neighbors) {
    if (!hit.dataset_id) continue
    const hits = grouped.get(hit.dataset_id) || []
    hits.push(hit)
    grouped.set(hit.dataset_id, hits)
  }
  return [...grouped].map(([id, hits]) => ({ id, hits, distance: medianDistance(hits) }))
    .sort((a, b) => result.query.per_atlas ? (a.distance ?? Infinity) - (b.distance ?? Infinity) || a.id.localeCompare(b.id) : b.hits.length - a.hits.length)
}
