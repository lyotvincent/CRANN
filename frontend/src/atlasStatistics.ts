import type { DatasetMeta } from './api'
import aliasText from './cellTypeAliases.json?raw'

const aliases: Record<string, string> = JSON.parse(aliasText)

export const ATLAS_COLORS = ['#1f6f6a', '#c45c26', '#3d6bb3', '#8a5a2b', '#6b3d9a', '#2d7a3e', '#a33d5c', '#4a6a7a', '#729b59', '#d09f4c', '#6a88be', '#ad6d92']
const missing = new Set(['', 'nan', 'none', 'null', 'na', 'n/a', 'unknown', 'unannotated', 'not reported'])

export function summarizeAtlasTypes(metadata: Pick<DatasetMeta, 'id' | 'n_cells' | 'distributions'>[], scope: string, total: number) {
  const counts = new Map<string, number>()
  const spellings = new Map<string, string>()
  const variants = new Map<string, Map<string, number>>()
  let unnamed = 0, covered = 0
  for (const meta of metadata.filter(d => !scope || d.id === scope)) {
    covered += meta.n_cells
    let accounted = 0
    for (const item of meta.distributions.cell_type || []) {
      accounted += item.count
      if (missing.has(item.label.trim().toLowerCase())) unnamed += item.count
      else {
        const trimmed = item.label.trim().replace(/\s+/g, ' ')
        const key = trimmed.toLowerCase()
        const label = aliases[key] || spellings.get(key) || trimmed
        spellings.set(key, label)
        counts.set(label, (counts.get(label) || 0) + item.count)
        const originals = variants.get(label) || new Map<string, number>()
        originals.set(item.label, (originals.get(item.label) || 0) + item.count)
        variants.set(label, originals)
      }
    }
    unnamed += Math.max(0, meta.n_cells - accounted)
  }
  const ranked = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
  const items = ranked.map(([label, count], i) => ({ label, count, color: ATLAS_COLORS[i] || `hsl(${(i * 137.508) % 360} 48% 43%)` }))
  if (unnamed) items.push({ label: 'Unannotated', count: unnamed, color: '#d6dedb' })
  if (total > covered) items.push({ label: 'Statistics unavailable', count: total - covered, color: '#e3c6ac' })
  const normalizations = [...variants].filter(([label, originals]) => originals.size > 1 || !originals.has(label))
    .map(([label, originals]) => ({label, variants: [...originals].map(([name, count]) => ({name, count}))}))
  return { items, types: counts.size, unnamed, normalizations }
}
