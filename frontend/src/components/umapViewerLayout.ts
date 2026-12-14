import type { Layout } from 'plotly.js'

export const umapViewerLayout = {
  autosize: true,
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,0,0,0)',
  margin: { l: 54, r: 18, t: 24, b: 48 },
  font: { family: 'Arial, sans-serif', color: '#405552', size: 11 },
  xaxis: { title: { text: 'UMAP 1' }, showgrid: false, zeroline: false, constrain: 'range' },
  yaxis: { title: { text: 'UMAP 2' }, showgrid: false, zeroline: false, constrain: 'range', scaleanchor: 'x', scaleratio: 1 },
} satisfies Partial<Layout>

export function umapPointSize(count: number) {
  return Math.max(1.6, 5 / Math.pow(Math.max(1, count / 600), .21))
}

export const WORKSPACE_UMAP_SAMPLE_SIZE = 12000

const TYPE_TINTS = [
  '#1b9e77',
  '#d95f02',
  '#7570b3',
  '#e7298a',
  '#66a61e',
  '#e6ab02',
  '#a6761d',
  '#1f78b4',
  '#b2df8a',
  '#fb9a99',
  '#cab2d6',
  '#ffff99',
  '#8dd3c7',
  '#bebada',
  '#fdb462',
  '#b3de69',
  '#fccde5',
  '#80b1d3',
  '#bc80bd',
  '#ccebc5',
]

export function cellTypeTint(label: string | null | undefined) {
  if (!label) return '#8aa39e'
  let h = 0
  for (let i = 0; i < label.length; i++) h = (h * 31 + label.charCodeAt(i)) >>> 0
  return TYPE_TINTS[h % TYPE_TINTS.length]
}

export function distinctCellTypeTints(labels: Iterable<string | null>) {
  const colors = new Map<string | null, string>()
  const available = new Set(TYPE_TINTS)
  for (const label of labels) {
    const preferred = cellTypeTint(label)
    const tint = !label || available.has(preferred) ? preferred : available.values().next().value ?? preferred
    available.delete(tint)
    colors.set(label, tint)
  }
  return colors
}
