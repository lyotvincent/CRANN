import { MAX_QUERY_CELLS, MAX_QUERY_MB } from './queryLimits'
import type { SearchableDataset } from './api'

const DEFAULT_SOURCE_ATLAS = 'tabula'
export const DIRECT_QUERY_ACCEPT = '.csv,.tsv,.csv.gz,.tsv.gz,.gz,.zip'

export function isDirectQueryFile(name: string) {
  return /\.(?:csv(?:\.gz)?|tsv(?:\.gz)?|zip)$/i.test(name)
}


export function builtInSourceAtlases(datasets: readonly SearchableDataset[]) {
  return datasets.filter(atlas => atlas.ready && atlas.has_umap)
    .sort((a, b) => Number(b.id === DEFAULT_SOURCE_ATLAS) - Number(a.id === DEFAULT_SOURCE_ATLAS))
}

export type Mode = 'direct' | 'custom' | 'built-in'
export type ExpressionScale = 'counts' | 'linear' | 'log1p'
export const customH5adDemos = [
  { id: 'pbmc3k', name: 'PBMC3k', filename: 'CRANN-pbmc3k-annotated.h5ad', scale: 'counts' },
  { id: 'ybc', name: 'YBC', filename: 'CRANN-YBC-demo.h5ad', scale: 'log1p' },
] as const satisfies readonly { id: string; name: string; filename: string; scale: ExpressionScale }[]

export type CustomH5adDemo = (typeof customH5adDemos)[number]

export const modes: Record<Mode, { label: string; hint: string; help: string }> = {
  'built-in': {
    label: 'Built-in Mode',
    hint: 'Pick cells of interest from a curated atlas, then retrieve their nearest neighbors across the dataset.',
    help: 'Start with a curated atlas. Use Lasso on its UMAP to select cells and search for similar reference cells.',
  },
  direct: {
    label: 'Direct Mode',
    hint: 'Choose a CSV or TSV expression matrix, optionally compressed with gzip or ZIP. Search starts automatically with Raw counts by default. Up to ' + MAX_QUERY_CELLS.toLocaleString('en-US') + ' cells and ' + MAX_QUERY_MB + ' MB.',
    help: 'Upload a matrix with cells in rows and genes in columns. Raw counts is the default. Choose linear normalized or natural log1p expression when your file already uses that scale. CRANN normalizes the data and searches all available atlases by default.',
  },
  custom: {
    label: 'Custom Mode',
    hint: 'Upload your own H5AD file, select cells of interest, and retrieve their nearest neighbors from the curated atlases.',
    help: 'Open your own H5AD with X_umap. Circle the cells you want to query. The file is previewed in your browser and only the selected expression rows are submitted.',
  },
}
