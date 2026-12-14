import type { Dataset, Group } from 'h5wasm'
import type { ExpressionScale } from './searchModes'

import { MAX_QUERY_CELLS, MAX_QUERY_MB } from './queryLimits'

const MAX_CSV_BYTES = MAX_QUERY_MB * 1024 * 1024

type H5 = typeof import('h5wasm').default
type Numeric = ArrayLike<number | bigint>
function numbers(value: unknown): Numeric {
  if (!Array.isArray(value) && !ArrayBuffer.isView(value)) throw new Error('Expected an H5AD array.')
  return value as Numeric
}

export type CustomH5adPreview = {
  x: number[]
  y: number[]
  cells: string[]
  cellTypes: (string | null)[] | null
}

export async function openCustomH5ad(source: Blob, h5: H5) {
  const { FS } = await h5.ready
  if (!FS?.filesystems.WORKERFS) throw new Error('The browser could not open the H5AD reader.')
  const directory = '/query-h5ad'
  FS.mkdir(directory)
  FS.mount(FS.filesystems.WORKERFS, { blobs: [{ name: 'input.h5ad', data: source }] }, directory)
  let file: InstanceType<H5['File']> | undefined
  const close = () => {
    try { file?.close() }
    finally { FS.unmount(directory); FS.rmdir(directory) }
  }
  try {
    const opened = file = new h5.File(directory + '/input.h5ad', 'r')
    function dataset(group: Group, key: string): Dataset {
      const value = group.get(key)
      if (!(value instanceof h5.Dataset)) throw new Error('Missing or unsupported H5AD field: ' + key)
      return value
    }
    function names(key: string, parent: Group = opened) {
      const frame = parent.get(key)
      if (!(frame instanceof h5.Group)) throw new Error('Missing H5AD ' + key + ' table.')
      const column = frame.get(String(frame.attrs['_index']?.value || '_index'))
      let values: unknown
      if (column instanceof h5.Dataset) {
        values = column.value
      } else if (column instanceof h5.Group) {
        const encoding = String(column.attrs['encoding-type']?.value)
        if (encoding === 'nullable-string-array') {
          const mask = dataset(column, 'mask').value
          if ((Array.isArray(mask) || ArrayBuffer.isView(mask)) && Array.from(mask as ArrayLike<unknown>).some(Boolean)) {
            throw new Error('H5AD cell and gene identifiers cannot be missing.')
          }
          values = dataset(column, 'values').value
        } else if (encoding === 'categorical') {
          const categories = dataset(column, 'categories').value
          if (Array.isArray(categories)) {
            values = Array.from(numbers(dataset(column, 'codes').value), code => categories[Number(code)])
          }
        }
      }
      if (!Array.isArray(values) || values.some(value => typeof value !== 'string' || !value.trim())) {
        throw new Error('H5AD cell and gene identifiers must be nonempty strings.')
      }
      return values as string[]
    }
    const cells = names('obs')
    const genes = names('var')
    if (!cells.length || cells.length > 200000 || !genes.length || genes.length > 60000) {
      throw new Error('Custom Mode supports up to 200,000 cells and 60,000 genes per file.')
    }
    if (new Set(cells).size !== cells.length || new Set(genes).size !== genes.length) {
      throw new Error('Cell and gene identifiers must be unique.')
    }
    const cellTypeFields = [
      'celltype', 'celltypelabel', 'celltypename', 'celltypeannotation',
      'cellontologyclass', 'authorcelltype', 'predictedcelltype',
    ]
    const obs = opened.get('obs')
    let cellTypes: (string | null)[] | null = null
    if (obs instanceof h5.Group) {
      const keys = obs.keys()
      for (const field of cellTypeFields) {
        const key = keys.find(key => key.toLowerCase().replace(/[^a-z0-9]/g, '') === field)
        if (!key) continue
        try {
          const column = obs.get(key)
          let values: unknown
          if (column instanceof h5.Dataset) values = column.value
          else if (column instanceof h5.Group) {
            const encoding = String(column.attrs['encoding-type']?.value)
            if (encoding === 'categorical') {
              const categories = dataset(column, 'categories').value
              const codes = numbers(dataset(column, 'codes').value)
              if (Array.isArray(categories) && codes.length === cells.length) {
                values = Array.from(codes, code => categories[Number(code)])
              }
            } else if (encoding === 'nullable-string-array') {
              const strings = dataset(column, 'values').value
              const mask = numbers(dataset(column, 'mask').value)
              if (Array.isArray(strings) && mask.length === cells.length) {
                values = strings.map((label, index) => mask[index] ? null : label)
              }
            }
          }
          if (!Array.isArray(values) || values.length !== cells.length) continue
          const labels = values.map(value => typeof value === 'string' ? value.trim() || null : null)
          if (labels.some(Boolean)) {
            cellTypes = labels
            break
          }
        } catch {
          // An optional annotation column may be unavailable in the browser.
        }
      }
    }
    const umap = dataset(opened, 'obsm/X_umap')
    if (umap.shape?.length !== 2 || umap.shape[0] !== cells.length || umap.shape[1] < 2) {
      throw new Error('X_umap must contain two coordinates for every cell.')
    }
    const xy = numbers(umap.slice([[], [0, 2]]))
    const x = cells.map((_, i) => Number(xy[i * 2]))
    const y = cells.map((_, i) => Number(xy[i * 2 + 1]))
    if (!x.every(Number.isFinite) || !y.every(Number.isFinite)) throw new Error('UMAP coordinates must be finite.')
    function* readExpression(parent: Group, key: string, geneNames: string[], selected: number[]) {
      const matrix = parent.get(key)
      const dense = matrix instanceof h5.Dataset
      const encoding = matrix instanceof h5.Group ? String(matrix.attrs['encoding-type']?.value) : ''
      const shape = dense ? matrix.shape : matrix instanceof h5.Group ? numbers(matrix.attrs.shape?.value) : null
      if (!shape || shape.length !== 2 || Number(shape[0]) !== cells.length || Number(shape[1]) !== geneNames.length ||
          !(dense || encoding === 'csr_matrix' || encoding === 'csc_matrix')) {
        throw new Error('Expression must be a dense, CSR or CSC matrix with one row per cell.')
      }
      if (selected.length * geneNames.length * 2 > MAX_CSV_BYTES) {
        throw new Error('Selected expression exceeds ' + MAX_QUERY_MB + ' MB as CSV. Select fewer cells.')
      }
      const width = geneNames.length
      if (matrix instanceof h5.Dataset) {
        for (let start = 0; start < selected.length;) {
          let end = start + 1
          while (end < selected.length && end - start < 32 && selected[end] === selected[end - 1] + 1) end++
          const block = numbers(matrix.slice([[selected[start], selected[end - 1] + 1], []]))
          for (let i = start; i < end; i++) {
            const row = new Float32Array(width)
            for (let col = 0; col < width; col++) row[col] = Number(block[(i - start) * width + col])
            yield row
          }
          start = end
        }
        return
      }
      if (!(matrix instanceof h5.Group)) return
      const ptr = numbers(dataset(matrix, 'indptr').value)
      const offsets = dataset(matrix, 'indices'), values = dataset(matrix, 'data')
      function entries(start: number, end: number) {
        if (start === end) return { columns: [], data: [] }
        return { columns: numbers(offsets.slice([[start, end]])), data: numbers(values.slice([[start, end]])) }
      }
      if (encoding === 'csr_matrix') {
        for (let start = 0; start < selected.length;) {
          const first = Number(ptr[selected[start]])
          let end = start + 1
          while (end < selected.length && end - start < 32 && selected[end] === selected[end - 1] + 1 &&
                 Number(ptr[selected[end] + 1]) - first <= 131072) end++
          const block = entries(first, Number(ptr[selected[end - 1] + 1]))
          for (let i = start; i < end; i++) {
            const row = new Float32Array(width)
            for (let entry = Number(ptr[selected[i]]) - first; entry < Number(ptr[selected[i] + 1]) - first; entry++) {
              row[Number(block.columns[entry])] += Number(block.data[entry])
            }
            yield row
          }
          start = end
        }
        return
      }

      // CSC is column-oriented, so scan adjacent columns in bounded blocks.
      const rows = selected.map(() => new Float32Array(width))
      const byRow = new Map(selected.map((id, i) => [id, rows[i]]))
      for (let start = 0; start < width;) {
        const first = Number(ptr[start])
        let end = start + 1
        while (end < width && end - start < 128 && Number(ptr[end + 1]) - first <= 131072) end++
        const block = entries(first, Number(ptr[end]))
        for (let col = start; col < end; col++) {
          for (let entry = Number(ptr[col]) - first; entry < Number(ptr[col + 1]) - first; entry++) {
            const row = byRow.get(Number(block.columns[entry]))
            if (row) row[col] += Number(block.data[entry])
          }
        }
        start = end
      }
      yield* rows
    }

    const quote = (value: string) => '"' + value.replaceAll('"', '""') + '"'

    function csv(indices: number[], scale: ExpressionScale, maxCells = MAX_QUERY_CELLS) {
      const selected = [...new Set(indices)].sort((a, b) => a - b)
      if (!selected.length || selected.length > maxCells || selected.some(i => !Number.isInteger(i) || i < 0 || i >= cells.length)) {
        throw new Error(`Select 1 to ${maxCells.toLocaleString('en-US')} valid cells.`)
      }

      if (scale === 'counts') {
        const layers = opened.get('layers')
        const raw = opened.get('raw')
        const candidates: { group: Group; key: string; geneNames: () => string[] }[] = []
        if (layers instanceof h5.Group) {
          for (const key of ['counts', 'raw_counts']) {
            if (layers.keys().includes(key)) candidates.push({ group: layers, key, geneNames: () => genes })
          }
        }
        if (raw instanceof h5.Group && raw.keys().includes('X')) {
          candidates.push({ group: raw, key: 'X', geneNames: () => names('var', raw) })
        }
        for (const candidate of candidates) {
          try {
            const ids = candidate.geneNames()
            if (ids.length > 60000 || new Set(ids).size !== ids.length) continue
            return buildCsv(candidate.group, candidate.key, ids, selected, scale, true)
          } catch {
            // An optional count matrix may be unavailable or incompatible.
          }
        }
      }
      return buildCsv(opened, 'X', genes, selected, scale)
    }

    function buildCsv(parent: Group, key: string, geneNames: string[], selected: number[], scale: ExpressionScale, requirePositive = false) {
      let factor = 1
      if (scale === 'log1p') {
        const log = opened.get('uns/log1p')
        const base = log instanceof h5.Group && log.keys().includes('base') ? log.get('base') : null
        const baseValue = base instanceof h5.Dataset ? base.value : null
        if (typeof baseValue === 'number' || typeof baseValue === 'bigint') factor = Math.log(Number(baseValue))
        if (!Number.isFinite(factor) || factor <= 0) throw new Error('The H5AD log1p base is invalid.')
      }

      const encoder = new TextEncoder()
      const chunks = [encoder.encode('cell_id,' + geneNames.map(quote).join(',') + '\n')]
      let size = chunks[0].length
      let index = 0
      let hasExpression = false
      for (const row of readExpression(parent, key, geneNames, selected)) {
        for (let col = 0; col < row.length; col++) {
          const value = row[col]
          if (!Number.isFinite(value) || value < 0) {
            throw new Error('Expression values must be finite and nonnegative. Use raw counts or unscaled expression.')
          }
          if (scale === 'counts' && !Number.isInteger(value)) {
            throw new Error('Raw counts must be whole numbers. Choose the expression scale used in your H5AD.')
          }
          if (value > 0) hasExpression = true
          if (scale === 'log1p') {
            const exponent = value * factor
            if (exponent > 30) throw new Error('Expression values are too large for the selected log1p scale.')
            row[col] = Math.expm1(exponent)
          }
        }
        const line = encoder.encode(quote(cells[selected[index++]]) + ',' + row.join(',') + '\n')
        size += line.length
        if (size > MAX_CSV_BYTES) throw new Error('Selected expression exceeds ' + MAX_QUERY_MB + ' MB as CSV. Select fewer cells.')
        chunks.push(line)
      }
      if (requirePositive && !hasExpression) throw new Error('This counts layer has no expression in the selected cells.')
      return new Blob(chunks, { type: 'text/csv' })
    }
    return { preview: { x, y, cells, cellTypes } satisfies CustomH5adPreview, csv, close }
  } catch (error) {
    close()
    throw error
  }
}
