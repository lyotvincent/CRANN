import ActionMenu from './ActionMenu'
import { downloadGeneCsv, downloadGeneList } from './markerCsv'

export default function GeneDownloadMenu<T>({ filename, rows, fields, geneName }: {
  filename: string
  rows: readonly T[]
  fields: readonly (keyof T & string)[]
  geneName: (row: T) => string
}) {
  if (!rows.length) return null
  return <ActionMenu label="Download">
    <button type="button" className="action-secondary" onClick={() => downloadGeneCsv(filename + '.csv', rows, fields)}>
      Download CSV
    </button>
    <button type="button" className="action-secondary" onClick={() => downloadGeneList(filename + '-genes.txt', rows.map(geneName))}>
      Download gene list (.txt)
    </button>
  </ActionMenu>
}
