export function downloadGeneCsv<T>(filename: string, genes: readonly T[], fields: readonly (keyof T & string)[]) {
  function encode(value: unknown) {
    let text = String(value ?? '')
    if (typeof value === 'string' && /^(?:\s*[=+@-]|[\t\r\n])/.test(text)) text = "'" + text
    return '"' + text.replaceAll('"', '""') + '"'
  }
  const csv = [fields.join(','), ...genes.map(gene => fields.map(field => encode(gene[field])).join(','))].join('\r\n')
  downloadFile(filename, ['\uFEFF', csv], 'text/csv;charset=utf-8')
}

export function downloadGeneList(filename: string, names: readonly string[]) {
  downloadFile(filename, [names.join('\n'), '\n'], 'text/plain;charset=utf-8')
}

function downloadFile(filename: string, parts: string[], type: string) {
  const url = URL.createObjectURL(new Blob(parts, { type }))
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}
