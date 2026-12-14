/** A single external embedding. Gene-expression matrices use the query-file flow. */
export function parseVectorInput(text: string): { vector: number[]; modelId?: string } {
  const input = text.trim()
  if (!input) throw new Error('Paste a vector or import a TXT, CSV or JSON file.')
  let values: unknown
  let modelId: string | undefined
  if (input.startsWith('[') || input.startsWith('{')) {
    let parsed: unknown
    try { parsed = JSON.parse(input) } catch { throw new Error('Invalid JSON. Use a numeric array or an object with vector and model_id.') }
    if (Array.isArray(parsed)) values = parsed
    else if (parsed && typeof parsed === 'object' && 'vector' in parsed) {
      const record = parsed as { vector: unknown; model_id?: unknown }
      values = record.vector
      if (typeof record.model_id === 'string') modelId = record.model_id.trim()
    }
  } else {
    const tokens = input.split(/[\s,;]+/).filter(Boolean)
    if (tokens.some(value => !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value))) throw new Error('Use numeric values only; remove headers and cell IDs.')
    values = tokens.map(Number)
  }
  if (!Array.isArray(values) || values.some(value => typeof value !== 'number' || !Number.isFinite(value))) throw new Error('Supply one flat array of finite numbers; matrices and missing values are not supported here.')
  return { vector: values as number[], modelId }
}
