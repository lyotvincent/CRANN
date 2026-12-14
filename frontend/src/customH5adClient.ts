import type { CustomH5adPreview } from './customH5ad'
import type { ExpressionScale } from './searchModes'

export type CustomH5adRequest =
  | { type: 'open'; source: Blob }
  | { type: 'export'; ids: number[]; scale: ExpressionScale; maxCells: number }
type ReaderData = CustomH5adPreview | Blob
export type CustomH5adReply = { data: ReaderData } | { error: string }

export function createCustomH5adReader() {
  const worker = new Worker(new URL('./customH5ad.worker.ts', import.meta.url), { type: 'module' })
  let pending: { resolve: (value: ReaderData) => void; reject: (error: Error) => void } | undefined
  let stopped: Error | undefined

  function stop(error: Error) {
    stopped = error
    worker.terminate()
    pending?.reject(error)
    pending = undefined
  }

  worker.onmessage = ({ data }: MessageEvent<CustomH5adReply>) => {
    const operation = pending
    pending = undefined
    if ('error' in data) operation?.reject(new Error(data.error))
    else operation?.resolve(data.data)
  }
  worker.onerror = () => stop(new Error('The H5AD reader stopped unexpectedly. Reopen the file to try again.'))
  worker.onmessageerror = () => stop(new Error('The H5AD reader could not return the data. Reopen the file to try again.'))

  function read<T extends ReaderData>(request: CustomH5adRequest): Promise<T> {
    if (stopped) return Promise.reject(stopped)
    if (pending) return Promise.reject(new Error('The H5AD reader is busy.'))
    return new Promise((resolve, reject) => {
      pending = { resolve: value => resolve(value as T), reject }
      try { worker.postMessage(request) }
      catch (error) { stop(error instanceof Error ? error : new Error(String(error))) }
    })
  }

  return {
    open: (source: Blob) => read<CustomH5adPreview>({ type: 'open', source }),
    exportSelection: (ids: number[], scale: ExpressionScale, maxCells: number) => read<Blob>({ type: 'export', ids, scale, maxCells }),
    close: () => stop(new Error('The H5AD file was closed.')),
  }
}
