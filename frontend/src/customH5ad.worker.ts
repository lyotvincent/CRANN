import h5wasm from 'h5wasm'
import { openCustomH5ad } from './customH5ad'
import type { CustomH5adRequest, CustomH5adReply } from './customH5adClient'

const worker = self as unknown as {
  onmessage: ((event: MessageEvent<CustomH5adRequest>) => void) | null
  postMessage: (reply: CustomH5adReply) => void
}
let atlas: Awaited<ReturnType<typeof openCustomH5ad>> | undefined

worker.onmessage = async ({ data }) => {
  try {
    if (data.type === 'open') {
      atlas = await openCustomH5ad(data.source, h5wasm)
      worker.postMessage({ data: atlas.preview })
    } else {
      if (!atlas) throw new Error('Choose an H5AD file and select cells.')
      worker.postMessage({ data: atlas.csv(data.ids, data.scale, data.maxCells) })
    }
  } catch (error) {
    worker.postMessage({ error: error instanceof Error ? error.message : String(error) })
  }
}
