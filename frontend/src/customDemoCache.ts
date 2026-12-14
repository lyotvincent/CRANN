import { customH5adDemos, type CustomH5adDemo } from './searchModes'

// Increment when replacing a published demo at the same URL.
const CACHE_VERSION = 'crann-custom-h5ad-demos-v1'
const inFlight = new Map<string, Promise<Blob>>()

export function loadCustomDemo(demo: CustomH5adDemo): Promise<Blob> {
  const url = `/assets/${demo.filename}`
  const pending = inFlight.get(url)
  if (pending) return pending

  async function load() {
    const cache = await window.caches?.open(CACHE_VERSION).catch(() => undefined)
    const cached = await cache?.match(url).catch(() => undefined)
    if (cached) return cached.blob()

    const response = await fetch(url, { cache: 'no-cache' })
    if (!response.ok) throw new Error(`The ${demo.name} example could not be downloaded.`)
    const file = await response.blob()
    await cache?.put(url, new Response(file)).catch(() => {})
    return file
  }

  const loading = load().finally(() => inFlight.delete(url))
  inFlight.set(url, loading)
  return loading
}

export async function prefetchCustomDemos() {
  for (const demo of customH5adDemos) {
    await loadCustomDemo(demo).catch(() => {})
  }
}
