declare module 'react-plotly.js' {
  import { ComponentType } from 'react'
  import type { Config, Data, Layout } from 'plotly.js'

  export type PlotSelectionEvent = {
    range?: { x?: number[]; y?: number[] }
    lassoPoints?: { x: number[]; y: number[] }
  }
  type PlotFigure = { layout: Partial<Layout> }
  type PlotParams = {
    data: Data[]
    layout?: Partial<Layout>
    config?: Partial<Config>
    style?: React.CSSProperties
    useResizeHandler?: boolean
    className?: string
    onInitialized?: (figure: PlotFigure, graphDiv: HTMLElement) => void
    onUpdate?: (figure: PlotFigure, graphDiv: HTMLElement) => void
    onSelected?: (event?: PlotSelectionEvent) => void
    onClick?: (event: { points?: { customdata?: unknown; pointIndex?: number; data?: unknown }[] }) => void
    onHover?: (...args: unknown[]) => void
    onUnhover?: (...args: unknown[]) => void
  }

  const Plot: ComponentType<PlotParams>
  export default Plot
}
