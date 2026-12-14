import { useEffect, useId, useRef, useState, type ReactNode } from 'react'

type Props = {
  parameters: ReactNode
  children: ReactNode | ((parameterToggle: ReactNode) => ReactNode)
  title?: string
  defaultOpen?: boolean
}

export default function AnalysisWorkspace({
  parameters, children, title = 'Search parameters', defaultOpen,
}: Props) {
  const [open, setOpen] = useState(() => defaultOpen ?? window.matchMedia('(min-width: 1100px)').matches)
  const toggleInToolbar = typeof children === 'function'
  const id = useId()
  const panel = useRef<HTMLElement>(null)
  const revealPanel = useRef(false)
  useEffect(() => {
    if (defaultOpen !== undefined) return
    const screen = window.matchMedia('(min-width: 1100px)')
    const update = (event: MediaQueryListEvent) => setOpen(event.matches)
    screen.addEventListener('change', update)
    return () => screen.removeEventListener('change', update)
  }, [defaultOpen])
  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      window.dispatchEvent(new Event('resize'))
      if (open && revealPanel.current && window.matchMedia('(max-width: 1099px)').matches) {
        panel.current?.scrollIntoView({ block: 'nearest' })
      }
      revealPanel.current = false
    })
    return () => cancelAnimationFrame(frame)
  }, [open, toggleInToolbar])

  const toggle = <button type="button" className={toggleInToolbar ? 'action-secondary workspace-parameters-toggle' : 'btn-text'}
    aria-expanded={open} aria-controls={id} onClick={() => { revealPanel.current = toggleInToolbar && !open; setOpen(!open) }}>
    {open ? 'Hide parameters' : 'Show parameters'} <span aria-hidden="true">{open ? '−' : '+'}</span>
  </button>
  const sidebar = <aside ref={panel} className="analysis-parameters" aria-label={title} hidden={toggleInToolbar && !open}>
    {!toggleInToolbar && <div className="analysis-parameters-heading">
      <div><p className="section-kicker">CONFIGURATION</p><h2>{title}</h2></div>
      {toggle}
    </div>}
    <div id={id} hidden={!open} className="analysis-parameters-body">{parameters}</div>
  </aside>

  return <div className={`analysis-workspace ${open ? 'parameters-open' : 'parameters-closed'}${toggleInToolbar ? ' parameters-toggle-toolbar' : ''}`}>
    {!toggleInToolbar && sidebar}
    <div className="analysis-canvas" aria-label="Analysis workspace">
      {toggleInToolbar ? children(toggle) : children}
    </div>
    {toggleInToolbar && sidebar}
  </div>
}
