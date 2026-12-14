import { useEffect, useRef, type ReactNode } from 'react'

type View<Id extends string> = { id: Id; label: string; content: ReactNode }

export default function WorkspaceViews<Id extends string>({
  views, active, onChange, controls,
}: {
  views: View<Id>[]
  active: Id
  onChange: (id: Id) => void
  controls?: ReactNode
}) {
  const content = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const panel = content.current
    if (panel) panel.scrollTop = 0
    const frame = requestAnimationFrame(() => window.dispatchEvent(new Event('resize')))
    return () => cancelAnimationFrame(frame)
  }, [active])

  const current = views.find(view => view.id === active)
  return <div className="workspace-views" data-active-view={active}>
    <div className="workspace-toolbar">
      <nav className="workspace-view-controls" aria-label="Workspace views">
        {views.map(view => <button key={view.id} type="button" aria-pressed={active === view.id}
          onClick={() => onChange(view.id)}>{view.label}</button>)}
      </nav>
      {controls}
    </div>
    <div ref={content} className="workspace-view-content" role="region" aria-label={current?.label} tabIndex={0}>
      {views.map(view => <div key={view.id} data-view={view.id} hidden={view.id !== active}>{view.content}</div>)}
    </div>
  </div>
}
