import { Suspense, useEffect, useLayoutEffect, useRef, type ReactNode } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { NAV_MODULES } from '../nav'

const brandName = 'CRANN'
const brandTagline = 'ANN-based Cell Retrieval Server'

export function LoadingWorkspace({ message = 'Loading workspace…' }: { message?: string }) {
  return <div className="empty-state" role="status">{message}</div>
}

export default function Layout({ workspace }: { workspace: ReactNode }) {
  const header = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    const element = header.current
    if (!element) return
    const root = document.documentElement
    const measure = () => root.style.setProperty('--site-header-height', `${element.offsetHeight}px`)
    const observer = new ResizeObserver(measure)
    measure()
    observer.observe(element)
    return () => {
      observer.disconnect()
      root.style.removeProperty('--site-header-height')
    }
  }, [])

  const { pathname } = useLocation()
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'instant' })
    const page = NAV_MODULES.find((m) => m.path === pathname)?.label
      ?? (pathname === '/search/results' ? 'Search results' : 'Atlas details')
    document.title = `${page} · ${brandName}`
  }, [pathname])
  return (
    <div className="app-shell">
      <div className="bg-glow" aria-hidden />
      <a className="skip-link" href="#main-content">Skip to content</a>
      <header className="site-header" ref={header}>
        <div className="site-header-inner">
          <Link to="/" className="brand">
            <img className="brand-logo" src="/assets/crann-logo.svg" alt="" width={48} height={48} />
            <span className="brand-copy">
              <span className="brand-mark">{brandName}</span>
              <span className="brand-sub">{brandTagline}</span>
            </span>
          </Link>
          <nav className="nav" aria-label="Primary">
            {NAV_MODULES.map((mod) => (
              <NavLink
                key={mod.id}
                to={mod.path}
                end={mod.path === '/'}
                className={({ isActive }) => (isActive ? 'active' : undefined)}
              >
                {mod.label}
                {mod.status === 'planned' && <span className="nav-dot" title="Planned" />}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main className="main" id="main-content" tabIndex={-1}>
        {workspace}
        <Suspense fallback={<LoadingWorkspace />}><Outlet /></Suspense>
      </main>
      <footer className="site-footer">
        <div className="site-footer-inner">
          <span>{brandName} · {brandTagline}</span>
          <span>津ICP备2024022781号</span>
          <div className="site-footer-links">
            <a href="https://www.apache.org/licenses/LICENSE-2.0">Open source under the Apache License 2.0</a>
            <span aria-hidden="true">·</span>
            <a href="https://github.com/cocoleeee/CRANN">GitHub</a>
          </div>
        </div>
      </footer>
    </div>
  )
}

