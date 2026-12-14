import { lazy, Suspense, useEffect, useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes, useLocation, useNavigationType, useParams, type Location } from 'react-router-dom'
import Layout, { LoadingWorkspace } from './components/Layout'
import Datasets from './pages/Datasets'
const DatasetDetail = lazy(() => import('./pages/DatasetDetail'))
const SearchLanding = lazy(() => import('./pages/SearchLanding'))
const Search = lazy(() => import('./pages/Search'))
const QueryUpload = lazy(() => import('./pages/QueryUpload'))
const Guide = lazy(() => import('./pages/Guide'))

function LegacyRoute({ to, detail = false }: { to: string; detail?: boolean }) {
  const { search, hash, state } = useLocation()
  const { id } = useParams()
  const path = detail && id ? `${to}/${encodeURIComponent(id)}` : to
  return <Navigate to={path + search + hash} state={state} replace />
}

function WorkspaceRoute({ active }: { active: boolean }) {
  const { state } = useLocation()
  const message = state?.queryFile instanceof File ? 'Preparing your search…' : undefined
  return <Suspense fallback={<LoadingWorkspace message={message} />}><QueryUpload activePage={active} /></Suspense>
}

function WorkspaceSurface() {
  const location = useLocation()
  const navigationType = useNavigationType()
  const active = location.pathname === '/workspace'
  const [session, setSession] = useState<{ location: Location; instance: string }>()
  if (active && session?.location.key !== location.key) {
    // The navigation link reopens the current workspace. Explicit inputs and
    // links to other jobs still open a new workspace.
    const resume = session && !location.search && !location.state
    const sameInput = session && location.search === session.location.search && location.state === session.location.state
    const updateJob = navigationType === 'REPLACE' && new URLSearchParams(location.search).has('job')
    setSession({
      location: resume ? { ...session.location, key: location.key } : location,
      instance: session && (resume || sameInput || updateJob) ? session.instance : location.key,
    })
  }

  useEffect(() => {
    if (!active) return
    const frame = requestAnimationFrame(() => window.dispatchEvent(new Event('resize')))
    return () => cancelAnimationFrame(frame)
  }, [active])

  if (!session) return null
  return <div className="workspace-surface" hidden={!active}>
    <Routes location={session.location}>
      <Route path="workspace" element={<WorkspaceRoute key={session.instance} active={active} />} />
    </Routes>
  </div>
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout workspace={<WorkspaceSurface />} />}>
          <Route index element={<SearchLanding />} />
          <Route path="atlases" element={<Datasets />} />
          <Route path="atlases/:id" element={<DatasetDetail />} />
          <Route path="search" element={<LegacyRoute to="/" />} />
          <Route path="search/results" element={<Search />} />
          <Route path="workspace" element={<></>} />
          <Route path="query-search" element={<LegacyRoute to="/workspace" />} />
          <Route path="datasets" element={<LegacyRoute to="/atlases" />} />
          <Route path="datasets/:id" element={<LegacyRoute to="/atlases" detail />} />
          <Route path="guide" element={<Guide />} />
          <Route path="todo1" element={<Navigate to="/guide" replace />} />
          <Route path="todo2" element={<Navigate to="/guide" replace />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}



