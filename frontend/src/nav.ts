export type ModuleStatus = 'live' | 'planned'
export type SiteModule = {
  id: string; path: string; label: string; title: string; summary?: string
  status: ModuleStatus; nav: boolean; plannedItems?: string[]
}
export const SITE_MODULES: SiteModule[] = [
  { id: 'search', path: '/', label: 'Home', title: 'Find similar cells', summary: 'Start with a cell or a selection and explore its nearest neighbors.', status: 'live', nav: true },
  { id: 'docs', path: '/guide', label: 'Guide', title: 'Learn the workflow', summary: 'Understand the inputs, visualizations and interpretation of results.', status: 'live', nav: true },
  { id: 'query-files', path: '/workspace', label: 'Workspace', title: 'Upload cells to search', summary: 'Search uploaded expression matrices or reference-compatible PCA vectors.', status: 'live', nav: true },
  { id: 'datasets', path: '/atlases', label: 'Atlases', title: 'Explore atlases', summary: 'Browse reference datasets, cell annotations and interactive UMAP views.', status: 'live', nav: true },
]
export const NAV_MODULES = SITE_MODULES.filter((m) => m.nav)



