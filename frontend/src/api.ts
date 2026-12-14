export type DatasetSummary = {
  search_compatible?: boolean
  id: string
  file: string
  title: string
  organism: string | null
  n_cells: number
  n_genes: number
  n_hvg: number
  size_bytes: number
  has_umap: boolean
  umap_n: number
  citation: string | null
}

export type DistItem = { label: string; count: number }

export type DatasetMeta = {
  search_compatible?: boolean
  id: string
  file: string
  title: string
  organism: string | null
  citation: string | null
  schema_version: string | null
  n_cells: number
  n_genes: number
  n_hvg: number
  size_bytes: number
  obsm_keys: string[]
  obs_columns: string[]
  distributions: Record<string, DistItem[]>
  qc: Record<string, { median: number; mean: number; p05: number; p95: number }>
  preprocess: Record<string, unknown>
  color_fields: string[]
  has_umap: boolean
  umap_n: number
}

export type UmapPayload = {
  id: string
  n: number
  umap_1: number[]
  umap_2: number[]
  color_field: string | null
  color_fields: string[]
  colors: string[] | null
}

async function getJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail.detail || `Request failed: ${res.status}`)
  }
  if (url.startsWith('/api/query-search/jobs/') && url.includes('/queries/')) {
    // Reports saved before the catalog title was translated retain the original title.
    return JSON.parse(await res.text(), (key, value) => {
      if ((key === 'title' || key === 'dataset_title' || key === 'label') && value === 'Human Brain Atlas 1.0 (非神经元)') {
        return 'Human Brain Atlas 1.0 (Non-neuronal)'
      }
      return value
    }) as T
  }
  return res.json() as Promise<T>
}

export function fetchDatasets() {
  return getJson<{ datasets: DatasetSummary[] }>('/api/datasets')
}

export function fetchDataset(id: string) {
  return getJson<DatasetMeta>(`/api/datasets/${encodeURIComponent(id)}`)
}

export function fetchDatasetCellTypes(id: string) {
  return getJson<Pick<DatasetMeta, 'id' | 'n_cells' | 'distributions'>>(`/api/datasets/${encodeURIComponent(id)}/cell-types`)
}

export function fetchUmap(id: string, color?: string) {
  const q = color ? `?color=${encodeURIComponent(color)}` : ''
  return getJson<UmapPayload>(`/api/datasets/${encodeURIComponent(id)}/umap${q}`)
}

export function formatNumber(n: number): string {
  return new Intl.NumberFormat('en-US').format(n)
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`
  return `${(bytes / 1024 ** 3).toFixed(1)} GiB`
}

export type SearchableDataset = {
  model_id?: string | null
  gene_panel_id?: string | null
  preprocess_version?: string | null
  representation_kind?: string; representation_group?: string | null
  id: string
  title: string
  rep: string | null
  n_cells?: number
  dim?: number
  n_cell_types?: number
  global_start?: number
  global_end?: number
  has_umap?: boolean
  default_k: number
  default_ef: number
  loaded: boolean
  ready: boolean
}

export type SearchStatus = {
  ann_ready: boolean
  mode?: string
  union_dir?: string
  rep?: string
  dim?: number
  n_total?: number
  detail?: string
  datasets: SearchableDataset[]
}

export type CellProfile = {
  dataset_id: string
  dataset_title?: string
  id: number
  local_id?: number
  global_id?: number
  cell_type: string | null
  disease: string | null
  donor: string | null
  subclass: string | null
  sex?: string | null
  age?: string | null
  region?: string | null
  sample?: string | null
  study?: string | null
  development_stage?: string | null
  cell_type_ontology_term_id?: string | null
  tissue?: string | null
  assay?: string | null
}

export type SearchHit = {
  sex?: string | null
  age?: string | null
  region?: string | null
  sample?: string | null
  study?: string | null
  development_stage?: string | null
  cell_type_ontology_term_id?: string | null
  umap_1?: number
  umap_2?: number
  id: number
  local_id?: number
  global_id?: number
  dataset_id?: string
  dataset_title?: string
  distance: number
  similarity: number
  cell_type: string | null
  disease: string | null
  donor: string | null
  subclass: string | null
  tissue?: string | null
  assay?: string | null
  rank?: number
  matched_query_count?: number
  query_support_fraction?: number
  mean_matched_distance?: number
}

export type VizPoint = {
  id: number | null
  global_id?: number | null
  dataset_id?: string | null
  role: string
  umap_1?: number
  umap_2?: number
  x?: number
  y?: number
  cell_type?: string | null
  distance?: number | null
  similarity?: number | null
}

export type SearchSummary = {
  n_neighbors: number
  mean_distance: number | null
  median_distance: number | null
  min_distance: number | null
  max_distance: number | null
  same_type_count: number | null
  same_type_fraction: number | null
  cross_dataset_count?: number | null
  cross_dataset_fraction?: number | null
  composition: { label: string; count: number; fraction: number }[]
  dataset_composition?: {
    dataset_id: string
    label: string
    count: number
    fraction: number
  }[]
}

export type SearchResult = {
  mode?: string
  dataset_id: string
  title: string
  rep: string
  subgroups?: {id:number;n_cells:number;fraction:number;local_ids:number[];member_cell_ids?:string[];report_index?:number;center?:number[];median_radius?:number;p90_radius?:number;source_types:{label:string;count:number}[];neighbors:SearchHit[]}[]
  neighbors: SearchHit[]
  summary: SearchSummary
  evidence?: SearchEvidence
  provenance?: SearchProvenance
  selection?: { dataset_id: string; local_ids: number[]; n_cells: number }
  filter_dataset_ids?: string[] | null
  hard?: boolean
  hard_score?: number
  viz?: {
    umap: VizPoint[]
    local: VizPoint[]
    has_umap: boolean
  }
  query: {
    mode: string
    per_atlas?: boolean
    input_id?: string
    input_vector?: number[]
    member_cell_ids?: string[]
    query_id?: number
    local_id?: number
    global_id?: number
    dataset_id?: string
    dataset_title?: string
    cell_type?: string | null
    disease?: string | null
    donor?: string | null
    subclass?: string | null
    k: number
    ef: number
    policy: string
    dim?: number
    local_ids?: number[]
    n_query_cells?: number
    n_selected_cells?: number
    grouping?: {method:string;all_cells_used:number;requested_groups:number;actual_groups:number;seed:number;note:string}
    representative_count?: number
    cohort_size?: number
    cohort_cell_type?: string | null
    cohort_disease?: string | null
    cohort_tissue?: string | null
    donors?: string[]
    seed?: number
    type_composition?: { label: string; count: number }[]
  }
}

export type SearchEvidence = {
  conclusion: string; assessment: string; alignment_validated: boolean
  dominant_type: string | null; dominant_fraction: number | null; label_margin: number | null
  annotated_neighbors: number; annotation_coverage: number; unique_donors: number
  donor_annotation_coverage: number; same_donor_count: number; reference_cells: number
  matched_queries: number; query_coverage: number; query_label_agreement: number | null
  type_composition: { label: string; count: number; fraction: number; annotated_fraction: number; reference_fraction: number; frequency_ratio: number | null }[]
  disease_composition: ContextCount[]; tissue_composition: ContextCount[]; donor_composition: ContextCount[]; assay_composition: ContextCount[]
  per_query: { local_id: number | null; cell_type: string | null; donor: string | null; n_neighbors: number; dominant_type: string | null; dominant_fraction: number | null }[]
  warnings: string[]; interpretation_note: string
}
export type ContextCount = { label: string; count: number; fraction: number }
export type SearchProvenance = {
  model_id?: string | null
  reference_scope?: 'within' | 'all' | 'cross' | 'custom'
  shortfall_reason?: string | null
  search_method?: string
  filtered_exact_fallback_queries?: number
  filtered_exact_reference_cells?: number
  timestamp: string; representation: string; dim: number; metric: string; ranking: string
  target_disease: string | null; target_tissue: string | null; exclude_same_donor: boolean; query_cells_excluded: boolean
  seed: number; candidate_count_per_query: number; candidate_limit: number; effective_ef: number
  search_ms: number; total_ms: number; short_queries: number; batch_total_ms?: number
  index_signature: { size: number; mtime_ns: string }
}
export type QueryOptions = {
  dataset_id: string; cell_types: DistItem[]; diseases: DistItem[]; tissues: DistItem[]
  donor_available: boolean; n_donors: number; representation: string
}
export function fetchQueryOptions(id: string) {
  return getJson<QueryOptions>(`/api/search/${encodeURIComponent(id)}/query-options`)
}
export type ReferenceOptions = {
  reference_scope?: 'within' | 'all' | 'cross' | 'custom'
  filter_dataset_ids?: string[]; target_disease?: string; target_tissue?: string
  exclude_same_donor?: boolean; k?: number; ef?: number; per_atlas?: boolean
}
export type CohortQuery = ReferenceOptions & {
  dataset_id: string; cell_type: string; disease?: string; tissue?: string
  representative_n?: number; seed?: number
}
export function runCohortSearch(body: CohortQuery) {
  return postJson<SearchResult>('/api/search/cohort', body)
}

async function postJson<T>(url: string, body: unknown): Promise<T> {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    const msg = typeof detail.detail === 'string' ? detail.detail : JSON.stringify(detail.detail || detail)
    throw new Error(msg || `Request failed: ${res.status}`)
  }
  return res.json() as Promise<T>
}

export function fetchSearchStatus() {
  return getJson<SearchStatus>('/api/search/status')
}

export function fetchCellTypes(datasetId: string) {
  return getJson<{
    dataset_id: string
    cell_types: { label: string; count: number }[]
  }>(`/api/search/${encodeURIComponent(datasetId)}/cell-types`)
}

export function fetchCellProfile(datasetId: string, cellId: number) {
  return getJson<CellProfile>(`/api/search/${encodeURIComponent(datasetId)}/cells/${cellId}`)
}

export function sampleCell(datasetId: string, cellType?: string, seed = 0) {
  const q = `?seed=${seed}${cellType ? `&cell_type=${encodeURIComponent(cellType)}` : ''}`
  return getJson<CellProfile>(`/api/search/${encodeURIComponent(datasetId)}/sample${q}`)
}

export function fetchAtlasUmap(datasetId: string, maxPoints = 8000) {
  return getJson<{
    dataset_id: string
    n: number
    umap_1: number[]
    umap_2: number[]
    cell_types: string[] | null
    ids: number[]
  }>(`/api/search/${encodeURIComponent(datasetId)}/atlas-umap?max_points=${maxPoints}`)
}

export function runSearch(body: ReferenceOptions & {
  dataset_id?: string
  query_id?: number
  global_id?: number
  vector?: number[]
  model_id?: string
  filter_dataset_ids?: string[]
  k?: number
  ef?: number
  policy?: string
}) {
  return postJson<SearchResult>('/api/search', body)
}

export function runSearchFromCells(body: ReferenceOptions & {
  dataset_id: string
  local_ids: number[]
  selection_method?: 'representatives' | 'robust_groups'
  group_count?: number
  filter_dataset_ids?: string[]
  k?: number
  ef?: number
  exclude_query_cells?: boolean
  representative_n?: number
  seed?: number
}) {
  return postJson<SearchResult>('/api/search/from-cells', body)
}

export type MarkerGene = {
  gene: string
  symbol: string
  score: number
  logfoldchange: number | null
  pval: number
  pval_adj: number
  mean_selected?: number
  mean_background?: number
  pct_selected?: number
  pct_background?: number
}

export type MarkersHeatmap = {
  genes: string[]
  groups: string[]
  z: number[][]
  n_selected_shown: number
  n_background_shown: number
}

export type MarkersMeans = {
  genes: string[]
  selected: number[]
  background: number[]
}

export type MarkersResult = {
  n_requested?: number
  seed?: number
  gene_scope?: string
  interpretation?: string
  donor_pairs?: number
  statistical_atlases?: number
  dataset_id: string
  contrast: string
  n_selected: number
  n_background: number
  n_genes_tested: number
  method: string
  genes: MarkerGene[]
  heatmap?: MarkersHeatmap
  means?: MarkersMeans
}

export function runMarkers(body: {
  dataset_id: string
  local_ids: number[]
  contrast?: string
  n_genes?: number
  background_n?: number
  seed?: number
}) {
  return postJson<MarkersResult>('/api/markers', body)
}

export type MarkerCohort =
  | { kind: 'input' }
  | { kind: 'atlas_cells'; dataset_id: string; local_ids: number[] }
  | { kind: 'atlas_sample'; dataset_id: string; sample_n: number }
  | { kind: 'atlas_all'; dataset_id: string }
  | { kind: 'pooled_cells'; atlas_groups: { dataset_id: string; local_ids: number[] }[] }
  | { kind: 'union_all'; sample_n: number }
  | { kind: 'atlas_selection'; dataset_ids: string[]; sample_n: number }

export type MarkerInput = { jobId: string; index: number; count: number }
type ComparisonInfo = {
  target_atlas: string; background_atlas: string
  n_selected: number; n_background: number; n_genes_tested: number
  background_eligible?: number
}
export type MarkerComparisonResult =
  | (MarkersResult & ComparisonInfo & { cross_atlas: false })
  | (MarkersResult & ComparisonInfo & { cross_atlas: true; method: 'paired_pseudobulk_t_bh' })
  | (ComparisonInfo & { cross_atlas: true; method: 'descriptive'; heatmap?: MarkersHeatmap; genes: Required<Pick<MarkerGene,
      'gene' | 'symbol' | 'mean_selected' | 'mean_background' | 'pct_selected' | 'pct_background'>>[] })

export function runMarkerComparison(body: {
  target: MarkerCohort; background: MarkerCohort; n_genes: number; seed: number
}, input?: MarkerInput) {
  const usesInput = body.target.kind === 'input' || body.background.kind === 'input'
  if (usesInput && !input) throw new Error('Open the original private query to compare input cells.')
  const path = usesInput && input
    ? '/api/query-search/jobs/' + encodeURIComponent(input.jobId) + '/queries/' + input.index + '/markers'
    : '/api/markers/compare'
  return getJson<MarkerComparisonResult>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(usesInput ? privateQueryHeaders() : {}) },
    body: JSON.stringify(body),
    cache: 'no-store',
  })
}

export type SharedGeneResult = {
  n_query: number; n_returned: number; n_background: number; n_genes_tested: number
  pearson_r: number | null
  points: { id: string; gene: string; query_mean: number; returned_mean: number }[]
}

type SharedGeneCells = { dataset_id: string; local_ids: number[] }
export function runSharedGenes(body: { query: SharedGeneCells; returned: SharedGeneCells } | { atlas_id: string }, input?: Pick<MarkerInput, 'jobId' | 'index'>) {
  const path = input
    ? '/api/query-search/jobs/' + encodeURIComponent(input.jobId) + '/queries/' + input.index + '/shared-genes'
    : '/api/shared-genes'
  return getJson<SharedGeneResult>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(input ? privateQueryHeaders() : {}) },
    body: JSON.stringify(body),
    cache: 'no-store',
  })
}

export type UploadJob = {
  id: string
  filename: string
  title: string | null
  dataset_id: string | null
  status: string
  stage: string
  progress: number
  message: string
  log: string[]
  error: string | null
  created_at: number
  updated_at: number
  result: {
    union?: { n_total?: number }
    [key: string]: unknown
  }
  options: Record<string, unknown>
}

export async function uploadDataset(form: FormData) {
  const res = await fetch('/api/upload', { method: 'POST', body: form })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    const msg =
      typeof detail.detail === 'string' ? detail.detail : JSON.stringify(detail.detail || detail)
    throw new Error(msg || `Upload failed: ${res.status}`)
  }
  return res.json() as Promise<{ job: UploadJob }>
}

export function fetchUploadJobs() {
  return getJson<{ jobs: UploadJob[] }>('/api/upload/jobs')
}

export function fetchUploadJob(jobId: string) {
  return getJson<UploadJob>(`/api/upload/jobs/${encodeURIComponent(jobId)}`)
}

export type QueryFileJob = { expression_detection?: { scale: 'counts' | 'linear' | 'log1p'; method: 'detected' | 'fallback' }; id: string; filename: string; status: 'queued'|'running'|'done'|'failed'|'cancelled'; stage: string; message: string; error: string|null; created_at: number; n_queries?: number; n_usable?: number; n_rejected?: number; total_ms?: number; options: QueryFileParams }
export type QueryFileParams = {query_source?:'custom_umap'; per_atlas?:boolean; filter_dataset_ids?:string[]; batch_correction?: 'none'|'mnn_reference'|'symphony'; batch_key?: string; dataset_id: string; kind: 'expression'|'embedding'; expression_scale: string; basis_confirmed: boolean; model_id?: string; k: number; ef: number; target_disease?: string; target_tissue?: string }
export type QueryFileOptions = {representation_kind?:string;batch_correction_methods?:string[];batch_correction_min_cells?:number; max_cells: number; max_custom_cells?: number; max_mb: number; dimension: number; unified?: boolean; model_id?: string; model_genes?: number; gene_coverage_warning_threshold?: number; reference_sample_limit: number; datasets: {id:string;title:string;n_cells:number;expression_available:boolean;model_ready:boolean}[] }
export type QueryFileRow = {n_cells?:number;batch_id?:string;batch_correction_status?:string;index:number;query_id:string;status:'done'|'rejected';error?:string;neighbors?:number;dominant_type?:string|null;dominant_fraction?:number|null;annotation_coverage?:number;donors?:number;assessment?:string;nearest_distance?:number|null;detected_variable_genes?:number|null}
export type QueryFileResults = {n_groups?:number; grouping?:{method:string;search_center:string;note:string};batch_correction?:{method:string;status:string;note?:string;reference_landmarks?:number;batch_source?:string;batch_count:number;applied_batches:number;batches:{batch_id:string;n_cells:number;status:string;reason?:string|null;anchor_cells?:number;anchor_pairs?:number;shift_norm:number;median_nearest_before?:number;median_nearest_after?:number}[]};job_id:string;filename:string;options:QueryFileParams;n_queries:number;n_usable:number;n_rejected:number;total_ms:number;warnings:string[];rows:QueryFileRow[];projection:null|{input_genes:number;matched_reference_genes:number;reference_gene_coverage:number;matched_variable_genes:number;reference_variable_genes:number;variable_gene_coverage:number;missing_variable_genes:number;unmapped_genes:number;ambiguous_symbols:number;unmapped_examples:string[];ambiguous_examples:string[];normalization:string;missing_gene_policy:string};reference_model:null|{representation_kind?:string;unified?:boolean;model_id:string;reference_cells:number;atlas_cells:number;features:number;dimension:number;variance_explained:number;sample_method:string;interpretation:string}}
export function fetchQueryFileOptions(){return getJson<QueryFileOptions>('/api/query-search/options')}
function privateQueryHeaders() {
  const storageKey = 'crann.private-query-key'
  try {
    let key = localStorage.getItem(storageKey)
    if (!key || !/^[a-f0-9]{64}$/.test(key)) {
      const previous = localStorage.getItem('cellann.private-query-key')
      if (previous && /^[a-f0-9]{64}$/.test(previous)) {
        localStorage.setItem(storageKey, previous)
        key = previous
      }
    }
    if (!key || !/^[a-f0-9]{64}$/.test(key)) {
      key = Array.from(crypto.getRandomValues(new Uint8Array(32)), byte => byte.toString(16).padStart(2, '0')).join('')
      localStorage.setItem(storageKey, key)
    }
    return { 'X-CRANN-Query-Key': key }
  } catch {
    throw new Error('Enable site storage to start or reopen private queries.')
  }
}

async function getPrivateQuery<T>(url: string) {
  return getJson<T>(url, { headers: privateQueryHeaders(), cache: 'no-store' })
}

export function fetchQueryFileJob(id:string){return getPrivateQuery<{job:QueryFileJob}>(`/api/query-search/jobs/${id}`)}
export function fetchQueryFileResults(id:string){return getPrivateQuery<QueryFileResults>(`/api/query-search/jobs/${id}/results`)}
export function fetchQueryFileReport(id:string,index:number){return getPrivateQuery<SearchResult>(`/api/query-search/jobs/${id}/queries/${index}`)}
export async function uploadQueryFile(file:File,params:QueryFileParams,batchMetadata?:File|null){
  const form=new FormData();form.append('file',file)
  if(batchMetadata)form.append('batch_metadata',batchMetadata)
  Object.entries(params).forEach(([key, value]) => {
    if (Array.isArray(value)) value.forEach(item => form.append(key, String(item)))
    else if (value !== undefined && value !== '') form.append(key, String(value))
  })
  const response=await fetch('/api/query-search/upload',{method:'POST',body:form,headers:privateQueryHeaders(),cache:'no-store'})
  if(!response.ok){const error=await response.json().catch(()=>({detail:'Query upload failed.'}));throw new Error(error.detail||'Query upload failed.')}
  return response.json() as Promise<{job:QueryFileJob}>
}




export type FullReferenceUmapInfo = {
  landmark_cells?: number;
  model_id: string; version: string; n_cells: number; n_atlases: number; cell_types: number;
  web: FullUmapWeb | null;
  current: boolean; indexed_cells: number; all_cells_in_snapshot: boolean; interactive: boolean;
  urls: { 'cell-types': string; atlases: string; report: string; legend: string; points: string; types: string; 'dataset-codes': string };
}
export function fetchFullReferenceUmap() {
  return getJson<FullReferenceUmapInfo>('/api/representation/umap')
}

export type FullUmapLabel = { id: number; label: string; count: number; color: string; dataset_id?: string }
export type FullUmapWeb = { n_cells: number; bounds: [number,number,number,number]; types: FullUmapLabel[]; datasets: FullUmapLabel[]; counts_by_dataset_type: number[][]; bytes: number; sampled: boolean }
