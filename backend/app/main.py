from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import json
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from . import ann_service, catalog, marker_comparison, markers, shared_genes, retrieval, query_upload, representation, full_umap, storage


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage.bootstrap(ann_service.ROOT)
    ann_service.init_ann()
    query_upload.resume_latest_job()
    yield


app = FastAPI(
    title="CRANN",
    description="Single-cell cross-atlas ANN retrieval",
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchBody(BaseModel):
    """Cross-atlas search. Prefer dataset_id+query_id (local) or global_id or vector."""

    dataset_id: str | None = None
    query_id: int | None = Field(default=None, ge=0)
    global_id: int | None = Field(default=None, ge=0)
    vector: list[float] | None = None
    model_id: str | None = None
    reference_scope: Literal["within", "all", "cross", "custom"] | None = None
    filter_dataset_ids: list[str] | None = None
    per_atlas: bool = False
    k: int = Field(100, ge=1, le=500)
    ef: int = Field(64, ge=1, le=2000)
    policy: str = Field("union")
    target_disease: str | None = None
    target_tissue: str | None = None
    exclude_same_donor: bool = False

    @model_validator(mode="after")
    def check_query(self):
        has_local = self.dataset_id is not None and self.query_id is not None
        has_global = self.global_id is not None
        has_vec = self.vector is not None and len(self.vector) > 0
        n = sum([has_local, has_global, has_vec])
        if n != 1:
            raise ValueError("Provide exactly one of: (dataset_id+query_id), global_id, or vector")
        return self


class FromCellsBody(BaseModel):
    dataset_id: str
    local_ids: list[int] = Field(..., min_length=1, max_length=retrieval.MAX_SELECTION_CELLS)
    reference_scope: Literal["within", "all", "cross", "custom"] | None = None
    filter_dataset_ids: list[str] | None = None
    per_atlas: bool = False
    k: int = Field(100, ge=1, le=500)
    ef: int = Field(128, ge=1, le=2000)
    exclude_query_cells: bool = True
    target_disease: str | None = None
    target_tissue: str | None = None
    exclude_same_donor: bool = False
    representative_n: int = Field(16, ge=1, le=32)
    seed: int = Field(0, ge=0, le=2147483647)
    selection_method: Literal['representatives', 'robust_groups'] = 'representatives'
    group_count: int = Field(0, ge=0, le=6)


class CohortBody(BaseModel):
    dataset_id: str
    cell_type: str
    disease: str | None = None
    tissue: str | None = None
    reference_scope: Literal["within", "all", "cross", "custom"] | None = None
    filter_dataset_ids: list[str] | None = None
    per_atlas: bool = False
    target_disease: str | None = None
    target_tissue: str | None = None
    exclude_same_donor: bool = False
    representative_n: int = Field(16, ge=1, le=32)
    seed: int = Field(0, ge=0, le=2147483647)
    k: int = Field(100, ge=1, le=500)
    ef: int = Field(128, ge=1, le=2000)


class MarkersBody(BaseModel):
    dataset_id: str
    local_ids: list[int] = Field(..., min_length=3, max_length=12000)
    contrast: str = Field("rest_subsample")
    n_genes: int = Field(40, ge=5, le=200)
    background_n: int = Field(800, ge=50, le=2000)
    seed: int = Field(0)


class MarkerAtlasCellsBody(BaseModel):
    dataset_id: str
    local_ids: list[int] = Field(..., min_length=1, max_length=12000)


class SharedGenesBody(BaseModel):
    query: MarkerAtlasCellsBody
    returned: MarkerAtlasCellsBody


class UploadedSharedGenesBody(BaseModel):
    atlas_id: str


@app.post("/api/shared-genes")
def compare_shared_genes(body: SharedGenesBody):
    try:
        return shared_genes.builtin(body.query, body.returned)
    except ann_service.AnnError as error:
        raise HTTPException(error.status_code, error.message) from error


class MarkerCohortBody(BaseModel):
    kind: Literal["input", "atlas_cells", "atlas_sample", "atlas_all", "pooled_cells", "union_all", "atlas_selection"]
    atlas_groups: list[MarkerAtlasCellsBody] = Field(default_factory=list, max_length=32)
    dataset_id: str | None = None
    dataset_ids: list[str] = Field(default_factory=list, max_length=32)
    local_ids: list[int] = Field(default_factory=list, max_length=12000)
    sample_n: int = Field(2000, ge=2, le=marker_comparison.UNION_BACKGROUND_LIMIT)

    @model_validator(mode="after")
    def check_cohort(self):
        if self.kind == "pooled_cells":
            ids = {group.dataset_id for group in self.atlas_groups}
            if not ids or len(ids) != len(self.atlas_groups) or sum(len(group.local_ids) for group in self.atlas_groups) > 12000:
                raise ValueError("Supply unique atlas groups with at most 12,000 cells in total.")
        elif self.atlas_groups:
            raise ValueError("Atlas groups are only accepted for pooled returned cells.")
        if self.kind == "atlas_selection":
            if not self.dataset_ids or len(set(self.dataset_ids)) != len(self.dataset_ids):
                raise ValueError("Choose one or more distinct reference atlases.")
        elif self.dataset_ids:
            raise ValueError("Multiple atlas IDs are only accepted for a selected reference background.")
        if self.kind in ("input", "pooled_cells", "union_all", "atlas_selection"):
            if self.dataset_id is not None or self.local_ids:
                raise ValueError("This cohort does not accept a single atlas or cell list.")
        elif not self.dataset_id:
            raise ValueError("Choose a reference atlas.")
        elif self.kind != "atlas_cells" and self.local_ids:
            raise ValueError("Atlas backgrounds do not accept an explicit cell list.")
        return self


class MarkerComparisonBody(BaseModel):
    target: MarkerCohortBody
    background: MarkerCohortBody
    n_genes: int = Field(40, ge=5, le=200)
    seed: int = Field(0, ge=0, le=2147483647)

    @model_validator(mode="after")
    def check_target(self):
        if self.target.kind not in ("input", "atlas_cells", "pooled_cells"):
            raise ValueError("Choose specific calculation cells.")
        if self.target.kind == self.background.kind == "input":
            raise ValueError("Choose different calculation and background cells.")
        return self


@app.post("/api/markers/compare")
def compare_reference_markers(body: MarkerComparisonBody):
    if "input" in (body.target.kind, body.background.kind):
        raise HTTPException(403, "Open the original private query to compare input cells.")
    try:
        return marker_comparison.compute(body)
    except ann_service.AnnError as e:
        raise HTTPException(e.status_code, e.message) from e


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "storage": storage.for_root(ann_service.ROOT).stats(),
        "catalog_ready": catalog.catalog_ready(),
        "n_datasets": len(catalog.load_index()) if catalog.catalog_ready() else 0,
        "ann": ann_service.status(),
    }


@app.get("/api/benchmarks")
def benchmarks():
    path = ann_service.ROOT / "data" / "benchmarks" / "pbmc-transfer" / "report.json"
    reports = [json.loads(path.read_text(encoding="utf-8"))] if path.is_file() else []
    try:
        available = set(ann_service._ensure_state().datasets)
    except ann_service.AnnError:
        available = set()
    for report in reports:
        report['search_available'] = all(item['id'] in available for item in report['datasets'])
    return {"benchmarks": reports}


@app.get("/api/benchmarks/pbmc-transfer/download")
def benchmark_report_download():
    path = ann_service.ROOT / "data" / "benchmarks" / "pbmc-transfer" / "report.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Benchmark is not prepared.")
    return FileResponse(path, media_type="application/json", filename="CRANN-pbmc-transfer-report.json")


@app.get("/api/studies")
def list_studies():
    return {"studies": storage.for_root(ann_service.ROOT).studies()}


@app.get("/api/datasets")
def list_datasets():
    try:
        try:
            available = set(ann_service._ensure_state().datasets)
        except ann_service.AnnError:
            available = set()
        return {"datasets": [{**item, 'search_compatible': item['id'] in available} for item in catalog.load_index()]}
    except catalog.CatalogError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str):
    try:
        meta = dict(catalog.load_meta(dataset_id))
        try:
            meta['search_compatible'] = dataset_id in ann_service._ensure_state().datasets
        except ann_service.AnnError:
            meta['search_compatible'] = False
        return meta
    except catalog.CatalogError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.get("/api/datasets/{dataset_id}/cell-types")
def get_dataset_cell_types(dataset_id: str):
    try:
        return catalog.load_cell_types(dataset_id)
    except catalog.CatalogError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.get("/api/datasets/{dataset_id}/umap")
def get_umap(
    dataset_id: str,
    color: str | None = Query(default=None),
    max_points: int = Query(default=50_000, ge=100, le=50_000),
):
    try:
        return catalog.load_umap(dataset_id, color=color, max_points=max_points)
    except catalog.CatalogError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.get("/api/search/status")
def search_status():
    return ann_service.status()


@app.get("/api/search/{dataset_id}/cell-types")
def search_cell_types(dataset_id: str):
    try:
        return ann_service.list_cell_types(dataset_id)
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.get("/api/search/{dataset_id}/cells/{cell_id}")
def search_cell_profile(dataset_id: str, cell_id: int):
    try:
        return retrieval.cell_profile(dataset_id, cell_id)
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.get("/api/search/{dataset_id}/sample")
def search_sample(
    dataset_id: str,
    cell_type: str | None = Query(default=None),
    seed: int | None = Query(default=None),
):
    try:
        profile = ann_service.sample_cell(dataset_id, cell_type=cell_type, seed=seed)
        return retrieval.cell_profile(dataset_id, profile["id"])
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.get("/api/search/{dataset_id}/atlas-umap")
def search_atlas_umap(
    dataset_id: str,
    max_points: int = Query(default=8000, ge=500, le=20000),
    seed: int = Query(default=0),
):
    try:
        return ann_service.atlas_umap_sample(dataset_id, max_points=max_points, seed=seed)
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.post("/api/search")
def search(body: SearchBody):
    try:
        return retrieval.retrieve(
            dataset_id=body.dataset_id,
            query_id=body.query_id,
            global_id=body.global_id,
            vector=body.vector,
            model_id=body.model_id,
            filter_dataset_ids=body.filter_dataset_ids,
            per_atlas=body.per_atlas,
            reference_scope=body.reference_scope,
            k=body.k,
            ef=body.ef,
            target_disease=body.target_disease,
            target_tissue=body.target_tissue,
            exclude_same_donor=body.exclude_same_donor,
        )
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/search/from-cells")
def search_from_cells(body: FromCellsBody):
    """Query representative cells separately and aggregate ANN matches."""
    try:
        return retrieval.retrieve(
            selection_method=body.selection_method,
            group_count=body.group_count,
            dataset_id=body.dataset_id,
            local_ids=body.local_ids,
            exclude_query_cells=body.exclude_query_cells,
            filter_dataset_ids=body.filter_dataset_ids,
            per_atlas=body.per_atlas,
            reference_scope=body.reference_scope,
            k=body.k,
            ef=body.ef,
            target_disease=body.target_disease,
            target_tissue=body.target_tissue,
            exclude_same_donor=body.exclude_same_donor,
            representative_n=body.representative_n,
            seed=body.seed,
        )
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/search/{dataset_id}/query-options")
def query_options(dataset_id: str):
    try:
        return retrieval.query_options(dataset_id)
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e


@app.post("/api/search/cohort")
def search_cohort(body: CohortBody):
    try:
        return retrieval.search_cohort(**body.model_dump())
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/markers")
def marker_genes(body: MarkersBody):
    """Exploratory Welch-style gene ranking for selected cells vs atlas subsample."""
    try:
        return markers.compute_markers(
            dataset_id=body.dataset_id,
            local_ids=body.local_ids,
            contrast=body.contrast,
            n_genes=body.n_genes,
            background_n=body.background_n,
            seed=body.seed,
        )
    except ann_service.AnnError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/admin/reload")
def admin_reload():
    catalog.clear_cache()
    ann_service.init_ann()
    return {"ok": True, "ann": ann_service.status()}


@app.get("/api/query-search/options")
def query_file_options():
    try:return query_upload.options()
    except ann_service.AnnError as e:raise HTTPException(e.status_code,e.message) from e


def private_query_owner(request: Request, token: Annotated[str | None, Header(alias="X-CRANN-Query-Key")] = None):
    if request.url.scheme != 'https':
        raise HTTPException(403, 'Private queries require HTTPS.')
    try:
        return query_upload.owner_digest(token or request.headers.get("X-CellANN-Query-Key"))
    except ann_service.AnnError as e:
        raise HTTPException(e.status_code, e.message) from e


QueryOwner = Annotated[str, Depends(private_query_owner)]


@app.middleware("http")
async def prevent_private_query_caching(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == '/api/query-search/upload' or path.startswith('/api/query-search/jobs'):
        response.headers['Cache-Control'] = 'private, no-store'
    return response


@app.post("/api/query-search/upload",status_code=202)
async def upload_query_file(owner: QueryOwner, file: UploadFile=File(...), dataset_id: str=Form(...), kind: str=Form(...),
                            expression_scale: str=Form("counts"), basis_confirmed: bool=Form(False),
                            model_id: str|None=Form(None),
                            target_disease: str|None=Form(None), target_tissue: str|None=Form(None),
                            k: int=Form(100,ge=1,le=500), ef: int=Form(128,ge=1,le=2000),
                            batch_correction: str=Form('none'), batch_key: str=Form(''), per_atlas: bool=Form(False),
                            batch_metadata: UploadFile|None=File(None),
                            filter_dataset_ids: list[str] | None = Form(None),
                            query_source: Literal['custom_umap'] | None = Form(None)):
    try:
        return {"job":query_upload.create_job(file.file,file.filename,{"dataset_id":dataset_id,"kind":kind,"filter_dataset_ids":filter_dataset_ids,
            "expression_scale":expression_scale,"basis_confirmed":basis_confirmed,"model_id":model_id,"target_disease":target_disease,
            "target_tissue":target_tissue,"k":k,"ef":ef,"per_atlas":per_atlas,"batch_correction":batch_correction,"batch_key":batch_key,**({"query_source":query_source} if query_source else {})},
            metadata_stream=batch_metadata.file if batch_metadata else None, metadata_filename=batch_metadata.filename if batch_metadata else None, owner_hash=owner)}
    except ann_service.AnnError as e:raise HTTPException(e.status_code,e.message) from e


@app.get("/api/query-search/jobs")
def query_file_jobs(owner: QueryOwner):return {"jobs":query_upload.jobs_list(owner)}


@app.get("/api/query-search/jobs/{job_id}")
def query_file_job(job_id: str, owner: QueryOwner):
    try:return {"job":query_upload.public(query_upload.require_job_owner(job_id, owner))}
    except ann_service.AnnError as e:raise HTTPException(e.status_code,e.message) from e


@app.get("/api/query-search/jobs/{job_id}/results")
def query_file_results(job_id: str, owner: QueryOwner):
    try:
        query_upload.require_job_owner(job_id, owner)
        return query_upload.results(job_id)
    except ann_service.AnnError as e:raise HTTPException(e.status_code,e.message) from e


@app.get("/api/query-search/jobs/{job_id}/queries/{index}")
def query_file_report(job_id: str, index: int, owner: QueryOwner):
    try:
        query_upload.require_job_owner(job_id, owner)
        return query_upload.report(job_id, index)
    except ann_service.AnnError as e:raise HTTPException(e.status_code,e.message) from e


@app.post("/api/query-search/jobs/{job_id}/queries/{index}/markers")
def compare_private_markers(job_id: str, index: int, body: MarkerComparisonBody, owner: QueryOwner):
    try:
        job = query_upload.require_job_owner(job_id, owner)
        return marker_comparison.compute(body, job=job, query_index=index)
    except ann_service.AnnError as e:
        raise HTTPException(e.status_code, e.message) from e


@app.post("/api/query-search/jobs/{job_id}/queries/{index}/shared-genes")
def compare_uploaded_shared_genes(job_id: str, index: int, body: UploadedSharedGenesBody, owner: QueryOwner):
    try:
        job = query_upload.require_job_owner(job_id, owner)
        return shared_genes.uploaded(job, index, body.atlas_id)
    except ann_service.AnnError as error:
        raise HTTPException(error.status_code, error.message) from error


@app.get("/api/query-search/jobs/{job_id}/download")
def query_file_download(job_id: str, owner: QueryOwner):
    try:
        job=query_upload.require_job_owner(job_id, owner)
        if job["status"]!="done":raise query_upload.QueryError("Results are not ready.",409)
        return FileResponse(query_upload.STORE/"results"/f"{job_id}.json",media_type="application/json",filename=f"CRANN-query-report-{job_id[:8]}.json")
    except ann_service.AnnError as e:raise HTTPException(e.status_code,e.message) from e


@app.get("/api/query-search/template")
def query_file_template(dataset_id: str,kind: str="expression"):
    try:
        import csv,io
        st=ann_service._ensure_state()
        if dataset_id not in st.datasets and not (st.rep == 'X_unified' and dataset_id == 'union'):raise query_upload.QueryError("Unknown reference atlas.",404)
        if kind not in {"expression","embedding"}:raise query_upload.QueryError("Unknown query type.")
        model = representation.active_model() if st.rep == 'X_unified' else None
        columns=(model['metadata']['genes'] if model else query_upload.reference_var(st.datasets[dataset_id]).index.astype(str).tolist()) if kind=="expression" else [f"PC{i+1}" for i in range(st.dim)]
        out=io.StringIO();csv.writer(out).writerow(["cell_id",*columns])
        return Response("\ufeff"+out.getvalue(),media_type="text/csv",headers={"Content-Disposition":f'attachment; filename="CRANN-{kind}-header.csv"'})
    except ann_service.AnnError as e:raise HTTPException(e.status_code,e.message) from e


@app.get("/api/representation/umap")
def full_reference_umap():
    try:
        return full_umap.snapshot()[1]
    except ann_service.AnnError as error:
        raise HTTPException(error.status_code,error.message) from error


@app.get("/api/representation/umap/{asset}")
def full_reference_umap_asset(asset: Literal['cell-types','atlases','report','legend','points','types','dataset-codes'], version: str | None = None, download: bool = False):
    try:
        path, media = full_umap.asset(asset,version)
        return FileResponse(path,media_type=media,filename=path.name if download else None,
            headers={'Cache-Control':'public, max-age=3600'})
    except ann_service.AnnError as error:
        raise HTTPException(error.status_code,error.message) from error


@app.get("/api/representation/model")
def unified_model_info():
    try:
        model = representation.active_model()
        if model is None:
            raise ann_service.AnnError("No unified model is active.", 404)
        return {key: value for key, value in model['metadata'].items() if key not in {'training_ids', 'symbol_to_gene'}}
    except ann_service.AnnError as e:
        raise HTTPException(e.status_code, e.message) from e


@app.get("/api/representation/projection.npz")
def unified_model_projection():
    representation.active_model()
    pointer = __import__('json').loads(ann_service.UNION_POINTER.read_text())
    if not pointer.get('model_dir'):
        raise HTTPException(404, 'No unified model is active.')
    return FileResponse(Path(pointer['model_dir']) / 'projection.npz', filename='unified-projection.npz')


@app.get("/api/representation/validation")
def unified_validation():
    model = representation.active_model()
    if model is None:
        raise HTTPException(404, 'No unified validation report is active.')
    pointer = json.loads(ann_service.UNION_POINTER.read_text())
    path = Path(pointer['model_dir']).parent / 'validation.json'
    if not path.is_file():
        raise HTTPException(404, 'Validation report unavailable.')
    report = json.loads(path.read_text())
    if report['model_id'] != model['metadata']['model_id']:
        raise HTTPException(409, 'Validation model version mismatch.')
    return report


class FrontendStaticFiles(StaticFiles):
    def file_response(self, full_path, stat_result, scope, status_code=200):
        filename = Path(full_path).name
        if filename.lower().endswith((".csv.gz", ".tsv.gz")):
            # These are downloadable archives, even though their contents are tables.
            return FileResponse(
                full_path, status_code=status_code, stat_result=stat_result,
                media_type="application/gzip", filename=filename,
                headers={"Cache-Control": "no-store"},
            )
        return super().file_response(full_path, stat_result, scope, status_code)


FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    assets = FRONTEND_DIST / "assets"
    if assets.is_dir():
        app.mount("/assets", FrontendStaticFiles(directory=assets), name="assets")

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        index = FRONTEND_DIST / "index.html"
        if index.is_file():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})
        raise HTTPException(status_code=404, detail="Frontend not built")


