"""Async upload → preprocess → catalog → union ingest jobs."""
from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
from . import storage
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
UPLOAD_ROOT = ROOT / "data" / "uploads"
JOBS_DIR = UPLOAD_ROOT / "jobs"
RAW_DIR = UPLOAD_ROOT / "raw"
PROCESSED = ROOT / "data" / "processed"
CATALOG = ROOT / "data" / "catalog"
SHARDS = ROOT / "data" / "ann" / "shards"
UNION = ROOT / "data" / "ann" / "union_pca50"
UNION_POINTER = ROOT / "data" / "ann" / "union.json"

_lock = threading.Lock()
_jobs: dict[str, "Job"] = {}
_active = False


@dataclass
class Job:
    id: str
    filename: str
    title: str | None
    dataset_id: str | None = None
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = "Waiting to start"
    log: list[str] = field(default_factory=list)
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    result: dict[str, Any] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "title": self.title,
            "dataset_id": self.dataset_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "log": self.log[-80:],
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "result": self.result,
            "options": self.options,
        }


class UploadError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _ensure_dirs() -> None:
    for p in (UPLOAD_ROOT, JOBS_DIR, RAW_DIR, PROCESSED, CATALOG, SHARDS):
        p.mkdir(parents=True, exist_ok=True)


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    if not base.lower().endswith(".h5ad"):
        raise UploadError("Only .h5ad files are accepted")
    stem = Path(base).stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    if not stem:
        raise UploadError("Invalid filename")
    return f"{stem}.h5ad"


def slug_id(filename: str) -> str:
    stem = Path(filename).stem
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).strip("-").lower()
    return slug or "dataset"


def _persist(job: Job) -> None:
    job.updated_at = time.time()
    storage.Repository(UPLOAD_ROOT.parent/'scann.sqlite3').save_job('ingest',asdict(job))


def _log(job: Job, msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    job.log.append(line)
    job.message = msg
    _persist(job)


def _set_stage(job: Job, stage: str, progress: float, message: str) -> None:
    job.stage = stage
    if stage == "failed":
        job.status = "failed"
    elif stage == "done":
        job.status = "done"
    else:
        job.status = "running"
    job.progress = progress
    _log(job, message)


def get_job(job_id: str) -> Job:
    with _lock:
        if job_id in _jobs:
            return _jobs[job_id]
    repo=storage.Repository(UPLOAD_ROOT.parent/'scann.sqlite3')
    repo.import_jobs(JOBS_DIR,'ingest')
    data=repo.job('ingest',job_id)
    if data is None:raise UploadError(f'Job not found: {job_id}',status_code=404)
    job = Job(**data)
    with _lock:
        _jobs[job_id] = job
    return job


def list_jobs(limit: int = 30) -> list[dict]:
    repo=storage.Repository(UPLOAD_ROOT.parent/'scann.sqlite3')
    repo.import_jobs(JOBS_DIR,'ingest')
    return [Job(**item).to_public() for item in repo.jobs('ingest',limit)]


def create_job(
    *,
    saved_path: Path,
    title: str | None,
    options: dict[str, Any],
) -> Job:
    _ensure_dirs()
    job_id = uuid.uuid4().hex[:12]
    filename = saved_path.name
    job = Job(
        id=job_id,
        filename=filename,
        title=(title or "").strip() or None,
        dataset_id=slug_id(filename),
        options=options,
        message="Upload received",
    )
    job_raw = RAW_DIR / job_id
    job_raw.mkdir(parents=True, exist_ok=True)
    dest = job_raw / filename
    if saved_path.resolve() != dest.resolve():
        shutil.move(str(saved_path), str(dest))
    job.result["raw_path"] = str(dest)
    with _lock:
        _jobs[job_id] = job
    _persist(job)
    _kick_worker()
    return job


def _kick_worker() -> None:
    global _active
    with _lock:
        if _active:
            return
        _active = True
    t = threading.Thread(target=_worker_loop, name="upload-worker", daemon=True)
    t.start()


def _next_queued() -> Job | None:
    with _lock:
        queued = [j for j in _jobs.values() if j.status == "queued"]
    if not queued:
        repo=storage.Repository(UPLOAD_ROOT.parent/'scann.sqlite3')
        repo.import_jobs(JOBS_DIR,'ingest')
        queued=[Job(**item) for item in repo.jobs('ingest',100000,status='queued')]
        with _lock:
            for job in queued:_jobs[job.id]=job
        if not queued:return None
    queued.sort(key=lambda j: j.created_at)
    return queued[0]


def _worker_loop() -> None:
    global _active
    try:
        while True:
            job = _next_queued()
            if job is None:
                break
            try:
                _run_pipeline(job)
            except Exception as e:
                job.error = str(e)
                job.status = "failed"
                job.stage = "failed"
                job.log.append(traceback.format_exc()[-2000:])
                _set_stage(job, "failed", job.progress, f"Failed: {e}")
    finally:
        with _lock:
            _active = False
            more = any(j.status == "queued" for j in _jobs.values())
        if more:
            _kick_worker()


def _import_preprocess():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import importlib
    import preprocess as prep  # type: ignore

    importlib.reload(prep)
    return prep.preprocess_one


def _import_catalog():
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import export_catalog as cat  # type: ignore

    return cat


def _upsert_catalog_index(entry: dict) -> None:
    CATALOG.mkdir(parents=True, exist_ok=True)
    index_path = CATALOG / "index.json"
    index: list[dict] = []
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            index = []
    index = [e for e in index if e.get("id") != entry["id"]]
    index.append(entry)
    index.sort(key=lambda e: str(e.get("title") or e.get("id") or ""))
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _rewrite_union_pointer(title_overrides: dict[str, str] | None = None) -> dict:
    from hnsw_longtail import load_manifest

    title_overrides = title_overrides or {}
    titles: dict[str, str] = {}
    if UNION_POINTER.is_file():
        try:
            old = json.loads(UNION_POINTER.read_text(encoding="utf-8"))
            for d in old.get("datasets", []):
                titles[d["id"]] = d.get("title") or d["id"]
        except Exception:
            pass
    titles.update(title_overrides)

    m = load_manifest(UNION)
    payload = {
        "union_dir": str(UNION),
        "dim": int(m.dim),
        "rep": "X_pca",
        "datasets": [
            {
                "id": e.dataset_id,
                "title": titles.get(e.dataset_id, e.dataset_id),
                "n": e.n,
                "global_start": e.global_start,
                "global_end": e.global_end,
                "shard_dir": str(SHARDS / e.dataset_id),
            }
            for e in m.datasets
        ],
        "n_total": m.n_total,
    }
    UNION_POINTER.parent.mkdir(parents=True, exist_ok=True)
    UNION_POINTER.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _run_pipeline(job: Job) -> None:
    global UNION
    from . import representation
    if representation.active_model() is not None:
        from .unified_ingest import run_pipeline
        return run_pipeline(job)
    if UNION_POINTER.is_file():
        UNION = Path(json.loads(UNION_POINTER.read_text(encoding="utf-8"))["union_dir"])
    raw_path = Path(job.result.get("raw_path") or (RAW_DIR / job.id / job.filename))
    if not raw_path.is_file():
        raise RuntimeError(f"Raw upload missing: {raw_path}")

    ds_id = job.dataset_id or slug_id(job.filename)
    job.dataset_id = ds_id
    max_cells = job.options.get("max_cells")
    max_cells_i = int(max_cells) if max_cells not in (None, "", 0, "0") else None
    title = job.title or Path(job.filename).stem

    from hnsw_longtail import load_manifest

    if UNION.is_dir() and (UNION / "manifest.json").is_file():
        m = load_manifest(UNION)
        if m.has_dataset(ds_id):
            raise RuntimeError(
                f"Dataset id '{ds_id}' already in Union. "
                "Rename the file (dataset id is derived from the filename)."
            )

    _set_stage(job, "preprocessing", 0.08, "Preprocessing (QC → HVG → PCA 50d)…")
    preprocess_one = _import_preprocess()
    summary = preprocess_one(
        raw_path,
        PROCESSED,
        min_genes=int(job.options.get("min_genes", 200)),
        min_cells=int(job.options.get("min_cells", 3)),
        max_mito=float(job.options.get("max_mito", 20.0)),
        n_top_genes=int(job.options.get("n_top_genes", 2000)),
        n_pcs=int(job.options.get("n_pcs", 50)),
        max_cells=max_cells_i,
    )
    processed_path = PROCESSED / raw_path.name
    if not processed_path.is_file():
        processed_path = Path(summary.get("output", processed_path))
    if not processed_path.is_file():
        raise RuntimeError("Preprocess finished but processed h5ad not found")
    expected = PROCESSED / job.filename
    if processed_path.resolve() != expected.resolve():
        if expected.exists():
            expected.unlink()
        shutil.move(str(processed_path), str(expected))
        processed_path = expected

    job.result["preprocess"] = summary
    job.result["processed_path"] = str(processed_path)
    _set_stage(
        job,
        "preprocessing",
        0.35,
        f"Preprocessed: {summary.get('n_cells_in')} → {summary.get('n_cells_out')} cells",
    )

    _set_stage(job, "catalog", 0.4, "Exporting catalog metadata…")
    cat = _import_catalog()
    cat.DISPLAY_TITLES[processed_path.name] = title
    entry = cat.export_one(processed_path, CATALOG, cat.UMAP_SAMPLE, 0)
    entry["title"] = title
    meta_path = CATALOG / ds_id / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["title"] = title
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _upsert_catalog_index(entry)
    job.result["catalog"] = entry
    _set_stage(job, "catalog", 0.5, f"Catalog updated for {ds_id}")

    _set_stage(job, "shard", 0.55, "Building ANN shard (X_pca 50d)…")
    from hnsw_longtail.union.prepare import load_x_pca, write_shard

    dim = int(job.options.get("n_pcs", 50))
    shard_dir = SHARDS / ds_id
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    Z, labels, names = load_x_pca(processed_path, "X_pca", dim)
    write_shard(shard_dir, ds_id, Z, labels, names, str(processed_path))
    meta_shard = shard_dir / "shard_meta.json"
    if meta_shard.is_file():
        sm = json.loads(meta_shard.read_text(encoding="utf-8"))
        sm["title"] = title
        meta_shard.write_text(json.dumps(sm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    job.result["shard_dir"] = str(shard_dir)
    job.result["n_cells"] = int(Z.shape[0])
    _set_stage(job, "shard", 0.7, f"Shard ready: {Z.shape[0]} × {Z.shape[1]}")

    _set_stage(job, "ingest", 0.75, "Ingesting into Union graph…")
    from hnsw_longtail import init_union, ingest_shard

    if not (UNION / "manifest.json").is_file():
        init_union(
            UNION,
            dim=dim,
            M=16,
            ef_construction=100,
            headroom=max(6_000_000, int(Z.shape[0]) + 100_000),
        )
        _log(job, f"Initialized new Union at {UNION}")

    m = load_manifest(UNION)
    if m.has_dataset(ds_id):
        raise RuntimeError(f"Dataset '{ds_id}' already ingested")

    m = ingest_shard(UNION, shard_dir, dataset_id=ds_id)
    pointer = _rewrite_union_pointer({ds_id: title})
    job.result["union"] = {
        "n_total": m.n_total,
        "dataset_id": ds_id,
        "n_datasets": len(m.datasets),
    }
    job.result["union_pointer"] = {
        "n_total": pointer["n_total"],
        "datasets": [d["id"] for d in pointer["datasets"]],
    }
    _set_stage(job, "ingest", 0.9, f"Ingested. Union now has {m.n_total} cells")

    _set_stage(job, "reload", 0.95, "Reloading API caches…")
    from . import ann_service, catalog

    catalog.clear_cache()
    ann_service.init_ann()
    _set_stage(job, "done", 1.0, f"Done — {ds_id} is searchable")
    job.status = "done"
    _persist(job)


def save_upload_stream(file_obj: Any, filename: str, *, chunk_size: int = 1024 * 1024) -> Path:
    """Write an UploadFile-like stream to disk under RAW_DIR."""
    _ensure_dirs()
    safe = sanitize_filename(filename)
    tmp = RAW_DIR / f".partial-{uuid.uuid4().hex}-{safe}"
    size = 0
    max_bytes = 80 * 1024**3
    with tmp.open("wb") as f:
        while True:
            chunk = file_obj.read(chunk_size)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                f.close()
                tmp.unlink(missing_ok=True)
                raise UploadError("File exceeds 80 GiB limit", status_code=413)
            f.write(chunk)
    if size == 0:
        tmp.unlink(missing_ok=True)
        raise UploadError("Empty file")
    final = RAW_DIR / safe
    if final.exists():
        final = RAW_DIR / f"{Path(safe).stem}-{uuid.uuid4().hex[:6]}{Path(safe).suffix}"
    tmp.rename(final)
    return final
