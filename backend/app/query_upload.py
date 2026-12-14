"""File queries: expression projection against a jointly fitted reference sample,
or explicitly declared existing-index embeddings. Never ingest query cells.
"""
from __future__ import annotations
import csv, gzip, hashlib, hmac, io, json, re, threading, time, uuid, zipfile, zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path, PurePosixPath
from tempfile import SpooledTemporaryFile
import numpy as np
import pandas as pd
from . import ann_service as ann, retrieval as r, representation, batch_correction as bc, symphony, storage, group_query
ROOT=Path(__file__).resolve().parents[2]
STORE=ROOT/'data'/'query_search'
MAX_MB = 300
MAX_BYTES = MAX_MB * 1024 * 1024
MAX_CELLS = 3000
MAX_CUSTOM_CELLS = MAX_CELLS
MAX_GENES = 60000
QUERY_READ_ROWS = 128
REFERENCE_N=12000
_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='query-search')
_lock=threading.RLock()
_jobs={}
_models={}

class QueryError(ann.AnnError): pass


class QueryCancelled(Exception):
    pass


def _check_cancelled(job):
    if job['status'] == 'cancelled':
        raise QueryCancelled()


def _cancel_previous_jobs(owner_hash):
    for previous in _jobs.values():
        if previous.get('owner_hash') == owner_hash and previous['status'] in {'queued', 'running'}:
            previous.update(status='cancelled', stage='cancelled',
                            message='Cancelled by a newer upload.', error=None)
            _persist(previous)


def _write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    temp.replace(path)

def _persist(job):
    job['updated_at']=time.time()
    storage.Repository(STORE.parent/'scann.sqlite3').save_job('query',job)

def public(job):
    return {k:v for k,v in job.items() if k not in {'path', 'batch_metadata_path', 'owner_hash'}}

def _stage(job,stage,message):
    with _lock:
        _check_cancelled(job)
        job.update(stage=stage,message=message)
        _persist(job)

def resume_latest_job():
    """Recover the newest unfinished upload for each owner."""
    with _lock:
        repo = storage.Repository(STORE.parent / 'scann.sqlite3')
        active = repo.jobs('query', -1, status='queued') + repo.jobs('query', -1, status='running')
        newest_by_owner = {}
        uploads = (STORE / 'uploads').resolve()
        for job in sorted(active, key=lambda row: (row['created_at'], row['id']), reverse=True):
            owner = job.get('owner_hash')
            if not owner or owner in newest_by_owner:
                job.update(status='cancelled', stage='cancelled', message='Query interrupted.', error=None)
                _persist(job)
                continue
            newest_by_owner[owner] = job
        for job in reversed(list(newest_by_owner.values())):
            paths = [job.get('path'), job.get('batch_metadata_path')]
            if not paths[0] or any(
                not Path(path).resolve().is_relative_to(uploads) or not Path(path).is_file()
                for path in paths if path
            ):
                job.update(status='failed', stage='interrupted', message='The original upload is unavailable.',
                           error='Upload the query file again.')
                _persist(job)
                continue
            job.update(status='queued', stage='queued', message='Restarting query.', error=None)
            _jobs[job['id']] = job
            _persist(job)
            _executor.submit(_run, job)


def get_job(job_id):
    if not re.fullmatch('[a-f0-9]{32}',job_id): raise QueryError('Unknown query job.',404)
    with _lock:
        if job_id not in _jobs:
            repo=storage.Repository(STORE.parent/'scann.sqlite3')
            repo.import_jobs(STORE/'jobs','query')
            job=repo.job('query',job_id)
            if job is None:raise QueryError('Unknown query job.',404)
            if job['status'] in {'running','queued'}:
                job.update(status='failed',stage='interrupted',error='The server restarted before this job completed. Upload the query again.')
                _persist(job)
            _jobs[job_id]=job
        return _jobs[job_id]

def owner_digest(token):
    if not token or not re.fullmatch('[a-f0-9]{64}', token):
        raise QueryError('A private query session is required.', 401)
    return hashlib.sha256(token.encode('ascii')).hexdigest()


def require_job_owner(job_id, owner_hash):
    if not re.fullmatch('[a-f0-9]{32}', job_id):
        raise QueryError('Unknown query job.', 404)
    repo = storage.Repository(STORE.parent / 'scann.sqlite3')
    stored = repo.job('query', job_id)
    saved_owner = stored.get('owner_hash') if stored else None
    if not saved_owner or not hmac.compare_digest(saved_owner, owner_hash):
        raise QueryError('Unknown query job.', 404)
    return get_job(job_id)


def jobs_list(owner_hash):
    repo = storage.Repository(STORE.parent / 'scann.sqlite3')
    return [public(get_job(job['id'])) for job in repo.jobs('query', 15, owner_hash=owner_hash)]


def gene_key(value):
    value=str(value).strip()
    return re.sub(r'\.[0-9]+$','',value) if re.match(r'^ENS[A-Z]*G[0-9]+\.[0-9]+$',value) else value

@lru_cache(maxsize=12)
def _var(path, stamp):
    import h5py
    from anndata.io import read_elem
    with h5py.File(path,'r') as file:
        frame=read_elem(file['var'])
    return frame

def reference_var(ds):
    if ds.processed_path is None:raise QueryError('This reference has no processed expression matrix.')
    return _var(str(ds.processed_path),ds.processed_path.stat().st_mtime_ns)

def model_key(ds):
    text=f'{ds.id}|{ds.processed_path}|{ds.processed_path.stat().st_mtime_ns}|{ds.n}|{REFERENCE_N}|expression-pca-v1'
    return hashlib.sha256(text.encode()).hexdigest()[:24]

def options():
    st=ann._ensure_state()
    model = representation.active_model() if getattr(st, 'rep', None) == 'X_unified' else None
    if model:
        meta = model['metadata']
        searchable_cells = sum(atlas.n for atlas in st.datasets.values())
        return {'max_cells':MAX_CELLS,'max_custom_cells':MAX_CUSTOM_CELLS,'max_mb':MAX_MB,'dimension':st.dim,'reference_sample_limit':searchable_cells,
            'model_id':meta['model_id'],'gene_panel_id':meta['gene_panel_id'],'model_genes':len(meta['genes']),
            'unified':True,'gene_coverage_warning_threshold':representation.QUERY_COVERAGE_WARNING_THRESHOLD,'representation_kind':meta.get('representation_kind','shared_pca'),'batch_correction_methods':(['symphony'] if meta.get('representation_kind')=='harmony_symphony' else ['none','mnn_reference']),'batch_correction_min_cells':bc.MIN_BATCH,
            'datasets':[{'id':'union','title':'All compatible atlases','n_cells':searchable_cells,'expression_available':True,'model_ready':True}]+
                [{'id':d.id,'title':d.title,'n_cells':d.n,'expression_available':True,'model_ready':True} for d in st.datasets.values()]}
    return {'max_cells':MAX_CELLS,'max_custom_cells':MAX_CUSTOM_CELLS,'max_mb':MAX_MB,'dimension':st.dim,'reference_sample_limit':REFERENCE_N,
        'gene_coverage_warning_threshold':representation.QUERY_COVERAGE_WARNING_THRESHOLD,
        'datasets':[{'id':d.id,'title':d.title,'n_cells':d.n,'expression_available':d.processed_path is not None,
                     'model_ready':(STORE/'models'/model_key(d)/'metadata.json').is_file() if d.processed_path else False} for d in st.datasets.values()]}


_TABLE_SUFFIXES = {'.csv', '.tsv'}
_COMPRESSED_TABLE_SUFFIXES = {'.csv.gz', '.tsv.gz', '.zip'}


def _query_suffix(filename):
    name = filename.lower()
    for extension in ('.csv.gz', '.tsv.gz'):
        if name.endswith(extension):
            return extension
    return Path(name).suffix


@contextmanager
def _open_query_table(path, extension):
    if extension in _TABLE_SUFFIXES:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            yield handle, extension
        return

    with SpooledTemporaryFile(max_size=8 * 1024 * 1024) as decompressed:
        try:
            with ExitStack() as stack:
                if extension == '.zip':
                    archive = stack.enter_context(zipfile.ZipFile(path))
                    files = []
                    for entry in archive.infolist():
                        name = PurePosixPath(entry.filename)
                        if entry.is_dir() or name.name == '.DS_Store' or '__MACOSX' in name.parts:
                            continue
                        files.append(entry)
                    if len(files) != 1 or Path(files[0].filename).suffix.lower() not in _TABLE_SUFFIXES:
                        raise QueryError('A ZIP query file must contain exactly one CSV or TSV file.')
                    member = files[0]
                    if member.flag_bits & 1 or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        raise QueryError('Choose an unencrypted ZIP file using standard ZIP compression.')
                    if member.file_size > MAX_BYTES:
                        raise QueryError(f'Uncompressed query file exceeds {MAX_MB} MB.', 413)
                    source = stack.enter_context(archive.open(member))
                    table_extension = Path(member.filename).suffix.lower()
                else:
                    source = stack.enter_context(gzip.open(path, 'rb'))
                    table_extension = extension.removesuffix('.gz')
                total = 0
                while block := source.read(1024 * 1024):
                    total += len(block)
                    if total > MAX_BYTES:
                        raise QueryError(f'Uncompressed query file exceeds {MAX_MB} MB.', 413)
                    decompressed.write(block)
        except (OSError, EOFError, zipfile.BadZipFile, zlib.error) as error:
            raise QueryError('The compressed query file is damaged or incomplete.') from error
        decompressed.seek(0)
        with io.TextIOWrapper(decompressed, encoding='utf-8-sig', newline='') as handle:
            yield handle, table_extension


def _table_header(reader):
    header = next(reader, [])
    if len(header) < 2 or header[0].strip().lower() not in {'cell_id', 'query_id'}:
        raise QueryError('First column must be cell_id or query_id; remaining headers are genes or vector dimensions. Cells must be rows.')
    columns = [gene.strip() for gene in header[1:]]
    if any(not gene for gene in columns) or len(set(columns)) != len(columns):
        raise QueryError('Gene/dimension headers must be nonempty and unique.')
    if len(columns) > MAX_GENES:
        raise QueryError(f'At most {MAX_GENES:,} expression columns are supported.')
    return header, columns


SCALE_SAMPLE_ROWS = 32


def _scale_row(values):
    try:
        row = np.asarray(values, dtype=np.float64)
    except (ValueError, OverflowError):
        return None
    if not np.isfinite(row).all() or np.any(row < 0):
        return None
    positive = row[row > 0]
    if positive.size < 5:
        return None
    # Above 30, log input would be rejected by the projection step.
    log_total = np.expm1(positive).sum() if positive.max() <= 30 else None
    fractional = np.count_nonzero(np.abs(positive - np.rint(positive)) > 1e-5)
    return positive.sum(), log_total, fractional, positive.size


def _detect_expression_scale(sample):
    def spread(totals):
        low, median, high = np.percentile(totals, [10, 50, 90])
        return (high - low) / median

    scale, method = 'counts', 'fallback'
    valid = [row for row in sample if row is not None]
    if len(valid) >= 6 and len(valid) >= 0.75 * len(sample):
        totals, log_totals, fractional, nonzero = zip(*valid)
        linear_spread = spread(totals)
        if sum(fractional) == 0 and linear_spread >= .08:
            method = 'detected'
        elif sum(fractional) >= .01 * sum(nonzero):
            log_spread = spread(log_totals) if None not in log_totals else float('inf')
            # Subsets of genes often lack a stable total, so require one strong,
            # distinct signal before classifying fractional values.
            if log_spread <= .02 and linear_spread >= .08:
                scale, method = 'log1p', 'detected'
            elif linear_spread <= .02 and log_spread >= .08:
                scale, method = 'linear', 'detected'
    return {'scale': scale, 'method': method}


def parse_direct_panel(path, model, max_cells, *, checkpoint=None, scale_sample=None):
    """Validate table structure while converting only the active model genes to floats."""
    with _open_query_table(path, _query_suffix(path.name)) as (handle, extension):
        reader = csv.reader(handle, delimiter='\t' if extension == '.tsv' else ',', strict=True)
        try:
            header, columns = _table_header(reader)
            meta = model['metadata']
            positions = representation.gene_positions(pd.DataFrame(index=columns), meta['genes'], meta.get('symbol_to_gene'))
            selected = sorted(int(pos) for pos in positions if pos >= 0)
            offsets = [pos + 1 for pos in selected]
            values = np.empty((max_cells, len(selected)), dtype=np.float32)
            ids = []
            for row in reader:
                if not row or (len(row) == 1 and not row[0].strip()):
                    continue
                if len(row) != len(header):
                    raise QueryError('Every query row must have the same number of entries as the header.')
                index = len(ids)
                if index == max_cells:
                    raise QueryError(f'Provide a 2D matrix with 1–{max_cells:,} query cells as rows.')
                if checkpoint is not None and index % QUERY_READ_ROWS == 0:
                    checkpoint()
                try:
                    values[index] = [row[offset] for offset in offsets]
                except (ValueError, OverflowError) as error:
                    raise QueryError('All matched expression entries must be numeric; missing values are not allowed.') from error
                if scale_sample is not None and len(scale_sample) < SCALE_SAMPLE_ROWS:
                    scale_sample.append(_scale_row(row[1:]))
                ids.append(row[0])
        except (csv.Error, UnicodeError) as error:
            raise QueryError('Unable to read the CSV/TSV table. Check its encoding and quoting.') from error
    if not selected:
        raise QueryError('No usable query cells remain: no uploaded genes match the reference model.')
    panel_columns = [columns[pos] for pos in selected]
    ids, panel_columns, matrix = _validate_upload(ids, panel_columns, values[:len(ids)], 'expression', 0, max_cells)
    return ids, panel_columns, matrix, len(columns)


def parse_upload(path, kind, dim, *, max_cells=MAX_CELLS):
    extension = _query_suffix(path.name)
    if extension in _TABLE_SUFFIXES or kind == 'expression' and extension in _COMPRESSED_TABLE_SUFFIXES:
        with _open_query_table(path, extension) as (handle, table_extension):
            sep = '\t' if table_extension == '.tsv' else ','
            header, columns = _table_header(csv.reader(handle, delimiter=sep))
            handle.seek(0)
            values = np.empty((max_cells, len(columns)), dtype=np.float32)
            ids = []
            dtypes = defaultdict(lambda: np.float32, {header[0]: str})
            try:
                with pd.read_csv(handle, sep=sep, nrows=max_cells + 1,
                                 dtype=dtypes, chunksize=QUERY_READ_ROWS) as chunks:
                    for frame in chunks:
                        if not isinstance(frame.index, pd.RangeIndex):
                            raise QueryError('Every query row must have the same number of entries as the header.')
                        stop = len(ids) + len(frame)
                        if stop > max_cells:
                            raise QueryError(f'Provide a 2D matrix with 1–{max_cells:,} query cells as rows.')
                        values[len(ids):stop] = frame.iloc[:, 1:].to_numpy(dtype=np.float32, copy=False)
                        ids.extend(frame.iloc[:, 0])
            except QueryError:
                raise
            except (ValueError, TypeError) as error:
                raise QueryError('All expression/vector entries must be numeric; missing values are not allowed.') from error
            values = values[:len(ids)]
    elif extension=='.npy' and kind=='embedding':
        try:values=np.load(path,allow_pickle=False,mmap_mode="r")
        except Exception:raise QueryError('Invalid NumPy array. Pickled/object arrays are not accepted.')
        columns=[];ids=[f'query_{i+1}' for i in range(len(values))] if values.ndim else []
    elif extension=='.h5ad' and kind=='expression':
        import anndata as ad
        from scipy import sparse
        data=ad.read_h5ad(path,backed='r')
        try:
            if data.n_obs > max_cells or data.n_vars > MAX_GENES:
                raise QueryError(f'This query file exceeds the {max_cells:,}-cell or {MAX_GENES:,}-gene limit.')
            ids = data.obs_names.astype(str).tolist()
            columns = data.var_names.astype(str).tolist()
            values = np.empty(data.shape, dtype=np.float32)
            matrix = data.X
            for start in range(0, data.n_obs, QUERY_READ_ROWS):
                stop = min(start + QUERY_READ_ROWS, data.n_obs)
                block = matrix[start:stop]
                if sparse.issparse(block):
                    values[start:stop] = block.astype(np.float32, copy=False).toarray()
                else:
                    values[start:stop] = block
        finally:data.file.close()
    else:raise QueryError('Expression supports CSV, TSV, gzip, ZIP and H5AD (.X). Embeddings support CSV, TSV and NPY.')
    return _validate_upload(ids, columns, values, kind, dim, max_cells)


def _validate_upload(ids, columns, values, kind, dim, max_cells):
    if np.ndim(values)!=2 or not 1<=len(values)<=max_cells:raise QueryError(f'Provide a 2D matrix with 1–{max_cells:,} query cells as rows.')
    if not 1 <= values.shape[1] <= MAX_GENES:raise QueryError('Query matrix is too large or empty.')
    if len(ids)!=len(values) or any(pd.isna(x) or not str(x).strip() for x in ids) or len(set(ids))!=len(ids):raise QueryError('Query cell IDs must be nonempty and unique.')
    if np.asarray(values).dtype.kind not in 'biuf':raise QueryError('Query values must be numeric.')
    values=np.asarray(values,dtype=np.float32)
    if not np.isfinite(values).all():raise QueryError('NaN, infinity and missing values are not supported.')
    if kind=='embedding' and values.shape[1]!=dim:raise QueryError(f'Expected exactly {dim} vector dimensions, found {values.shape[1]}.')
    if kind=='expression' and (values<0).any():raise QueryError('Expression must be nonnegative counts or log1p-normalized expression; scaled expression is not supported.')
    if kind=='expression' and (len(set(columns))!=len(columns) or any(not x.strip() for x in columns)):raise QueryError('Gene identifiers must be unique and nonempty.')
    return [str(x) for x in ids],columns,values

def _model(ds, job):
    key=model_key(ds)
    if key in _models:return _models[key]
    folder=STORE/'models'/key
    meta_path=folder/'metadata.json'
    import hnswlib
    if meta_path.is_file():
        meta=json.loads(meta_path.read_text())
        with np.load(folder/'projection.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        index=hnswlib.Index(space='l2',dim=arrays['components'].shape[0]);index.load_index(str(folder/'hnsw.index'))
    else:
        _stage(job,'reference_model','Building a shared expression projection and sampled-reference ANN index; first use takes longer.')
        import anndata as ad
        from scipy import sparse
        from sklearn.decomposition import PCA
        from threadpoolctl import threadpool_limits
        var=reference_var(ds)
        if 'highly_variable' not in var:raise QueryError('Reference has no variable-gene annotation. Choose another atlas.')
        features=np.flatnonzero(var['highly_variable'].to_numpy(dtype=bool))
        if len(features)>2000:
            rank=var['highly_variable_rank'].to_numpy()[features] if 'highly_variable_rank' in var else features
            features=features[np.argsort(rank,kind='stable')[:2000]];features.sort()
        if len(features)<51 or ds.n<52:raise QueryError('Reference needs at least 51 variable genes and 52 cells.')
        ids=np.sort(np.random.default_rng(0).choice(ds.n,min(REFERENCE_N,ds.n),replace=False))
        data=ad.read_h5ad(ds.processed_path,backed='r')
        try:
            if 'log1p' not in data.uns or 'preprocess' not in data.uns:raise QueryError('Reference preprocessing is not documented as the site log-normalization pipeline.')
            chunks=[]
            for start in range(0,len(ids),512):
                if start%1024==0:_stage(job,'reference_model',f'Reading reference expression: {start:,}/{len(ids):,} sampled cells.')
                block=data[ids[start:start+512],:].X
                block=block[:,features]
                chunks.append(block.toarray() if sparse.issparse(block) else np.asarray(block))
            expression=np.concatenate(chunks).astype(np.float32)
        finally:data.file.close()
        if not np.isfinite(expression).all() or (expression<0).any():raise QueryError('Reference expression is not a finite nonnegative log-normalized matrix.')
        mean=expression.mean(axis=0);scale=expression.std(axis=0,ddof=1);scale[scale<1e-6]=1
        scaled=np.clip((expression-mean)/scale,-10,10)
        _stage(job,'reference_model','Fitting and saving the shared expression projection and reference index.')
        with threadpool_limits(limits=8):
            pca=PCA(n_components=50,svd_solver='randomized',random_state=0).fit(scaled)
            vectors=pca.transform(scaled).astype(np.float32)
        arrays={'mean':mean,'scale':scale,'pca_mean':pca.mean_.astype(np.float32),'components':pca.components_.astype(np.float32),'variance':pca.explained_variance_.astype(np.float32),'local_ids':ids,'vectors':vectors,'feature_positions':features}
        meta={'model_id':key,'version':'expression-pca-v1','dataset_id':ds.id,'reference_cells':len(ids),'atlas_cells':ds.n,'features':len(features),'dimension':50,'sample_seed':0,'sample_method':'uniform seeded sample','normalization':'log1p(total-normalized to 10,000)','scale_clip':10,'variance_explained':float(pca.explained_variance_ratio_.sum()),'created_at':time.time(),'source_mtime_ns':str(ds.processed_path.stat().st_mtime_ns),'interpretation':'This is a jointly fitted sampled-reference expression model, distinct from the existing Union PCA index.'}
        index=hnswlib.Index(space='l2',dim=50);index.init_index(max_elements=len(ids),ef_construction=200,M=16,random_seed=0);index.add_items(vectors,np.arange(len(ids)),num_threads=1)
        folder.mkdir(parents=True,exist_ok=True);np.savez_compressed(folder/'projection.npz',**arrays);index.save_index(str(folder/'hnsw.index'));_write(meta_path,meta)
    model={'metadata':meta,'arrays':arrays,'index':index}
    if len(_models)>=2:_models.pop(next(iter(_models)))
    _models[key]=model
    return model

def align_expression(values, columns, var, features, arrays, scale_kind):
    # Exact canonical identifiers first; ambiguous symbols cannot silently map.
    canonical={gene_key(g):i for i,g in enumerate(var.index)}
    if len(canonical)!=len(var):raise QueryError('Reference contains duplicate canonical gene identifiers.')
    aliases={}
    if 'feature_name' in var:
        for i,name in enumerate(var['feature_name'].astype(str)):
            aliases.setdefault(name,[]).append(i)
    mapped={};unknown=[];ambiguous=[]
    for col,gene in enumerate(columns):
        key=gene_key(gene)
        pos=canonical.get(key)
        if pos is None:
            matches=aliases.get(str(gene),[])
            if len(matches)==1:pos=matches[0]
            elif len(matches)>1:ambiguous.append(str(gene));continue
        if pos is None:unknown.append(str(gene));continue
        if pos in mapped:raise QueryError('Multiple input columns map to the same reference gene. Use one identifier system without duplicate genes.')
        mapped[pos]=col
    matched=sum(int(i) in mapped for i in features);coverage=matched/len(features)
    if scale_kind=='counts':
        totals=values.sum(axis=1,dtype=np.float64)
        valid=totals>0
        normalized=np.log1p(values * np.divide(1e4,totals,out=np.zeros_like(totals),where=valid)[:,None]).astype(np.float32)
    elif scale_kind=='log1p_total_1e4':
        if values.max()>30:raise QueryError('Values exceed the supported log1p-expression range. If this is raw expression, select counts normalization.')
        normalized=values;valid=values.sum(axis=1)>0
    else:raise QueryError('Choose counts or log1p(total-normalized to 10,000).')
    aligned=np.broadcast_to(arrays['mean'],(len(values),len(features))).copy()
    for j,pos in enumerate(features):
        if int(pos) in mapped:aligned[:,j]=normalized[:,mapped[int(pos)]]
    detected=(aligned[:,[j for j,pos in enumerate(features) if int(pos) in mapped]]>0).sum(axis=1)
    valid &= detected>=5
    scaled=np.clip((aligned-arrays['mean'])/arrays['scale'],-10,10)
    vectors=((scaled-arrays['pca_mean']) @ arrays['components'].T).astype(np.float32)
    diagnostics={'input_genes':len(columns),'matched_reference_genes':len(mapped),'reference_gene_coverage':len(mapped)/len(var),'matched_variable_genes':matched,'reference_variable_genes':len(features),'variable_gene_coverage':coverage,'missing_variable_genes':len(features)-matched,'unmapped_genes':len(unknown),'ambiguous_symbols':len(ambiguous),'unmapped_examples':unknown[:12],'ambiguous_examples':ambiguous[:12],'normalization':scale_kind,'missing_gene_policy':'Missing variable genes are imputed to reference-sample means (zero after scaling).'}
    return vectors,valid,detected,diagnostics

def _expression_knn(model, ds, vectors, opts):
    ids=model['arrays']['local_ids'];frame=r.obs_for(ds)
    eligible=np.ones(len(ids),dtype=bool)
    for field,key in [('disease','target_disease'),('tissue','target_tissue')]:
        value=opts.get(key)
        if value:
            if field not in frame:raise QueryError(f'Reference {field} annotations are unavailable.')
            eligible &= frame[field].iloc[ids].eq(value).to_numpy()
    if not eligible.any():raise QueryError('No sampled reference cells match these filters. Change filters or reference atlas; this does not demonstrate biological absence.')
    labels=Counter(r.clean(ann._cell_type(ds,int(i))) or 'Unannotated' for i in ids[eligible])
    k=opts['k'];wanted=min(k,int(eligible.sum()));candidate=min(len(ids),max(k*5,64));start=time.perf_counter()
    while True:
        model['index'].set_ef(max(opts['ef'],candidate))
        found,distances=model['index'].knn_query(np.ascontiguousarray(vectors),k=candidate,num_threads=1)
        batches=[[(ds.global_start+int(ids[int(i)]),float(d)) for i,d in zip(row,dists) if eligible[int(i)]][:wanted] for row,dists in zip(found,distances)]
        if all(len(b)==wanted for b in batches) or candidate==len(ids):break
        candidate=min(len(ids),candidate*2)
    return batches,labels,int(eligible.sum()),{'candidate_count_per_query':candidate,'candidate_limit':len(ids),'effective_ef':max(opts['ef'],candidate),'search_ms':round((time.perf_counter()-start)*1000,2)}

def _report(st,ds,query_id,vector,batch,baseline,n_reference,diag,opts,kind,model_meta=None,scope=None):
    scope = scope or [ds.id]
    unified = getattr(st, 'rep', None) == 'X_unified'
    neighbors=r._enrich(st,[{'global_id':gid,'distance':distance,'rank':i+1,'matched_query_count':1,'query_support_fraction':1.,'mean_matched_distance':distance} for i,(gid,distance) in enumerate(batch)])
    query={'mode':'expression' if kind=='expression' else 'vector','dataset_id':ds.id,'dataset_title':ds.title,'input_id':query_id,'input_vector':vector.tolist(),'n_query_cells':1,'k':opts['k'],'ef':opts['ef'],'policy':'uploaded group-centroid ANN','donors':[]}
    per_atlas = opts.get('per_atlas', False)
    requested_k = opts['k'] * len(scope) if per_atlas else opts['k']
    query['per_atlas'] = per_atlas
    counts=Counter(h['cell_type'] for h in neighbors if h['cell_type']);top=counts.most_common(1)
    per_query=[{'local_id':None,'cell_type':None,'donor':None,'n_neighbors':len(neighbors),'dominant_type':top[0][0] if top else None,'dominant_fraction':top[0][1]/sum(counts.values()) if top else None}]
    diagnostics={**diag,'short_queries':int(len(neighbors)<requested_k)}
    if unified:
        diagnostics['shared_reference_basis'] = True
        diagnostics['reference_batch_correction'] = bool((model_meta and model_meta.get('representation_kind')=='harmony_symphony') or getattr(ds,'representation_kind',None)=='harmony_symphony')
        query['dataset_id'] = None if opts['dataset_id'] == 'union' else ds.id
    evidence=r.build_evidence(neighbors,query,baseline,scope,n_reference,diagnostics,per_query,requested_k)
    evidence['warnings'].append('Uploaded cell IDs are file labels, not reference IDs. Matching reference cells and shared donors cannot be automatically excluded.')
    if kind=='expression' and not unified:
        evidence['warnings'].append(f"Expression search covers a seeded sample of {model_meta['reference_cells']:,} reference cells, not all {ds.n:,} atlas cells or the Union index. Missing matches do not imply biological absence.")
        evidence['conclusion']+= ' This describes the shared expression model and sampled reference only.'
    index_path = st.union_dir/'hnsw.index' if kind=='embedding' or unified else STORE/'models'/model_meta['model_id']/'hnsw.index'
    provenance={'timestamp':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'representation':'shared expression PCA' if kind=='expression' else st.rep,'dim':len(vector),'metric':'squared Euclidean distance','ranking':'distance','target_disease':opts.get('target_disease'),'target_tissue':opts.get('target_tissue'),'exclude_same_donor':False,'query_cells_excluded':False,'seed':0,'total_ms':diag['search_ms'],'index_signature':{'size':index_path.stat().st_size,'mtime_ns':str(index_path.stat().st_mtime_ns)},**diagnostics,'model':model_meta}
    if unified:
        provenance.update(representation=st.rep, model_id=model_meta['model_id'] if model_meta else opts.get('model_id'))
    return {'mode':'file-query','dataset_id':opts['dataset_id'],'title':f'Query {query_id}','rep':provenance['representation'],'query':query,'neighbors':neighbors,'summary':ann._summarize(neighbors,query),'evidence':evidence,'provenance':provenance,'filter_dataset_ids':scope}

def _query_scope(state, options):
    selected = options.get('filter_dataset_ids')
    dataset = options['dataset_id']
    if selected is not None:
        if dataset != 'union' or not selected:
            raise QueryError('Select at least one atlas in the unified reference.')
        return r._validated_scope(state, selected)
    return r._validated_scope(state, None if dataset == 'union' else [dataset])


def _run(job):
    start=time.perf_counter()
    try:
        with _lock:
            _check_cancelled(job)
            job['status'] = 'running'
            _stage(job, 'validating', 'Checking shape, numeric values and query identifiers.')

        def checkpoint():
            _check_cancelled(job)

        opts=job['options'];st=ann._ensure_state();ann._open_arrays(st)
        unified = getattr(st, 'rep', None) == 'X_unified'
        scope = _query_scope(st, opts)
        ds = st.datasets[scope[0]]
        max_cells = MAX_CUSTOM_CELLS if opts.get('query_source') == 'custom_umap' else MAX_CELLS
        path = Path(job['path'])
        unified_expression = unified and opts['kind'] == 'expression'
        model = representation.active_model() if unified_expression else None
        direct_table = not opts.get('query_source') and _query_suffix(path.name) in (_TABLE_SUFFIXES | _COMPRESSED_TABLE_SUFFIXES)
        scale_sample = [] if opts.get('expression_scale') == 'auto' else None
        if model and direct_table:
            ids, columns, values, input_genes = parse_direct_panel(
                path, model, max_cells, checkpoint=checkpoint, scale_sample=scale_sample,
            )
        else:
            ids, columns, values = parse_upload(path, opts['kind'], st.dim, max_cells=max_cells)
            input_genes = len(columns)
            if scale_sample is not None:
                scale_sample.extend(_scale_row(row) for row in values[:SCALE_SAMPLE_ROWS])
        if scale_sample is not None:
            detection = _detect_expression_scale(scale_sample)
            resolved = 'log1p_total_1e4' if detection['scale'] == 'log1p' else 'counts'
            opts = {**opts, 'expression_scale': resolved}
            with _lock:
                checkpoint()
                job.update(options=opts, expression_detection=detection)
        valid=np.ones(len(ids),dtype=bool);detected=None;projection=None;model_meta=None
        if unified_expression:
            _stage(job,'projecting','Applying the frozen unified RNA model; no new PCA is fitted.')
            vectors,valid,detected,projection=representation.project(values,pd.DataFrame(index=columns),opts['expression_scale'],model,apply_mapping=False)
            meta=model['metadata']
            projection['extra_input_columns_ignored'] += input_genes - len(columns)
            projection.update(input_genes=input_genes,matched_variable_genes=projection['matched_model_genes'],
                reference_variable_genes=projection['model_genes'],variable_gene_coverage=projection['gene_coverage'],
                matched_reference_genes=projection['matched_model_genes'],unmapped_genes=projection['extra_input_columns_ignored'],ambiguous_symbols=0,
                unmapped_examples=[],ambiguous_examples=[])
            model_meta={key:meta[key] for key in ['model_id','gene_panel_id','preprocess_version','normalization','dimension','batch_correction','variance_explained']}
            model_meta.update(representation_kind=meta.get('representation_kind','shared_pca'),reference_cells=sum(st.datasets[did].n for did in scope),atlas_cells=sum(st.datasets[did].n for did in scope),
                features=len(meta['genes']),reference_scope='full indexed reference',unified=True)
        elif opts['kind']=='expression':
            model=_model(ds,job);_stage(job,'projecting','Aligning genes, applying the shared reference normalization and projection.')
            vectors,valid,detected,projection=align_expression(values,columns,reference_var(ds),model['arrays']['feature_positions'],model['arrays'],opts['expression_scale'])
            model_meta=model['metadata']
        else:
            vectors=values
            if unified:
                model=representation.active_model();meta=model['metadata']
                model_meta={key:meta[key] for key in ['model_id','gene_panel_id','preprocess_version','normalization','dimension','batch_correction','variance_explained']}
                model_meta.update(representation_kind=meta.get('representation_kind','shared_pca'),features=len(meta['genes']),unified=True,
                    reference_cells=sum(st.datasets[did].n for did in scope),atlas_cells=sum(st.datasets[did].n for did in scope))
        if unified and any(st.datasets[did].model_id!=model_meta['model_id'] for did in scope):
            raise QueryError('Reference version changed while starting this query; retry against the current reference.',409)
        if not valid.any():raise QueryError('No usable query cells remain: rows need positive expression and at least five detected reference variable genes.')
        original_vectors = vectors.copy()
        correction = {'method':'none','status':'disabled','batches':[],'batch_count':0,'applied_batches':0}
        batch_ids = np.array(['uploaded_batch'] * len(ids))
        use_symphony = unified and opts['kind']=='expression' and model['metadata'].get('representation_kind')=='harmony_symphony'
        if use_symphony:
            _stage(job,'batch_alignment','Mapping complete experimental batches into the frozen Harmony reference with Symphony.')
            batch_ids, label_source = bc.batch_labels(Path(job['path']), ids, opts.get('batch_key',''), job.get('batch_metadata_path'))
            vectors[valid], correction = symphony.map_query(vectors[valid],model['arrays'],batch_ids[valid])
            shift=np.linalg.norm(vectors-original_vectors,axis=1)
            correction.update(batch_source=label_source,reference_model_id=model['metadata']['model_id'],reference_scope='frozen Harmony reference',
                batch_count=len(correction['batch_sizes']),applied_batches=len(correction['batch_sizes']),
                batches=[{'batch_id':label,'n_cells':count,'status':'applied','shift_norm':float(np.median(shift[(batch_ids==label)&valid])),
                    'reason':'Small query batch; mapping stability requires inspection.' if count<20 else None} for label,count in correction['batch_sizes'].items()])
            projection['mapping']={key:value for key,value in correction.items() if key!='batches'}
            opts['batch_correction']='symphony'
        elif opts.get('batch_correction', 'none') == 'mnn_reference':
            _stage(job,'batch_alignment','Estimating robust mutual-neighbor reference shifts for each uploaded experimental batch.')
            batch_ids, label_source = bc.batch_labels(Path(job['path']), ids, opts.get('batch_key',''), job.get('batch_metadata_path'))
            landmarks, landmark_ids = bc.reference_landmarks(st,scope)
            aligned, correction = bc.align_batches(vectors[valid], batch_ids[valid], landmarks, landmark_ids, np.asarray(ids)[valid])
            vectors = vectors.copy(); vectors[valid] = aligned
            correction.update(batch_source=label_source, reference_model_id=representation.active_model()['metadata']['model_id'], reference_scope=scope,
                reference_index_signature={'size':(st.union_dir/'hnsw.index').stat().st_size,'mtime_ns':str((st.union_dir/'hnsw.index').stat().st_mtime_ns)})
        _stage(job, 'grouping', 'Grouping usable cells in reference space.')
        groups, grouping = group_query.summarize_groups(vectors[valid], np.flatnonzero(valid).tolist())
        grouping['search_center'] = 'arithmetic centroid of mapped cell vectors'
        grouping['note'] = 'Groups reflect expression similarity and may not correspond to biological cell types.'
        centroids = np.asarray([
            vectors[group['local_ids']].mean(axis=0, dtype=np.float64) for group in groups
        ], dtype=np.float32)
        _stage(job, 'searching', f'Searching {len(groups)} group centroid(s) from {int(valid.sum())} usable cells.')
        if opts['kind']=='expression' and not unified:batches,baseline,n_reference,diag=_expression_knn(model,ds,centroids,opts)
        else:
            if unified and opts['kind']=='embedding' and opts.get('model_id') != representation.active_model()['metadata']['model_id']:
                raise QueryError('Embedding model_id does not match the active unified index.')
            reference,baseline,_=r._reference(st,scope,opts.get('target_disease'),opts.get('target_tissue'),[],set())
            if opts.get('per_atlas') and len(scope) > 1:
                batches,diag,_=r._knn_per_atlas(st,centroids,reference,scope,opts['k'],opts['ef'],[],checkpoint=checkpoint)
            else:
                batches,diag=r._knn(st,centroids,reference,opts['k'],opts['ef'],[],checkpoint=checkpoint)
            n_reference=int(reference.sum())
        rows, reports = [], {}
        for index, (group, centroid, batch) in enumerate(zip(groups, centroids, batches, strict=True)):
            checkpoint()
            query_id = f"Group {group['id']}"
            member_ids = [ids[i] for i in group['local_ids']]
            report = _report(st, ds, query_id, centroid, batch, baseline, n_reference, diag, opts, opts['kind'], model_meta, scope)
            report['query'].update(n_selected_cells=group['n_cells'], group_id=group['id'], member_cell_ids=member_ids,
                                   center_method=grouping['search_center'])
            report['provenance']['query_batch_alignment'] = {key: value for key, value in correction.items() if key != 'batches'}
            if opts.get('batch_correction') in {'mnn_reference', 'symphony'}:
                report['evidence']['warnings'].append(correction['note'])
            reports[str(index)] = report
            evidence = report['evidence']
            rows.append({
                'index': index, 'query_id': query_id, 'status': 'done', 'n_cells': group['n_cells'],
                'neighbors': len(report['neighbors']), 'dominant_type': evidence['dominant_type'],
                'dominant_fraction': evidence['dominant_fraction'], 'annotation_coverage': evidence['annotation_coverage'],
                'donors': evidence['unique_donors'], 'assessment': evidence['assessment'],
                'nearest_distance': report['neighbors'][0]['distance'] if report['neighbors'] else None,
            })
        result={'job_id':job['id'],'filename':job['filename'],'sha256':job['sha256'],'options':opts,'n_queries':len(ids),'n_groups':len(groups),'grouping':grouping,'rejected_cell_ids':[ids[i] for i in np.flatnonzero(~valid)],'n_usable':int(valid.sum()),'n_rejected':int((~valid).sum()),'batch_correction':correction,'projection':projection,'reference_model':model_meta,'rows':rows,'reports':reports,'total_ms':round((time.perf_counter()-start)*1000,2),'warnings':['Each group centroid is searched once. Leading neighbor labels describe the retrieved reference cells.', (('Harmony reference + Symphony query mapping. '+correction.get('note','')) if model_meta and model_meta.get('representation_kind')=='harmony_symphony' else ('Reference atlases use frozen shared PCA without cross-atlas batch correction. Query-side alignment status: '+correction['status']+'. '+correction.get('note',''))) if unified else 'Expression reference sampling and dataset coverage must be considered when interpreting missing or rare populations.' if model_meta else 'Embedding origin is declared by the user and cannot be verified. Matching dimension is insufficient for biological compatibility.']}
        for item in reports.values():item['provenance']['batch_total_ms']=result['total_ms']
        final_path = STORE / 'results' / f"{job['id']}.json"
        pending_path = final_path.with_suffix('.pending')
        try:
            checkpoint()
            _write(pending_path, result)
            with _lock:
                checkpoint()
                pending_path.replace(final_path)
                job.update(status='done', stage='done',
                           message=f"Completed {len(groups)} group searches from {int(valid.sum())} usable cells; {int((~valid).sum())} rows rejected.",
                           n_groups=len(groups),
                           n_queries=len(ids), n_usable=int(valid.sum()), n_rejected=int((~valid).sum()),
                           total_ms=result['total_ms'])
                _persist(job)
        finally:
            pending_path.unlink(missing_ok=True)
            pending_path.with_suffix('.tmp').unlink(missing_ok=True)
    except QueryCancelled:
        return
    except Exception as error:
        with _lock:
            if job['status'] != 'cancelled':
                job.update(status='failed', stage='failed', error=str(error), message='Query processing failed.')
                _persist(job)

def create_job(stream,filename,opts,metadata_stream=None,metadata_filename=None, *, owner_hash):
    st=ann._ensure_state()
    if opts['dataset_id'] not in st.datasets and not (getattr(st, 'rep', None) == 'X_unified' and opts['dataset_id']=='union'):raise QueryError('Choose an indexed reference atlas.')
    _query_scope(st, opts)
    if getattr(st, 'rep', None) == 'X_unified' and opts['kind']=='embedding' and opts.get('model_id') != representation.active_model()['metadata']['model_id']:
        raise QueryError('Supply the active model_id for an embedding upload. Arbitrary 50-dimensional PCA is incompatible.')
    if opts['kind'] not in {'expression','embedding'}:raise QueryError('Choose expression or embedding upload.')
    if opts['kind']=='embedding' and not opts['basis_confirmed']:raise QueryError('Confirm that embeddings were produced in the exact coordinate system of the active reference model.')
    method=opts.get('batch_correction','none')
    if method not in {'none','mnn_reference','symphony'}:raise QueryError('Unknown batch correction method.')
    active = representation.active_model() if getattr(st,'rep',None)=='X_unified' else None
    if opts['kind']=='expression' and active and active['metadata'].get('representation_kind')=='harmony_symphony':
        if method=='mnn_reference':raise QueryError('The active Harmony reference requires Symphony mapping; MNN cannot be stacked on this model.')
        method=opts['batch_correction']='symphony'
    elif method=='symphony':raise QueryError('Symphony requires an active Harmony reference.')
    if method not in {'none','mnn_reference','symphony'}:raise QueryError('Unknown batch correction method.')
    if method != 'none' and (opts['kind'] != 'expression' or getattr(st,'rep',None) != 'X_unified'):raise QueryError('Reference batch alignment requires expression input and the unified reference model.')
    if method == 'none' and (metadata_stream is not None or opts.get('batch_key')):raise QueryError('Batch metadata requires enabling batch alignment.')
    if metadata_stream is not None and (Path(metadata_filename or '').suffix.lower() != '.csv' or opts.get('batch_key')):raise QueryError('Use a batch metadata CSV or an h5ad obs batch column, not both.')
    suffix = _query_suffix(filename or '')
    if opts['kind'] == 'expression':
        scale = opts.get('expression_scale')
        auto_allowed = not opts.get('query_source') and suffix in (_TABLE_SUFFIXES | _COMPRESSED_TABLE_SUFFIXES)
        if scale not in {'counts', 'log1p_total_1e4'} and not (scale == 'auto' and auto_allowed):
            raise QueryError('Choose a supported expression scale.')
    if opts.get('query_source') == 'custom_umap' and (opts['kind'] != 'expression' or suffix != '.csv'):
        raise QueryError('Custom UMAP selection requires an expression CSV.')
    supported = _TABLE_SUFFIXES | ({'.h5ad'} | _COMPRESSED_TABLE_SUFFIXES if opts['kind'] == 'expression' else {'.npy'})
    if suffix not in supported:
        raise QueryError('Unsupported file extension for this query type.')
    if not 1<=opts['k']<=500 or not 1<=opts['ef']<=2000:raise QueryError('Invalid search settings.')
    with _lock:
        job_id=uuid.uuid4().hex;path=STORE/'uploads'/f'{job_id}{suffix}';path.parent.mkdir(parents=True,exist_ok=True)
        total=0;digest=hashlib.sha256()
        try:
            with path.open('wb') as target:
                while block:=stream.read(1024*1024):
                    total+=len(block)
                    if total>MAX_BYTES:raise QueryError(f'File exceeds the {MAX_MB} MB query-upload limit.',413)
                    digest.update(block);target.write(block)
            if total==0:raise QueryError('The uploaded file is empty.')
        except Exception:path.unlink(missing_ok=True);raise
        metadata_path=None
        if metadata_stream is not None:
            try:
                block=metadata_stream.read(1024*1024+1)
                if not block or len(block)>1024*1024:raise QueryError('Batch metadata CSV must be nonempty and at most 1 MB.')
                metadata_path=STORE/'uploads'/f'{job_id}.batches.csv'
                metadata_path.write_bytes(block)
            except Exception:
                path.unlink(missing_ok=True)
                raise
        job={'owner_hash':owner_hash,'batch_metadata_path':str(metadata_path) if metadata_path else None,'id':job_id,'filename':Path(filename).name,'path':str(path),'options':opts,'status':'queued','stage':'queued','message':'Waiting for the query worker.','error':None,'created_at':time.time(),'updated_at':time.time(),'bytes':total,'sha256':digest.hexdigest()}
        _persist(job)
        _cancel_previous_jobs(owner_hash)
        _jobs[job_id] = job
        _executor.submit(_run, job)
    return public(job)

@lru_cache(maxsize=8)
def _result(job_id):
    job=get_job(job_id)
    if job['status']!='done':raise QueryError('Results are not ready.',409)
    return json.loads((STORE/'results'/f'{job_id}.json').read_text())

def results(job_id):
    return {k:v for k,v in _result(job_id).items() if k!='reports'}

def _grouped_file_report(result):
    reports = [
        (row['index'], result['reports'][str(row['index'])])
        for row in result['rows'] if row['status'] == 'done'
    ]
    if not reports:
        raise QueryError('This query has no retrieval report.', 404)
    first = reports[0][1]
    count = result['n_usable']
    scope = first['filter_dataset_ids']
    k = first['query']['k']
    per_atlas = first['query']['per_atlas']
    subgroups, batches, per_query = [], [], []
    hits, matched, distances = {}, Counter(), {}
    baseline = {}
    reference_n = first['evidence']['reference_cells']
    for index, report in reports:
        query = report['query']
        neighbors = report['neighbors']
        subgroups.append({
            'id': query['group_id'], 'report_index': index, 'n_cells': query['n_selected_cells'],
            'fraction': query['n_selected_cells'] / count, 'member_cell_ids': query['member_cell_ids'],
            'local_ids': [], 'source_types': [], 'neighbors': neighbors,
        })
        batches.append([(hit['global_id'], hit['distance']) for hit in neighbors])
        per_query.extend(report['evidence']['per_query'])
        for item in report['evidence']['type_composition']:
            baseline[item['label']] = round(item['reference_fraction'] * reference_n)
        for hit in neighbors:
            gid = hit['global_id']
            if gid not in hits or hit['distance'] < hits[gid]['distance']:
                hits[gid] = hit
            matched[gid] += 1
            distances.setdefault(gid, []).append(hit['distance'])
    fractions = [group['fraction'] for group in subgroups]
    if per_atlas:
        ordered = [
            gid for dataset in scope for gid in group_query.pooled_neighbor_order(
                [[(gid, d) for gid, d in batch if hits[gid]['dataset_id'] == dataset] for batch in batches],
                fractions, k,
            )
        ]
        ordered.sort(key=lambda gid: (hits[gid]['distance'], gid))
    else:
        ordered = group_query.pooled_neighbor_order(batches, fractions, k)
    neighbors = [
        dict(hits[gid], rank=rank, matched_query_count=matched[gid],
             mean_matched_distance=float(np.mean(distances[gid])), query_support_fraction=matched[gid] / len(subgroups))
        for rank, gid in enumerate(ordered, 1)
    ]
    query = dict(first['query'], mode='robust_groups', input_id='All groups',
                 n_selected_cells=count, n_query_cells=len(subgroups), grouping=result.get('grouping'),
                 member_cell_ids=[cell for group in subgroups for cell in group['member_cell_ids']])
    query.pop('group_id', None)
    query.pop('input_vector', None)
    evidence = r.build_evidence(neighbors, query, baseline, scope, reference_n, {
        'short_queries': sum(not item['n_neighbors'] for item in per_query),
        'shared_reference_basis': first['evidence']['shared_reference_basis'],
        'reference_batch_correction': bool(first['provenance'].get('query_batch_alignment', {}).get('applied_batches')),
    }, per_query, k * len(scope) if per_atlas else k)
    return dict(first, title='All groups', query=query, neighbors=neighbors,
                subgroups=subgroups, evidence=evidence, summary=ann._summarize(neighbors, query))


def report(job_id,index):
    result=_result(job_id)
    if index == -1 and (result.get('n_groups') is not None or result['options'].get('query_source') == 'custom_umap'):
        return _grouped_file_report(result)
    item=result['reports'].get(str(index))
    if item is None:raise QueryError('This query row has no retrieval report.',404)
    return item

