#!/usr/bin/env python3
"""Full-cell joint UMAP of a frozen unified index, with auditable row identity."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'backend'))
from app import ann_service as ann

def log(message):print(time.strftime('%H:%M:%S'),message,flush=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--neighbors',type=int,default=15);parser.add_argument('--epochs',type=int,default=100);parser.add_argument('--threads',type=int,default=32)
    parser.add_argument('--output',type=Path,default=None)
    parser.add_argument('--knn-only', action='store_true', help='Build and checkpoint the neighbor graph without running layout optimization.')
    args=parser.parse_args();payload=(ROOT/'data/ann/union.json').read_bytes();pointer=json.loads(payload)
    output=args.output or (Path(pointer['model_dir']).parent/'all-cells-umap');output.mkdir(exist_ok=True)
    snapshot=output/'source-pointer.json'
    if snapshot.exists() and snapshot.read_bytes()!=payload:raise RuntimeError('Reference changed; use a new output version.')
    snapshot.write_bytes(payload);ann.UNION_POINTER=snapshot;ann.init_ann();st=ann._ensure_state();ann._open_arrays(st)
    n=st.n_total;k=args.neighbors;index_file=Path(pointer['union_dir'])/'hnsw.index'
    config={'model_id':pointer['model_id'],'n_cells':n,'n_atlases':len(st.datasets),'dimension':st.dim,'n_neighbors':k,'n_epochs':args.epochs,
        'min_dist':.3,'metric':'euclidean','knn_method':'active HNSW index, ef=96; stored squared distances square-rooted',
        'layout_method':'all cells optimized jointly, no subsampling or landmark transform','initialization':'first two integrated coordinates; scaled by UMAP',
        'parallel':True,'seed_note':'NumPy seed 20261025; parallel UMAP layout is not bitwise deterministic','threads':args.threads,
        'index_signature':{'size':index_file.stat().st_size,'mtime_ns':str(index_file.stat().st_mtime_ns)}}
    conf=output/'config.json'
    if conf.exists() and json.loads(conf.read_text())!=config:raise RuntimeError('Existing UMAP configuration differs.')
    conf.write_text(json.dumps(config,indent=2));log(f'Full-cell UMAP: {n:,} cells; {st.dim} dimensions')
    inds_path=output/'knn-indices.npy';dist_path=output/'knn-distances.npy';checkpoint=output/'knn-checkpoint.json'
    if not checkpoint.exists():
        inds=np.lib.format.open_memmap(inds_path,mode='w+',dtype=np.int32,shape=(n,k));dist=np.lib.format.open_memmap(dist_path,mode='w+',dtype=np.float32,shape=(n,k));start=0
    else:
        start=json.loads(checkpoint.read_text())['rows'];inds=np.load(inds_path,mmap_mode='r+');dist=np.load(dist_path,mmap_mode='r+')
    if start<n:
        import hnswlib
        graph=hnswlib.Index(space='l2',dim=st.dim);graph.load_index(str(index_file));graph.set_ef(96);graph.set_num_threads(args.threads)
        for lo in range(start,n,50000):
            hi=min(n,lo+50000);self_ids=np.arange(lo,hi,dtype=np.int64)
            found,squared=graph.knn_query(np.ascontiguousarray(st.Z[lo:hi]),k=k,num_threads=args.threads)
            # UMAP expects self at column zero. Remove self wherever HNSW placed it,
            # then retain the closest k-1 nonself neighbors (duplicates may tie).
            order=np.argsort(found==self_ids[:,None],axis=1,kind='stable')[:,:k-1]
            inds[lo:hi,0]=self_ids;dist[lo:hi,0]=0
            inds[lo:hi,1:]=np.take_along_axis(found,order,axis=1)
            dist[lo:hi,1:]=np.sqrt(np.maximum(0,np.take_along_axis(squared,order,axis=1)))
            if hi%250000==0 or hi==n:
                inds.flush();dist.flush();checkpoint.write_text(json.dumps({'rows':hi}));log(f'Neighbors {hi:,}/{n:,}')
        del graph
    if args.knn_only:
        log(f'Neighbor graph ready: {n:,} rows')
        return
    coords_path=output/'coordinates.npy'
    if not coords_path.exists():
        import umap,numba
        numba.set_num_threads(args.threads);np.random.seed(20261025)
        log('Optimize joint full-cell UMAP layout')
        mapper=umap.UMAP(n_neighbors=k,n_components=2,min_dist=.3,n_epochs=args.epochs,metric='euclidean',init=np.array(st.Z[:,:2]),
            n_jobs=args.threads,random_state=None,low_memory=True,verbose=True,force_approximation_algorithm=True,
            precomputed_knn=(inds,dist,None))
        embedding=mapper.fit_transform(st.Z)
        if embedding.shape!=(n,2) or not np.isfinite(embedding).all():raise RuntimeError('Invalid UMAP output.')
        np.save(coords_path,embedding.astype(np.float32));log('Complete embedding saved')
    coords=np.load(coords_path,mmap_mode='r');assert coords.shape==(n,2) and np.isfinite(coords).all()
    aliases=json.loads((ROOT/'frontend/src/cellTypeAliases.json').read_text());spellings={};names=[];codes=np.empty(n,dtype=np.int32);atlas_codes=np.empty(n,dtype=np.int16)
    missing={'','nan','none','null','na','n/a','unknown','unannotated','not reported'};lookup={};atlases=[]
    for number,(did,ds) in enumerate(st.datasets.items()):
        remap=[]
        for value in ds.label_names:
            name=' '.join(str(value).split());key=name.lower();label='Unannotated' if key in missing else aliases.get(key,spellings.get(key,name));spellings[key]=label
            if label not in lookup:lookup[label]=len(names);names.append(label)
            remap.append(lookup[label])
        local=np.asarray(ds.labels);assert len(local)==ds.n and (local>=0).all() and (local<len(remap)).all()
        codes[ds.global_start:ds.global_end]=np.asarray(remap,dtype=np.int32)[local];atlas_codes[ds.global_start:ds.global_end]=number
        atlases.append({'id':did,'title':ds.title,'n_cells':ds.n,'global_start':ds.global_start,'global_end':ds.global_end})
    np.save(output/'cell-type-codes.npy',codes);np.save(output/'atlas-codes.npy',atlas_codes)
    (output/'cell-types.json').write_text(json.dumps(names,indent=2));(output/'atlases.json').write_text(json.dumps(atlases,indent=2))
    summary={**config,'cell_types':len(names),'finite_rows':int(np.isfinite(coords).all(axis=1).sum()),'coordinates_sha256':hashlib.sha256(coords_path.read_bytes()).hexdigest(),
        'global_id_rule':'coordinates[row] corresponds to unchanged Union global ID row; use atlas offsets for local ID','umap_version':__import__('umap').__version__}
    (output/'summary.json').write_text(json.dumps(summary,indent=2));log(f'Validated: {n:,} cells, {len(names)} cell types. Output {output}')
if __name__=='__main__':main()
