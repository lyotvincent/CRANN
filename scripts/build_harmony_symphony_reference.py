#!/usr/bin/env python3
"""Build an isolated Harmony/Symphony reference and full ANN graph, resumably."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from app import ann_service as ann, representation as rep, symphony
from build_unified_reference import sample_ids, write, log


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'data/ann/unified-rna-harmony-v2')
    parser.add_argument('--source-pointer',type=Path,default=ROOT/'data/ann/union.json')
    parser.add_argument('--fit-dir',type=Path,default=ROOT/'work/harmony-symphony')
    parser.add_argument('--sample-per-atlas',type=int,default=10000)
    parser.add_argument('--clusters',type=int,default=100)
    parser.add_argument('--theta',type=float,default=2)
    parser.add_argument('--threads',type=int,default=32)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/'candidate-pointer.json').is_file():
        log('Candidate complete; validate before activation.');return
    snapshot=out/'source-pointer.json'
    if not snapshot.exists():shutil.copy2(args.source_pointer,snapshot)
    ann.UNION_POINTER=snapshot;ann.init_ann();st=ann._ensure_state();ann._open_arrays(st)
    source=json.loads(snapshot.read_text());base_folder=Path(source['model_dir'])
    base=rep.load_model(str(base_folder),(base_folder/'metadata.json').stat().st_mtime_ns)
    if base['metadata'].get('representation_kind')=='harmony_symphony':raise RuntimeError('Use the uncorrected unified PCA baseline as build input.')
    folder=out/'model';folder.mkdir(exist_ok=True)
    fit=args.fit_dir;fit.mkdir(parents=True,exist_ok=True)
    training_ids_path=out/'training-ids.json'
    if not (folder/'metadata.json').exists():
        ids_by_atlas={};chunks=[];metadata=[]
        for did,ds in st.datasets.items():
            if did=='immune':continue  # whole-study holdout from Harmony fitting
            ids=sample_ids(ds,args.sample_per_atlas,20261025)
            ids_by_atlas[did]=ids.tolist()
            chunks.append(np.asarray(st.Z[ds.global_start+ids],dtype=np.float64))
            metadata.extend({'dataset_id':did,'local_id':int(i),'cell_type':ann._cell_type(ds,int(i)) or 'Unannotated'} for i in ids)
        z=np.concatenate(chunks)
        write(training_ids_path,ids_by_atlas)
        pd.DataFrame(metadata).to_csv(fit/'training.csv',index=False)
        z.tofile(fit/'training-pca.bin')
        config={'dimension':st.dim,'seed':20261025,'theta':args.theta,'sigma':.1,'clusters':args.clusters,'sample_per_atlas':args.sample_per_atlas,'source_model_id':source['model_id']}
        if (fit/'fit-summary.json').exists():
            if json.loads((fit/'config.json').read_text())!=config:raise RuntimeError('Harmony fit configuration changed; use a fresh fit directory.')
        else:
            write(fit/'config.json',config)
            log(f'Fit Harmony reference: {z.shape}, {len(ids_by_atlas)} studies, theta={args.theta}')
            subprocess.run(['Rscript',str(ROOT/'scripts/build_harmony_reference.R'),str(fit)],check=True,
                env={**os.environ,'R_LIBS_USER':str(ROOT/'work/harmony-symphony/R-library'),'OPENBLAS_NUM_THREADS':'8','OMP_NUM_THREADS':'8'})
        summary=json.loads((fit/'fit-summary.json').read_text());k=summary['clusters'];d=st.dim
        arrays=dict(base['arrays'])
        arrays.update(symphony_centroids=np.fromfile(fit/'centroids.bin',dtype='<f8').reshape(k,d),
            symphony_n_ref=np.fromfile(fit/'n-ref.bin',dtype='<f8'),
            symphony_c_ref=np.fromfile(fit/'c-ref.bin',dtype='<f8').reshape(k,d),symphony_sigma=np.array([.1]))
        expected=np.fromfile(fit/'parity-mapped.bin',dtype='<f8').reshape(-1,d)
        labels=np.array(['query_a' if i%2==0 else 'query_b' for i in range(len(expected))])
        mapped,_=symphony.map_query(z[:len(expected)],arrays,labels)
        error=float(np.max(np.abs(mapped-expected)))
        if error>1e-4:raise RuntimeError(f'Python/official R Symphony parity failed: {error}')
        np.savez_compressed(folder/'projection.npz',**arrays)
        checksum=hashlib.sha256((folder/'projection.npz').read_bytes()).hexdigest()
        meta=dict(base['metadata'])
        meta.update(model_id='unified-rna-harmony-symphony-v2-'+checksum[:16],projection_sha256=checksum,
            representation_kind='harmony_symphony',batch_correction=True,
            preprocess_version=base['metadata']['preprocess_version']+'-symphony-v1',
            base_pca_model_id=base['metadata']['model_id'],base_pca_training_ids=base['metadata']['training_ids'],
            training_ids=ids_by_atlas,training_cells=len(z),harmony={**config,**summary},
            symphony={'official_R_max_abs_error':error,'ridge':1,'sigma':.1,'chunk_invariant':True},
            holdout_dataset='immune',created_at=time.time())
        write(folder/'metadata.json',meta)
        shutil.copy2(fit/'symphony-reference.rds',folder/'symphony-reference.rds')
        shutil.copy2(fit/'training-harmony.bin',folder/'training-harmony.bin')
        shutil.copy2(fit/'training.csv',folder/'training.csv')
        log(f'Official R parity passed: max error {error:.3g}; {meta["model_id"]}')
    model=rep.load_model(str(folder),(folder/'metadata.json').stat().st_mtime_ns);meta=model['metadata'];arrays=model['arrays']
    levels=sorted(st.datasets)
    def chunks():
        for did in levels:
            ds=st.datasets[did]
            for start in range(ds.global_start,ds.global_end,32768):
                block=st.Z[start:min(start+32768,ds.global_end)]
                yield block,np.full(len(block),did)
    coefficients=folder/'atlas-mapping.npz'
    if not coefficients.exists():
        log('Pass 1: fit Symphony batch coefficients using all existing cells')
        beta,counts=symphony.fit_coefficients(chunks(),arrays,levels)
        np.savez_compressed(coefficients,beta=beta,counts=counts)
        write(folder/'atlas-mapping.json',{'levels':levels,'sha256':hashlib.sha256(coefficients.read_bytes()).hexdigest(),'source_model_id':source['model_id']})
    saved=np.load(coefficients);beta=saved['beta']
    train_ids=json.loads(training_ids_path.read_text());train_z=np.fromfile(folder/'training-harmony.bin',dtype='<f8').reshape(-1,st.dim)
    train_offset=0
    for did,ds in st.datasets.items():
        shard=out/'shards'/did;shard.mkdir(parents=True,exist_ok=True)
        path=shard/'shard_meta.json'
        ntrain=len(train_ids.get(did,[]));fitted=train_z[train_offset:train_offset+ntrain];train_offset+=ntrain
        if path.exists() and json.loads(path.read_text()).get('model_id')==meta['model_id']:
            log(f'Resume mapped atlas {did}');continue
        target=np.lib.format.open_memmap(shard/'mapped.partial.npy',mode='w+',dtype=np.float32,shape=(ds.n,st.dim))
        log(f'Pass 2: map {did}, {ds.n:,} cells')
        for start in range(0,ds.n,32768):
            block=st.Z[ds.global_start+start:ds.global_start+min(start+32768,ds.n)]
            target[start:start+len(block)]=symphony.apply_coefficients(block,np.full(len(block),did),arrays,beta,levels)
        # True Harmony-fitted reference anchors retain the original fitted coordinates.
        if ntrain:target[np.array(train_ids[did])]=fitted
        target.flush();del target;(shard/'mapped.partial.npy').replace(shard/'Z.npy')
        shutil.copy2(ds.shard_dir/'labels.npy',shard/'labels.npy');shutil.copy2(ds.shard_dir/'label_names.json',shard/'label_names.json')
        write(path,{'dataset_id':did,'title':ds.title,'source':str(ds.processed_path),'n':ds.n,'dim':st.dim,'rep':'X_unified',
            'model_id':meta['model_id'],'gene_panel_id':meta['gene_panel_id'],'preprocess_version':meta['preprocess_version'],
            'representation_group':meta['model_id'],'representation_kind':'harmony_symphony','batch_correction':'Harmony reference + Symphony mapping','mapping_batch':did})
        log(f'Mapped complete {did}')
    # Allocate the full vector store once and save the graph once. Growing/re-saving
    # per atlas rewrites many GB and stalls heavily on busy shared storage.
    from hnsw_longtail import init_union,load_manifest
    from hnsw_longtail.union.manifest import DatasetEntry,save_manifest
    from hnsw_longtail.union.store import create_or_resize_Z,append_side_arrays
    from hnsw_longtail.union.build import load_index,save_index
    import hnswlib
    union=out/'union-single-write'
    if not (union/'manifest.json').exists():init_union(union,dim=st.dim,M=16,ef_construction=120,headroom=max(6000000,st.n_total+100000))
    manifest=load_manifest(union)
    index=hnswlib.Index(space='l2',dim=st.dim)
    index.init_index(max_elements=manifest.max_elements,ef_construction=120,M=16,random_seed=100)
    index.set_num_threads(args.threads)
    mm=create_or_resize_Z(union,manifest,st.n_total,copy_old=False)
    datasets=[];codes=[];locals_=[];labels=[]
    for number,(did,ds) in enumerate(st.datasets.items()):
        z=np.load(out/'shards'/did/'Z.npy',mmap_mode='r');offset=ds.global_start
        mm[offset:ds.global_end]=z
        for start in range(0,ds.n,100000):
            stop=min(ds.n,start+100000);index.add_items(z[start:stop],np.arange(offset+start,offset+stop),num_threads=args.threads)
            log(f'Graph {did} {stop:,}/{ds.n:,}')
        datasets.append(DatasetEntry(dataset_id=did,source=str(ds.processed_path),n=ds.n,global_start=offset,global_end=ds.global_end))
        codes.append(np.full(ds.n,number,dtype=np.int32));locals_.append(np.arange(ds.n,dtype=np.int64));labels.append(ds.labels)
    log('Flush complete vector store once')
    mm.flush();del mm
    log('Save complete ANN graph once')
    save_index(union,index,manifest)
    # A fresh target is used after interrupted checkpoint builds; never append twice.
    np.save(union/'dataset_ids.npy',np.concatenate(codes))
    np.save(union/'local_ids.npy',np.concatenate(locals_))
    np.save(union/'global_ids.npy',np.arange(st.n_total,dtype=np.int64))
    np.save(union/'labels.npy',np.concatenate(labels))
    manifest.datasets=datasets;manifest.n_total=manifest.next_global_id=st.n_total;save_manifest(union,manifest)
    for did in st.datasets:
        path=out/'shards'/did/'shard_meta.json';info=json.loads(path.read_text());info.update(representation_kind='harmony_symphony',search_index=str(union/'hnsw.index'),group_cells=manifest.n_total);write(path,info)
    candidate={**source,'union_dir':str(union),'model_dir':str(folder),'model_id':meta['model_id'],'preprocess_version':meta['preprocess_version'],
        'representation_kind':'harmony_symphony','batch_correction':True,
        'datasets':[{**entry,'shard_dir':str(out/'shards'/entry['id'])} for entry in source['datasets']]}
    write(out/'candidate-pointer.json',candidate);log('Candidate complete; not activated')


if __name__=='__main__':main()
