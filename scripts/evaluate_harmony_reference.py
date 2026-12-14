#!/usr/bin/env python3
"""Audit a candidate against exact neighbors and whole-dataset holdout queries."""
import argparse
import hashlib
import json
import sys
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from anndata.io import sparse_dataset, read_elem
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(os.environ.get('ANN_APP_ROOT',ROOT))/'backend'))
from app import ann_service as ann, retrieval as r, representation as rep, symphony


def lineage(label):
    """Explicit coarse evaluation taxonomy, never used to train or rank."""
    value=(label or '').lower()
    if any(word in value for word in ['plasma cell','plasmablast']):return 'B/plasma'
    if any(word in value for word in ['b cell','b lymphocyte','b-cell']):return 'B/plasma'
    if any(word in value for word in ['natural killer','nk cell']):return 'NK'
    if re.search(r'\bt[- ]cell\b|\bt lymphocyte\b|\bthymocyte\b',value):return 'T'
    if any(word in value for word in ['macrophage','monocyte','microglial','myeloid','dendritic']):return 'myeloid'
    if any(word in value for word in ['mast cell','basophil']):return 'mast/basophil'
    if any(word in value for word in ['neutrophil','eosinophil','granulocyte']):return 'granulocyte'
    if any(word in value for word in ['platelet','megakaryo']):return 'platelet'
    if 'erythro' in value:return 'erythroid'
    return None


def describe(st,batch):
    types=Counter();datasets=Counter();classes=Counter()
    for gid,distance in batch:
        ds=next(d for d in st.datasets.values() if d.global_start<=gid<d.global_end)
        label=ann._cell_type(ds,gid-ds.global_start)
        types[label or 'Unannotated']+=1;datasets[ds.id]+=1
        broad=lineage(label)
        classes[broad or ('Other/unmapped' if r.clean(label) else 'Unannotated')]+=1
    return {'types':dict(types),'datasets':dict(datasets),'leading_lineage':classes.most_common(1)[0][0] if classes else None}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--candidate',type=Path,default=ROOT/'data/ann/unified-rna-harmony-v2/candidate-pointer.json')
    args=parser.parse_args();started=time.time();pointer=json.loads(args.candidate.read_text())
    folder=Path(pointer['model_dir']);model=rep.load_model(str(folder),(folder/'metadata.json').stat().st_mtime_ns)
    original=json.loads((args.candidate.parent/'source-pointer.json').read_text())
    source_shards={item['id']:Path(item['shard_dir']) for item in original['datasets']}
    atlas_mapping=json.loads((folder/'atlas-mapping.json').read_text())
    coefficient_path=folder/'atlas-mapping.npz'
    assert hashlib.sha256(coefficient_path.read_bytes()).hexdigest()==atlas_mapping['sha256']
    beta=np.load(coefficient_path)['beta']
    anchor_ids=model['metadata']['training_ids']
    anchor_z=np.fromfile(folder/'training-harmony.bin',dtype='<f8').reshape(-1,pointer['dim'])
    anchor_lookup={};offset=0
    for did,local_ids in anchor_ids.items():
        anchor_lookup[did]={int(local):anchor_z[offset+i] for i,local in enumerate(local_ids)}
        offset+=len(local_ids)
    with patch.object(ann,'UNION_POINTER',args.candidate):
        ann.init_ann();st=ann._ensure_state();ann._open_arrays(st)
        integrity=[]
        for ds in st.datasets.values():
            vectors=np.load(ds.shard_dir/'Z.npy',mmap_mode='r')
            assert vectors.shape==(ds.n,st.dim)
            assert ds.model_id==pointer['model_id']
            invalid=0
            for start in range(0,ds.n,131072):invalid+=int((~np.isfinite(vectors[start:start+131072]).all(axis=1)).sum())
            ids=np.unique(np.linspace(0,ds.n-1,5,dtype=int))
            with h5py.File(ds.processed_path,'r') as file:
                var=read_elem(file['var']);source=sparse_dataset(file['X']) if isinstance(file['X'],h5py.Group) else file['X']
                projected,valid,_,diag=rep.project(source[ids],var,'log1p_total_1e4',model,apply_mapping=False)
            base=np.load(source_shards[ds.id]/'Z.npy',mmap_mode='r')
            base_error=float(np.max(np.abs(projected-base[ids])))
            assert base_error<1e-3
            projected=symphony.apply_coefficients(projected,np.full(len(ids),ds.id),model['arrays'],beta,atlas_mapping['levels'])
            for j,local in enumerate(ids):
                if int(local) in anchor_lookup.get(ds.id,{}):projected[j]=anchor_lookup[ds.id][int(local)]
            delta=float(np.max(np.abs(projected-vectors[ids])))
            assert valid.all() and delta<1e-3 and invalid==0
            assert np.array_equal(st.Z[ds.global_start+ids],vectors[ids])
            integrity.append({'id':ds.id,'cells':ds.n,'invalid_vectors':invalid,'projection_max_abs_error':delta,'gene_coverage':diag['gene_coverage']})
            print('Integrity',integrity[-1],flush=True)
        # Hold out the complete Immune Atlas from PCA fitting. Query its usable
        # annotated immune classes; source atlas is entirely excluded as reference.
        ds=st.datasets['immune'];rng=np.random.default_rng(20261025);ids=[]
        for code,name in enumerate(ds.label_names):
            if lineage(name):
                candidates=np.flatnonzero(ds.labels==code)
                ids.extend(rng.choice(candidates,min(3,len(candidates)),replace=False).tolist())
        ids=sorted(ids)
        reference=np.ones(st.n_total,dtype=bool);reference[ds.global_start:ds.global_end]=False
        batches,diagnostics=r._knn(st,st.Z[ds.global_start+np.array(ids)],reference,30,512,[])
        rows=[]
        for local,batch in zip(ids,batches):
            row={'local_id':local,'source_label':ann._cell_type(ds,local),**describe(st,batch)}
            row['expected_lineage']=lineage(row['source_label']);row['lineage_agrees']=row['expected_lineage']==row['leading_lineage'];rows.append(row)
        supported=[row for row in rows if row['leading_lineage'] is not None]
        agreement=float(np.mean([row['lineage_agrees'] for row in rows]))
        macro=float(balanced_accuracy_score([row['expected_lineage'] for row in rows],[row['leading_lineage'] or 'Unannotated' for row in rows]))
        # Exact comparison covers both within-atlas and cross-atlas scopes.
        recall_rows=[]
        for did,locals_,cross in [('sea-ad',[337,688590],False),('lung',[285009,284702],False),('immune',ids[:4],True)]:
            source=st.datasets[did];mask=np.zeros(st.n_total,dtype=bool)
            if cross:mask[:]=True;mask[source.global_start:source.global_end]=False
            else:mask[source.global_start:source.global_end]=True;mask[source.global_start+np.array(locals_)]=False
            query=st.Z[source.global_start+np.array(locals_)]
            approx,diag=r._knn(st,query,mask,30,512,[])
            with threadpool_limits(limits=8):exact=r._exact_filtered_knn(st,query,mask,30)
            for local,a,b in zip(locals_,approx,exact):
                recall_rows.append({'dataset':did,'id':local,'cross':cross,'recall_at_30':len({g for g,d in a}&{g for g,d in b})/30,
                    'search_method':diag['search_method'],'fallback_queries_in_batch':diag['filtered_exact_fallback_queries']})
        filtered_recall=float(np.mean([row['recall_at_30'] for row in recall_rows]))
        # Separately measure the ANN graph itself, without exact completion.
        query_gids=np.array([st.datasets[row['dataset']].global_start+row['id'] for row in recall_rows])
        mask=np.ones(st.n_total,dtype=bool);mask[query_gids]=False
        r._cached_index.set_ef(512)
        labels,_=r._cached_index.knn_query(np.ascontiguousarray(st.Z[query_gids]),k=30+len(query_gids),num_threads=1)
        with threadpool_limits(limits=8):raw_exact=r._exact_filtered_knn(st,st.Z[query_gids],mask,30)
        pure_checks=[]
        for gid,found,exact in zip(query_gids,labels,raw_exact):
            approximate=[int(g) for g in found if mask[int(g)]][:30]
            pure_checks.append({'query_global_id':int(gid),'recall_at_30':len(set(approximate)&{g for g,d in exact})/30})
        recall=float(np.mean([row['recall_at_30'] for row in pure_checks]))
        # Concrete prior failure: SEA-AD microglia against all other atlases.
        source=st.datasets['sea-ad'];mask=np.ones(st.n_total,dtype=bool);mask[source.global_start:source.global_end]=False
        example,_=r._knn(st,st.Z[[source.global_start+337]],mask,30,512,[])
        result={'model_id':pointer['model_id'],'candidate_pointer_sha256':hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
            'n_cells':st.n_total,'n_datasets':len(st.datasets),'integrity':integrity,'ann_recall_at_30':recall,'ann_exact_checks':pure_checks,
            'filtered_retrieval_recall_at_30':filtered_recall,'filtered_exact_checks':recall_rows,
            'holdout':{'dataset':'immune','excluded_from_model_training':True,'k':30,'n_queries':len(rows),
                'coarse_lineage_agreement':agreement,'coarse_lineage_macro_recall':macro,'rows':rows,'diagnostics':diagnostics,
                'interpretation':'Small stratified label-based evaluation at broad immune lineage level; not fine-type accuracy or independent annotation truth.'},
            'sea_ad_337_cross':describe(st,example[0]),'index_signature':{'size':(st.union_dir/'hnsw.index').stat().st_size,'mtime_ns':str((st.union_dir/'hnsw.index').stat().st_mtime_ns)},
            'batch_correction':True,'official_R_parity_max_abs_error':model['metadata']['symphony']['official_R_max_abs_error'],'elapsed_seconds':time.time()-started,
            'gate':{'all_vectors_finite':True,'projection_reproducible':True,'min_ann_recall':.95,
                'passed':recall>=.95 and filtered_recall>=.95 and agreement>=.90 and macro>=.80 and model['metadata']['symphony']['official_R_max_abs_error']<1e-4,
                'min_holdout_coarse_lineage_agreement':.90,'min_holdout_coarse_lineage_macro_recall':.80},
            'limitations':['Harmony integration and Symphony mapping reduce estimated batch effects; neither guarantees removal of all technical variation or preservation of disease effects.',
                'Immune holdout checks broad lineages only; multi-tissue fine-type and disease-preservation validation remain necessary.',
                'Synthetic and reduced 764-gene benchmarks remain archived outside the production model.']}
        biology=json.loads((args.candidate.parent/'biology-validation.json').read_text())
        assert biology['model_id']==pointer['model_id']
        result['biological_validation']=biology
        result['gate']['passed']=result['gate']['passed'] and biology['biology_gate']['passed']
        output=args.candidate.parent/'validation.json';output.write_text(json.dumps(result,indent=2))
        print(json.dumps({key:result[key] for key in ['model_id','n_cells','ann_recall_at_30','gate','sea_ad_337_cross']}),flush=True)
        print('Holdout',len(rows),'agreement',agreement,'macro',macro,flush=True)


if __name__=='__main__':main()
