#!/usr/bin/env python3
"""Biological preservation and conditional atlas mixing before pointer activation."""
import json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'backend'))
from app import ann_service as ann,retrieval as r,representation as rep
from evaluate_unified_reference import lineage,describe

def broad(label):
    value=str(label).lower()
    immune=lineage(value)
    if immune:return immune
    if 'oligodendrocyte precursor' in value or 'committed oligodendrocyte' in value or value=='opc':return 'OPC'
    if 'oligodendro' in value:return 'oligodendrocyte'
    if 'astro' in value:return 'astrocyte'
    if any(s in value for s in ['neuron','excitatory','inhibitory']):return 'neuron'
    if 'endothelial' in value:return 'endothelial'
    if 'fibroblast' in value:return 'fibroblast'
    if 'cardiomyocyte' in value:return 'cardiomyocyte'
    if 'pericyte' in value:return 'pericyte'
    if 'smooth muscle' in value:return 'smooth muscle'
    if 'epithelial' in value:return 'epithelial'
    return None

def main():
    out=ROOT/'data/ann/unified-rna-harmony-v2';source=json.loads((out/'source-pointer.json').read_text())
    ann.UNION_POINTER=out/'source-pointer.json';ann.init_ann();st=ann._ensure_state();ann._open_arrays(st)
    model=rep.load_model(str(out/'model'),(out/'model/metadata.json').stat().st_mtime_ns)
    meta=model['metadata'];ids=meta['training_ids'];old=[];new=[];labels=[];batches=[]
    for did,local in ids.items():
        ds=st.datasets[did];local=np.array(local);old.append(st.Z[ds.global_start+local]);new.append(np.load(out/'shards'/did/'Z.npy',mmap_mode='r')[local])
        labels.extend(broad(ann._cell_type(ds,int(i))) or 'unmapped' for i in local);batches.extend([did]*len(local))
    old=np.concatenate(old);new=np.concatenate(new);labels=np.array(labels);batches=np.array(batches)
    # Identical query cells / reference counts in the two spaces. Labels are evaluation only.
    query=np.random.default_rng(20261025).choice(len(old),1000,replace=False)
    query=query[labels[query]!='unmapped'];mix={}
    for name,z in [('baseline_pca',old),('harmony',new)]:
        with threadpool_limits(limits=8):
            distances=np.sum(z[query]**2,axis=1)[:,None]+np.sum(z**2,axis=1)[None,:]-2*z[query]@z.T
        distances[np.arange(len(query)),query]=np.inf
        nn=np.argpartition(distances,30,axis=1)[:,:30]
        purity=float(np.mean(labels[nn]==labels[query,None]))
        observed=[];expected=[]
        for i,q in enumerate(query):
            same=labels[nn[i]]==labels[q]
            if same.any():
                observed.append(float(np.mean(batches[nn[i]][same]!=batches[q])))
                expected.append(float(np.mean(batches[labels==labels[q]]!=batches[q])))
        mix[name]={'broad_lineage_neighbor_purity':purity,'cross_atlas_fraction_among_same_lineage_neighbors':float(np.mean(observed)),
            'balanced_reference_expected_cross_atlas_fraction':float(np.mean(expected)),'queries':len(query)}
        del distances
    # Full mapped library and exact cross-study neighbors; Immune was excluded from both fits.
    print('Reference biology:',json.dumps(mix),flush=True)
    st.Z=np.concatenate([np.load(out/'shards'/did/'Z.npy',mmap_mode='r') for did in st.datasets])
    ds=st.datasets['immune'];rng=np.random.default_rng(20261025);holdout=[]
    for code,name in enumerate(ds.label_names):
        if lineage(name):
            candidates=np.flatnonzero(ds.labels==code);holdout.extend(rng.choice(candidates,min(3,len(candidates)),replace=False).tolist())
    holdout=sorted(holdout);mask=np.ones(st.n_total,dtype=bool);mask[ds.global_start:ds.global_end]=False
    with threadpool_limits(limits=8):knn=r._exact_filtered_knn(st,st.Z[ds.global_start+np.array(holdout)],mask,30)
    rows=[]
    for local,neighbors in zip(holdout,knn):
        row={'local_id':local,'source_label':ann._cell_type(ds,local),**describe(st,neighbors)}
        row['expected_lineage']=lineage(row['source_label']);rows.append(row)
    accuracy=float(np.mean([row['expected_lineage']==row['leading_lineage'] for row in rows]))
    macro=float(balanced_accuracy_score([row['expected_lineage'] for row in rows],[row['leading_lineage'] or 'unmapped' for row in rows]))
    result={'model_id':meta['model_id'],'reference_mixing':mix,'holdout':{'dataset':'immune','n_queries':len(rows),'coarse_lineage_agreement':accuracy,'macro_recall':macro,'rows':rows},
        'biology_gate':{'passed':accuracy>=.90 and macro>=.80 and mix['harmony']['broad_lineage_neighbor_purity']>=mix['baseline_pca']['broad_lineage_neighbor_purity']-.03,
            'min_holdout_agreement':.90,'min_holdout_macro_recall':.80,'max_reference_purity_drop':.03},
        'limitations':['Small label-based evaluation; not independent annotation truth.','Disease-state preservation, donor-level generalization and fine cell-type benchmarks remain to be evaluated.','Global mixing is not a target: unrelated organs should remain distinct.']}
    (out/'biology-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='holdout'}),flush=True)
    print('Immune holdout',accuracy,macro,flush=True)
if __name__=='__main__':main()
