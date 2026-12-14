#!/usr/bin/env python3
"""Install prepared PBMC datasets using a new Union version and atomic pointer switch."""
import json,sys,shutil,time
from pathlib import Path
import numpy as np
import anndata as ad
import hnswlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from export_catalog import export_one
from hnsw_longtail import ingest_shard,load_manifest
from hnsw_longtail.union.prepare import load_x_pca,write_shard
report=json.loads((ROOT/'data/benchmarks/pbmc-transfer/report.json').read_text())
ptrpath=ROOT/'data/ann/union.json';old=json.loads(ptrpath.read_text());old_union=Path(old['union_dir'])
union=ROOT/'data/ann/union_pbmc_reference_v1'
if not union.exists():
 print('Cloning existing Union to preserve the current index',flush=True);shutil.copytree(old_union,union)
shards=ROOT/'data/ann/shards';catalog=ROOT/'data/catalog';entries=[];vectors=[];global_ids=[]
for ds in report['datasets']:
 did=ds['id'];processed=ROOT/'data/processed'/f'{did}.h5ad';shard=shards/did
 if not shard.exists():
  Z,labels,names=load_x_pca(processed,'X_pca',50);write_shard(shard,did,Z,labels,names,str(processed))
 m=load_manifest(union)
 if not m.has_dataset(did):
  print('Appending',did,flush=True);ingest_shard(union,shard,dataset_id=did)
 m=load_manifest(union);d=next(d for d in m.datasets if d.dataset_id==did)
 a=ad.read_h5ad(processed);vectors.append(np.asarray(a.obsm['X_pca'],dtype=np.float32));global_ids.extend(range(d.global_start,d.global_end))
 (ROOT/'data/ann/umap').mkdir(parents=True,exist_ok=True);np.save(ROOT/'data/ann/umap'/f'{did}.npy',a.obsm['X_umap'])
 entries.append(export_one(processed,catalog,50000,0))
graph_path=ROOT/'data/ann/benchmarks/pbmc-reference-pca-v1/hnsw.index';graph_path.parent.mkdir(parents=True,exist_ok=True)
Z=np.vstack(vectors);idx=hnswlib.Index(space='l2',dim=50);idx.init_index(max_elements=len(Z),M=16,ef_construction=100,random_seed=0);idx.add_items(Z,np.asarray(global_ids,dtype=np.int64),num_threads=1);idx.save_index(str(graph_path))
for ds in report['datasets']:
 meta=shards/ds['id']/'shard_meta.json';sm=json.loads(meta.read_text());sm.update(title=ds['title'],representation_group=report['representation_group'],search_index=str(graph_path),group_cells=len(Z),model_id=report['model_id']);meta.write_text(json.dumps(sm,indent=2))
indexpath=catalog/'index.json';old_entries=json.loads(indexpath.read_text());newids={d['id'] for d in entries};merged=[d for d in old_entries if d['id'] not in newids]+entries
indexpath.with_suffix('.json.next').write_text(json.dumps(merged,indent=2,ensure_ascii=False));indexpath.with_suffix('.json.next').replace(indexpath)
titles={d['id']:d['title'] for d in old['datasets']};titles.update({d['id']:d['title'] for d in report['datasets']});m=load_manifest(union)
payload={'union_dir':str(union),'dim':m.dim,'rep':'X_pca','n_total':m.n_total,'datasets':[{'id':d.dataset_id,'title':titles.get(d.dataset_id,d.dataset_id),'n':d.n,'global_start':d.global_start,'global_end':d.global_end,'shard_dir':str(shards/d.dataset_id)} for d in m.datasets]}
backup=ROOT/'work/backups/pbmc-data-before';backup.mkdir(parents=True,exist_ok=True)
if not (backup/'union.json').exists():(backup/'union.json').write_text(json.dumps(old,indent=2));(backup/'catalog-index.json').write_text(json.dumps(old_entries,indent=2))
ptrpath.with_suffix('.json.next').write_text(json.dumps(payload,indent=2));ptrpath.with_suffix('.json.next').replace(ptrpath)
print('Installed',len(newids),'datasets; Union',m.n_total,'cells; original index retained at',old_union,flush=True)
