#!/usr/bin/env python3
"""Prepare an auditable, reference-only PCA cross-dataset PBMC benchmark."""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits
import umap
ROOT=Path(__file__).resolve().parents[1]
GROUP='pbmc-reference-pca-v1'
IDS=['pbmc3k-benchmark','pbmc68k-benchmark']
TITLES=['PBMC 3k · annotated reference (Scanpy)','PBMC 68k · 700-cell query subset (Scanpy)']
SOURCES=['https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad','https://scanpy.scverse.org/en/stable/generated/scanpy.datasets.pbmc68k_reduced.html']
MAP={'CD4 T cells':'CD4 T','CD8 T cells':'CD8 T','B cells':'B','NK cells':'NK','CD14+ Monocytes':'Monocyte','FCGR3A+ Monocytes':'Monocyte','Dendritic cells':'Dendritic','Megakaryocytes':'Platelet','CD14+ Monocyte':'Monocyte','CD19+ B':'B','CD4+/CD25 T Reg':'CD4 T','CD8+ Cytotoxic T':'CD8 T','CD8+/CD45RA+ Naive Cytotoxic':'CD8 T','CD56+ NK':'NK','CD4+/CD45RO+ Memory':'CD4 T','CD34+':'Progenitor','CD4+/CD45RA+/CD25- Naive T':'CD4 T','Dendritic':'Dendritic'}
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);args=p.parse_args();root=args.root
 out=root/'data/benchmarks/pbmc-transfer';out.mkdir(parents=True,exist_ok=True)
 inputs=[out/'raw/pbmc3k_processed.h5ad',out/'raw/pbmc68k_reduced.h5ad']
 original=[ad.read_h5ad(path) for path in inputs]
 raw=[a.raw.to_adata() for a in original]
 genes=raw[0].var_names.intersection(raw[1].var_names)
 assert len(genes)>50 and genes.is_unique
 matrices=[]
 for a in raw:
  x=a[:,genes].X
  x=x.toarray() if sparse.issparse(x) else np.asarray(x)
  assert np.isfinite(x).all() and x.min()>=0
  # Both sources retain pre-regression natural log1p expression in .raw.
  # Relative abundance is recovered; no raw UMI-count claim is made.
  abundance=np.expm1(x.astype(np.float64));total=abundance.sum(axis=1,keepdims=True)
  assert (total>0).all()
  matrices.append(np.log1p(abundance/total*1e4).astype(np.float32))
 mean=matrices[0].mean(axis=0);scale=matrices[0].std(axis=0,ddof=1);scale=np.where(scale>1e-6,scale,1.)
 standardized=[np.clip((x-mean)/scale,-10,10) for x in matrices]
 with threadpool_limits(limits=8):
  model=PCA(n_components=50,svd_solver='randomized',random_state=0).fit(standardized[0])
  vectors=[model.transform(x).astype(np.float32) for x in standardized]
 model_id=hashlib.sha256(np.ascontiguousarray(model.components_).tobytes()+','.join(genes).encode()).hexdigest()[:24]
 np.savez_compressed(out/'reference_model.npz',genes=np.asarray(genes,dtype=str),mean=mean,scale=scale,pca_mean=model.mean_,components=model.components_,variance_ratio=model.explained_variance_ratio_)
 print('Shared panel',len(genes),'model',model_id,flush=True)
 mapper=umap.UMAP(n_neighbors=15,min_dist=.3,random_state=0,n_jobs=1).fit(vectors[0]);embedding=[mapper.embedding_,mapper.transform(vectors[1])]
 datasets=[];labels=[]
 for i,a in enumerate(original):
  original_labels=a.obs['louvain' if i==0 else 'bulk_labels'].astype(str)
  if not set(original_labels)<=set(MAP):raise RuntimeError(f'Unmapped annotations: {set(original_labels)-set(MAP)}')
  harmonized=original_labels.map(MAP);labels.append(harmonized.to_numpy())
  obs=pd.DataFrame({'cell_type':pd.Categorical(harmonized.to_numpy()),'original_cell_type':original_labels.to_numpy(),'original_cell_id':a.obs_names.astype(str),'tissue':'blood','assay':'10x Chromium','organism':'Homo sapiens','study':IDS[i]},index=[f'{IDS[i]}:{id}' for id in a.obs_names])
  var=pd.DataFrame({'feature_name':genes.astype(str),'highly_variable':True},index=genes)
  x=ad.AnnData(sparse.csr_matrix(matrices[i]),obs=obs,var=var)
  x.obsm['X_pca']=vectors[i];x.obsm['X_umap']=embedding[i].astype(np.float32)
  x.uns['title']=TITLES[i];x.uns['citation']=SOURCES[i];x.uns['organism']='Homo sapiens'
  x.uns['preprocess']={'method':'shared_reference_pca','normalization':'log1p(relative abundance on common gene panel normalized to 10000)','reference_dataset':IDS[0],'representation_group':GROUP,'model_id':model_id,'label_use':'evaluation only; no label input to feature selection, PCA or index','batch_correction':False,'n_genes_out':len(genes),'n_cells_out':x.n_obs}
  path=root/'data/processed'/f'{IDS[i]}.h5ad';path.parent.mkdir(parents=True,exist_ok=True);x.write_h5ad(path,compression='gzip')
  datasets.append({'id':IDS[i],'title':TITLES[i],'cells':x.n_obs,'genes':x.n_vars,'source':SOURCES[i],'input_sha256':sha(inputs[i]),'types':harmonized.value_counts().to_dict()})
 np.savez_compressed(out/'vectors.npz',reference=vectors[0],query=vectors[1])
 # Compare all 700 query cells with reference-only neighbors. Never use query labels for retrieval.
 import hnswlib
 idx=hnswlib.Index(space='l2',dim=50);idx.init_index(max_elements=len(vectors[0]),M=16,ef_construction=100,random_seed=0);idx.add_items(vectors[0],np.arange(len(vectors[0])),num_threads=1);idx.set_ef(256)
 neighbors,distances=idx.knn_query(vectors[1],k=15,num_threads=1)
 prediction=[]
 for ids in neighbors:
  counts=pd.Series(labels[0][ids]).value_counts();prediction.append(str(counts.index[0]))
 exact=[]
 for q in vectors[1]:exact.append(np.argsort(np.sum((vectors[0]-q)**2,axis=1))[:15])
 recall=float(np.mean([len(set(a)&set(b))/15 for a,b in zip(neighbors,exact)]))
 truth=labels[1];known=np.isin(truth,np.unique(labels[0]));classes=sorted(set(truth)|set(prediction))
 per_type=[{'label':label,'queries':int((truth==label).sum()),'reference_cells':int((labels[0]==label).sum()),'recall':float(np.mean(np.asarray(prediction)[truth==label]==label))} for label in sorted(set(truth))]
 metrics={'query_dataset':IDS[1],'reference_dataset':IDS[0],'queries':len(truth),'k':15,'accuracy_all':float(accuracy_score(truth,prediction)),'accuracy_supported_types':float(accuracy_score(truth[known],np.asarray(prediction)[known])),'macro_recall_all':float(balanced_accuracy_score(truth,prediction)),'supported_queries':int(known.sum()),'unsupported_queries':int((~known).sum()),'ann_recall_at_15':recall,'per_type':per_type,'confusion':{'labels':classes,'counts':confusion_matrix(truth,prediction,labels=classes).tolist()},'seed':0,'ef':256}
 report={'id':'pbmc-transfer','title':'PBMC cross-dataset baseline','representation_group':GROUP,'model_id':model_id,'common_genes':len(genes),'dimension':50,'model_fit_dataset':IDS[0],'datasets':datasets,'metrics':metrics,'warnings':['Compact 700-cell subsample, not the full PBMC 68k atlas.','Reference PCA uses only PBMC 3k expression; held-out query expression and labels are not used to fit PCA.','Original labels are RNA-derived and harmonized to broad types; label agreement is not an independent gold-standard annotation benchmark.','No donor metadata or disease contrast is asserted. Batch effects remain uncorrected.','Expression and marker analysis are limited to the shared gene panel, reconstructed from retained log1p expression.']}
 (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
 (out/'predictions.csv').write_text(pd.DataFrame({'query_local_id':np.arange(len(truth)),'original_label':original[1].obs.bulk_labels.astype(str).to_numpy(),'evaluation_label':truth,'predicted_label':prediction,'nearest_distance':distances[:,0]}).to_csv(index=False))
 print(json.dumps(metrics),flush=True)
if __name__=='__main__':main()
