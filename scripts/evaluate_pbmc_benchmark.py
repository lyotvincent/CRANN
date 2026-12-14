#!/usr/bin/env python3
"""Measure the deployed scoped ANN path against exact reference neighbors."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'backend'))
from app import ann_service as ann,retrieval as r
ann.init_ann();st=ann._ensure_state();ann._open_arrays(st)
root=ROOT/'data/benchmarks/pbmc-transfer';report=json.loads((root/'report.json').read_text());ref=st.datasets['pbmc3k-benchmark'];query=st.datasets['pbmc68k-benchmark']
reference=np.zeros(st.n_total,dtype=bool);reference[ref.global_start:ref.global_end]=True
Zq=np.array(st.Z[query.global_start:query.global_end]);Zr=np.array(st.Z[ref.global_start:ref.global_end]);batches,diagnostics=r._knn(st,Zq,reference,15,256,[])
assert all(len(b)==15 and all(ref.global_start<=id<ref.global_end for id,d in b) for b in batches)
truth=np.array([ann._cell_type(query,i) for i in range(query.n)]);ref_labels=np.array([ann._cell_type(ref,i) for i in range(ref.n)])
predictions=[str(pd.Series(ref_labels[[id-ref.global_start for id,d in batch]]).value_counts().index[0]) for batch in batches]
exact=[np.argsort(np.sum((Zr-q)**2,axis=1))[:15]+ref.global_start for q in Zq]
recall=np.mean([len({id for id,d in a}&set(b))/15 for a,b in zip(batches,exact)]);supported=np.isin(truth,ref_labels);classes=sorted(set(truth)|set(predictions))
metrics=report['metrics'];metrics.update(accuracy_all=float(accuracy_score(truth,predictions)),accuracy_supported_types=float(accuracy_score(truth[supported],np.asarray(predictions)[supported])),macro_recall_all=float(balanced_accuracy_score(truth,predictions)),ann_recall_at_15=float(recall),per_type=[{'label':label,'queries':int((truth==label).sum()),'reference_cells':int((ref_labels==label).sum()),'recall':float(np.mean(np.asarray(predictions)[truth==label]==label))} for label in sorted(set(truth))],confusion={'labels':classes,'counts':confusion_matrix(truth,predictions,labels=classes).tolist()},production_search=diagnostics)
(root/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));pd.DataFrame({'query_local_id':np.arange(query.n),'evaluation_label':truth,'predicted_label':predictions,'nearest_distance':[b[0][1] for b in batches]}).to_csv(root/'predictions.csv',index=False)
print(json.dumps({k:metrics[k] for k in ['accuracy_all','macro_recall_all','ann_recall_at_15','production_search']}))
