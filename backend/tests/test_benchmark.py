import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import hnswlib
from app import retrieval as r
class BenchmarkContracts(unittest.TestCase):
 def test_scoped_index_global_ids_and_reference_filter(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);path=root/'group.index';idx=hnswlib.Index(space='l2',dim=2);idx.init_index(max_elements=4,M=8,ef_construction=50);idx.add_items(np.array([[0,0],[1,0],[0,0],[0,1]],dtype=np.float32),np.array([3,4,5,6]));idx.save_index(str(path))
   def ds(a,b):return SimpleNamespace(global_start=a,global_end=b,search_index=path,representation_group='shared',group_cells=4)
   state=SimpleNamespace(union_dir=root,n_total=10,dim=2,datasets={'a':ds(3,5),'b':ds(5,7)})
   ref=np.zeros(10,dtype=bool);ref[3:5]=True
   with patch('hnsw_longtail.load_manifest',return_value=SimpleNamespace(index_path='missing.index')):
    batches,diag=r._knn(state,np.array([[0.,0.]],dtype=np.float32),ref,2,16,[])
   self.assertEqual([i for i,d in batches[0]],[3,4]);self.assertEqual(diag['candidate_limit'],4);self.assertEqual(diag['index_signature']['scope'],'compatible benchmark')
 def test_shared_basis_is_not_an_arbitrary_vector_claim(self):
  hits=[{'cell_type':'B','donor':None,'dataset_id':'ref'}]*5
  query={'dataset_id':'query','mode':'id','donors':[]}
  args=(hits,query,{'B':10},['ref'],10,{'short_queries':0,'shared_reference_basis':True},[],5)
  out=r.build_evidence(*args);self.assertTrue(out['alignment_validated']);self.assertTrue(any('Batch effects' in w for w in out['warnings']))
  query['mode']='vector';self.assertFalse(r.build_evidence(*args)['alignment_validated'])
if __name__=='__main__':unittest.main()
