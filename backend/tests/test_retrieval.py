"""Contract tests for evidence-aware retrieval (run in the web_mvp environment)."""
import importlib.util, os, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT = Path(os.environ.get('ANN_TEST_ROOT', Path(__file__).resolve().parents[2]))
APP = Path(os.environ.get('ANN_TEST_APP_PATH', ROOT / 'backend' / 'app'))
sys.path.insert(0, str(ROOT / 'backend'))
from app import ann_service as ann
spec=importlib.util.spec_from_file_location('app.retrieval',APP / 'retrieval.py')
r=importlib.util.module_from_spec(spec);sys.modules['app.retrieval']=r;spec.loader.exec_module(r)
import app
app.retrieval=r
class RetrievalContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);(root/'hnsw.index').write_bytes(b'test')
        self.ds=SimpleNamespace(id='a',title='Atlas A',n=10,global_start=0,global_end=10,labels=np.array([0]*5+[1]*5),label_names=['A','B'])
        self.st=SimpleNamespace(datasets={'a':self.ds},n_total=10,union_dir=root,Z=np.arange(20,dtype=np.float32).reshape(10,2),dim=2,rep='X_pca')
        self.frame=pd.DataFrame({'donor':['d1','d2','d3','d1','d2','d3','d1','d2','d3','d4'],'disease':['dementia']*3+['normal']*7,'tissue':['brain']*10})
        self.patchers=[patch.object(ann,'_ensure_state',return_value=self.st),patch.object(ann,'_open_arrays'),patch.object(r,'obs_for',return_value=self.frame),patch.object(ann,'_summarize',return_value={}),patch.object(ann,'_attach_viz',return_value={'umap':[],'local':[],'has_umap':False}),patch.object(ann,'_ensure_umap',return_value=None),patch.object(r,'cell_profile',side_effect=lambda did,i:{'id':i,'local_id':i,'global_id':i,'dataset_id':did,'cell_type':'A' if i<5 else 'B', 'donor':self.frame.donor.iloc[i]})]
        for p in self.patchers:p.start();self.addCleanup(p.stop)
    def test_donor_balanced_reproducible_sampling(self):
        a=r._sample_ids(self.ds,list(range(10)),4,7)
        self.assertEqual(a,r._sample_ids(self.ds,list(range(10)),4,7))
        self.assertEqual(len(set(self.frame.donor.iloc[a])),4)
    def test_unified_search_rejects_wrong_vector_or_reference_model(self):
        self.st.rep='X_unified';self.ds.model_id='v1'
        with patch.object(r.representation,'active_model',return_value={'metadata':{'model_id':'v1'}}):
            with self.assertRaisesRegex(ann.AnnError,'model_id'):
                r.retrieve(dataset_id='a',vector=[0.,0.],model_id='v2',k=3)
            self.ds.model_id='v2'
            with self.assertRaisesRegex(ann.AnnError,'versions disagree'):
                r.retrieve(dataset_id='a',query_id=0,k=3)
    def test_external_vector_needs_no_source_and_excludes_no_reference_cell(self):
        self.st.rep = 'X_unified'; self.ds.model_id = 'v1'; self.ds.representation_group = 'v1'
        with patch.object(r.representation, 'active_model', return_value={'metadata': {'model_id': 'v1'}}), patch.object(r, '_knn', return_value=([[(0, .125), (1, .25)]], {'short_queries': 0, 'effective_ef': 64})) as knn:
            for scope in ['all', 'custom']:
                out = r.retrieve(vector=[.25, .75], model_id='v1', reference_scope=scope, filter_dataset_ids=['a'], k=2)
                self.assertIsNone(out['query']['dataset_id'])
                self.assertEqual(out['filter_dataset_ids'], ['a'])
                self.assertTrue(knn.call_args.args[2].all())
                self.assertFalse(out['provenance']['query_cells_excluded'])
                self.assertTrue(out['evidence']['shared_reference_basis'])
                self.assertFalse(out['evidence']['alignment_validated'])
                self.assertFalse(any('Independent PCA' in warning for warning in out['evidence']['warnings']))
        with self.assertRaises(ann.AnnError):
            r.retrieve(vector=[.25, .75], reference_scope='within', k=2)

    def test_robust_selection_uses_all_cells_without_sampling_and_excludes_all_query_donors(self):
        with patch.object(r, '_sample_ids', side_effect=AssertionError('must not sample')), patch.object(r, '_knn', return_value=([[(9, 1.)]], {'short_queries':0, 'effective_ef':64})) as knn:
            out = r.retrieve(dataset_id='a', local_ids=[0,1,2], selection_method='robust_groups', group_count=1, exclude_same_donor=True, k=1)
        self.assertEqual(out['query']['mode'], 'robust_groups')
        self.assertEqual(out['query']['grouping']['all_cells_used'], 3)
        self.assertEqual(out['subgroups'][0]['local_ids'], [0,1,2])
        self.assertEqual(out['subgroups'][0]['neighbors'][0]['global_id'], 9)
        np.testing.assert_allclose(knn.call_args.args[1], [[2.,3.]])
        self.assertEqual(np.flatnonzero(knn.call_args.args[2]).tolist(), [9])
        self.assertTrue(out['provenance']['query_cells_excluded'])
        self.assertEqual(out['neighbors'][0]['group_support_fraction'], 1.)

    def test_exact_filtered_search_matches_brute_force_across_chunks(self):
        z=np.array([[0,0],[1,0],[2,0],[np.nan,0],[4,0],[5,0]],dtype=np.float32)
        state=SimpleNamespace(Z=z,n_total=len(z))
        reference=np.array([False,True,True,True,False,True])
        queries=np.array([[0,0],[5,0]],dtype=np.float32)
        actual=r._exact_filtered_knn(state,queries,reference,3,chunk_size=2)
        for query,rows in zip(queries,actual):
            expected=sorted([(i,float(np.sum((z[i].astype(float)-query)**2))) for i in np.flatnonzero(reference) if np.isfinite(z[i]).all()],key=lambda pair:(pair[1],pair[0]))[:3]
            self.assertEqual(rows,expected)
    def test_exact_filtered_search_ties_and_small_reference(self):
        state=SimpleNamespace(Z=np.zeros((9,2)),n_total=9)
        reference=np.array([False,True,True,False,True,True,True,True,True])
        self.assertEqual(r._exact_filtered_knn(state,[[0,0]],reference,3,chunk_size=2)[0],[(1,0.),(2,0.),(4,0.)])
        self.assertEqual(len(r._exact_filtered_knn(state,[[0,0]],reference,20,chunk_size=2)[0]),7)
    def test_global_ann_cutoff_cannot_hide_nonempty_target_atlas(self):
        source=SimpleNamespace(global_start=0,global_end=5000)
        target=SimpleNamespace(global_start=5000,global_end=5005)
        z=np.zeros((5005,2),dtype=np.float32);z[5000:,0]=[5,4,3,2,1]
        state=SimpleNamespace(union_dir=self.st.union_dir,n_total=5005,dim=2,Z=z,datasets={'source':source,'target':target})
        reference=np.zeros(5005,dtype=bool);reference[5000:]=True
        class Graph:
            def set_ef(self,ef):pass
            def knn_query(self,vectors,k,num_threads):
                # Query zero sees only the source atlas. Query one already has
                # target matches and must retain its ANN result without a scan.
                labels=np.tile(np.arange(k),(len(vectors),1))
                labels[1,:3]=[5000,5001,5002]
                return labels,np.zeros(labels.shape)
        old_index,old_signature=r._cached_index,r._index_signature
        try:
            r._cached_index=None;r._index_signature=None
            with patch('hnsw_longtail.load_manifest',return_value=SimpleNamespace(index_path='hnsw.index')),patch('hnsw_longtail.union.build.load_index',return_value=Graph()),patch.object(r,'_exact_filtered_knn',wraps=r._exact_filtered_knn) as exact:
                rows,diag=r._knn(state,np.array([[0,0],[0,0]],dtype=np.float32),reference,3,16,[])
            self.assertEqual([i for i,d in rows[0]],[5004,5003,5002])
            self.assertEqual([i for i,d in rows[1]],[5000,5001,5002])
            self.assertEqual(exact.call_args.args[1].shape,(1,2))
            self.assertEqual(diag['filtered_exact_fallback_queries'],1)
            self.assertEqual(diag['filtered_exact_reference_cells'],5)
            self.assertEqual(diag['short_queries'],0)
        finally:
            r._cached_index,r._index_signature=old_index,old_signature
    def test_hit_coordinates_use_own_atlas_and_skip_nonfinite(self):
        other=SimpleNamespace(id='b',title='Atlas B',global_start=10,global_end=12,labels=np.array([0,0]),label_names=['B'])
        self.st.datasets['b']=other
        coords={'a':np.array([[1.,2.]]*10),'b':np.array([[101.,202.],[np.nan,3.]])}
        with patch.object(ann,'_ensure_umap',side_effect=lambda ds:coords[ds.id]),patch.object(r,'metadata',side_effect=lambda ds,ids:[{} for _ in ids]):
            rows=r._enrich(self.st,[{'global_id':0,'distance':1.},{'global_id':10,'distance':2.},{'global_id':11,'distance':3.}])
        self.assertEqual((rows[0]['umap_1'],rows[0]['umap_2']),(1.,2.))
        self.assertEqual((rows[1]['umap_1'],rows[1]['umap_2']),(101.,202.))
        self.assertNotIn('umap_1',rows[2])
    def test_reference_filters_and_baseline(self):
        mask,counts,_=r._reference(self.st,['a'],'normal','brain',[9],{'d1'})
        self.assertEqual(np.flatnonzero(mask).tolist(),[4,5,7,8])
        self.assertEqual(dict(counts),{'A':1,'B':3})
    def test_empty_and_unknown_scopes_rejected(self):
        for scope in [[],['nope']]:
            with self.assertRaises(ann.AnnError):r._validated_scope(self.st,scope)
    def test_four_explicit_scopes_are_resolved_on_server(self):
        self.st.datasets.update({'b':SimpleNamespace(),'c':SimpleNamespace()})
        self.assertEqual(r._resolve_scope(self.st,'a','within',['b']),['a'])
        self.assertEqual(r._resolve_scope(self.st,'a','all',['b']),['a','b','c'])
        self.assertEqual(r._resolve_scope(self.st,'a','cross',['a']),['b','c'])
        self.assertEqual(r._resolve_scope(self.st,'a','custom',['c','c']),['c'])
        with self.assertRaises(ann.AnnError):r._resolve_scope(self.st,'a','custom',[])
        with self.assertRaises(ann.AnnError):r._resolve_scope(self.st,None,'cross',None)
    def test_small_reference_reports_true_neighbor_shortfall(self):
        with patch.object(r,'_knn',return_value=([[(i,float(i)) for i in range(1,10)]],{'short_queries':0,'effective_ef':64})):
            out=r.retrieve(dataset_id='a',query_id=0,k=30,reference_scope='within')
        self.assertEqual(len(out['neighbors']),9)
        self.assertEqual(out['evidence']['reference_cells'],9)
        self.assertIn('Only 9 eligible',out['provenance']['shortfall_reason'])
        self.assertEqual(out['provenance']['reference_scope'],'within')
    def test_thirty_unique_neighbors_are_not_truncated_to_representative_count(self):
        self.ds.n=40;self.ds.global_end=40;self.ds.labels=np.array([0]*20+[1]*20)
        self.st.n_total=40;self.st.Z=np.arange(80,dtype=np.float32).reshape(40,2)
        with patch.object(r,'_knn',return_value=([[(i,float(i)) for i in range(1,31)]],{'short_queries':0,'effective_ef':128})),patch.object(r,'metadata',side_effect=lambda ds,ids:[{} for _ in ids]):
            out=r.retrieve(dataset_id='a',query_id=0,k=30,reference_scope='all')
        self.assertEqual(len(out['neighbors']),30)
        self.assertEqual(len({h['global_id'] for h in out['neighbors']}),30)
        self.assertIsNone(out['provenance']['shortfall_reason'])
    def test_per_cell_query_and_overlap_ranking(self):
        with patch.object(r,'_knn',return_value=([[(4,4.),(5,1.)],[(4,3.),(6,.1)]],{'short_queries':0,'effective_ef':128})) as knn:
            out=r.retrieve(dataset_id='a',local_ids=[0,1],k=3)
        np.testing.assert_array_equal(knn.call_args.args[1],self.st.Z[[0,1]])
        self.assertEqual([h['global_id'] for h in out['neighbors']],[4,6,5])
        self.assertEqual(out['neighbors'][0]['matched_query_count'],2)
        self.assertFalse(knn.call_args.args[2][0]);self.assertFalse(knn.call_args.args[2][1])
    def test_self_match_opt_out_is_truthful(self):
        with patch.object(r,'_knn',return_value=([[(0,0.)]],{'short_queries':0,'effective_ef':64})):
            out=r.retrieve(dataset_id='a',query_id=0,exclude_query_cells=False)
        self.assertFalse(out['provenance']['query_cells_excluded'])
        self.assertTrue(any('self-matches' in w for w in out['evidence']['warnings']))
    def test_selected_donors_all_excluded_even_when_subsampled(self):
        with patch.object(r,'_sample_ids',return_value=[0]),patch.object(r,'_knn',return_value=([[(9,1.)]],{'short_queries':0,'effective_ef':64})) as knn:
            out=r.retrieve(dataset_id='a',local_ids=[0,1,2],representative_n=1,exclude_same_donor=True)
        self.assertEqual(np.flatnonzero(knn.call_args.args[2]).tolist(),[9])
        self.assertEqual(out['query']['donors'],['d1','d2','d3'])
    def test_missing_query_donor_cannot_be_silently_excluded(self):
        self.frame.loc[2,'donor']=None
        with self.assertRaises(ann.AnnError):r.retrieve(dataset_id='a',local_ids=[0,1,2],exclude_same_donor=True)
    def test_vector_basis_never_claims_validated_alignment(self):
        e=r.build_evidence([{'cell_type':'A','donor':'d1'}]*30,{'dataset_id':'a','mode':'vector'},{'A':10},['a'],10,{'short_queries':0},[{'n_neighbors':30,'dominant_type':'A'}],30)
        self.assertFalse(e['alignment_validated']);self.assertIn('unverified',e['conclusion'])
    def test_unmatched_query_is_visible_in_conclusion(self):
        e=r.build_evidence([{'cell_type':'A','donor':'d1'}]*30,{'dataset_id':'a','n_query_cells':2},{'A':10},['a'],10,{'short_queries':1},[{'n_neighbors':30,'dominant_type':'A'},{'n_neighbors':0}],30)
        self.assertEqual(e['query_coverage'],.5);self.assertIn('1/2 representatives',e['conclusion']);self.assertEqual(e['assessment'],'mixed or limited support')
    def test_api_models_and_error_status(self):
        spec=importlib.util.spec_from_file_location('app.review_main',APP / 'main.py')
        m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
        from pydantic import ValidationError
        from fastapi import HTTPException
        with self.assertRaises(ValidationError):m.SearchBody(dataset_id='a',query_id=0,vector=[1,2])
        with self.assertRaises(ValidationError):m.CohortBody(dataset_id='a',cell_type='A',representative_n=0)
        with self.assertRaises(HTTPException) as error:m.search_from_cells(m.FromCellsBody(dataset_id='a',local_ids=[-1]))
        self.assertEqual(error.exception.status_code,400)
        with patch.object(r,'search_cohort',return_value={'ok':True}) as fn:
            self.assertEqual(m.search_cohort(m.CohortBody(dataset_id='a',cell_type='A',target_disease='normal')),{'ok':True})
            self.assertEqual(fn.call_args.kwargs['target_disease'],'normal')
if __name__=='__main__':unittest.main(verbosity=2)
