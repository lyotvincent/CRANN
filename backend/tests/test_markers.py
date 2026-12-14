"""Marker statistics and expression contract checks."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ttest_ind
from app import markers as m

class MarkerContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        path=Path(self.tmp.name)/'ref.h5ad';path.touch()
        self.ds=SimpleNamespace(id='a',n=70,processed_path=path)
        rng=np.random.default_rng(1)
        self.X=rng.poisson(2,(70,6)).astype(float);self.X[:5,5]+=10;self.X[:,0]=0
        class Backed:
            n_vars=6
            var_names=pd.Index(['g0','g1','g2','g3','g4','g5'])
            var=pd.DataFrame({'highly_variable':[True]*5+[False],'feature_name':['A','B','C','D','E','MARKER']})
            def __getitem__(inner,key):return SimpleNamespace(X=sparse.csr_matrix(self.X[key[0]]))
        self.adata=Backed()
        for p in [patch.object(m.ann_service,'_ensure_state',return_value=SimpleNamespace(datasets={'a':self.ds})),patch.object(m,'_get_backed_adata',return_value=self.adata)]:
            p.start();self.addCleanup(p.stop)
    def test_bh_known_and_monotonic(self):
        np.testing.assert_allclose(m._benjamini_hochberg(np.array([.01,.04,.03,.5])),[.04,.053333333,.053333333,.5])
    def test_non_hvg_marker_and_true_welch(self):
        out=m.compute_markers(dataset_id='a',local_ids=list(range(5)),n_genes=6,background_n=50)
        self.assertEqual(out['genes'][0]['gene'],'g5');self.assertEqual(out['n_genes_tested'],6)
        bg=m._sample_background(70,np.arange(5),50,np.random.default_rng(0))
        expected=ttest_ind(self.X[:5,5],self.X[bg,5],equal_var=False)
        self.assertAlmostEqual(out['genes'][0]['score'],expected.statistic)
        self.assertAlmostEqual(out['genes'][0]['pval'],expected.pvalue)
        self.assertEqual(next(g for g in out['genes'] if g['gene']=='g0')['pval'],1)
        import json;json.dumps(out,allow_nan=False)
    def test_background_unique_excludes_selection(self):
        ids=m._sample_background(70,np.arange(5),65,np.random.default_rng(0))
        self.assertEqual(len(set(ids)),65);self.assertFalse(set(ids)&set(range(5)))
    def test_reproducible_and_invalid_small_selection(self):
        args=dict(dataset_id='a',local_ids=list(range(5)),n_genes=6,background_n=50,seed=9)
        self.assertEqual(m.compute_markers(**args),m.compute_markers(**args))
        with self.assertRaises(m.ann_service.AnnError):m.compute_markers(dataset_id='a',local_ids=[0,1])
if __name__=='__main__':unittest.main()
