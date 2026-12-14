import importlib.util
import os
from pathlib import Path
import unittest
import numpy as np

APP = Path(os.environ.get('ANN_TEST_APP_PATH',Path(__file__).resolve().parents[1]/'app'))
spec=importlib.util.spec_from_file_location('symphony_contract',APP/'symphony.py')
symphony=importlib.util.module_from_spec(spec);spec.loader.exec_module(symphony)

class SymphonyContracts(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(18)
        self.arrays={'symphony_centroids':rng.normal(size=(6,4)), 'symphony_n_ref':np.full(6,100.),
            'symphony_c_ref':rng.normal(size=(6,4))*5,'symphony_sigma':np.array([.1])}
        self.query=rng.normal(size=(203,4));self.labels=np.array(['a','b','c']*67+['a','c'])

    def test_mapping_does_not_depend_on_io_chunks_or_row_order(self):
        full,_=symphony.map_query(self.query,self.arrays,self.labels,chunk_size=203)
        chunked,_=symphony.map_query(self.query,self.arrays,self.labels,chunk_size=7)
        np.testing.assert_allclose(full,chunked,atol=1e-6)
        order=np.random.default_rng(9).permutation(len(full))
        shuffled,_=symphony.map_query(self.query[order],self.arrays,self.labels[order],chunk_size=19)
        np.testing.assert_allclose(shuffled,full[order],atol=1e-6)

    def test_equations_match_independent_full_design_ridge_regression(self):
        r=symphony.responsibilities(self.query,self.arrays)
        x=np.vstack([np.ones(len(self.query)),self.labels=='a',self.labels=='b',self.labels=='c']).astype(float)
        expected=self.query.copy()
        for k in range(6):
            gram=(x*r[:,k])@x.T+np.diag([0,1,1,1]);gram[0,0]+=self.arrays['symphony_n_ref'][k]
            target=(x*r[:,k])@self.query;target[0]+=self.arrays['symphony_c_ref'][k]
            beta=np.linalg.solve(gram,target);beta[0]=0
            expected-=r[:,k,None]*(x.T@beta)
        actual,_=symphony.map_query(self.query,self.arrays,self.labels,chunk_size=11)
        np.testing.assert_allclose(actual,expected,atol=1e-6)

    def test_reference_and_input_are_immutable_and_default_is_one_batch(self):
        before={key:value.copy() for key,value in self.arrays.items()};query=self.query.copy()
        out,info=symphony.map_query(self.query,self.arrays)
        self.assertEqual(info['batch_sizes'],{'query_batch':203})
        np.testing.assert_array_equal(query,self.query)
        for key in before:np.testing.assert_array_equal(before[key],self.arrays[key])
        self.assertTrue(np.isfinite(out).all())

    def test_invalid_numeric_values_and_labels_fail(self):
        for labels in [['a'],['']*203]:
            with self.assertRaises(ValueError):symphony.map_query(self.query,self.arrays,labels)
        bad=self.query.copy();bad[0,0]=np.nan
        with self.assertRaises(ValueError):symphony.map_query(bad,self.arrays)

if __name__=='__main__':unittest.main()
