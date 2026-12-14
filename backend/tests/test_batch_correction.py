import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

APP = Path(os.environ.get('ANN_TEST_APP_PATH', Path(__file__).resolve().parents[1] / 'app'))
spec = importlib.util.spec_from_file_location('app.batch_correction_contract', APP / 'batch_correction.py')
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)


class BatchAlignmentContracts(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9)
        self.reference = np.c_[rng.normal(0, 5, (200,2)), np.zeros(200)]

    def test_known_technical_shift_is_reduced_and_within_batch_geometry_preserved(self):
        query = self.reference[:60] + [0,0,1]
        result, info = bc.align_batches(query, ['a']*60, self.reference)
        self.assertEqual(info['status'], 'applied')
        self.assertAlmostEqual(info['batches'][0]['shift'][2], -1, places=5)
        self.assertLess(info['batches'][0]['median_nearest_after'], info['batches'][0]['median_nearest_before'])
        np.testing.assert_allclose(pdist(query), pdist(result), atol=2e-6)
        again, _ = bc.align_batches(query, ['a']*60, self.reference)
        np.testing.assert_array_equal(result, again)

    def test_experimental_batches_receive_separate_shifts(self):
        query = np.r_[self.reference[:30]+[0,0,1],self.reference[30:60]+[0,0,-1]]
        result, info = bc.align_batches(query, ['a']*30+['b']*30, self.reference)
        self.assertEqual(info['applied_batches'], 2)
        self.assertAlmostEqual(float(np.median(result[:30,2])), 0, places=5)
        self.assertAlmostEqual(float(np.median(result[30:,2])), 0, places=5)

    def test_tiny_or_large_shift_batches_stay_unchanged_and_explain_why(self):
        for query in [self.reference[:19]+[0,0,1], self.reference[:60]+[0,0,100]]:
            result, info = bc.align_batches(query, ['a']*len(query), self.reference)
            self.assertEqual(info['status'], 'skipped')
            self.assertTrue(info['batches'][0]['reason'])
            np.testing.assert_allclose(result, query)

    def test_metadata_matches_cell_ids_instead_of_row_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'batches.csv'
            path.write_text('cell_id,batch_id\nb,lib2\na,lib1\n')
            labels, _ = bc.batch_labels('query.csv', ['a','b'], metadata_path=path)
            self.assertEqual(labels.tolist(), ['lib1','lib2'])
            for text in ['cell_id,batch_id\na,lib1\na,lib2\n','cell_id,batch_id\na,lib1\nc,lib2\n','cell_id,batch_id\na,\nb,lib2\n']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    bc.batch_labels('query.csv',['a','b'],metadata_path=path)

    def test_h5ad_batch_column_and_biological_key_guard(self):
        import anndata as ad
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'query.h5ad'
            ad.AnnData(np.ones((2,3)),obs=pd.DataFrame({'library_id':pd.Categorical(['l1','l2'])},index=['a','b'])).write_h5ad(path)
            labels, _ = bc.batch_labels(path,['a','b'],'library_id')
            self.assertEqual(labels.tolist(), ['l1','l2'])
            for key in ['disease','cell_type','missing_column']:
                with self.assertRaises(ValueError):bc.batch_labels(path,['a','b'],key)


if __name__ == '__main__':
    unittest.main()
