import tempfile
import unittest
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from scipy import sparse

from app import marker_pseudobulk


class TestMarkerPseudobulk(unittest.TestCase):
    def test_paired_test_and_unmatched_fallback(self):
        counts = np.array([[14, 4, 2], [9, 6, 5], [19, 3, 3], [7, 16, 2],
                           [3, 13, 4], [6, 14, 5]])
        totals = counts.sum(axis=1)
        with tempfile.TemporaryDirectory() as folder:
            atlas_inputs = []
            for atlas in range(2):
                matrix = np.log1p(1e4 * counts / totals[:, None])
                obs = pd.DataFrame({"donor_id": pd.Categorical(["a", "b", "c"] * 2),
                                    "total_counts": totals}, index=[str(i) for i in range(6)])
                adata = anndata.AnnData(sparse.csr_matrix(matrix.astype("float32")), obs=obs)
                adata.uns["log1p"] = {"base": None}
                path = Path(folder) / f"{atlas}.h5ad"
                adata.write_h5ad(path)
                atlas_inputs.append((path, np.arange(3), np.arange(3, 6), np.arange(3)))
            tested, effect, score, pval, ranked, donors, atlases = marker_pseudobulk.fit(atlas_inputs, 3)
            gene = np.flatnonzero(tested == 0)[0]
            self.assertGreater(effect[gene], 0)
            self.assertGreater(score[gene], 0)
            self.assertLess(pval[gene], .05)
            self.assertEqual(ranked[0], gene)
            self.assertEqual((donors, atlases), (6, 2))
            self.assertIsNone(marker_pseudobulk.fit(atlas_inputs[:1], 3))

