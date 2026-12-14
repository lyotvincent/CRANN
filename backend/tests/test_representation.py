"""Shared-space contracts: one gene order, normalization, model and input gate."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from app import representation as rep
from app import ann_service as ann


class RepresentationContracts(unittest.TestCase):
    def setUp(self):
        self.genes = [f'ENSG{i:08}' for i in range(100)]
        self.var = pd.DataFrame(index=self.genes)
        rng = np.random.default_rng(7)
        self.counts = rng.poisson(4, (4, 100)).astype(np.float32)
        self.arrays = {'mean':np.ones(100,dtype=np.float32),'scale':np.ones(100,dtype=np.float32),
            'pca_mean':np.zeros(100,dtype=np.float32),'components':rng.normal(size=(3,100)).astype(np.float32)}
        self.model = {'metadata':{'model_id':'test-v1','gene_panel_id':'panel','preprocess_version':rep.PREPROCESS_VERSION,
            'genes':self.genes,'normalization':'fixed-panel-log1p'},'arrays':self.arrays}

    def test_counts_and_log_input_have_same_projection(self):
        logged = np.log1p(self.counts * (1e4/self.counts.sum(axis=1))[:,None])
        a = rep.project(self.counts,self.var,'counts',self.model)[0]
        b = rep.project(logged,self.var,'log1p_total_1e4',self.model)[0]
        np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-5)

    def test_sparse_dense_and_gene_order_invariance(self):
        a = rep.project(self.counts,self.var,'counts',self.model)[0]
        b = rep.project(sparse.csr_matrix(self.counts[:,::-1]),self.var.iloc[::-1],'counts',self.model)[0]
        np.testing.assert_allclose(a,b,atol=1e-5)

    def test_low_query_coverage_allowed_but_reference_gate_and_duplicate_checks_remain(self):
        vectors, valid, _, diagnostics = rep.project(self.counts[:, :65], self.var.iloc[:65], 'counts', self.model)
        self.assertEqual(diagnostics['gene_coverage'], 0.65)
        self.assertTrue(valid.all())
        self.assertTrue(np.isfinite(vectors).all())
        positions = rep.gene_positions(self.var.iloc[:96], self.genes)
        with self.assertRaisesRegex(ann.AnnError, 'requires 98%'):
            rep.normalize_panel(self.counts[:, :96], positions, 'counts')
        duplicate = self.var.copy()
        duplicate.index = [self.genes[0]]*100
        with self.assertRaisesRegex(ann.AnnError,'Duplicate'):
            rep.project(self.counts,duplicate,'counts',self.model)

    def test_versioned_ensembl_and_symbol_aliases(self):
        var = pd.DataFrame(index=[name+'.12' for name in self.genes])
        np.testing.assert_array_equal(rep.gene_positions(var,self.genes),np.arange(100))
        aliases = {f'gene{i}':gene for i,gene in enumerate(self.genes)}
        symbols = pd.DataFrame(index=list(aliases))
        np.testing.assert_array_equal(rep.gene_positions(symbols,self.genes,aliases),np.arange(100))

    def test_zero_expression_rows_are_rejected_and_residuals_fail(self):
        values = self.counts.copy();values[0]=0
        _,valid,detected,diag = rep.project(values,self.var,'counts',self.model)
        self.assertEqual(valid.tolist(),[False,True,True,True])
        self.assertEqual(detected[0],0)
        self.assertEqual(diag['model_id'],'test-v1')
        values[0,0]=-1
        with self.assertRaises(ann.AnnError):rep.project(values,self.var,'counts',self.model)

    def test_model_checksum_checked_before_use(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);np.savez(folder/'projection.npz',**self.arrays)
            checksum=hashlib.sha256((folder/'projection.npz').read_bytes()).hexdigest()
            (folder/'metadata.json').write_text(json.dumps({'projection_sha256':checksum,'model_id':'test-v1'}))
            model=rep.load_model(str(folder),1)
            self.assertEqual(model['metadata']['model_id'],'test-v1')
            (folder/'projection.npz').write_bytes(b'corrupt')
            rep.load_model.cache_clear()
            with self.assertRaises(Exception):rep.load_model(str(folder),2)


if __name__=='__main__':unittest.main()
