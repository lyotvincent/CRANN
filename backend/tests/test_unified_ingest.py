"""Real small-index ingestion: frozen projection, publication, old-index safety."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import hnswlib
import numpy as np
import pandas as pd

from app import representation as rep, unified_ingest as ingest, upload_jobs as jobs


class UnifiedIngestionContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.genes=[f'ENSG{i:08}' for i in range(100)]
        self.model={'metadata':{'model_id':'test-v1','genes':self.genes,'symbol_to_gene':{},'gene_panel_id':'panel',
            'preprocess_version':rep.PREPROCESS_VERSION,'normalization':'fixed-panel-log1p'},
            'arrays':{'mean':np.ones(100,dtype=np.float32),'scale':np.ones(100,dtype=np.float32),
                'pca_mean':np.zeros(100,dtype=np.float32),'components':np.eye(100,dtype=np.float32)[:3]}}
        a=ad.AnnData(np.random.default_rng(2).poisson(5,(6,100)).astype(np.float32),
            obs=pd.DataFrame({'cell_type':['B']*6},index=[f'cell{i}' for i in range(6)]),var=pd.DataFrame(index=self.genes))
        a.obsm['X_pca']=np.ones((6,3),dtype=np.float32)*999
        a.obsm['X_umap']=np.zeros((6,2),dtype=np.float32)
        self.raw=self.root/'newatlas.h5ad';a.write_h5ad(self.raw)
        self.options={'expression_scale':'counts','min_genes':5,'max_mito':100}

    def test_existing_pca_ignored_and_output_is_reproducible(self):
        output=self.root/'projected.h5ad'
        summary=ingest.prepare(self.raw,output,self.options,self.model)
        result=ad.read_h5ad(output)
        expected=rep.project(ad.read_h5ad(self.raw).X,result.var,'counts',self.model)[0]
        np.testing.assert_allclose(result.obsm['X_unified'],expected,atol=1e-5)
        self.assertEqual(summary['n_cells_out'],6)
        self.assertEqual(result.uns['preprocess']['model_id'],'test-v1')
        self.assertFalse(np.all(result.obsm['X_pca']==999))

    def test_symphony_ingestion_and_query_projection_share_full_batch_mapping(self):
        self.model['metadata']['representation_kind']='harmony_symphony'
        self.model['arrays'].update(symphony_centroids=np.eye(3),symphony_n_ref=np.ones(3)*100,
            symphony_c_ref=np.zeros((3,3)),symphony_sigma=np.array([.1]))
        raw=ad.read_h5ad(self.raw);raw.obs['library_id']=['a']*3+['b']*3;raw.write_h5ad(self.raw)
        options={**self.options,'batch_key':'library_id'}
        output=self.root/'mapped.h5ad';ingest.prepare(self.raw,output,options,self.model)
        result=ad.read_h5ad(output)
        expected,valid,_,diag=rep.project(raw.X,raw.var,'counts',self.model,batch_ids=raw.obs.library_id.to_numpy())
        np.testing.assert_allclose(result.obsm['X_unified'],expected,atol=1e-5)
        self.assertTrue(result.uns['preprocess']['batch_correction'])
        self.assertIn('X_reference_pca',result.obsm)
        self.assertEqual(diag['mapping']['batch_sizes'],{'a':3,'b':3})
        np.testing.assert_allclose(np.expm1(result.X).sum(axis=1),10000,atol=.01)

    def test_declared_count_scale_mismatch_fails(self):
        a=ad.read_h5ad(self.raw);a.X=np.log1p(a.X);a.write_h5ad(self.raw)
        with self.assertRaisesRegex(Exception,'fractional'):
            ingest.prepare(self.raw,self.root/'bad.h5ad',self.options,self.model)

    def test_copy_on_write_ingestion_preserves_old_index(self):
        from hnsw_longtail import init_union,ingest_shard,load_manifest
        from hnsw_longtail.union.prepare import write_shard
        union=self.root/'old-union';shard=self.root/'old-shard'
        init_union(union,dim=3,M=8,headroom=100)
        write_shard(shard,'old',np.zeros((5,3),dtype=np.float32),np.zeros(5,dtype=np.int32),['B'],str(self.raw))
        path=shard/'shard_meta.json';meta=json.loads(path.read_text());meta['model_id']='test-v1';path.write_text(json.dumps(meta))
        ingest_shard(union,shard,dataset_id='old')
        pointer=self.root/'data/ann/union.json';pointer.parent.mkdir(parents=True)
        pointer.write_text(json.dumps({'union_dir':str(union),'model_id':'test-v1','n_total':5,'datasets':[
            {'id':'old','title':'Old','n':5,'global_start':0,'global_end':5,'shard_dir':str(shard)}]}))
        processed=self.root/'data/processed';processed.mkdir(parents=True)
        catalog=self.root/'data/catalog';catalog.mkdir(parents=True)
        jobdir=self.root/'jobs';jobdir.mkdir()
        job=jobs.Job(id='testjob',filename='newatlas.h5ad',title='New',dataset_id='newatlas',
            options=self.options,result={'raw_path':str(self.raw)})
        catalog_module=jobs._import_catalog()
        with (patch.object(jobs,'ROOT',self.root),patch.object(jobs,'PROCESSED',processed),patch.object(jobs,'CATALOG',catalog),
            patch.object(jobs,'JOBS_DIR',jobdir),patch.object(jobs,'UNION_POINTER',pointer),patch.object(rep,'active_model',return_value=self.model),
            patch.object(jobs,'_import_catalog',return_value=catalog_module),patch.object(ingest.ann,'init_ann')):
            ingest.run_pipeline(job)
        active=json.loads(pointer.read_text())
        self.assertNotEqual(active['union_dir'],str(union))
        self.assertEqual(active['n_total'],11)
        self.assertEqual(load_manifest(union).n_total,5)
        self.assertEqual(load_manifest(Path(active['union_dir'])).n_total,11)
        self.assertEqual(json.loads((shard/'shard_meta.json').read_text()),meta)
        self.assertEqual(job.status,'done')


if __name__=='__main__':unittest.main()
