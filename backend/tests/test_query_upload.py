"""File-query contracts: formats, gene mapping, shared projection and upload bounds."""
import gzip, importlib.util, io, os, tempfile, unittest, zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT=Path(os.environ.get('ANN_TEST_ROOT',Path(__file__).resolve().parents[2]))
APP=Path(os.environ.get('ANN_TEST_APP_PATH',ROOT/'backend'/'app'))
import sys
sys.path.insert(0,str(ROOT/'backend'))
import app
from app import ann_service as ann
spec=importlib.util.spec_from_file_location('app.query_upload',APP/'query_upload.py')
q=importlib.util.module_from_spec(spec);sys.modules['app.query_upload']=q;spec.loader.exec_module(q);app.query_upload=q

OWNER = q.owner_digest('a'*64)
OTHER = q.owner_digest('b'*64)

class FileQueryContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.var=pd.DataFrame(index=[f'ENSG{i:05}' for i in range(10)])
        self.features=np.arange(10)
        self.arrays={'mean':np.ones(10,dtype=np.float32),'scale':np.ones(10,dtype=np.float32),'pca_mean':np.zeros(10,dtype=np.float32),'components':np.eye(10,dtype=np.float32)[:2]}
    def file(self,name,content):
        p=self.root/name;p.write_text(content,encoding='utf-8');return p
    def test_direct_group_report_exposes_pooled_and_individual_neighbors(self):
        def group(number, cells, neighbors):
            return {
                'mode': 'file-query', 'filter_dataset_ids': ['atlas'],
                'query': {'group_id': number, 'k': 2, 'per_atlas': False,
                          'n_selected_cells': len(cells), 'member_cell_ids': cells},
                'neighbors': [
                    {'global_id': idx, 'dataset_id': 'atlas', 'distance': distance}
                    for idx, distance in neighbors
                ],
                'evidence': {'reference_cells': 100, 'shared_reference_basis': True,
                             'per_query': [{'n_neighbors': len(neighbors)}],
                             'type_composition': []},
                'provenance': {},
            }

        first = group(1, ['a', 'b'], [(1, .1), (2, .3)])
        second = group(2, ['c'], [(1, .2), (3, .4)])
        result = {'options': {'kind': 'expression'}, 'n_groups': 2, 'n_usable': 3,
                  'rows': [{'index': 0, 'status': 'done'}, {'index': 1, 'status': 'done'}],
                  'reports': {'0': first, '1': second}}
        with patch.object(q, '_result', return_value=result), \
                patch.object(q.r, 'build_evidence', return_value={}), \
                patch.object(q.ann, '_summarize', return_value={}):
            pooled = q.report('direct', -1)
            self.assertEqual(pooled['query']['mode'], 'robust_groups')
            self.assertEqual(pooled['query']['member_cell_ids'], ['a', 'b', 'c'])
            self.assertEqual([item['id'] for item in pooled['subgroups']], [1, 2])
            self.assertEqual([item['report_index'] for item in pooled['subgroups']], [0, 1])
            self.assertEqual([item['n_cells'] for item in pooled['subgroups']], [2, 1])
            self.assertEqual([item['global_id'] for item in pooled['neighbors']], [1, 3])
            self.assertIs(q.report('direct', 1), second)

    def test_csv_query_ids_and_values(self):
        ids,cols,x=q.parse_upload(self.file('x.csv','cell_id,G1,G2\na,1,2\nb,3,4\n'),'expression',2)
        self.assertEqual(ids,['a','b']);self.assertEqual(cols,['G1','G2']);self.assertEqual(x.shape,(2,2))

    def test_reads_gzip_csv_and_tsv_and_zip(self):
        csv_bytes = b'cell_id,G1,G2\na,1,2\nb,3,4\n'
        tsv_bytes = csv_bytes.replace(b',', b'\t')
        for suffix, contents in [('CSV.GZ', csv_bytes), ('tsv.gz', tsv_bytes), ('zip', tsv_bytes)]:
            with self.subTest(suffix=suffix):
                path = self.root / ('query.' + suffix)
                if suffix == 'zip':
                    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr('tables/cells.tsv', contents)
                else:
                    path.write_bytes(gzip.compress(contents))
                ids, genes, values = q.parse_upload(path, 'expression', 2)
                self.assertEqual((ids, genes), (['a', 'b'], ['G1', 'G2']))
                np.testing.assert_array_equal(values, [[1, 2], [3, 4]])

    def test_rejects_invalid_or_oversize_compressed_tables(self):
        contents = b'cell_id,G1\na,1\n'
        gz = self.root / 'query.csv.gz'
        gz.write_bytes(gzip.compress(contents)[:-2])
        with self.assertRaisesRegex(q.QueryError, 'damaged or incomplete'):
            q.parse_upload(gz, 'expression', 2)
        gz.write_bytes(gzip.compress(contents))
        with patch.object(q, 'MAX_BYTES', len(contents) - 1), self.assertRaisesRegex(q.QueryError, 'Uncompressed'):
            q.parse_upload(gz, 'expression', 2)
        z = self.root / 'query.zip'
        with zipfile.ZipFile(z, 'w') as archive:
            archive.writestr('a.csv', contents)
            archive.writestr('b.csv', contents)
        with self.assertRaisesRegex(q.QueryError, 'exactly one'):
            q.parse_upload(z, 'expression', 2)

    def test_direct_panel_matches_full_parse_and_keeps_input_width(self):
        model = {"metadata": {"genes": ["ENSG00001", "ENSG00002", "ENSG00003"],
                              "symbol_to_gene": {"Gene2": "ENSG00002"}}}
        text = 'cell_id,Extra,Gene2,ENSG00001.7\n"cell,1",ignored,4,2\n0002,ignored,6,3\n'
        path = self.file('wide.csv', text)
        ids, genes, values, width = q.parse_direct_panel(path, model, 2)
        self.assertEqual((ids, genes, width), (['cell,1', '0002'], ['Gene2', 'ENSG00001.7'], 3))
        np.testing.assert_array_equal(values, [[4, 2], [6, 3]])
        plain = self.file('full.csv', text.replace('ignored', '99'))
        full_ids, full_genes, full_values = q.parse_upload(plain, 'expression', 50)
        self.assertEqual(ids, full_ids)
        for columns, matrix in [(full_genes, full_values), (genes, values)]:
            positions = q.representation.gene_positions(pd.DataFrame(index=columns), model["metadata"]["genes"],
                                                        model["metadata"]["symbol_to_gene"])
            normalized, _, _, coverage = q.representation.normalize_panel(matrix, positions, 'counts', min_coverage=0)
            self.assertAlmostEqual(coverage, 2/3)
            if columns == full_genes:
                expected = normalized
            else:
                np.testing.assert_array_equal(normalized, expected)

    def test_direct_panel_rejects_ragged_and_invalid_matched_values(self):
        model = {"metadata": {"genes": ["G1"]}}
        for row in ['a,1', 'a,1,2,3', 'a,NaN,2', 'a,-1,2', 'a,missing,2']:
            with self.subTest(row=row), self.assertRaises(q.QueryError):
                q.parse_direct_panel(self.file('bad.csv', 'cell_id,G1,Extra\n'+row+'\n'), model, 3)

    def test_direct_panel_reads_compressed_tsv_and_checks_full_header(self):
        model = {"metadata": {"genes": ["ENSG00001"], "symbol_to_gene": {"Gene1": "ENSG00001"}}}
        path = self.root / 'table.tsv.gz'
        path.write_bytes(gzip.compress(b'query_id\tExtra\tGene1\na\tignored\t8\n'))
        _, _, values, width = q.parse_direct_panel(path, model, 3)
        np.testing.assert_array_equal(values, [[8]])
        self.assertEqual(width, 2)
        path.write_bytes(gzip.compress(b'query_id\tGene1\tENSG00001.1\na\t1\t2\n'))
        with self.assertRaisesRegex(q.ann.AnnError, 'Both symbol and canonical ID'):
            q.parse_direct_panel(path, model, 3)

    def test_tsv_embedding(self):
        ids,_,x=q.parse_upload(self.file('x.tsv','query_id\tPC1\tPC2\na\t1\t2\n'),'embedding',2)
        self.assertEqual(ids,['a']);np.testing.assert_array_equal(x,[[1,2]])
    def test_missing_id_header(self):
        with self.assertRaises(q.QueryError):q.parse_upload(self.file('x.csv','G1,G2\n1,2\n'),'expression',2)
    def test_duplicate_genes_and_ids(self):
        for text in ['cell_id,G1,G1\na,1,2\n','cell_id,G1,G2\na,1,2\na,2,3\n']:
            with self.assertRaises(q.QueryError):q.parse_upload(self.file('x.csv',text),'expression',2)
    def test_nonfinite_and_negative_expression(self):
        for value in ['NaN','inf','-1','missing']:
            with self.assertRaises(q.QueryError):q.parse_upload(self.file('x.csv',f'cell_id,G1\na,{value}\n'),'expression',2)
    def test_dimension_mismatch(self):
        with self.assertRaises(q.QueryError):q.parse_upload(self.file('x.csv','cell_id,PC1\na,1\n'),'embedding',50)
    def test_direct_and_custom_query_cell_limit(self):
        self.assertEqual((q.MAX_CELLS, q.MAX_CUSTOM_CELLS, q.MAX_BYTES), (3000, 3000, 300 * 1024 ** 2))
        text = 'cell_id,G1\n' + ''.join(f'c{i},1\n' for i in range(3000))
        accepted = self.file('queries.csv', text)
        rejected = self.file('over.csv', text + 'extra,1\n')
        for limit in {q.MAX_CELLS, q.MAX_CUSTOM_CELLS}:
            ids, _, values = q.parse_upload(accepted, 'expression', 2, max_cells=limit)
            self.assertEqual((len(ids), values.shape, values.dtype), (3000, (3000, 1), np.float32))
            with self.assertRaisesRegex(q.QueryError, '3,000'):
                q.parse_upload(rejected, 'expression', 2, max_cells=limit)


    def test_npy_numeric_and_pickle_rejection(self):
        p=self.root/'x.npy';np.save(p,np.ones((3,2)))
        ids,_,x=q.parse_upload(p,'embedding',2);self.assertEqual(ids,['query_1','query_2','query_3'])
        np.save(p,np.array([{'bad':1}],dtype=object))
        with self.assertRaises(q.QueryError):q.parse_upload(p,'embedding',2)
        np.save(p,np.ones((2,2),dtype=complex))
        with self.assertRaises(q.QueryError):q.parse_upload(p,'embedding',2)
    def test_h5ad_uses_x_and_var_names(self):
        import anndata as ad
        a=ad.AnnData(np.ones((2,10),dtype=np.float32),obs=pd.DataFrame(index=['a','b']),var=self.var)
        a.write_h5ad(self.root/'x.h5ad')
        ids,genes,x=q.parse_upload(self.root/'x.h5ad','expression',50)
        self.assertEqual(ids,['a','b']);self.assertEqual(genes,self.var.index.tolist())
    def test_gene_order_invariance(self):
        values=np.arange(1,11,dtype=np.float32)[None,:]
        a=q.align_expression(values,self.var.index.tolist(),self.var,self.features,self.arrays,'counts')[0]
        b=q.align_expression(values[:,::-1],self.var.index[::-1].tolist(),self.var,self.features,self.arrays,'counts')[0]
        np.testing.assert_allclose(a,b,atol=1e-6)
    def test_counts_and_matching_log_normalized_projection(self):
        x=np.arange(1,11,dtype=np.float32)[None,:];logged=np.log1p(x*1e4/x.sum())
        a=q.align_expression(x,self.var.index.tolist(),self.var,self.features,self.arrays,'counts')[0]
        b=q.align_expression(logged,self.var.index.tolist(),self.var,self.features,self.arrays,'log1p_total_1e4')[0]
        np.testing.assert_allclose(a,b,atol=1e-6)
    def test_low_gene_overlap_still_projects_usable_cells(self):
        _, valid, _, diag = q.align_expression(np.ones((1,6)), self.var.index[:6].tolist(), self.var, self.features, self.arrays, 'counts')
        self.assertTrue(valid[0])
        self.assertEqual(diag['variable_gene_coverage'], .6)
    def test_missing_variable_gene_imputed_to_reference_mean(self):
        _,valid,_,diag=q.align_expression(np.ones((1,9)),self.var.index[:9].tolist(),self.var,self.features,self.arrays,'log1p_total_1e4')
        self.assertTrue(valid[0]);self.assertEqual(diag['missing_variable_genes'],1)
    def test_zero_rows_rejected_individually(self):
        _,valid,_,_=q.align_expression(np.array([[0]*10,[1]*10],dtype=np.float32),self.var.index.tolist(),self.var,self.features,self.arrays,'counts')
        self.assertEqual(valid.tolist(),[False,True])
    def test_alias_collision_rejected(self):
        self.var['feature_name']=[f'sym{i}' for i in range(10)]
        columns=self.var.index.tolist()+['sym0']
        with self.assertRaises(q.QueryError):q.align_expression(np.ones((1,11)),columns,self.var,self.features,self.arrays,'counts')
    def test_versioned_gene_ids(self):
        self.assertEqual(q.gene_key('ENSG0000001.12'),'ENSG0000001');self.assertEqual(q.gene_key('gene.12'),'gene.12')
    def test_counts_variable_gene_only_matrix_reports_reference_coverage(self):
        var=pd.DataFrame(index=[f'G{i}' for i in range(100)])
        _, valid, _, diag = q.align_expression(np.ones((1,10)), var.index[:10].tolist(), var, np.arange(10), self.arrays, 'counts')
        self.assertTrue(valid[0])
        self.assertEqual(diag['reference_gene_coverage'], .1)
    def test_embedded_basis_confirmation_required(self):
        with patch.object(ann,'_ensure_state',return_value=SimpleNamespace(datasets={'a':object()})):
            with self.assertRaises(q.QueryError):q.create_job(io.BytesIO(b'x'),'x.npy',{'dataset_id':'a','kind':'embedding','basis_confirmed':False}, owner_hash=OWNER)
    def test_upload_limit_cleans_partial_file(self):
        opts={'dataset_id':'a','kind':'expression','expression_scale':'counts','basis_confirmed':False,'k':15,'ef':64}
        with patch.object(q,'STORE',self.root),patch.object(q,'MAX_BYTES',3),patch.object(ann,'_ensure_state',return_value=SimpleNamespace(datasets={'a':object()})),patch.dict(q._jobs,{},clear=True):
            with self.assertRaises(q.QueryError):q.create_job(io.BytesIO(b'1234'),'x.csv',opts, owner_hash=OWNER)
            self.assertEqual(list((self.root/'uploads').glob('*')),[])
    def test_async_upload_keeps_checksum_and_does_not_ingest(self):
        opts={'dataset_id':'a','kind':'expression','expression_scale':'counts','basis_confirmed':False,'k':15,'ef':64}
        with patch.object(q,'STORE',self.root),patch.object(ann,'_ensure_state',return_value=SimpleNamespace(datasets={'a':object()})),patch.object(q._executor,'submit') as submit,patch.dict(q._jobs,{},clear=True):
            job=q.create_job(io.BytesIO(b'cell_id,G1\na,2\n'),'x.csv',opts, owner_hash=OWNER)
            self.assertEqual(job['status'],'queued');self.assertEqual(len(job['sha256']),64);self.assertNotIn('path',job)
            submit.assert_called_once();self.assertEqual(q.get_job(job['id'])['status'],'queued')
    def test_latest_upload_cancels_active_jobs_only(self):
        opts = dict(dataset_id='a', kind='expression', expression_scale='counts',
                    basis_confirmed=False, k=15, ef=64)
        prior = {state: {'id': state, 'status': state, 'error': None, 'owner_hash': OWNER}
                 for state in ('running', 'queued', 'done')}
        prior['another'] = {'id': 'another', 'status': 'queued', 'owner_hash': OTHER}
        state = SimpleNamespace(datasets={'a': object()})
        with patch.object(q, 'STORE', self.root), patch.object(q, '_persist'), \
             patch.object(ann, '_ensure_state', return_value=state) as ensure_state, \
             patch.object(q._executor, 'submit') as submit, patch.dict(q._jobs, prior, clear=True):
            with self.assertRaises(q.QueryError):
                q.create_job(io.BytesIO(), 'empty.csv', opts.copy(), owner_hash=OWNER)
            self.assertEqual(q._jobs['running']['status'], 'running')
            self.assertEqual(q._jobs['queued']['status'], 'queued')

            newest = q.create_job(io.BytesIO(b'cell_id,G1\na,2\n'), 'new.csv', opts.copy(), owner_hash=OWNER)
            self.assertEqual(newest['status'], 'queued')
            self.assertEqual(q._jobs['running']['status'], 'cancelled')
            self.assertEqual(q._jobs['queued']['status'], 'cancelled')
            self.assertEqual(q._jobs['done']['status'], 'done')
            self.assertEqual(q._jobs['another']['status'], 'queued')
            submit.assert_called_once_with(q._run, q._jobs[newest['id']])
            ensure_state.reset_mock()
            q._run(q._jobs['queued'])
            ensure_state.assert_not_called()
            self.assertEqual(q._jobs['queued']['status'], 'cancelled')

    def test_restart_resumes_only_latest_upload(self):
        uploads = self.root / 'uploads'
        uploads.mkdir()
        path = uploads / 'latest.csv'
        path.write_text('cell_id,G1\na,2\n')
        old = {'id': 'old', 'status': 'running', 'created_at': 1, 'owner_hash': OWNER}
        newest = {'id': 'newest', 'status': 'queued', 'created_at': 2, 'path': str(path), 'owner_hash': OWNER}
        with patch.object(q, 'STORE', self.root), patch.object(q, '_persist'), \
             patch.object(q.storage, 'Repository') as repository, \
             patch.object(q._executor, 'submit') as submit, patch.dict(q._jobs, {}, clear=True):
            other = {**newest, 'id': 'other', 'created_at': 3, 'owner_hash': OTHER}
            legacy = {**newest, 'id': 'legacy', 'created_at': 4, 'owner_hash': None}
            repository.return_value.jobs.side_effect = [[newest, other, legacy], [old]]
            q.resume_latest_job()
            self.assertEqual(old['status'], 'cancelled')
            self.assertEqual(newest['status'], 'queued')
            self.assertEqual(legacy['status'], 'cancelled')
            self.assertEqual([call.args for call in submit.call_args_list], [(q._run, newest), (q._run, other)])

    def test_result_paths_reject_traversal(self):
        with self.assertRaises(q.QueryError):q.get_job('../../file')
    def test_alignment_rejects_unknown_method_and_metadata_when_disabled(self):
        opts={'dataset_id':'a','kind':'expression','expression_scale':'counts','basis_confirmed':False,'k':15,'ef':64}
        state=SimpleNamespace(datasets={'a':object()},rep='X_unified')
        with patch.object(ann,'_ensure_state',return_value=state),patch.object(q.representation,'active_model',return_value=None):
            with self.assertRaises(q.QueryError):q.create_job(io.BytesIO(b'x'),'x.csv',{**opts,'batch_correction':'unknown'}, owner_hash=OWNER)
            with self.assertRaises(q.QueryError):q.create_job(io.BytesIO(b'x'),'x.csv',opts,metadata_stream=io.BytesIO(b'cell_id,batch_id'), owner_hash=OWNER)
    def test_alignment_metadata_is_saved_and_private_path_is_hidden(self):
        opts={'dataset_id':'a','kind':'expression','expression_scale':'counts','basis_confirmed':False,'k':15,'ef':64,'batch_correction':'mnn_reference'}
        state=SimpleNamespace(datasets={'a':object()},rep='X_unified')
        with patch.object(q,'STORE',self.root),patch.object(ann,'_ensure_state',return_value=state),patch.object(q.representation,'active_model',return_value=None),patch.object(q._executor,'submit'),patch.dict(q._jobs,{},clear=True):
            job=q.create_job(io.BytesIO(b'cell_id,G1\na,2\n'),'x.csv',opts,metadata_stream=io.BytesIO(b'cell_id,batch_id\na,l1\n'),metadata_filename='batches.csv', owner_hash=OWNER)
            self.assertNotIn('batch_metadata_path',job)
            self.assertTrue(Path(q.get_job(job['id'])['batch_metadata_path']).is_file())
    def test_harmony_reference_requires_symphony_and_prevents_double_alignment(self):
        opts={'dataset_id':'a','kind':'expression','expression_scale':'counts','basis_confirmed':False,'k':15,'ef':64}
        state=SimpleNamespace(datasets={'a':object()},rep='X_unified')
        model={'metadata':{'representation_kind':'harmony_symphony'}}
        with patch.object(q,'STORE',self.root),patch.object(ann,'_ensure_state',return_value=state),patch.object(q.representation,'active_model',return_value=model),patch.object(q._executor,'submit'),patch.dict(q._jobs,{},clear=True):
            job=q.create_job(io.BytesIO(b'cell_id,G1\na,2\n'),'x.csv',dict(opts), owner_hash=OWNER)
            self.assertEqual(job['options']['batch_correction'],'symphony')
            for method in ['mnn_reference','garbage']:
                with self.assertRaises(q.QueryError):q.create_job(io.BytesIO(b'x'),'x.csv',{**opts,'batch_correction':method}, owner_hash=OWNER)

if __name__=='__main__':unittest.main(verbosity=2)
