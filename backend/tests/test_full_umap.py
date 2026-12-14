import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from app import full_umap as maps,ann_service as ann

class FullUmapContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.parent=self.root/'reference';self.model=self.parent/'model';self.model.mkdir(parents=True)
        self.folder=self.parent/'all-cells-umap';self.folder.mkdir()
        self.pointer=self.root/'union.json';self.data={'model_dir':str(self.model),'model_id':'test-model','n_total':5,'datasets':[{'id':'a','n':5}]}
        self.write_pointer();self.summary={'model_id':'test-model','n_cells':5,'finite_rows':5,'n_atlases':1,'cell_types':2,'n_neighbors':15,'min_dist':.3,'n_epochs':100,'coordinates_sha256':'abc123'}
        (self.folder/'summary.json').write_text(json.dumps(self.summary));(self.folder/'atlases.json').write_text(json.dumps([{'id':'a','title':'Atlas A','n_cells':5}]))
        for name,media in maps.ASSETS.values():(self.folder/name).write_bytes(b'test fixture')
        self.patch=patch.object(ann,'UNION_POINTER',self.pointer);self.patch.start();self.addCleanup(self.patch.stop)
    def write_pointer(self):self.pointer.write_text(json.dumps(self.data))
    def test_complete_snapshot_and_versioned_whitelisted_assets(self):
        folder,info=maps.snapshot();self.assertEqual(folder,self.folder);self.assertTrue(info['current']);self.assertEqual(info['n_cells'],5)
        for name in ('cell-types', 'atlases'):
            self.assertIn('version=abc123&format=svg', info['urls'][name])
            path, media = maps.asset(name, 'abc123')
            self.assertEqual(media, 'image/svg+xml')
            self.assertEqual(path.suffix, '.svg')
            self.assertTrue(path.is_file())
        with self.assertRaises(ann.AnnError):maps.asset('../summary.json')
        with self.assertRaises(ann.AnnError):maps.asset('cell-types','different-version')
    def test_new_atlas_is_explicitly_flagged_as_snapshot_coverage(self):
        self.data['datasets'].append({'id':'b','n':3});self.data['n_total']=8;self.write_pointer()
        _,info=maps.snapshot();self.assertFalse(info['current']);self.assertEqual(info['n_cells'],5);self.assertEqual(info['indexed_cells'],8)
    def test_wrong_model_and_incomplete_layout_are_rejected(self):
        self.data['model_id']='new-model';self.write_pointer()
        with self.assertRaises(ann.AnnError):maps.snapshot()
        self.data['model_id']='test-model';self.write_pointer();self.summary['finite_rows']=4;(self.folder/'summary.json').write_text(json.dumps(self.summary))
        with self.assertRaises(ann.AnnError):maps.snapshot()
    def test_native_coordinates_are_gated_by_the_layout_version(self):
        web={'n_cells':5,'coordinates_sha256':'abc123'}
        (self.folder/'web-metadata.json').write_text(json.dumps(web))
        _,info=maps.snapshot();self.assertTrue(info['interactive']);self.assertEqual(info['web']['n_cells'],5)
        web['coordinates_sha256']='different'
        (self.folder/'web-metadata.json').write_text(json.dumps(web))
        with self.assertRaises(ann.AnnError):maps.snapshot()

    def test_manifest_cannot_serve_files_outside_reference(self):
        (self.parent/'all-cells-umap-current.json').write_text(json.dumps({'folder':str(self.root)}))
        with self.assertRaises(ann.AnnError):maps.snapshot()

if __name__=='__main__':unittest.main()
