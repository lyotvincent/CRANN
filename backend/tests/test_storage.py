import json
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from app.storage import Repository

class StorageContracts(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.repo=Repository(self.root/'db.sqlite3')

    def test_legacy_import_is_idempotent_and_does_not_overwrite_new_status(self):
        folder=self.root/'jobs';folder.mkdir()
        job={'id':'a','status':'queued','created_at':1,'updated_at':1}
        (folder/'a.json').write_text(json.dumps(job))
        self.repo.import_jobs(folder,'query')
        job.update(status='done',updated_at=2);self.repo.save_job('query',job)
        self.repo.import_jobs(folder,'query')
        self.assertEqual(self.repo.job('query','a')['status'],'done')
        self.assertEqual(len(self.repo.jobs('query')),1)

    def test_catalog_removed_atlas_is_not_returned(self):
        folder=self.root/'catalog';folder.mkdir()
        for did in ['a','b']:
            (folder/did).mkdir();(folder/did/'meta.json').write_text(json.dumps({'id':did,'n_cells':10}))
        (folder/'index.json').write_text(json.dumps([{'id':'b'},{'id':'a'}]))
        self.repo.sync_catalog(folder)
        self.assertEqual([x['id'] for x in self.repo.catalog()],['b','a'])
        (folder/'index.json').write_text('[{"id":"a"}]');self.repo.sync_catalog(folder)
        self.assertEqual(self.repo.catalog(),[{'id':'a'}]);self.assertIsNone(self.repo.metadata('b'))

    def test_catalog_bad_json_does_not_partially_replace_snapshot(self):
        folder=self.root/'catalog';folder.mkdir();(folder/'index.json').write_text('[{"id":"a"}]')
        self.repo.sync_catalog(folder);(folder/'b').mkdir();(folder/'b'/'meta.json').write_text('{')
        (folder/'index.json').write_text('[{"id":"b"}]')
        with self.assertRaises(ValueError):self.repo.sync_catalog(folder)
        self.assertEqual(self.repo.catalog(),[{'id':'a'}])

    def test_concurrent_job_writes_remain_readable(self):
        self.repo.stats()
        def write(i):self.repo.save_job('query',{'id':str(i),'status':'done','created_at':i,'updated_at':i})
        with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(write,range(40)))
        self.assertEqual(len(self.repo.jobs('query',100)),40)
        self.assertEqual(self.repo.jobs('query',1)[0]['id'],'39')

    def test_reference_registration_preserves_history_with_one_active(self):
        for i in [1,2,2]:self.repo.register_reference({'model_id':str(i),'union_dir':str(i)})
        with self.repo.connect() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM index_versions').fetchone()[0],2)
            self.assertEqual(db.execute('SELECT model_id FROM index_versions WHERE active=1').fetchone()[0],'2')

    def test_study_import_rolls_back_invalid_count(self):
        folder=self.root/'catalog';folder.mkdir();(folder/'index.json').write_text('[{"id":"lung"}]');self.repo.sync_catalog(folder)
        good=[{'id':'lung','n_cells':10,'fields':{'study':{'counts':{'studyA':10}}}}]
        self.repo.import_studies(good);self.repo.import_studies(good)
        self.assertEqual(self.repo.stats()['studies'],1)
        good[0]['n_cells']=11
        with self.assertRaises(ValueError):self.repo.import_studies(good)
        self.assertEqual(self.repo.stats()['studies'],1)

if __name__=='__main__':unittest.main()
