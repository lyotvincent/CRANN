"""SQLite metadata repository. Large matrices, reports and ANN indexes stay on disk."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
import time

SCHEMA = '''
CREATE TABLE IF NOT EXISTS atlases(id TEXT PRIMARY KEY, ordinal INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1, summary_json TEXT NOT NULL, metadata_json TEXT);
CREATE TABLE IF NOT EXISTS jobs(kind TEXT NOT NULL CHECK(kind IN ('query','ingest')), id TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL, payload_json TEXT NOT NULL, PRIMARY KEY(kind,id));
CREATE INDEX IF NOT EXISTS jobs_recent ON jobs(kind,created_at DESC);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(kind,status,created_at);
CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY, metadata_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS index_versions(id TEXT PRIMARY KEY, model_id TEXT, active INTEGER NOT NULL, pointer_json TEXT NOT NULL, registered_at REAL NOT NULL, FOREIGN KEY(model_id) REFERENCES models(id));
CREATE UNIQUE INDEX IF NOT EXISTS one_active_index ON index_versions(active) WHERE active=1;
CREATE TABLE IF NOT EXISTS studies(id TEXT PRIMARY KEY, title TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS atlas_studies(atlas_id TEXT NOT NULL REFERENCES atlases(id), study_id TEXT NOT NULL REFERENCES studies(id), n_cells INTEGER NOT NULL CHECK(n_cells>=0), basis TEXT NOT NULL, PRIMARY KEY(atlas_id,study_id));
CREATE TABLE IF NOT EXISTS migrations(name TEXT PRIMARY KEY, completed_at REAL NOT NULL);
PRAGMA user_version=1;
'''

def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)

class Repository:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            db.execute('PRAGMA foreign_keys=ON')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version > 1:
                raise RuntimeError('SQLite schema is newer than this application supports')
            if version == 0:
                db.execute('PRAGMA journal_mode=WAL')
                db.executescript(SCHEMA)
            with db:
                yield db
        finally:
            db.close()

    def save_job(self, kind, job, overwrite=True):
        payload = encode(job)
        conflict = 'DO UPDATE SET status=excluded.status, updated_at=excluded.updated_at, payload_json=excluded.payload_json' if overwrite else 'DO NOTHING'
        with self.connect() as db:
            db.execute(f'''INSERT INTO jobs VALUES(?,?,?,?,?,?) ON CONFLICT(kind,id) {conflict}''',
                       (kind,job['id'],job['status'],job.get('created_at',0),job.get('updated_at',0),payload))

    def job(self, kind, job_id):
        with self.connect() as db:
            row = db.execute('SELECT payload_json FROM jobs WHERE kind=? AND id=?',(kind,job_id)).fetchone()
            return json.loads(row[0]) if row else None

    def jobs(self, kind, limit=30, status=None, *, owner_hash=None):
        sql = 'SELECT payload_json FROM jobs WHERE kind=?'
        params = [kind]
        if status is not None:
            sql += ' AND status=?'
            params.append(status)
        if owner_hash is not None:
            sql += " AND json_extract(payload_json, '$.owner_hash')=?"
            params.append(owner_hash)
        with self.connect() as db:
            rows = db.execute(sql + ' ORDER BY created_at DESC,id LIMIT ?', [*params, limit]).fetchall()
            return [json.loads(row[0]) for row in rows]

    def import_jobs(self, folder, kind):
        # One-time import; old JSON must never overwrite newer SQLite state.
        name = 'jobs:'+kind+':'+str(Path(folder).resolve())
        with self.connect() as db:
            if db.execute('SELECT 1 FROM migrations WHERE name=?',(name,)).fetchone(): return
            for path in sorted(Path(folder).glob('*.json')):
                job = json.loads(path.read_text(encoding='utf-8'))
                db.execute('INSERT INTO jobs VALUES(?,?,?,?,?,?) ON CONFLICT(kind,id) DO NOTHING',
                           (kind,job['id'],job['status'],job.get('created_at',0),job.get('updated_at',0),encode(job)))
            db.execute('INSERT INTO migrations VALUES(?,?)',(name,time.time()))

    def sync_catalog(self, folder):
        folder = Path(folder)
        if not (folder/'index.json').is_file(): return
        items = json.loads((folder/'index.json').read_text(encoding='utf-8'))
        records=[]
        for i,item in enumerate(items):
            meta=folder/item['id']/'meta.json'
            records.append((item['id'],i,encode(item),encode(json.loads(meta.read_text(encoding='utf-8'))) if meta.is_file() else None))
        with self.connect() as db:
            db.execute('UPDATE atlases SET active=0')
            for did,ordinal,summary,meta in records:
                db.execute('''INSERT INTO atlases VALUES(?,?,1,?,?) ON CONFLICT(id) DO UPDATE SET ordinal=excluded.ordinal, active=1, summary_json=excluded.summary_json, metadata_json=excluded.metadata_json''',(did,ordinal,summary,meta))

    def catalog(self):
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute('SELECT summary_json FROM atlases WHERE active=1 ORDER BY ordinal,id')]

    def metadata(self, dataset_id):
        with self.connect() as db:
            row=db.execute('SELECT metadata_json FROM atlases WHERE id=? AND active=1',(dataset_id,)).fetchone()
            return json.loads(row[0]) if row and row[0] else None

    def register_reference(self, pointer):
        model_id=pointer.get('model_id');meta={}
        if pointer.get('model_dir'):
            path=Path(pointer['model_dir'])/'metadata.json'
            if path.is_file():meta=json.loads(path.read_text(encoding='utf-8'))
        payload=encode(pointer);key=hashlib.sha256(payload.encode()).hexdigest()
        with self.connect() as db:
            if model_id:db.execute('INSERT INTO models VALUES(?,?) ON CONFLICT(id) DO UPDATE SET metadata_json=excluded.metadata_json',(model_id,encode(meta)))
            db.execute('UPDATE index_versions SET active=0 WHERE active=1')
            db.execute('INSERT INTO index_versions VALUES(?,?,1,?,?) ON CONFLICT(id) DO UPDATE SET active=1',(key,model_id,payload,time.time()))

    def import_studies(self, inventory):
        # Explicitly reviewed source labels, not donor/sample/library counts.
        with self.connect() as db:
            for atlas in inventory:
                did=atlas['id']
                if not db.execute('SELECT 1 FROM atlases WHERE id=? AND active=1',(did,)).fetchone():continue
                field='study' if did=='lung' else 'batch' if did=='hbc' else None
                counts=atlas['fields'][field]['counts'] if field else {did:atlas['n_cells']}
                if sum(counts.values())!=atlas['n_cells']:raise ValueError('Study counts disagree with atlas size: '+did)
                db.execute('DELETE FROM atlas_studies WHERE atlas_id=?',(did,))
                for label,count in counts.items():
                    key=('source:' if field else 'project:')+label
                    db.execute('INSERT INTO studies VALUES(?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title',(key,label if field else atlas['title']))
                    db.execute('INSERT INTO atlas_studies VALUES(?,?,?,?)',(did,key,count,field or 'source project; no study column'))

    def studies(self):
        with self.connect() as db:
            rows=db.execute('SELECT s.id,s.title,a.id atlas_id,r.n_cells,r.basis FROM studies s JOIN atlas_studies r ON r.study_id=s.id JOIN atlases a ON a.id=r.atlas_id WHERE a.active=1 ORDER BY s.id,a.id').fetchall()
            records={}
            for row in rows:
                item=records.setdefault(row['id'],{'id':row['id'],'title':row['title'],'n_cells':0,'atlases':[]})
                item['n_cells']+=row['n_cells']
                item['atlases'].append({'id':row['atlas_id'],'n_cells':row['n_cells'],'basis':row['basis']})
            return list(records.values())

    def stats(self):
        with self.connect() as db:
            return {'engine':'sqlite','sqlite_version':sqlite3.sqlite_version,'schema_version':db.execute('PRAGMA user_version').fetchone()[0],
                    'atlases':db.execute('SELECT count(*) FROM atlases WHERE active=1').fetchone()[0],
                    'studies':db.execute('SELECT count(DISTINCT study_id) FROM atlas_studies s JOIN atlases a ON a.id=s.atlas_id WHERE a.active=1').fetchone()[0],
                    'query_jobs':db.execute("SELECT count(*) FROM jobs WHERE kind='query'").fetchone()[0],
                    'ingest_jobs':db.execute("SELECT count(*) FROM jobs WHERE kind='ingest'").fetchone()[0]}

def for_root(root):
    return Repository(Path(root)/'data'/'scann.sqlite3')

def bootstrap(root):
    root=Path(root);repo=for_root(root)
    repo.sync_catalog(root/'data/catalog')
    repo.import_jobs(root/'data/query_search/jobs','query')
    repo.import_jobs(root/'data/uploads/jobs','ingest')
    pointer=root/'data/ann/union.json'
    if pointer.is_file():repo.register_reference(json.loads(pointer.read_text(encoding='utf-8')))
    return repo.stats()
