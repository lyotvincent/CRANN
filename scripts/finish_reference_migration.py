from pathlib import Path
import json,sqlite3,shutil
root=Path('/home/ubuntu/cellANN_web')
old='/home/lk/web_mvp'
new=str(root)
backup=root/'migration-backup/pre-path-rewrite'
backup.mkdir(parents=True,exist_ok=True)
count=0
for p in (root/'data').rglob('*.json'):
 text=p.read_text(encoding='utf-8')
 if old in text:
  json.loads(text)
  dst=backup/p.relative_to(root); dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dst)
  p.write_text(text.replace(old,new),encoding='utf-8'); count+=1
p=root/'data/scann.sqlite3'
shutil.copy2(p,backup/'scann.sqlite3')
with sqlite3.connect(p) as db:
 assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
 for (table,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall():
  qt='"'+table.replace('"','""')+'"'
  for col in db.execute('PRAGMA table_info('+qt+')').fetchall():
   qc='"'+col[1].replace('"','""')+'"'
   db.execute('UPDATE '+qt+' SET '+qc+'=replace('+qc+',?,?) WHERE typeof('+qc+")='text' AND instr("+qc+',?)>0',(old,new,old))
pointer=json.loads((root/'data/ann/union.json').read_text())
for k in ['union_dir','model_dir']: assert Path(pointer[k]).is_dir(),pointer[k]
for d in pointer['datasets']:
 s=Path(d['shard_dir']); assert s.is_dir(),str(s)
 meta=json.loads((s/'shard_meta.json').read_text())
 if meta.get('source'): assert Path(meta['source']).is_file(),meta['source']
print('PATH_REWRITE_OK',count,'JSON files;',len(pointer['datasets']),'atlases;',pointer['n_total'],'cells')
