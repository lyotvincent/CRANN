from pathlib import Path
import json,time,subprocess,urllib.request,traceback
root=Path('/home/ubuntu/cellANN_web')
items=json.loads((root/'reference-files.json').read_text())
while True:
 missing=[name for name,size in items.items() if not (root/'data'/name).is_file() or (root/'data'/name).stat().st_size!=size]
 (root/'migration-progress.json').write_text(json.dumps({'remaining_files':len(missing),'remaining_bytes':sum(items[n] for n in missing),'next_files':missing[:5],'updated':time.time()}))
 if not missing and subprocess.run(['pgrep','-x','rsync'],capture_output=True).returncode != 0:break
 time.sleep(30)
try:
 subprocess.run([str(root/'.venv/bin/python'),'scripts/finish_reference_migration.py'],cwd=root,check=True)
 subprocess.run(['systemctl','start','cellann-web'],check=True)
 results={}
 for attempt in range(30):
  try:
   with urllib.request.urlopen('http://127.0.0.1:8001/api/health',timeout=10) as r:results['health']=json.load(r)
   break
  except Exception:time.sleep(2)
 assert results['health']['ann']['ann_ready'],results
 for path in ['/api/datasets','/api/search/status','/api/representation/umap']:
  try:
   with urllib.request.urlopen('http://127.0.0.1:8001'+path,timeout=60) as r:results[path]=json.load(r)
  except Exception as e:results[path]={'error':str(e)}
 req=urllib.request.Request('http://127.0.0.1:8001/api/search',data=json.dumps({'dataset_id':'thymic','query_id':0,'k':5,'reference_scope':'within'}).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=300) as r:results['search']=json.load(r)
 (root/'migration-validation.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
 (root/'migration-complete.txt').write_text('Reference files copied, paths rewritten, service started, search request succeeded.\n')
 print('MIGRATION_COMPLETE',flush=True)
except Exception:
 (root/'migration-error.txt').write_text(traceback.format_exc())
 raise
