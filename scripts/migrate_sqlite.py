"""Import legacy metadata without removing source files. Safe to rerun."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app import storage

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--study-inventory',type=Path)
    parser.add_argument('--export-jobs',action='store_true',help='Export DB jobs as legacy JSON for rollback')
    args=parser.parse_args()
    storage.bootstrap(args.root)
    repo=storage.for_root(args.root)
    if args.study_inventory:repo.import_studies(json.loads(args.study_inventory.read_text(encoding='utf-8-sig')))
    if args.export_jobs:
        for kind,folder in [('query',args.root/'data/query_search/jobs'),('ingest',args.root/'data/uploads/jobs')]:
            folder.mkdir(parents=True,exist_ok=True)
            for job in repo.jobs(kind,1000000):
                path=folder/(job['id']+'.json');tmp=path.with_suffix('.json.tmp')
                tmp.write_text(json.dumps(job,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
    print(json.dumps(repo.stats(),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
