#!/usr/bin/env python3
"""Activate a candidate only after recorded validation; retain the old pointer."""
import argparse
import hashlib
import json
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def activate(candidate, active):
    validation=json.loads((candidate.parent/'validation.json').read_text())
    payload=json.loads(candidate.read_text())
    current=json.loads(active.read_text())
    permitted={item['id'] for item in payload['datasets']} | {item['id'] for item in payload.get('excluded_datasets',[])}
    if any(item['id'] not in permitted for item in current['datasets']):
        raise RuntimeError('An additional atlas was ingested after this build; migrate it before switching.')
    counts={item['id']:item['n'] for item in current['datasets']}
    if any(item['id'] in counts and counts[item['id']]!=item['n'] for item in payload['datasets']):
        raise RuntimeError('Active atlas row counts changed after this build; rebuild before switching.')
    if not validation['gate']['passed']:
        raise RuntimeError('Validation gate did not pass; preserve the active index.')
    if validation['model_id']!=payload['model_id'] or validation['candidate_pointer_sha256']!=hashlib.sha256(candidate.read_bytes()).hexdigest():
        raise RuntimeError('Candidate changed since validation.')
    index=Path(payload['union_dir'])/'hnsw.index';stat=index.stat()
    if validation['index_signature']!={'size':stat.st_size,'mtime_ns':str(stat.st_mtime_ns)}:
        raise RuntimeError('Index changed since validation.')
    backup=ROOT/'work/backups'/f'unified-activation-{time.time_ns()}.json'
    backup.parent.mkdir(parents=True,exist_ok=True)
    backup.write_bytes(active.read_bytes())
    temporary=active.with_suffix('.json.next');temporary.write_bytes(candidate.read_bytes());temporary.replace(active)
    print(f'Activated {payload["model_id"]}, {payload["n_total"]:,} cells; rollback pointer {backup}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--candidate',type=Path,default=ROOT/'data/ann/unified-rna-v1/candidate-pointer.json');args=parser.parse_args()
    activate(args.candidate,ROOT/'data/ann/union.json')
