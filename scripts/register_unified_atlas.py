#!/usr/bin/env python3
"""Register a new atlas through the same worker used by the website."""
import argparse
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from app import representation, upload_jobs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('--expression-scale',required=True,choices=['counts','log1p_total_1e4'])
    parser.add_argument('--title')
    parser.add_argument('--min-genes',type=int,default=200)
    parser.add_argument('--max-mito',type=float,default=20)
    args=parser.parse_args()
    model=representation.active_model()
    if model is None:raise SystemExit('No unified reference model is active.')
    with args.input.open('rb') as handle:
        saved=upload_jobs.save_upload_stream(handle,args.input.name)
    job=upload_jobs.create_job(saved_path=saved,title=args.title,options={'expression_scale':args.expression_scale,
        'min_genes':args.min_genes,'max_mito':args.max_mito})
    print('Job',job.id,'reference model',model['metadata']['model_id'],flush=True)
    last=''
    while job.status not in {'done','failed'}:
        if job.message!=last:print(job.message,flush=True);last=job.message
        time.sleep(1)
    print(job.message,flush=True)
    if job.status=='failed':raise SystemExit(job.error)


if __name__=='__main__':main()
