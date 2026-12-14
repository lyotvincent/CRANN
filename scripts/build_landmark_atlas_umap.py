"""Fit a joint landmark UMAP and map every active reference row into that layout."""
import argparse
import hashlib
import json
from pathlib import Path

import hnswlib
import numpy as np
from umap import UMAP
from umap.umap_ import smooth_knn_dist

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('pointer', type=Path)
parser.add_argument('output', type=Path)
args = parser.parse_args()
pointer = json.loads(args.pointer.read_text())
folder = args.output
folder.mkdir(exist_ok=False)
(folder / 'source-pointer.json').write_bytes(args.pointer.read_bytes())
union = Path(pointer['union_dir'])
with (union / 'manifest.json').open() as stream:
    manifest = json.load(stream)
n, dim = pointer['n_total'], pointer['dim']
z = np.memmap(union / manifest['z_path'], mode='r', dtype=np.float32, shape=(n, dim))
rng = np.random.default_rng(20261214)
# Sample each atlas proportionally, with a minimum to represent smaller atlases.
landmarks = np.sort(np.concatenate([
    d['global_start'] + rng.choice(d['n'], min(d['n'], max(2500, round(64000*d['n']/n))), replace=False)
    for d in pointer['datasets']
]))
np.save(folder / 'landmark-rows.npy', landmarks)
features = np.ascontiguousarray(z[landmarks])
k, epochs, min_dist = 15, 150, .3
print(f'Fitting UMAP on {len(landmarks):,} landmarks across {len(pointer["datasets"])} atlases', flush=True)
layout = UMAP(n_neighbors=k, min_dist=min_dist, n_epochs=epochs, random_state=20261214, n_jobs=1).fit_transform(features)
index = hnswlib.Index(space='l2', dim=dim)
index.init_index(max_elements=len(landmarks), ef_construction=100, M=16, random_seed=1214)
index.add_items(features, num_threads=2)
index.set_ef(36)
coordinates_path = folder / 'coordinates.npy'
coordinates = np.lib.format.open_memmap(coordinates_path, mode='w+', dtype=np.float32, shape=(n, 2))
for start in range(0, n, 32000):
    stop = min(start + 32000, n)
    neighbors, squared = index.knn_query(np.ascontiguousarray(z[start:stop]), k=k, num_threads=2)
    distances = np.sqrt(np.maximum(squared, 0), dtype=np.float32)
    sigmas, rhos = smooth_knn_dist(distances, float(k), local_connectivity=0.)
    weights = np.exp(-np.maximum(distances-rhos[:, None], 0) / np.maximum(sigmas[:, None], 1e-12))
    coordinates[start:stop] = np.einsum('ij,ijk->ik', weights / weights.sum(axis=1, keepdims=True), layout[neighbors])
    if start % 512000 == 0:
        print(f'Projected {stop:,}/{n:,} cells', flush=True)
coordinates[landmarks] = layout
coordinates.flush()
assert np.isfinite(coordinates).all()

aliases = json.loads((ROOT / 'frontend/src/cellTypeAliases.json').read_text())
missing = {'', 'nan', 'none', 'null', 'na', 'n/a', 'unknown', 'unannotated', 'not reported'}
names, lookup, atlases = [], {}, []
types = np.empty(n, dtype=np.int32)
atlas_codes = np.empty(n, dtype=np.int16)
for code, dataset in enumerate(pointer['datasets']):
    shard = Path(dataset['shard_dir'])
    local_names = json.loads((shard / 'label_names.json').read_text())
    local_to_global = []
    for raw in local_names:
        value = ' '.join(str(raw).split())
        key = value.lower()
        label = 'Unannotated' if key in missing else aliases.get(key, value)
        canonical = label.lower()
        if canonical not in lookup:
            lookup[canonical] = len(names)
            names.append(label)
        local_to_global.append(lookup[canonical])
    rows = slice(dataset['global_start'], dataset['global_end'])
    local = np.load(shard / 'labels.npy', mmap_mode='r')
    assert local.shape == (dataset['n'],) and local.min() >= 0 and local.max() < len(local_names)
    types[rows] = np.asarray(local_to_global)[local]
    atlas_codes[rows] = code
    atlases.append(dict(id=dataset['id'], title=dataset['title'], n_cells=dataset['n'],
                        global_start=rows.start, global_end=rows.stop))
for key, data in [('cell-types', names), ('atlases', atlases)]:
    (folder / f'{key}.json').write_text(json.dumps(data, indent=2))
np.save(folder / 'cell-type-codes.npy', types)
np.save(folder / 'atlas-codes.npy', atlas_codes)
with coordinates_path.open('rb') as stream:
    checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
summary = dict(model_id=pointer['model_id'], n_cells=n, n_atlases=len(atlases), cell_types=len(names),
               finite_rows=n, n_neighbors=k, n_epochs=epochs, min_dist=min_dist, coordinates_sha256=checksum,
               landmark_cells=len(landmarks), layout_method='landmark_umap',
               projection_method='UMAP neighbor membership weighted interpolation in the integrated reference space')
(folder / 'summary.json').write_text(json.dumps(summary, indent=2))
print(f'Wrote {n:,} coordinates; checksum {checksum}', flush=True)

