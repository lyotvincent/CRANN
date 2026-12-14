"""Conservative MNN-anchor translation of query batches into a fixed reference.

This is a query-only alignment, not Harmony, Symphony, fastMNN, or reference
integration. A constant robust shift preserves within-batch distances exactly.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits

from .group_query import geometric_median

METHOD = 'mnn-reference-translation-v1'
MIN_BATCH = 20
REFERENCE_LIMIT = 12000


def batch_labels(path, ids, batch_key='', metadata_path=None):
    if batch_key.lower().strip() in {'disease', 'condition', 'cell_type', 'tissue'}:
        raise ValueError('Use an experimental batch column, not disease, tissue or cell-type labels.')
    if metadata_path:
        if batch_key:
            raise ValueError('Choose either a batch metadata CSV or an h5ad batch column.')
        frame = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
        if list(frame.columns) != ['cell_id', 'batch_id']:
            raise ValueError('Batch metadata CSV must have exactly cell_id,batch_id columns.')
        if frame.cell_id.duplicated().any() or set(frame.cell_id) != set(ids):
            raise ValueError('Batch metadata must contain each uploaded cell ID exactly once, with no extra IDs.')
        mapping = dict(zip(frame.cell_id, frame.batch_id))
        labels = [mapping[cell] for cell in ids]
        source = 'metadata CSV'
    elif batch_key:
        if Path(path).suffix.lower() != '.h5ad':
            raise ValueError('An obs batch column requires h5ad. Use a metadata CSV for expression CSV/TSV.')
        import h5py
        from anndata.io import read_elem
        with h5py.File(path, 'r') as handle:
            if batch_key not in handle['obs']:
                raise ValueError(f'h5ad obs has no batch column: {batch_key}')
            labels = pd.Series(read_elem(handle['obs'][batch_key])).tolist()
        source = f'h5ad obs[{batch_key}]'
    else:
        labels, source = ['uploaded_batch'] * len(ids), 'one uploaded batch'
    if len(labels) != len(ids) or any(pd.isna(label) or not str(label).strip() for label in labels):
        raise ValueError('Every uploaded cell must have a nonempty batch ID.')
    return np.asarray([str(label).strip() for label in labels]), source


def reference_landmarks(st, scope):
    rng = np.random.default_rng(0)
    ids = []
    quota = max(1, REFERENCE_LIMIT // len(scope))
    for did in sorted(scope):
        ds = st.datasets[did]
        local = np.sort(rng.choice(ds.n, min(ds.n, quota), replace=False))
        ids.extend((local + ds.global_start).tolist())
    gids = np.asarray(ids, dtype=np.int64)
    values = np.asarray(st.Z[gids], dtype=np.float64)
    valid = np.isfinite(values).all(axis=1)
    return values[valid], gids[valid]


def align_batches(vectors, labels, reference, reference_ids=None, query_ids=None):
    labels = np.asarray(labels, dtype=str)
    query = np.asarray(vectors, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1] or len(query) != len(labels):
        raise ValueError('Batch-alignment coordinate shapes do not match.')
    if not np.isfinite(query).all() or not np.isfinite(reference).all() or len(reference) < 20:
        raise ValueError('Batch alignment requires finite coordinates and at least 20 reference landmarks.')
    output = query.copy()
    reports = []
    with threadpool_limits(limits=4):
        for label in dict.fromkeys(labels):
            positions = np.flatnonzero(labels == label)
            values = query[positions]
            report = {'batch_id': str(label), 'n_cells': len(values), 'status': 'skipped', 'reason': None,
                      'shift': [0.] * query.shape[1], 'shift_norm': 0., 'anchor_cells': 0, 'anchor_pairs': 0}
            if len(values) < MIN_BATCH:
                report['reason'] = f'At least {MIN_BATCH} usable cells per experimental batch are required.'
                reports.append(report)
                continue
            distances = pairwise_distances(values, reference)
            forward_k, reverse_k = min(10, len(reference)), min(3, len(values))
            forward = np.argsort(distances, axis=1, kind='stable')[:, :forward_k]
            reverse = np.argsort(distances, axis=0, kind='stable')[:reverse_k]
            pairs = [(i, j) for i, row in enumerate(forward) for j in row if i in reverse[:, j]]
            anchor_cells = sorted(set(i for i, _ in pairs))
            report.update(anchor_cells=len(anchor_cells), anchor_pairs=len(pairs),
                          median_nearest_before=float(np.median(distances.min(axis=1))))
            if len(anchor_cells) < max(10, int(np.ceil(len(values) * .2))):
                report['reason'] = 'Insufficient mutual-neighbor anchor coverage; vectors were retained unchanged.'
                reports.append(report)
                continue
            # Give each anchored query cell equal influence, regardless of how
            # many reference neighbors it pairs with.
            per_cell = [geometric_median(reference[[j for i, j in pairs if i == cell]] - values[cell]) for cell in anchor_cells]
            shift = geometric_median(per_cell)
            anchor_reference = np.unique([j for _, j in pairs])
            if len(anchor_reference) > 256:
                anchor_reference = anchor_reference[np.linspace(0, len(anchor_reference)-1, 256, dtype=int)]
            local_distances = pairwise_distances(reference[anchor_reference], reference)
            radius_index = min(10, len(reference) - 1)
            scale = float(np.median(np.partition(local_distances, radius_index, axis=1)[:, radius_index]))
            report.update(reference_local_radius=scale, reference_radius_probes=len(anchor_reference), proposed_shift_norm=float(np.linalg.norm(shift)))
            # Fail closed on a large displacement relative to local reference
            # variation. Better geometric proximity is not biological validation.
            if np.linalg.norm(shift) > max(1e-8, 2 * scale):
                report['reason'] = 'Estimated shift exceeds twice the local reference radius; alignment was skipped.'
                reports.append(report)
                continue
            mapped = values + shift
            after = pairwise_distances(mapped, reference).min(axis=1)
            if float(np.median(after)) > report['median_nearest_before'] + 1e-6:
                report['reason'] = 'Alignment worsened median reference proximity; vectors were retained unchanged.'
                reports.append(report)
                continue
            output[positions] = mapped
            report.update(status='applied', shift=shift.tolist(), shift_norm=float(np.linalg.norm(shift)),
                          median_nearest_after=float(np.median(after)),
                          anchor_examples=[{'query_id': str(query_ids[positions[i]]) if query_ids is not None else int(positions[i]),
                                            'reference_global_id': int(reference_ids[j]) if reference_ids is not None else int(j)} for i, j in pairs[:100]])
            reports.append(report)
    applied = sum(item['status'] == 'applied' for item in reports)
    signature = hashlib.sha256(np.ascontiguousarray(reference).tobytes()).hexdigest()
    return output.astype(np.float32), {'method': METHOD, 'status': 'applied' if applied == len(reports) else 'partial' if applied else 'skipped',
        'reference_landmarks': len(reference), 'reference_landmark_sha256': signature, 'reference_seed': 0,
        'parameters': {'forward_k': 10, 'reverse_k': 3, 'min_batch_cells': MIN_BATCH, 'min_anchor_cells': 10,
                       'min_anchor_fraction': .2, 'maximum_shift_local_radius_multiple': 2},
        'batches': reports, 'batch_count': len(reports), 'applied_batches': applied,
        'note': 'Experimental query-only robust MNN translation into frozen reference PCA. Reference atlases remain uncorrected. Shared populations are required; disease and technical shifts can be confounded. Reduced distance is not evidence of biological accuracy.'}
