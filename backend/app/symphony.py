"""Symphony soft assignments and reference-anchored mixture-of-experts mapping.

Equations follow immunogenomics/symphony src/utils.cpp (soft_cluster and
moe_correct_ref). The two-pass implementation aggregates complete batch
statistics before applying coefficients, independently of I/O chunk size.
"""
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits


def responsibilities(values, arrays):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Symphony requires finite PCA coordinates.')
    centers = np.asarray(arrays['symphony_centroids'], dtype=np.float64)
    zn = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-15)
    cn = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-15)
    return softmax(-2 * (1 - zn @ cn.T) / float(arrays['symphony_sigma'][0]), axis=1)


def fit_coefficients(chunks, arrays, levels):
    """chunks yields (N×D PCA, N batch labels); all rows participate."""
    if not 1 <= len(levels) <= 128 or len(set(levels)) != len(levels):
        raise ValueError('Symphony supports 1–128 experimental batches per mapping job; use library IDs, not individual cell IDs.')
    lookup = {str(level): i for i, level in enumerate(levels)}
    k, d = arrays['symphony_centroids'].shape
    counts = np.zeros((k, len(levels)), dtype=np.float64)
    sums = np.zeros((k, len(levels), d), dtype=np.float64)
    with threadpool_limits(limits=8):
        for values, labels in chunks:
            values = np.asarray(values, dtype=np.float64)
            labels = np.asarray(labels, dtype=str)
            if len(labels) != len(values):
                raise ValueError('Symphony batch labels and cell count disagree.')
            r = responsibilities(values, arrays)
            for label in np.unique(labels):
                if label not in lookup:
                    raise ValueError('Unknown Symphony query batch.')
                mask = labels == label
                b = lookup[label]
                counts[:, b] += r[mask].sum(axis=0)
                sums[:, b] += r[mask].T @ values[mask]
        gram = np.zeros((k, len(levels)+1, len(levels)+1))
        gram[:, 0, 0] = arrays['symphony_n_ref'] + counts.sum(axis=1)
        gram[:, 0, 1:] = counts
        gram[:, 1:, 0] = counts
        for b in range(len(levels)):
            gram[:, b+1, b+1] = counts[:, b] + 1.  # ridge, intercept unpenalized
        target = np.concatenate([(arrays['symphony_c_ref'] + sums.sum(axis=1))[:, None, :], sums], axis=1)
        beta = np.linalg.solve(gram, target)
    return np.transpose(beta[:, 1:, :], (1, 0, 2)), counts


def apply_coefficients(values, labels, arrays, beta, levels):
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=str)
    mapped = values.copy()
    lookup = {str(level): i for i, level in enumerate(levels)}
    with threadpool_limits(limits=8):
        r = responsibilities(values, arrays)
        for label in np.unique(labels):
            mask = labels == label
            mapped[mask] -= r[mask] @ beta[lookup[label]]
    if not np.isfinite(mapped).all():
        raise ValueError('Symphony mapping produced nonfinite coordinates.')
    return mapped.astype(np.float32)


def map_query(values, arrays, batch_ids=None, chunk_size=8192):
    values = np.asarray(values)
    if values.ndim != 2 or not len(values) or chunk_size < 1:
        raise ValueError('Symphony needs a nonempty cells × PCA matrix and positive chunk size.')
    labels = np.asarray(batch_ids if batch_ids is not None else ['query_batch']*len(values), dtype=str)
    if len(labels) != len(values) or any(not label.strip() for label in labels):
        raise ValueError('Every Symphony query cell needs a nonempty experimental batch ID.')
    levels = sorted(set(labels))
    beta, counts = fit_coefficients(((values[i:i+chunk_size], labels[i:i+chunk_size]) for i in range(0,len(values),chunk_size)), arrays, levels)
    output = np.empty(values.shape, dtype=np.float32)
    for start in range(0,len(values),chunk_size):
        output[start:start+chunk_size] = apply_coefficients(values[start:start+chunk_size], labels[start:start+chunk_size], arrays, beta, levels)
    return output, {'method':'symphony-moe-v1','status':'applied','reference_mapping':'Harmony reference + Symphony query mapping',
        'sigma':float(arrays['symphony_sigma'][0]),'ridge':1.,'batch_sizes':{label:int((labels==label).sum()) for label in levels},
        'clusters':int(counts.shape[0]),'chunk_invariant':True,
        'note':'Reference coordinates remain fixed. Query batch effects are estimated with reference-anchored mixture-of-experts regression. Novel states and small query batches may map unreliably; distance is not biological confidence.'}
