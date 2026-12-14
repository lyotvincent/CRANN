"""Donor-paired pseudobulk contrasts on shared reference genes."""
import h5py
import numpy as np
from anndata.io import read_elem, sparse_dataset
from scipy import sparse
from scipy.stats import t


METHOD = "paired_pseudobulk_t_bh"
_UNKNOWN = {"", "unknown", "not reported", "unreported", "na", "n/a", "nan", "none", "missing"}


def _storage(node):
    return sparse_dataset(node) if isinstance(node, h5py.Group) else node


def _read_counts(handle, ids, columns):
    node = handle.get("layers/counts")
    if node is None:
        node = handle["X"]
        totals = handle.get("obs/total_counts")
        # The reference preprocessing logs counts after library-size normalization to 10,000.
        if totals is None or "uns/log1p" not in handle:
            data = sparse.csr_matrix(_storage(node)[ids, :], dtype=np.float64)
            nearest = np.rint(data.data)
            bad = ~np.isfinite(data.data) | (data.data < 0) | (data.data != nearest)
        else:
            data = sparse.csr_matrix(_storage(node)[ids, :], dtype=np.float64)
            totals = np.asarray(totals[ids], dtype=np.float64)
            recovered = np.expm1(data.data) * np.repeat(totals / 10_000, np.diff(data.indptr))
            nearest = np.rint(recovered)
            # Reject rows that are inconsistent with integer counts at the stored size factor.
            bad = ~np.isfinite(recovered) | (nearest < 1) | (np.abs(recovered - nearest) > .05)
            retained = np.bincount(
                np.repeat(np.arange(len(ids)), np.diff(data.indptr)),
                weights=np.where(bad, 0, nearest), minlength=len(ids),
            )
            scales = np.divide(10_000, retained, out=np.zeros_like(retained), where=retained > 0)
            round_trip = np.log1p(np.where(bad, 0, nearest) * np.repeat(scales, np.diff(data.indptr)))
            bad |= np.abs(round_trip - data.data) > 1e-4
    else:
        data = sparse.csr_matrix(_storage(node)[ids, :], dtype=np.float64)
        nearest = np.rint(data.data)
        bad = ~np.isfinite(data.data) | (data.data < 0) | (data.data != nearest)
    bad_rows = np.unique(np.searchsorted(data.indptr[1:], np.flatnonzero(bad), side="right"))
    valid = np.ones(len(ids), dtype=bool)
    valid[bad_rows] = False
    data.data = np.where(bad, 0, nearest)
    return data[:, columns], valid


def _aggregate(handle, ids, donor, donor_codes, columns):
    positions = np.searchsorted(donor_codes, donor)
    use = np.isin(donor, donor_codes)
    ids, positions = ids[use], positions[use]
    counts = np.zeros((len(donor_codes), len(columns)), dtype=np.float64)
    for start in range(0, len(ids), 256):
        rows, valid = _read_counts(handle, ids[start:start + 256], columns)
        row_positions = positions[start:start + 256][valid]
        membership = sparse.csr_matrix(
            (np.ones(len(row_positions)), (row_positions, np.arange(len(row_positions)))),
            shape=(len(donor_codes), len(row_positions)),
        )
        counts += (membership @ rows[valid]).toarray()
    return counts


def _atlas_pairs(path, target_ids, background_ids, columns):
    with h5py.File(path, "r") as handle:
        node = handle.get("obs/donor_id")
        if node is None:
            return None
        if isinstance(node, h5py.Group) and "codes" in node and "categories" in node:
            categories = read_elem(node["categories"])
            good = np.array([str(value).strip().lower() not in _UNKNOWN for value in categories])
            # Read a contiguous block for HDF5 rather than gathering thousands of scalars.
            codes = node["codes"][:]
        else:
            donors = np.asarray(read_elem(node), dtype=str)
            categories, codes = np.unique(donors, return_inverse=True)
            good = np.array([value.strip().lower() not in _UNKNOWN for value in categories])
        selected, background = codes[target_ids], codes[background_ids]
        donors = np.intersect1d(selected[selected >= 0], background[background >= 0])
        donors = donors[good[donors]]
        if len(donors) < 2:
            return None
        a = _aggregate(handle, target_ids, selected, donors, columns)
        b = _aggregate(handle, background_ids, background, donors, columns)
        valid = (a.sum(axis=1) > 0) & (b.sum(axis=1) > 0)
        return a[valid], b[valid]


def fit(paths_and_groups, n_genes):
    pairs = []
    for path, ids_a, ids_b, columns in paths_and_groups:
        if not h5py.is_hdf5(path):
            continue
        pair = _atlas_pairs(path, ids_a, ids_b, columns)
        if pair is not None and len(pair[0]) >= 2:
            pairs.append(pair)
    if len(pairs) < 2:
        return None
    a = np.vstack([pair[0] for pair in pairs])
    b = np.vstack([pair[1] for pair in pairs])
    # Pair differences remove the donor intercept, which also absorbs the donor's atlas.
    difference_by_donor = np.log2(1 + 1e6 * a / a.sum(axis=1, keepdims=True))
    difference_by_donor -= np.log2(1 + 1e6 * b / b.sum(axis=1, keepdims=True))
    tested = np.flatnonzero(np.count_nonzero((a > 0) | (b > 0), axis=0) >= 2)
    if not len(tested):
        return None
    differences = difference_by_donor[:, tested]
    effect = differences.mean(axis=0)
    error = differences.std(axis=0, ddof=1) / np.sqrt(len(a))
    estimable = error > 1e-10
    if not estimable.any():
        return None
    tested, effect, error = tested[estimable], effect[estimable], error[estimable]
    score = effect / error
    pval = 2 * t.sf(np.abs(score), df=len(a) - 1)
    ranked = np.argsort(pval, kind="stable")[:n_genes]
    return tested, effect, score, pval, ranked, len(a), len(pairs)

