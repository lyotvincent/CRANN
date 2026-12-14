"""Deterministic subgroup queries in the frozen reference space; no cell sampling."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances, silhouette_score
from threadpoolctl import threadpool_limits


def pooled_neighbor_order(batches, fractions, limit):
    """Interleave each subgroup's distance-ranked hits in proportion to its size."""
    positions = [0] * len(batches)
    served = [0] * len(batches)
    selected, used = [], set()
    while len(selected) < limit:
        choices = []
        for index, batch in enumerate(batches):
            while positions[index] < len(batch) and batch[positions[index]][0] in used:
                positions[index] += 1
            if positions[index] < len(batch):
                gid, distance = batch[positions[index]]
                choices.append(((served[index] + .5) / fractions[index], distance, index, gid))
        if not choices:
            break
        _, _, index, gid = min(choices)
        selected.append(gid)
        used.add(gid)
        served[index] += 1
        positions[index] += 1
    return selected


def geometric_median(values):
    values = np.asarray(values, dtype=np.float64)
    center = np.median(values, axis=0)
    for _ in range(200):
        distances = np.linalg.norm(values - center, axis=1)
        weights = 1 / np.maximum(distances, 1e-8)
        updated = np.average(values, axis=0, weights=weights)
        if np.linalg.norm(updated - center) <= 1e-6 * max(1, np.linalg.norm(center)):
            return updated
        center = updated
    return center


def _fit(values, count, seed):
    labels = KMeans(n_clusters=count, n_init=5, random_state=seed).fit_predict(values)
    for _ in range(30):
        ids = np.unique(labels)
        centers = np.array([geometric_median(values[labels == index]) for index in ids])
        updated = np.argmin(np.linalg.norm(values[:, None] - centers[None], axis=2), axis=1)
        # Tied/duplicate centers can leave a cluster empty; collapse it safely.
        _, updated = np.unique(updated, return_inverse=True)
        if np.array_equal(updated, labels):
            break
        labels = updated
    return labels


def summarize_groups(values, local_ids, group_count=0, seed=0):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(local_ids) or not len(values) or not np.isfinite(values).all():
        raise ValueError('All selected cells need finite reference-model coordinates.')
    if not isinstance(group_count, int) or not 0 <= group_count <= 6:
        raise ValueError('Use automatic grouping (0) or 1–6 subgroups.')
    if group_count > len(values):
        raise ValueError('The subgroup count cannot exceed the selected cell count.')
    labels = np.zeros(len(values), dtype=int)
    scores = []
    with threadpool_limits(limits=1):
        unique = len(np.unique(values, axis=0))
        if group_count:
            labels = _fit(values, min(group_count, unique), seed) if unique > 1 and group_count > 1 else labels
        elif len(values) >= 6 and unique > 1:
            distances = pairwise_distances(values)
            np.fill_diagonal(distances, 0)
            candidates = []
            minimum = max(3, int(np.ceil(len(values) * .01)))
            for count in range(2, min(6, unique, len(values) // minimum) + 1):
                candidate = _fit(values, count, seed)
                sizes = np.bincount(candidate)
                if len(sizes) < 2 or sizes.min() < minimum:
                    continue
                score = float(silhouette_score(distances, candidate, metric='precomputed'))
                scores.append({'groups': len(sizes), 'silhouette': score})
                candidates.append((score, candidate))
            if candidates:
                best = max(score for score, _ in candidates)
                if best >= .25:
                    # Prefer fewer groups if separation is almost as good.
                    labels = min((candidate for score, candidate in candidates if score >= best - .03), key=lambda item: len(np.unique(item)))
    groups = []
    for index in np.unique(labels):
        member_positions = np.flatnonzero(labels == index)
        center = geometric_median(values[member_positions])
        radii = np.linalg.norm(values[member_positions] - center, axis=1)
        groups.append({'local_ids': [int(local_ids[i]) for i in member_positions], 'center': center.tolist(),
                       'n_cells': len(member_positions), 'fraction': len(member_positions) / len(values),
                       'median_radius': float(np.median(radii)), 'p90_radius': float(np.quantile(radii, .9))})
    groups.sort(key=lambda item: (-item['n_cells'], item['local_ids'][0]))
    for index, group in enumerate(groups):
        group['id'] = index + 1
    return groups, {'method': 'k-medians refinement with geometric-median centers', 'all_cells_used': len(values),
                    'requested_groups': group_count, 'actual_groups': len(groups), 'seed': seed,
                    'auto_scores': scores, 'auto_min_silhouette': .25, 'auto_min_group_cells': max(3, int(np.ceil(len(values) * .01))),
                    'note': 'Exploratory groups in reference PCA space, not validated biological subtypes. No selected cells are discarded. Automatic mode can miss rare or continuous states.'}
