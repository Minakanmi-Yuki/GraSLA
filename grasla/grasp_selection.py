"""Select grasp candidates using the predicted spatial groups in a shared world frame."""
from __future__ import annotations

import numpy as np


def _boolean_rows(value, n, name):
    if value is None:
        return np.zeros(n, dtype=bool)
    result = np.asarray(value)
    if result.dtype != np.bool_ or result.shape != (n,):
        raise ValueError(f'{name} must be boolean [G]')
    return result


def _canonical_rows(grasps, rows):
    # Break equal-score ties by position and pose.
    values = np.column_stack((-grasps[rows, 0], grasps[rows, 13:16], grasps[rows, 1:13]))
    order = np.lexsort(tuple(values[:, i] for i in range(values.shape[1] - 1, -1, -1)))
    return rows[order]


def _ordered_group(grasps, rows, mode, limit):
    ordered = _canonical_rows(grasps, rows)
    if mode == 'score' or len(ordered) < 2:
        return ordered[:limit].tolist()
    xyz = grasps[ordered, 13:16].astype(np.float64)
    distances = np.full(len(ordered), np.inf)
    selected = []
    used = np.zeros(len(ordered), dtype=bool)
    next_row = 0
    for _ in range(min(limit, len(ordered))):
        selected.append(int(ordered[next_row]))
        distances = np.minimum(distances, np.square(xyz - xyz[next_row]).sum(axis=1))
        used[next_row] = True
        distances[used] = -np.inf
        next_row = int(distances.argmax())
    return selected


def _interleave(queues, limit):
    out, cursor = [], [0] * len(queues)
    while len(out) < limit:
        advanced = False
        for j, queue in enumerate(queues):
            if cursor[j] < len(queue):
                out.append(queue[cursor[j]])
                cursor[j] += 1
                advanced = True
                if len(out) == limit:
                    break
        if not advanced:
            break
    return out


def select_grasp_indices(grasps, config, *, object_ids=None,
                         geometry_valid=None, geometry_known=None):
    """Distribute the grasp budget across groups and sample candidate centers within each group."""
    config.validate_selection()
    g = np.asarray(grasps)
    if g.ndim != 2 or g.shape[1] != 17 or not np.isfinite(g).all():
        raise ValueError('Selector requires finite grasps [G,17]')
    n = len(g)
    known = _boolean_rows(geometry_known, n, 'grasp_geometry_known')
    valid = _boolean_rows(geometry_valid, n, 'grasp_geometry_valid')
    if geometry_valid is None and known.any():
        raise ValueError('Known geometry requires grasp_geometry_valid')
    ids = None
    if object_ids is not None:
        ids = np.asarray(object_ids)
        if ids.shape != (n,) or ids.dtype.kind not in 'iu' or (ids < -1).any():
            raise ValueError('grasp_object_ids must be integer [G], with -1 for unknown')
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if config.selection == 'score':
        return np.argsort(-g[:, 0], kind='stable')[:config.max_candidates].astype(np.int64)
    if ids is None:
        raise ValueError('object_balanced requires explicit predicted grasp_object_ids')
    grouped = [np.flatnonzero(ids == label) for label in np.unique(ids)]
    # Allocate remaining slots in spatial order, with unknown instances last.
    def group_key(rows):
        canonical = _canonical_rows(g, rows)
        center = g[canonical, 13:16].astype(np.float64).mean(0)
        signature = tuple(sorted(tuple(g[i, :16].tolist()) + (bool(known[i]), bool(valid[i]))
                                 for i in rows))
        return (int(ids[rows[0]] < 0), *center.tolist(), signature)
    grouped.sort(key=group_key)
    queues = []
    for rows in grouped:
        if config.balance_geometry_status:
            strata = [rows[known[rows] & valid[rows]],
                      rows[known[rows] & ~valid[rows]], rows[~known[rows]]]
        else:
            strata = [rows]
        queues.append(_interleave([
            _ordered_group(g, part, config.object_within_group_sampling, config.max_candidates)
            for part in strata if len(part)], config.max_candidates))
    return np.asarray(_interleave(queues, config.max_candidates), dtype=np.int64)
