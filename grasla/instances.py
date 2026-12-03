"""Group GSNet foreground points by spatial connectivity in the world frame."""
from __future__ import annotations

import numpy as np


def group_foreground_points(point_clouds, foreground_masks, *, voxel_size=.005,
                            connection_radius=.025, min_points=20, proposal_backend='gsnet'):
    """Cluster occupied voxels across views and return row-aligned group IDs and clustering
    statistics. Background points and small components receive -1.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    object_id_source = proposal_backend + '_foreground_geometry'

    if (not np.isfinite(voxel_size) or voxel_size <= 0
            or not np.isfinite(connection_radius) or connection_radius < voxel_size):
        raise ValueError('Require finite voxel_size > 0 and connection_radius >= voxel_size')
    if isinstance(min_points, (bool, np.bool_)) or not isinstance(min_points, (int, np.integer)) or min_points < 1:
        raise ValueError('min_points must be a positive integer occupied-voxel count')
    if len(point_clouds) != len(foreground_masks):
        raise ValueError('Foreground mask and point-cloud view counts differ')
    clouds, masks = [], []
    for xyz, mask in zip(point_clouds, foreground_masks):
        xyz, mask = np.asarray(xyz), np.asarray(mask)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.dtype.kind not in 'fiu' or not np.isfinite(xyz).all():
            raise ValueError('World-frame points must be finite numeric [N,3] arrays')
        if mask.dtype != np.bool_ or mask.shape != (len(xyz),):
            raise ValueError('GSNet foreground masks must be boolean [N] aligned to points')
        clouds.append(xyz)
        masks.append(mask)
    counts = [int(mask.sum()) for mask in masks]
    labels = [np.full(len(xyz), -1, dtype=np.int64) for xyz in clouds]
    stats = {
        'source': object_id_source,
        'voxel_size_m': float(voxel_size),
        'connection_radius_m': float(connection_radius),
        'min_points': int(min_points),
        'input_rows_per_view': [len(xyz) for xyz in clouds],
        'foreground_rows_per_view': counts,
    }
    if not sum(counts):
        stats.update(occupied_voxels=0, retained_groups=0,
                     assigned_rows_per_view=[0] * len(clouds))
        return {'point_object_ids': labels, 'stats': stats}

    foreground = np.concatenate([xyz[mask].astype(np.float64, copy=False)
                                 for xyz, mask in zip(clouds, masks)], axis=0)
    scaled = np.floor(foreground / voxel_size)
    if (np.abs(scaled) >= np.iinfo(np.int64).max).any():
        raise ValueError('Point coordinates exceed the voxel integer range')
    voxels, inverse = np.unique(scaled.astype(np.int64), axis=0, return_inverse=True)
    # Order components by occupied voxel coordinates.
    centers = (voxels.astype(np.float64) + .5) * voxel_size
    edges = cKDTree(centers).query_pairs(connection_radius, output_type='ndarray')
    graph = coo_matrix((np.ones(len(edges), dtype=np.uint8),
                        (edges[:, 0], edges[:, 1])), shape=(len(voxels), len(voxels)))
    _, components = connected_components(graph, directed=False)
    sizes = np.bincount(components)
    retained = np.flatnonzero(sizes >= min_points)
    component_ids = np.full(len(sizes), -1, dtype=np.int64)
    component_ids[retained] = np.arange(len(retained), dtype=np.int64)
    foreground_ids = component_ids[components[inverse]]
    start = 0
    for out, mask, count in zip(labels, masks, counts):
        out[mask] = foreground_ids[start:start + count]
        start += count
    stats.update(occupied_voxels=len(voxels), retained_groups=len(retained),
                 assigned_rows_per_view=[int((x >= 0).sum()) for x in labels])
    return {'point_object_ids': labels, 'stats': stats}
