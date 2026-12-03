"""Mask robot and support points and prepare a camera-frame GSNet input."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class PreparedProposalInput:
    proposal_xyz: np.ndarray
    proposal_rgb: np.ndarray
    collision_xyz: np.ndarray
    robot_xyz: np.ndarray
    candidate_mask: np.ndarray
    source_indices: np.ndarray
    diagnostics: dict
    collision_candidate_mask: np.ndarray
    # Keep robot and support points for checking the nearest surface.
    scene_xyz: np.ndarray | None = None
    scene_candidate_mask: np.ndarray | None = None
    scene_object_ids: np.ndarray | None = None
    object_id_source: str = 'none'

    @property
    def has_candidates(self) -> bool:
        """Whether the scene contains an eligible grasp center."""
        return bool(self.candidate_mask.any())


def _xyz_array(value, name):
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] != 3 or array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must be a real numeric array of shape [N,3]')
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must contain only finite values')
    with np.errstate(over='ignore'):
        array = np.asarray(array, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must be representable as finite float32 values')
    return array


def _mask_array(value, count, name, default):
    if value is None:
        return np.full(count, default, dtype=np.bool_)
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.shape != (count,):
        raise ValueError(f'{name} must be a boolean array of shape [{count}]')
    return array


def prepare_proposal_input(xyz, rgb, robot_mask=None, workspace_mask=None,
                           support_mask=None, max_points=15000,
                           require_robot_mask=False, object_ids=None,
                           object_id_source='none'):
    """Sample proposal points in camera coordinates and retain the dense scene for collision
    checks. Source indices map sampled points to their input rows.
    """
    points = _xyz_array(xyz, 'xyz')
    colors = _xyz_array(rgb, 'rgb')
    if colors.shape != points.shape:
        raise ValueError('rgb must be row-aligned with xyz')
    raw_colors = np.asarray(rgb)
    if (raw_colors < 0).any() or (raw_colors > 1).any():
        raise ValueError('rgb must already be normalized to [0,1]')
    if isinstance(max_points, (bool, np.bool_)) or not isinstance(max_points, Integral) or max_points < 1:
        raise ValueError('max_points must be a positive integer')
    if not isinstance(require_robot_mask, (bool, np.bool_)):
        raise ValueError('require_robot_mask must be boolean')
    if require_robot_mask and robot_mask is None:
        raise ValueError('robot_mask is required and must include arm and gripper')
    count = len(points)
    robot = _mask_array(robot_mask, count, 'robot_mask', False)
    workspace = _mask_array(workspace_mask, count, 'workspace_mask', True)
    support = _mask_array(support_mask, count, 'support_mask', False)
    if object_id_source not in {'none', 'predicted', 'gsnet_foreground_geometry',
                                'proposal_foreground_geometry'}:
        raise ValueError('object_id_source must be none, predicted, or gsnet_foreground_geometry')
    if object_ids is None:
        if object_id_source != 'none':
            raise ValueError('object_ids is required when object_id_source is set')
        instances = np.full(count, -1, dtype=np.int64)
    else:
        instances = np.asarray(object_ids)
        if (instances.shape != (count,) or instances.dtype.kind not in 'iu'
                or (instances < -1).any() or (instances > np.iinfo(np.int64).max).any()):
            raise ValueError('object_ids must be integer [N] with -1 for unknown')
        instances = instances.astype(np.int64, copy=False)
        if object_id_source == 'none' and (instances >= 0).any():
            raise ValueError('Known object_ids require a non-empty object_id_source')
    environment_indices = np.flatnonzero(workspace & ~robot)
    source_indices = environment_indices
    if len(source_indices) > max_points:
        select = np.linspace(0, len(source_indices) - 1, int(max_points), dtype=np.int64)
        source_indices = source_indices[select]
    candidate_mask = ~support[source_indices]
    diagnostics = {
        'input_points': count,
        'workspace_points': int(workspace.sum()),
        'robot_points': int(robot.sum()),
        'robot_points_in_workspace': int((robot & workspace).sum()),
        'collision_points': len(environment_indices),
        'support_points_in_collision': int(support[environment_indices].sum()),
        'candidate_points_in_collision': int((~support[environment_indices]).sum()),
        'proposal_points': len(source_indices),
        'candidate_points': int(candidate_mask.sum()),
        'robot_mask_supplied': robot_mask is not None,
        'workspace_mask_supplied': workspace_mask is not None,
        'support_mask_supplied': support_mask is not None,
        'sampling': 'deterministic_source_order_uniform',
        'has_candidates': bool(candidate_mask.any()),
        'object_id_source': object_id_source,
        'predicted_instance_points': int((instances >= 0).sum()),
    }
    return PreparedProposalInput(
        proposal_xyz=points[source_indices],
        proposal_rgb=colors[source_indices],
        collision_xyz=points[environment_indices],
        robot_xyz=points[robot],
        candidate_mask=candidate_mask,
        source_indices=source_indices.copy(),
        diagnostics=diagnostics,
        collision_candidate_mask=~support[environment_indices],
        scene_xyz=points.copy(),
        scene_candidate_mask=(workspace & ~robot & ~support).copy(),
        scene_object_ids=instances.copy(),
        object_id_source=object_id_source,
    )


def filter_candidate_centers(centers, source_xyz, candidate_mask, max_distance=0.02):
    """Keep centers within the distance threshold whose nearest scene point is eligible. Ties with
    an ineligible point are rejected.
    """
    centers = _xyz_array(centers, 'centers')
    source = _xyz_array(source_xyz, 'source_xyz')
    if candidate_mask is None:
        raise ValueError('candidate_mask is required')
    eligible = _mask_array(candidate_mask, len(source), 'candidate_mask', False)
    if (isinstance(max_distance, (bool, np.bool_)) or not isinstance(max_distance, Real)
            or not np.isfinite(max_distance) or max_distance <= 0):
        raise ValueError('max_distance must be a finite positive metric distance')
    keep = np.zeros(len(centers), dtype=np.bool_)
    if not len(centers) or not len(source) or not eligible.any():
        return keep
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        for query_start in range(0, len(centers), 128):
            query = centers[query_start:query_start + 128].astype(np.float64)
            nearest_allowed = np.full(len(query), np.inf)
            nearest_blocked = np.full(len(query), np.inf)
            for source_start in range(0, len(source), 4096):
                source_block = source[source_start:source_start + 4096].astype(np.float64)
                allowed_block = eligible[source_start:source_start + 4096]
                delta = query[:, None, :] - source_block[None, :, :]
                squared = np.einsum('qnc,qnc->qn', delta, delta)
                if allowed_block.any():
                    nearest_allowed = np.minimum(nearest_allowed, squared[:, allowed_block].min(axis=1))
                if (~allowed_block).any():
                    nearest_blocked = np.minimum(nearest_blocked, squared[:, ~allowed_block].min(axis=1))
            keep[query_start:query_start + len(query)] = (
                (nearest_allowed <= float(max_distance) ** 2)
                & (nearest_allowed < nearest_blocked)
            )
        return keep

    # Compare squared distances for the nearest eligible and blocked points.
    query = centers.astype(np.float64)
    allowed_source = source[eligible].astype(np.float64, copy=False)
    allowed_tree = cKDTree(allowed_source)
    _, allowed_index = allowed_tree.query(query, k=1, p=2, eps=0, workers=1)
    allowed_delta = query - allowed_source[allowed_index]
    nearest_allowed_squared = np.einsum('ij,ij->i', allowed_delta, allowed_delta)
    if eligible.all():
        nearest_blocked = np.full(len(query), np.inf)
    else:
        blocked_source = source[~eligible].astype(np.float64, copy=False)
        blocked_tree = cKDTree(blocked_source)
        _, blocked_index = blocked_tree.query(query, k=1, p=2, eps=0, workers=1)
        blocked_delta = query - blocked_source[blocked_index]
        nearest_blocked = np.einsum('ij,ij->i', blocked_delta, blocked_delta)
    keep = ((nearest_allowed_squared <= float(max_distance) ** 2)
            & (nearest_allowed_squared < nearest_blocked))
    return keep
