"""Encode GSNet grasp poses and local features in the policy coordinate frame."""
from __future__ import annotations

import torch
from torch import nn

from .encoders import configure_trainability, _clean_tensor
from .grasp_selection import select_grasp_indices


def _candidate_metadata(value, shape, name, *, device, boolean=False):
    """Validate row-aligned candidate metadata."""
    if value is None:
        return None
    tensor = torch.as_tensor(value, device=device)
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f'{name} must have shape {tuple(shape)}')
    if boolean:
        if tensor.dtype != torch.bool:
            raise ValueError(f'{name} must contain boolean values')
    else:
        if tensor.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(f'{name} must contain integer object IDs (-1 means unknown)')
        tensor = tensor.long()
        if (tensor < -1).any():
            raise ValueError(f'{name} uses -1 for unknown IDs; IDs below -1 are invalid')
    return tensor


def transform_grasps(grasps, transform):
    """Transform grasp positions and orientations into the target frame."""
    tensor = torch.as_tensor(grasps)
    if not tensor.is_floating_point():
        tensor = tensor.float()
    if tensor.ndim != 2 or tensor.shape[-1] != 17:
        raise ValueError('GraspGroup rows must have shape [G,17]')
    matrix = torch.as_tensor(transform, device=tensor.device, dtype=tensor.dtype)
    if matrix.shape != (4, 4) or not torch.isfinite(matrix).all():
        raise ValueError('Coordinate transform must be a finite 4x4 SE(3) matrix')
    rotation = matrix[:3, :3]
    eye = torch.eye(3, device=tensor.device, dtype=tensor.dtype)
    if not (torch.allclose(matrix[3], matrix.new_tensor([0., 0., 0., 1.]), atol=1e-5)
            and torch.allclose(rotation.T @ rotation, eye, atol=1e-4)
            and torch.allclose(torch.linalg.det(rotation), matrix.new_tensor(1.), atol=1e-4)):
        raise ValueError('Coordinate transform must contain a proper rotation, not reflection/scaling')
    result = tensor.clone()
    result[:, 4:13] = (rotation.unsqueeze(0) @ tensor[:, 4:13].reshape(-1, 3, 3)).reshape(-1, 9)
    result[:, 13:16] = tensor[:, 13:16] @ rotation.T + matrix[:3, 3]
    return result


def from_grasp_group(group, *, transform=None, local_features=None, local_mask=None,
                     geometry_valid=None, geometry_known=None, object_ids=None):
    """Convert an unbatched GraspGroup, array, or tensor to a policy sample. Local features and
    geometry labels follow the row order of the supplied grasps.
    """
    if group is None:
        group = torch.empty(0, 17)
    array = getattr(group, 'grasp_group_array', group)
    grasps = torch.as_tensor(array, dtype=torch.float32).clone()
    if grasps.ndim != 2 or grasps.shape[-1] != 17:
        raise ValueError('Expected a GraspGroup or [G,17] array')
    if not torch.isfinite(grasps).all():
        raise ValueError('Grasp candidates must be finite')
    if transform is not None:
        grasps = transform_grasps(grasps, transform)
    result = {'grasps': grasps, 'grasp_mask': torch.ones(len(grasps), dtype=torch.bool,
                                                      device=grasps.device)}
    if local_features is not None:
        features = torch.as_tensor(local_features, dtype=torch.float32, device=grasps.device).clone()
        if features.ndim != 2 or len(features) != len(grasps):
            raise ValueError('Local features must have one row for each final grasp candidate')
        available = (torch.ones(len(grasps), dtype=torch.bool, device=grasps.device) if local_mask is None
                     else torch.as_tensor(local_mask, dtype=torch.bool, device=grasps.device))
        if available.shape != (len(grasps),) or not torch.isfinite(features[available]).all():
            raise ValueError('Invalid local feature mask or nonfinite available local features')
        result['grasp_local_features'] = features.masked_fill(~available[:, None], 0)
        result['grasp_local_mask'] = available
    elif local_mask is not None:
        raise ValueError('local_mask requires local_features')
    for name, value, boolean in (
            ('grasp_geometry_valid', geometry_valid, True),
            ('grasp_geometry_known', geometry_known, True),
            ('grasp_object_ids', object_ids, False)):
        metadata = _candidate_metadata(value, (len(grasps),), name,
                                       device=grasps.device, boolean=boolean)
        if metadata is not None:
            result[name] = metadata.clone()
    if geometry_valid is None and geometry_known is not None and result['grasp_geometry_known'].any():
        raise ValueError('Known geometry checks require geometry_valid')
    return result


class GSNetGraspEncoder(nn.Module):
    """Encode each grasp pose together with its frozen 256-dimensional GSNet crop descriptor."""

    def __init__(self, config, hidden_dim):
        super().__init__()
        from .vision_projection import VisionProjection

        if config.local_feature_dim != 256:
            raise ValueError('GSNetGraspEncoder requires grasp.local_feature_dim=256')
        self.config = config
        self.hidden_dim = hidden_dim
        self.geometry = nn.Sequential(nn.Linear(16, hidden_dim), nn.GELU(),
                                       nn.Linear(hidden_dim, hidden_dim))
        self.local_projection = VisionProjection(256, hidden_dim, dropout=0.1)
        self.geometry_embedding = nn.Embedding(2, hidden_dim)
        configure_trainability(self, config.frozen)

    def train(self, mode=True):
        super().train(mode and not self.config.frozen)
        return self

    def forward(self, batch):
        grasps = batch.get('grasps')
        if (not isinstance(grasps, torch.Tensor) or grasps.ndim != 3
                or grasps.shape[-1] != 17 or grasps.shape[0] == 0
                or not grasps.is_floating_point()):
            raise ValueError('grasps must be a floating-point tensor [B,K,17] with B > 0')
        if grasps.device != self.local_projection.skip.weight.device:
            raise ValueError('Grasps and GSNetGraspEncoder must be on the same device')
        valid = batch.get('grasp_mask')
        if valid is None:
            valid = torch.ones(grasps.shape[:2], dtype=torch.bool, device=grasps.device)
        elif (not isinstance(valid, torch.Tensor) or valid.dtype != torch.bool
              or valid.shape != grasps.shape[:2] or valid.device != grasps.device):
            raise ValueError('grasp_mask must be boolean [B,K] on the grasps device')
        grasps = _clean_tensor(grasps, valid, 'grasps')

        geometry_valid = _candidate_metadata(batch.get('grasp_geometry_valid'), valid.shape,
            'grasp_geometry_valid', device=grasps.device, boolean=True)
        geometry_known = _candidate_metadata(batch.get('grasp_geometry_known'), valid.shape,
            'grasp_geometry_known', device=grasps.device, boolean=True)
        object_ids = _candidate_metadata(batch.get('grasp_object_ids'), valid.shape,
            'grasp_object_ids', device=grasps.device)
        geometry_known = torch.zeros_like(valid) if geometry_known is None else geometry_known & valid
        if geometry_valid is None:
            if geometry_known.any():
                raise ValueError('Known geometry checks require grasp_geometry_valid')
            geometry_valid = torch.zeros_like(valid)
        if self.config.selection == 'object_balanced' and valid.any():
            if object_ids is None:
                raise ValueError('object_balanced selection requires explicit grasp_object_ids')

        local = batch.get('grasp_local_features')
        available = batch.get('grasp_local_mask')
        if available is None:
            if valid.any():
                raise ValueError('Every valid grasp requires an explicit grasp_local_mask=True')
            available = torch.zeros_like(valid)
        elif (not isinstance(available, torch.Tensor) or available.dtype != torch.bool
              or available.shape != valid.shape or available.device != grasps.device):
            raise ValueError('grasp_local_mask must be boolean [B,K] on the grasps device')
        if (valid & ~available).any():
            raise ValueError('Every valid grasp requires a GSNet crop feature')
        available = available & valid
        if local is None:
            if available.any():
                raise ValueError('Every valid grasp requires grasp_local_features[B,K,256]')
            local = self.local_projection.skip.weight.new_zeros((*valid.shape, 256))
        elif (not isinstance(local, torch.Tensor) or local.shape != (*valid.shape, 256)
              or not local.is_floating_point() or local.device != grasps.device):
            raise ValueError('grasp_local_features must be floating-point [B,K,256] on the grasps device')
        local = _clean_tensor(local.detach().to(dtype=self.local_projection.skip.weight.dtype), valid,
                              'GSNet crop features')
        if grasps.shape[1] == 0:
            return (self.local_projection.skip.weight.new_zeros((len(grasps), 1, self.hidden_dim)),
                    valid.new_zeros((len(grasps), 1)))

        if grasps.shape[1] > self.config.max_candidates:
            selected = torch.zeros((len(grasps), self.config.max_candidates), dtype=torch.long,
                                   device=grasps.device)
            selected_valid = torch.zeros_like(selected, dtype=torch.bool)
            for index in range(len(grasps)):
                rows = valid[index].nonzero(as_tuple=True)[0]
                chosen = select_grasp_indices(
                    grasps[index, rows].detach().float().cpu().numpy(), self.config,
                    object_ids=(object_ids[index, rows].detach().cpu().numpy()
                                if object_ids is not None else None),
                    geometry_valid=geometry_valid[index, rows].detach().cpu().numpy(),
                    geometry_known=geometry_known[index, rows].detach().cpu().numpy())
                chosen = torch.as_tensor(chosen, dtype=torch.long, device=grasps.device)
                selected[index, :len(chosen)] = rows[chosen]
                selected_valid[index, :len(chosen)] = True
            grasps = grasps.gather(1, selected[..., None].expand(-1, -1, 17))
            valid = valid.gather(1, selected) & selected_valid
            available = available.gather(1, selected) & valid
            geometry_valid = geometry_valid.gather(1, selected)
            geometry_known = geometry_known.gather(1, selected) & valid
            if object_ids is not None:
                object_ids = object_ids.gather(1, selected)
            local = local.gather(1, selected[..., None].expand(-1, -1, 256))

        # Object IDs are used for sampling.
        geometry = _clean_tensor(grasps[..., :16].to(dtype=self.geometry[0].weight.dtype),
                                 valid, 'grasp geometry')
        geometry_term = self.geometry(geometry)
        local_term = self.local_projection(local)
        tokens = geometry_term + local_term
        status = self.geometry_embedding(geometry_valid.long())
        tokens = tokens + status.masked_fill(~geometry_known[..., None], 0)
        return tokens.masked_fill(~valid[..., None], 0), valid
