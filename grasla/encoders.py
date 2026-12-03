"""Encode multi-view point clouds as tokens paired with metric world coordinates."""
from __future__ import annotations

from contextlib import nullcontext
from fnmatch import fnmatchcase
import importlib
from pathlib import Path
from .resources import resource_path
import sys

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


USE_CUDA_FPS = True
USE_PACKED_VOXELS = True


def configure_trainability(module, frozen=False, patterns=()):
    """Patterns (glob or substring) select trainable backbone parameters explicitly."""
    matched = set()
    for name, parameter in module.named_parameters():
        hits = [p for p in patterns if fnmatchcase(name, p) or p in name]
        matched.update(hits)
        parameter.requires_grad_(bool(hits) if patterns else not frozen)
    missing = set(patterns) - matched
    if missing:
        raise ValueError(f'Trainable patterns matched no parameters: {sorted(missing)}')
    if not any(p.requires_grad for p in module.parameters()):
        module.eval()


def _clean_tensor(value, valid, name):
    if value.shape[:2] != valid.shape:
        raise ValueError(f'{name} shape must agree with its valid mask')
    if not torch.isfinite(value[valid]).all():
        raise ValueError(f'{name} contains nonfinite values in valid entries')
    return value.masked_fill(~valid.unsqueeze(-1), 0)


def _pack(rows, xyz_rows, hidden_dim, device, dtype):
    """Pack variable-sized token sets, retaining one masked slot for empty sets."""
    max_len = max(1, max(len(row) for row in rows))
    features = torch.zeros(len(rows), max_len, hidden_dim, device=device, dtype=dtype)
    # Keep metric geometry in float32 even when token projection uses autocast.
    xyz = torch.zeros(len(rows), max_len, 3, device=device, dtype=torch.float32)
    valid = torch.zeros(len(rows), max_len, device=device, dtype=torch.bool)
    for i, (row, coords) in enumerate(zip(rows, xyz_rows)):
        features[i, :len(row)] = row
        xyz[i, :len(row)] = coords
        valid[i, :len(row)] = True
    return features, xyz, valid


@torch.no_grad()
def _sample_point_indices_batched(xyz_rows, maximum):
    """Sample farthest points across a batch of views and return row indices for each view."""
    result = [torch.arange(min(len(xyz), maximum), device=xyz.device) for xyz in xyz_rows]
    active = [i for i, xyz in enumerate(xyz_rows) if len(xyz) > maximum]
    if not active:
        return result
    unpadded = [xyz_rows[i].detach().float() for i in active]
    centroids = torch.stack([xyz.mean(0) for xyz in unpadded])
    coords = pad_sequence(unpadded, batch_first=True)
    lengths = torch.tensor([len(xyz) for xyz in unpadded], device=coords.device)
    valid = torch.arange(coords.shape[1], device=coords.device)[None] < lengths[:, None]
    indexes = torch.empty((len(active), maximum), dtype=torch.long, device=coords.device)
    nearest = torch.full(valid.shape, float('inf'), device=coords.device).masked_fill(~valid, -float('inf'))
    farthest = ((coords - centroids[:, None]) ** 2).sum(-1).masked_fill(~valid, -float('inf')).argmax(-1)
    fused_indexes = None
    if USE_CUDA_FPS and coords.is_cuda:
        try:
            from .fps_cuda import sample_fps_cuda
            fused_indexes = sample_fps_cuda(coords, lengths, farthest, maximum)
        except Exception:
            pass
    if fused_indexes is not None:
        indexes = fused_indexes
    else:
        for i in range(maximum):
            indexes[:, i] = farthest
            centers = coords.gather(1, farthest[:, None, None].expand(-1, 1, 3))
            distance = ((coords - centers) ** 2).sum(-1)
            nearest = torch.minimum(nearest, distance)
            nearest.scatter_(1, farthest[:, None], -1)
            farthest = nearest.argmax(-1)
    for row, original in enumerate(active):
        result[original] = indexes[row]
    return result


class _BackboneEncoder(nn.Module):
    def train(self, mode=True):
        super().train(mode)
        if not self.backbone_trainable:
            self.backbone.eval()
        return self

    def _configure(self, config):
        configure_trainability(self.backbone, config.frozen, config.trainable_patterns)
        self.backbone_trainable = any(p.requires_grad for p in self.backbone.parameters())
        configure_trainability(self.projection, config.projection_frozen)

    def _context(self):
        return nullcontext() if self.backbone_trainable else torch.no_grad()


class PointEncoder(_BackboneEncoder):
    def __init__(self, config, hidden_dim, *, projection_factory=None):
        super().__init__()
        config.validate_resolution()
        self.config = config
        self.hidden_dim = hidden_dim
        repo = resource_path(config.repo_path, 'GRASLA_UTONIA_ROOT')
        if repo:
            if not Path(repo, 'utonia').is_dir():
                raise FileNotFoundError(f'Utonia package directory missing in {repo}')
            if repo not in sys.path:
                sys.path.insert(0, repo)
        try:
            utonia = importlib.import_module('utonia')
        except ImportError as exc:
            raise ImportError('Live Utonia requires its official package, spconv and '
                              'torch-scatter. Install the Utonia dependencies.') from exc
        checkpoint = utonia.load(resource_path(config.checkpoint, 'GRASLA_UTONIA_CHECKPOINT', allow_model_name=True), ckpt_only=True,
                                 custom_config={'enable_flash': config.enable_flash})
        architecture = checkpoint['config']
        if not architecture.get('enc_mode', False):
            raise ValueError('Expected an encoder-only Utonia checkpoint (enc_mode=True)')
        self.backbone = utonia.model.PointTransformerV3(**architecture)
        self.backbone.load_state_dict(checkpoint['state_dict'], strict=True)
        widths = architecture['enc_channels']
        if not 0 <= config.upcast_levels < len(widths):
            raise ValueError(f'point.upcast_levels must be in [0,{len(widths)-1}] for this checkpoint')
        feature_dim = sum(widths[-(config.upcast_levels + 1):])
        self.input_dim = int(architecture['in_channels'])
        if self.input_dim != 9:
            raise ValueError('This Utonia adapter expects checkpoint input [coord,rgb,normal] (9D)')
        self.feature_dim = feature_dim
        self.projection = (nn.Linear(feature_dim, hidden_dim) if projection_factory is None
                           else projection_factory(feature_dim, hidden_dim))
        self.view_embedding = nn.Embedding(config.num_views, hidden_dim) if config.num_views > 1 else None
        if self.view_embedding is not None:
            nn.init.normal_(self.view_embedding.weight, std=0.02)
            configure_trainability(self.view_embedding, config.projection_frozen)
        self._configure(config)

    def forward(self, batch):
        xyz = batch['point_xyz']
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[0] == 0:
            raise ValueError('point_xyz must be [B,N,3] with B > 0')
        valid = batch.get('point_mask', torch.ones(xyz.shape[:2], dtype=torch.bool, device=xyz.device)).bool()
        xyz = _clean_tensor(xyz, valid, 'point_xyz')
        view_ids = self._view_ids(batch, valid)
        return self._utonia(batch, xyz, valid, view_ids)

    def _view_ids(self, batch, valid):
        view_ids = batch.get('point_view_ids')
        if view_ids is None:
            if self.config.num_views > 1:
                raise ValueError('point_view_ids [B,N] is required when point.num_views > 1')
            return torch.zeros_like(valid, dtype=torch.long).masked_fill(~valid, -1)
        if (not isinstance(view_ids, torch.Tensor) or view_ids.shape != valid.shape
                or view_ids.dtype != torch.long or view_ids.device != valid.device):
            raise ValueError('point_view_ids must be int64 [B,N] on the point_xyz device')
        if ((view_ids[valid] < 0) | (view_ids[valid] >= self.config.num_views)).any():
            raise ValueError('Valid point_view_ids must be in [0, point.num_views)')
        return view_ids.masked_fill(~valid, -1)

    def _project_tokens(self, features, view):
        if self.config.backbone_precision == 'bf16':
            features = features.float()
        tokens = self.projection(features)
        if self.view_embedding is not None:
            tokens = tokens + self.view_embedding.weight[view].to(tokens)
        return tokens

    def _project_token_views(self, features, views):
        """Project sampled tokens and add the camera embedding for each view."""
        if len(features) != len(views):
            raise ValueError('features and views must contain the same number of entries')
        return [self._project_tokens(row, view) for row, view in zip(features, views)]

    @staticmethod
    def _optional(batch, name, xyz, valid):
        value = batch.get(name)
        if value is None:
            return torch.zeros_like(xyz)
        value = _clean_tensor(value, valid, name)
        if value.shape[-1] != 3:
            raise ValueError(f'{name} must have three channels')
        if name == 'point_rgb' and ((value[valid] < 0).any() or (value[valid] > 1).any()):
            raise ValueError('point_rgb must be normalized to [0,1]; convert uint8 RGB before calling')
        return value

    def _utonia(self, batch, xyz, valid, view_ids):
        """Pack camera views into voxel grids, encode them with Utonia, and restore world
        coordinates.
        """
        rgb = self._optional(batch, 'point_rgb', xyz, valid)
        normal = self._optional(batch, 'point_normal', xyz, valid)
        bulk = None
        if USE_PACKED_VOXELS:
            from .point_packing import pack_utonia_views
            bulk = pack_utonia_views(xyz, valid, view_ids, rgb, normal,
                num_views=self.config.num_views, coordinate_scale=self.config.coordinate_scale,
                grid_size=self.config.grid_size)
        coords, grids, feats, shifts, sample_ids, counts = [], [], [], [], [], []
        for b in (range(len(xyz)) if bulk is None else ()):
            for view in range(self.config.num_views):
                select = valid[b] & (view_ids[b] == view)
                source_indexes = select.nonzero().flatten()
                original = xyz[b].index_select(0, source_indexes).float()
                if not len(original):
                    continue
                low, high = original.amin(0), original.amax(0)
                shift = torch.stack([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]])
                coord = (original - shift) * self.config.coordinate_scale
                grid = torch.floor(coord / self.config.grid_size).long()
                grid = grid - grid.amin(0)
                unique, inverse = torch.unique(grid, dim=0, return_inverse=True)
                indexes = torch.arange(len(grid), device=grid.device)
                first = torch.full((len(unique),), len(grid), device=grid.device, dtype=torch.long)
                first.scatter_reduce_(0, inverse, indexes, reduce='amin', include_self=True)
                coord = coord[first]
                feature = torch.cat([coord, rgb[b].index_select(0, source_indexes)[first].float(),
                                     normal[b].index_select(0, source_indexes)[first].float()], -1)
                coords.append(coord)
                grids.append(unique)
                feats.append(feature)
                shifts.append(shift)
                sample_ids.append((b, view))
                counts.append(len(coord))
        if bulk is not None:
            packed, shifts, sample_ids, counts = bulk
        rows = [xyz.new_empty((0, self.hidden_dim)) for _ in range(len(xyz))]
        xyz_rows = [xyz.new_empty((0, 3)) for _ in range(len(xyz))]
        if not sample_ids:
            packed_output = _pack(rows, xyz_rows, self.hidden_dim, xyz.device,
                                  next(self.projection.parameters()).dtype)
            return packed_output
        if bulk is None:
            counts_tensor = torch.tensor(counts, device=xyz.device, dtype=torch.long)
            offsets = counts_tensor.cumsum(0)
            packed = {'coord': torch.cat(coords), 'grid_coord': torch.cat(grids),
                      'feat': torch.cat(feats), 'offset': offsets,
                      'batch': torch.repeat_interleave(torch.arange(len(counts), device=xyz.device),
                                                      counts_tensor, output_size=sum(counts))}
        # Restore the world coordinates of each hierarchy level.
        with self._context():
            with (torch.autocast(xyz.device.type, dtype=torch.bfloat16)
                  if self.config.backbone_precision == 'bf16' else nullcontext()):
                point = self.backbone(packed)
            # Join each child feature with its pooled parent feature.
            for _ in range(self.config.upcast_levels):
                if 'pooling_parent' not in point or 'pooling_inverse' not in point:
                    raise ValueError(f'{self.config.backend} output lacks traceable hierarchy required by upcast_levels')
                parent = point['pooling_parent']
                parent['feat'] = torch.cat([parent['feat'], point['feat'][point['pooling_inverse']]], -1)
                point = parent
        row_parts = [[] for _ in range(len(xyz))]
        xyz_parts = [[] for _ in range(len(xyz))]
        output_dtype = next(self.projection.parameters()).dtype
        view_features, view_coords = [], []
        # Reuse contiguous view ranges when the upcast returns the input point layout.
        contiguous_views = (point['batch'] is packed['batch']
                            and point['coord'] is packed['coord'])
        view_start = 0
        for encoded_b in range(len(sample_ids)):
            if contiguous_views:
                view_end = view_start + counts[encoded_b]
                select = slice(view_start, view_end)
            else:
                select = point['batch'] == encoded_b
            metric = point['coord'][select] / self.config.coordinate_scale + shifts[encoded_b]
            view_features.append(point['feat'][select])
            view_coords.append(metric)
            if contiguous_views:
                view_start = view_end
        selections = _sample_point_indices_batched(view_coords,
            self.config.max_tokens // self.config.num_views)
        selected_features, selected_coords = [], []
        for encoded_b in range(len(sample_ids)):
            features = view_features[encoded_b][selections[encoded_b]]
            selected_features.append(features)
            selected_coords.append(view_coords[encoded_b][selections[encoded_b]])
        projected_rows = self._project_token_views(selected_features, [view for _, view in sample_ids])
        for (original_b, _), row, metric in zip(sample_ids, projected_rows, selected_coords):
            row_parts[original_b].append(row)
            xyz_parts[original_b].append(metric)
            output_dtype = row.dtype
        for b in range(len(xyz)):
            if row_parts[b]:
                rows[b], xyz_rows[b] = torch.cat(row_parts[b]), torch.cat(xyz_parts[b])
        packed_output = _pack(rows, xyz_rows, self.hidden_dim, xyz.device, output_dtype)
        return packed_output
