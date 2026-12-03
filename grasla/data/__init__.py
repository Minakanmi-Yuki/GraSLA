"""Load demonstrations, normalize actions and states, and collate variable-length observations."""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
from ..resources import resource_path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

from ..grasp_selection import select_grasp_indices
from ..selection_cache import select_grasp_indices_cached


_GRASP_ROW_METADATA_KEYS = ('grasp_geometry_valid', 'grasp_geometry_known', 'grasp_object_ids')


class Normalizer:
    """Normalize arm actions by range and states by standard deviation. Preserve continuous gripper
    values during denormalization.
    """

    def __init__(self, stats: Mapping):
        state = stats.get('state', stats.get('proprio'))
        if state is None or 'action' not in stats:
            raise ValueError('Statistics require state/proprio mean/std and action min/max')
        self.state_mean = torch.as_tensor(state['mean'], dtype=torch.float32)
        self.state_std = torch.as_tensor(state['std'], dtype=torch.float32)
        self.action_min = torch.as_tensor(stats['action']['min'], dtype=torch.float32)
        self.action_max = torch.as_tensor(stats['action']['max'], dtype=torch.float32)
        for key in ('state_mean', 'state_std', 'action_min', 'action_max'):
            value = getattr(self, key)
            if value.ndim != 1 or not torch.isfinite(value).all():
                raise ValueError(f'{key} must be a finite vector')
        if self.state_mean.shape != self.state_std.shape or (self.state_std < 0).any():
            raise ValueError('Invalid state standard deviation')
        if self.action_min.shape != (7,) or self.action_max.shape != (7,):
            raise ValueError('Only 7D EE delta actions are supported; joint targets require conversion')
        if (self.action_max[:6] <= self.action_min[:6]).any():
            raise ValueError('Each arm action maximum must exceed its minimum')
        lo, hi = float(self.action_min[-1]), float(self.action_max[-1])
        if np.isclose(lo, 0) and np.isclose(hi, 1):
            self.binary_gripper = True
        elif np.isclose(lo, -1) and np.isclose(hi, 1):
            self.binary_gripper = False
        else:
            raise ValueError('Gripper statistics must declare either [0,1] or [-1,1]')

    @classmethod
    def from_config(cls, config):
        if not config.data.stats_path:
            raise ValueError('data.stats_path is required for normalization')
        payload = json.loads(Path(resource_path(config.data.stats_path, 'GRASLA_STATS_PATH')).read_text())
        if config.data.stats_key:
            if config.data.stats_key not in payload:
                raise KeyError(f'Statistics key not found: {config.data.stats_key}')
            payload = payload[config.data.stats_key]
        normalizer = cls(payload)
        if normalizer.state_mean.numel() != config.action.state_dim:
            raise ValueError('Statistics state width does not match action.state_dim')
        return normalizer

    def to_dict(self):
        return {'state': {'mean': self.state_mean.tolist(), 'std': self.state_std.tolist()},
                'action': {'min': self.action_min.tolist(), 'max': self.action_max.tolist()}}

    @staticmethod
    def _tensor(value, width):
        result = torch.as_tensor(value)
        if not result.is_floating_point():
            result = result.float()
        if result.ndim < 1 or result.shape[-1] != width or not torch.isfinite(result).all():
            raise ValueError(f'Expected finite input with last dimension {width}')
        return result

    def normalize_state(self, state):
        state = self._tensor(state, self.state_mean.numel())
        return (state - self.state_mean.to(state)) / (self.state_std.to(state) + 1e-6)

    def normalize_actions(self, actions):
        result = self._tensor(actions, 7).clone()
        low, high = self.action_min.to(result), self.action_max.to(result)
        result[..., :6] = (2 * (result[..., :6] - low[:6]) / (high[:6] - low[:6] + 1e-6) - 1).clamp(-1, 1)
        if self.binary_gripper:
            result[..., 6] = result[..., 6] * 2 - 1
        if (result[..., 6].abs() > 1.00001).any():
            raise ValueError('Gripper targets lie outside the encoding declared by statistics')
        return result

    def denormalize_actions(self, actions):
        result = self._tensor(actions, 7).clone()
        low, high = self.action_min.to(result), self.action_max.to(result)
        result[..., :6] = .5 * (result[..., :6] + 1) * (high[:6] - low[:6]) + low[:6]
        if self.binary_gripper:
            result[..., 6] = .5 * (result[..., 6] + 1)
        return result


def validate_manifest(payload, config):
    expected = {'schema_version': 1, 'coordinate_frame': config.data.coordinate_frame,
                'point_unit': 'metre', 'action_representation': config.action.representation,
                'action_frame': config.action.frame, 'actions_normalized': False,
                'states_normalized': False}
    for key, value in expected.items():
        if key not in payload or payload[key] != value:
            raise ValueError(f'Manifest {key} must be {value!r}, got {payload.get(key)!r}')
    if not isinstance(payload.get('episodes'), list) or not payload['episodes']:
        raise ValueError('Manifest requires a nonempty episodes list')


def _finite_array(value, name, shape_tail):
    result = np.asarray(value, dtype=np.float32)
    if result.ndim != len(shape_tail) + 1 or result.shape[1:] != tuple(shape_tail):
        raise ValueError(f'{name} must be [N,{",".join(map(str, shape_tail))}], got {result.shape}')
    if not np.isfinite(result).all():
        raise ValueError(f'{name} contains NaN/Inf')
    return result


def _length(value, available, name):
    value = np.asarray(value)
    if value.shape != () or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f'{name} must be an integer scalar')
    length = int(value)
    if length < 0 or length > available:
        raise ValueError(f'{name}={length} exceeds available size {available}')
    return length


def _integer_rows(value, name, length, shape_tail=()):
    result = np.asarray(value)
    if result.shape != (length, *shape_tail) or not np.issubdtype(result.dtype, np.integer):
        raise ValueError(f'{name} must be integer {list((length, *shape_tail))}')
    return result.astype(np.int64, copy=False)


def _boolean_rows(value, name, length):
    result = np.asarray(value)
    if result.dtype != np.bool_ or result.shape != (length,):
        raise ValueError(f'{name} must be boolean [{length}] aligned with grasps')
    return result


def _spatial_sample(arrays, config):
    if 'point_xyz' not in arrays:
        raise ValueError('Missing point_xyz: RGB-only datasets need calibrated depth/pointcloud sidecars')
    xyz = _finite_array(arrays['point_xyz'], 'point_xyz', (3,))
    n = _length(arrays.get('point_lengths', np.int64(len(xyz))), len(xyz), 'point_lengths')
    if n < 1:
        raise ValueError('A point cloud must have at least one valid point')
    num_views = config.point.num_views
    if config.data.max_points < num_views or config.data.max_points % num_views:
        raise ValueError('data.max_points must be divisible by point.num_views with at least one point per view')
    if 'point_view_ids' not in arrays:
        if num_views != 1:
            raise ValueError('point_view_ids is required when point.num_views > 1; regenerate multiview spatial sidecars')
        view_ids = np.zeros(len(xyz), dtype=np.int64)
    else:
        view_ids = _integer_rows(arrays['point_view_ids'], 'point_view_ids', len(xyz))
    if ((view_ids[:n] < 0) | (view_ids[:n] >= num_views)).any():
        raise ValueError(f'Valid point_view_ids must lie in [0, {num_views})')
    # Sample each view independently and use the same rows for every point attribute.
    per_view = config.data.max_points // num_views
    selected_by_view = []
    for view in range(num_views):
        indices = np.flatnonzero(view_ids[:n] == view)
        if len(indices):
            selected_by_view.append(indices[np.linspace(0, len(indices) - 1,
                                                        min(len(indices), per_view), dtype=np.int64)])
    selected = np.concatenate(selected_by_view)
    sample = {'point_xyz': torch.from_numpy(xyz[selected].copy()),
              'point_view_ids': torch.from_numpy(view_ids[selected].copy())}
    if 'point_pixel_rc' in arrays:
        pixel_rc = _integer_rows(arrays['point_pixel_rc'], 'point_pixel_rc', len(xyz), (2,))
        if (pixel_rc[:n] < 0).any():
            raise ValueError('Valid point_pixel_rc must contain nonnegative row/column coordinates')
        sample['point_pixel_rc'] = torch.from_numpy(pixel_rc[selected].copy())
    for key in ('point_rgb', 'point_normal', 'point_features'):
        if key not in arrays:
            continue
        value = np.asarray(arrays[key], dtype=np.float32)
        width = config.point.feature_dim if key == 'point_features' else 3
        value = _finite_array(value, key, (width,))
        if len(value) != len(xyz):
            raise ValueError(f'{key} length differs from point_xyz')
        if key == 'point_rgb' and (value.min() < 0 or value.max() > 1):
            raise ValueError('point_rgb must be in [0,1]; convert uint8 colors explicitly')
        sample[key] = torch.from_numpy(value[selected].copy())
    if config.point.backend == 'cached' and 'point_features' not in sample:
        raise ValueError('Cached Utonia backend requires aligned point_features')

    grasp_key = 'grasps' if 'grasps' in arrays else 'grasp_group_array'
    if grasp_key not in arrays:
        raise ValueError('Missing grasps/grasp_group_array; use explicit [0,17] for no candidates')
    grasps = _finite_array(arrays[grasp_key], 'grasps', (17,))
    k = _length(arrays.get('grasp_lengths', np.int64(len(grasps))), len(grasps), 'grasp_lengths')
    valid_grasps = grasps[:k]
    if config.grasp.encoder == 'gsnet_crop':
        from ..proposal_views import resolve_proposal_view_ids
        camera_names = np.asarray(arrays.get('camera_names')).tolist()
        source_ids = resolve_proposal_view_ids(camera_names, config.grasp.proposal_camera)
        if (len(camera_names) != num_views
                or np.asarray(arrays.get('proposal_camera')).tolist() != config.grasp.proposal_camera
                or np.asarray(arrays.get('proposal_cameras')).tolist() != [config.grasp.proposal_camera]
                or 'grasp_view_ids' not in arrays):
            raise ValueError('GSNet crop observations must explicitly bind the configured proposal camera')
        source_views = _integer_rows(arrays['grasp_view_ids'], 'grasp_view_ids', len(grasps))
        if (source_views != source_ids[0]).any():
            raise ValueError('GSNet crop candidates contain an unconfigured source camera; regenerate features')
    if k and (valid_grasps[:, 1:4] < 0).any():
        raise ValueError('Grasp width/height/depth must be nonnegative metres')
    # Require a rotation in SO(3) for each grasp.
    if k:
        rotations = valid_grasps[:, 4:13].reshape(-1, 3, 3)
        if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=2e-3) or not np.allclose(np.linalg.det(rotations), 1, atol=2e-3):
            raise ValueError('Valid grasp rotations must be proper orthonormal matrices')
    # Geometry labels are independent of the candidate presence mask.
    geometry_valid = _boolean_rows(arrays.get('grasp_geometry_valid',
        np.zeros(len(grasps), dtype=bool)), 'grasp_geometry_valid', len(grasps))
    geometry_known = _boolean_rows(arrays.get('grasp_geometry_known',
        np.zeros(len(grasps), dtype=bool)), 'grasp_geometry_known', len(grasps))
    if 'grasp_geometry_valid' not in arrays and geometry_known[:k].any():
        raise ValueError('grasp_geometry_known=True requires grasp_geometry_valid')
    object_ids = None
    if 'grasp_object_ids' in arrays:
        object_ids = _integer_rows(arrays['grasp_object_ids'], 'grasp_object_ids', len(grasps))
        if (object_ids[:k] < -1).any():
            raise ValueError('grasp_object_ids must be nonnegative object IDs or -1 for unknown')
    elif config.grasp.selection == 'object_balanced':
        raise ValueError('object_balanced selection requires grasp_object_ids')
    selection_metadata = dict(object_ids=None if object_ids is None else object_ids[:k],
        geometry_valid=geometry_valid[:k], geometry_known=geometry_known[:k])
    cache_dir = getattr(config.data, 'grasp_selection_cache_dir', '')
    order = (select_grasp_indices_cached(valid_grasps, config.grasp, cache_dir, **selection_metadata)
             if cache_dir else select_grasp_indices(valid_grasps, config.grasp, **selection_metadata))
    sample['grasps'] = torch.from_numpy(valid_grasps[order].copy())
    sample['grasp_geometry_valid'] = torch.from_numpy(geometry_valid[:k][order].copy())
    sample['grasp_geometry_known'] = torch.from_numpy(geometry_known[:k][order].copy())
    if object_ids is None:
        object_ids = np.full(len(grasps), -1, dtype=np.int64)
    sample['grasp_object_ids'] = torch.from_numpy(object_ids[:k][order].copy())
    if 'grasp_view_ids' in arrays:
        grasp_views = _integer_rows(arrays['grasp_view_ids'], 'grasp_view_ids', len(grasps))
        if ((grasp_views[:k] < 0) | (grasp_views[:k] >= num_views)).any():
            raise ValueError(f'Valid grasp_view_ids must lie in [0, {num_views})')
        sample['grasp_view_ids'] = torch.from_numpy(grasp_views[:k][order].copy())
    if 'grasp_local_features' in arrays:
        width = config.grasp.local_feature_dim
        if width < 1:
            raise ValueError('Set grasp.local_feature_dim to use supplied local features')
        local = _finite_array(arrays['grasp_local_features'], 'grasp_local_features', (width,))
        if len(local) != len(grasps):
            raise ValueError('Local features and grasp candidates must have identical lengths')
        mask = np.asarray(arrays.get('grasp_local_mask', np.ones(len(grasps), dtype=bool)))
        if mask.dtype != np.bool_ or mask.shape != (len(grasps),):
            raise ValueError('grasp_local_mask must be boolean [K]')
        if config.grasp.encoder == 'gsnet_crop' and not mask[:k].all():
            raise ValueError('Every valid grasp requires its GSNet crop feature; point-token fallback is disabled')
        sample['grasp_local_features'] = torch.from_numpy(local[:k][order].copy())
        sample['grasp_local_mask'] = torch.from_numpy(mask[:k][order].copy())
    elif 'grasp_local_mask' in arrays:
        raise ValueError('grasp_local_mask requires grasp_local_features')
    elif config.grasp.encoder == 'gsnet_crop':
        if k:
            raise ValueError('Missing GSNet crop256 features; re-export candidates with --local-features')
        sample['grasp_local_features'] = torch.empty((0, 256), dtype=torch.float32)
        sample['grasp_local_mask'] = torch.empty((0,), dtype=torch.bool)
    return sample


class EpisodeDataset(Dataset):
    """Load a normalized action chunk and its observation for each episode timestep. Steps beyond
    the episode repeat the final action and are masked from the loss.
    """

    def __init__(self, config, normalizer=None):
        self.config = config
        self._core_cache_size = getattr(config.data, 'core_cache_size', 1)
        if (isinstance(self._core_cache_size, bool) or not isinstance(self._core_cache_size, int)
                or self._core_cache_size < 0):
            raise ValueError('data.core_cache_size must be a nonnegative integer')
        self._core_cache = OrderedDict()
        self.path = Path(resource_path(config.data.manifest)).resolve()
        self.manifest = json.loads(self.path.read_text())
        validate_manifest(self.manifest, config)
        self.normalizer = normalizer if normalizer is not None else Normalizer.from_config(config)
        if self.normalizer.state_mean.numel() != config.action.state_dim:
            raise ValueError('Statistics state width does not match action.state_dim')
        self.episodes = []
        self.lengths = []
        for entry in self.manifest['episodes']:
            episode = dict(entry)
            episode['path'] = self._resolve(episode['path'])
            if 'spatial_dir' in episode:
                episode['spatial_dir'] = self._resolve(episode['spatial_dir'])
                if not episode['spatial_dir'].is_dir():
                    raise FileNotFoundError(episode['spatial_dir'])
            with np.load(episode['path'], allow_pickle=False) as arrays:
                state, actions, instructions = self._core(arrays)
                length = len(actions)
                if 'spatial_dir' not in episode:
                    if 'point_xyz' not in arrays.files:
                        raise ValueError(f"{episode['path']}: no point_xyz or spatial_dir")
                    if 'grasps' not in arrays.files and 'grasp_group_array' not in arrays.files:
                        raise ValueError(f"{episode['path']}: missing grasp candidates")
            if 'num_steps' in episode and episode['num_steps'] != length:
                raise ValueError('Manifest num_steps differs from episode length')
            self.episodes.append(episode)
            self.lengths.append(length)
        self.ends = np.cumsum(self.lengths)

    def _resolve(self, path):
        path = Path(path)
        return path if path.is_absolute() else self.path.parent / path

    def _core(self, arrays):
        for key in ('state', 'actions', 'instructions'):
            if key not in arrays:
                raise ValueError(f'Episode missing {key}; GraspNet-only data has no action trajectories')
        state = _finite_array(arrays['state'], 'state', (self.config.action.state_dim,))
        actions = _finite_array(arrays['actions'], 'actions', (self.config.action.action_dim,))
        if len(actions) < 1 or len(state) != len(actions):
            raise ValueError('state/actions require the same nonzero number of timesteps')
        instructions = np.asarray(arrays['instructions'])
        if instructions.dtype.kind not in ('U', 'S') or instructions.shape not in [(), (len(actions),)]:
            raise ValueError('instructions must be a UTF-8 scalar or [T] string array, without pickle')
        return state, actions, instructions

    def _load_core(self, episode_index):
        if episode_index in self._core_cache:
            self._core_cache.move_to_end(episode_index)
            return self._core_cache[episode_index]
        with np.load(self.episodes[episode_index]['path'], allow_pickle=False) as arrays:
            core = self._core(arrays)
        if self._core_cache_size:
            self._core_cache[episode_index] = core
            if len(self._core_cache) > self._core_cache_size:
                self._core_cache.popitem(last=False)
        return core

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        episode_index = int(np.searchsorted(self.ends, index, side='right'))
        start = 0 if episode_index == 0 else int(self.ends[episode_index - 1])
        t = index - start
        entry = self.episodes[episode_index]
        state, actions, instructions = self._load_core(episode_index)
        if 'spatial_dir' in entry:
            spatial_path = entry['spatial_dir'] / f'{t:06d}.npz'
            with np.load(spatial_path, allow_pickle=False) as arrays:
                spatial = {key: arrays[key] for key in _SPATIAL_KEYS if key in arrays.files}
        else:
            with np.load(entry['path'], allow_pickle=False) as arrays:
                spatial = {}
                for key in _SPATIAL_KEYS:
                    if key in arrays.files:
                        value = arrays[key]
                        # Packed camera metadata also carries time: camera_names
                        # [T,V], proposal_camera [T], proposal_cameras [T,1].
                        if value.ndim < 1 or len(value) != len(actions):
                            raise ValueError(f'Episode {key} must have time dimension T={len(actions)}')
                        if key in _GRASP_ROW_METADATA_KEYS and value.ndim != 2:
                            raise ValueError(f'Episode {key} must be [T,G]; single-frame [G] arrays belong in spatial_dir sidecars')
                        spatial[key] = value[t]
        sample = _spatial_sample(spatial, self.config)
        raw_instruction = instructions.item() if instructions.ndim == 0 else instructions[t]
        instruction = raw_instruction.decode('utf-8') if isinstance(raw_instruction, bytes) else str(raw_instruction)
        if not instruction.strip():
            raise ValueError('Language instruction cannot be empty')
        horizon = self.config.action.horizon
        valid = min(horizon, len(actions) - t)
        indices = np.minimum(np.arange(t, t + horizon), len(actions) - 1)
        sample.update(instruction=instruction,
                      state=self.normalizer.normalize_state(state[t].copy()),
                      actions=self.normalizer.normalize_actions(actions[indices].copy()),
                      action_mask=torch.arange(horizon) < valid)
        return sample


_SPATIAL_KEYS = ('camera_names', 'proposal_camera', 'proposal_cameras',
                 'point_xyz', 'point_rgb', 'point_normal', 'point_features', 'point_lengths',
                 'point_view_ids', 'point_pixel_rc',
                 'grasps', 'grasp_group_array', 'grasp_lengths', 'grasp_local_features',
                 'grasp_local_mask', 'grasp_view_ids', *_GRASP_ROW_METADATA_KEYS)


def collate_samples(samples):
    """Pad variable-length observations and build masks for points, grasps, and geometry labels."""
    if not samples:
        raise ValueError('Cannot collate an empty batch')
    batch = {'instructions': [s['instruction'] for s in samples],
             'state': torch.stack([s['state'] for s in samples])}
    for key, mask_key in [('point_xyz', 'point_mask'), ('grasps', 'grasp_mask')]:
        lengths = [len(s[key]) for s in samples]
        maximum = max(1, max(lengths))  # all-empty grasps keep a fully-masked slot
        output = samples[0][key].new_zeros((len(samples), maximum, samples[0][key].shape[-1]))
        mask = torch.zeros(len(samples), maximum, dtype=torch.bool)
        for i, (sample, length) in enumerate(zip(samples, lengths)):
            output[i, :length] = sample[key]
            mask[i, :length] = True
        batch[key], batch[mask_key] = output, mask
        if key == 'point_xyz':
            # Single-view samples default to camera zero.
            view_ids = torch.full((len(samples), maximum), -1, dtype=torch.int64)
            for i, (sample, length) in enumerate(zip(samples, lengths)):
                ids = sample.get('point_view_ids', torch.zeros(length, dtype=torch.int64))
                if ids.shape != (length,) or ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                    raise ValueError('point_view_ids must be integer [N] aligned with point_xyz')
                if (ids < 0).any():
                    raise ValueError('Unpadded point_view_ids must be nonnegative')
                view_ids[i, :length] = ids
            batch['point_view_ids'] = view_ids
            if any('point_pixel_rc' in sample for sample in samples):
                if not all('point_pixel_rc' in sample for sample in samples):
                    raise ValueError('Mixed presence of point_pixel_rc in a batch is ambiguous')
                pixel_rc = torch.full((len(samples), maximum, 2), -1, dtype=torch.int64)
                for i, (sample, length) in enumerate(zip(samples, lengths)):
                    rc = sample['point_pixel_rc']
                    if rc.shape != (length, 2) or rc.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                        raise ValueError('point_pixel_rc must be integer [N,2] aligned with point_xyz')
                    if (rc < 0).any():
                        raise ValueError('Unpadded point_pixel_rc must be nonnegative')
                    pixel_rc[i, :length] = rc
                batch['point_pixel_rc'] = pixel_rc
        elif any('grasp_view_ids' in sample for sample in samples):
            # Use -1 for grasps without source-camera metadata.
            grasp_views = torch.full((len(samples), maximum), -1, dtype=torch.int64)
            for i, (sample, length) in enumerate(zip(samples, lengths)):
                if 'grasp_view_ids' not in sample:
                    continue
                ids = sample['grasp_view_ids']
                if (ids.shape != (length,) or ids.dtype not in
                        (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                    raise ValueError('grasp_view_ids must be integer [G] aligned with grasps')
                if (ids < 0).any():
                    raise ValueError('Unpadded grasp_view_ids must be nonnegative')
                grasp_views[i, :length] = ids
            batch['grasp_view_ids'] = grasp_views
        if key == 'grasps':
            geometry_valid = torch.zeros(len(samples), maximum, dtype=torch.bool)
            geometry_known = torch.zeros_like(geometry_valid)
            object_ids = torch.full((len(samples), maximum), -1, dtype=torch.int64)
            for i, (sample, length) in enumerate(zip(samples, lengths)):
                for name, output in (('grasp_geometry_valid', geometry_valid),
                                     ('grasp_geometry_known', geometry_known)):
                    if name in sample:
                        value = sample[name]
                        if value.shape != (length,) or value.dtype != torch.bool:
                            raise ValueError(f'{name} must be boolean [G] aligned with grasps')
                        output[i, :length] = value
                if 'grasp_geometry_valid' not in sample and geometry_known[i, :length].any():
                    raise ValueError('grasp_geometry_known=True requires grasp_geometry_valid')
                if 'grasp_object_ids' in sample:
                    ids = sample['grasp_object_ids']
                    if (ids.shape != (length,) or ids.dtype not in
                            (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
                        raise ValueError('grasp_object_ids must be integer [G] aligned with grasps')
                    ids = ids.to(dtype=torch.int64)
                    if (ids < -1).any():
                        raise ValueError('grasp_object_ids must be nonnegative object IDs or -1 for unknown')
                    object_ids[i, :length] = ids
            batch['grasp_geometry_valid'] = geometry_valid
            batch['grasp_geometry_known'] = geometry_known
            batch['grasp_object_ids'] = object_ids
        extra_keys = ('point_rgb', 'point_normal', 'point_features') if key == 'point_xyz' else ('grasp_local_features',)
        for extra in extra_keys:
            present = [sample[extra] for sample in samples if extra in sample]
            if not present:
                continue
            if extra in ('point_rgb', 'point_normal', 'point_features') and len(present) != len(samples):
                raise ValueError(f'Mixed presence of {extra} in a batch is ambiguous')
            width = present[0].shape[-1]
            tensor = present[0].new_zeros((len(samples), maximum, width))
            local_mask = torch.zeros_like(mask)
            for i, sample in enumerate(samples):
                if extra in sample:
                    if sample[extra].shape != (lengths[i], width):
                        raise ValueError(f'{extra} must align with its token sequence')
                    tensor[i, :lengths[i]] = sample[extra]
                    if extra == 'grasp_local_features':
                        local_mask[i, :lengths[i]] = sample.get('grasp_local_mask', torch.ones(lengths[i], dtype=torch.bool))
            batch[extra] = tensor
            if extra == 'grasp_local_features':
                batch['grasp_local_mask'] = local_mask
    for key in ('actions', 'action_mask'):
        if any(key in sample for sample in samples):
            if not all(key in sample for sample in samples):
                raise ValueError(f'Mixed presence of {key}')
            batch[key] = torch.stack([sample[key] for sample in samples])
    return batch
