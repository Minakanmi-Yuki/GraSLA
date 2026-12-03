"""Generate GSNet grasps in the camera frame and evaluate them against the observed scene geometry."""
from __future__ import annotations

import importlib
import importlib.util
import hashlib
import gc
from functools import lru_cache
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .proposal_input import PreparedProposalInput, filter_candidate_centers


GSNET_LOCAL_FEATURE_DIM = 256


def _local_feature_rows(value, count):
    features = np.asarray(value, dtype=np.float32)
    if features.shape != (count, GSNET_LOCAL_FEATURE_DIM) or not np.isfinite(features).all():
        raise ValueError('GSNet local_features must be finite [G,256] aligned with decoded rows')
    return features


def _positive(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


def _bool_rows(value, count, name):
    array = np.asarray(value)
    if array.dtype != np.bool_ or array.shape != (count,):
        raise ValueError(f'{name} must be boolean [{count}]')
    return array


def _grasp_rows(value):
    rows = np.asarray(value)
    if rows.ndim != 2 or rows.shape[1] != 17 or rows.dtype.kind not in 'fiu' or not np.isfinite(rows).all():
        raise ValueError('Decoded grasps must be finite numeric [G,17]')
    return rows.astype(np.float32, copy=False)


def scene_center_mask(grasps, scene, max_distance=.02):
    """Reject support/robot centers, retaining support in collision geometry."""
    if scene.scene_xyz is not None and scene.scene_candidate_mask is not None:
        xyz, eligible = scene.scene_xyz, scene.scene_candidate_mask
    else:
        # Include robot points when checking the nearest surface.
        xyz = np.concatenate((scene.collision_xyz, scene.robot_xyz))
        eligible = np.concatenate((scene.collision_candidate_mask,
                                   np.zeros(len(scene.robot_xyz), dtype=bool)))
    return filter_candidate_centers(grasps[:, 13:16], xyz, eligible, max_distance)


def associate_predicted_instances(centers, scene, max_distance=.002):
    """Assign each grasp center the nearest point's predicted instance ID. Unmatched centers and
    ambiguous ties receive -1.
    """
    radius = _positive(max_distance, 'instance association distance')
    centers = np.asarray(centers, dtype=np.float64)
    if centers.ndim != 2 or centers.shape[1] != 3 or not np.isfinite(centers).all():
        raise ValueError('centers must be finite [G,3]')
    result = np.full(len(centers), -1, dtype=np.int64)
    if scene.object_id_source == 'none':
        return result
    if scene.object_id_source not in {'predicted', 'gsnet_foreground_geometry',
                                      'proposal_foreground_geometry'}:
        raise ValueError('Only predicted foreground or geometry instances are allowed')
    if scene.scene_xyz is None or scene.scene_object_ids is None:
        raise ValueError('Predicted instances require full scene_xyz and scene_object_ids')
    xyz, ids = np.asarray(scene.scene_xyz), np.asarray(scene.scene_object_ids)
    if ids.shape != (len(xyz),) or ids.dtype.kind not in 'iu' or (ids < -1).any():
        raise ValueError('scene_object_ids must be integer [N] with -1 for unknown')
    if not len(xyz) or not len(centers):
        return result
    xyz = xyz.astype(np.float64, copy=False)
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    # Add a margin to the search radius, then evaluate squared distances.
    use_tree = (cKDTree is not None and xyz.ndim == 2 and xyz.shape[1] == 3
                and np.isfinite(xyz).all()
                and not (ids.dtype.kind == 'u' and ids.dtype.itemsize >= 8)
                and np.max(np.abs(xyz), initial=0.) <= 1e6
                and np.max(np.abs(centers), initial=0.) <= 1e6)
    if use_tree:
        best = np.full(len(centers), np.inf)
        labels = np.full(len(centers), -1, dtype=np.int64)
        ambiguous = np.zeros(len(centers), bool)
        # Process source blocks in order when updating nearest-neighbor ties.
        for start in range(0, len(xyz), 4096):
            block = xyz[start:start + 4096]
            block_ids = ids[start:start + 4096]
            tree = cKDTree(block)
            _, nearest_index = tree.query(centers, k=1, p=2, eps=0, workers=1)
            delta = centers - block[nearest_index]
            nearest_squared = np.einsum('qc,qc->q', delta, delta)
            pad = (32 * np.finfo(np.float64).eps
                   * (1. + np.max(np.abs(block)) + np.max(np.abs(centers))))
            search_radius = np.nextafter(np.sqrt(nearest_squared + 1e-12) + pad,
                                         np.inf)
            neighborhoods = tree.query_ball_point(centers, search_radius,
                p=2, eps=0, workers=1, return_sorted=True)
            nearest = np.empty(len(centers), np.float64)
            block_labels = np.empty(len(centers), np.int64)
            block_ambiguous = np.zeros(len(centers), bool)
            # Reduce the ragged neighborhoods by candidate.
            for begin in range(0, len(centers), 128):
                nearby = neighborhoods[begin:begin + 128]
                lengths = np.fromiter((len(value) for value in nearby), dtype=np.intp)
                if (lengths == 0).any():
                    raise RuntimeError('KDTree neighborhood omitted its nearest point')
                offsets = np.concatenate((np.zeros(1, np.intp), np.cumsum(lengths)[:-1]))
                source_rows = np.concatenate(nearby).astype(np.intp, copy=False)
                query_rows = np.repeat(np.arange(len(nearby)), lengths)
                delta = centers[begin + query_rows] - block[source_rows]
                squared = np.einsum('nc,nc->n', delta, delta)
                minimum = np.minimum.reduceat(squared, offsets)
                positions = np.arange(len(source_rows), dtype=np.intp)
                first = np.minimum.reduceat(np.where(squared == minimum[query_rows],
                    positions, len(source_rows)), offsets)
                selected_labels = block_ids[source_rows[first]]
                ambiguous_rows = ((np.abs(squared - minimum[query_rows]) <= 1e-12)
                                  & (block_ids[source_rows] != selected_labels[query_rows]))
                end = begin + len(nearby)
                nearest[begin:end] = minimum
                block_labels[begin:end] = selected_labels
                block_ambiguous[begin:end] = np.logical_or.reduceat(ambiguous_rows, offsets)
            closer = nearest < best - 1e-12
            tied = np.abs(nearest - best) <= 1e-12
            ambiguous = np.where(closer, block_ambiguous,
                ambiguous | (tied & (block_ambiguous | (labels != block_labels))))
            labels = np.where(closer, block_labels, labels)
            best = np.minimum(best, nearest)
        accepted = (best <= radius ** 2) & ~ambiguous
        return np.where(accepted, labels, -1)
    for begin in range(0, len(centers), 64):
        query = centers[begin:begin + 64]
        best = np.full(len(query), np.inf)
        labels = np.full(len(query), -1, dtype=np.int64)
        ambiguous = np.zeros(len(query), bool)
        for start in range(0, len(xyz), 4096):
            delta = query[:, None] - xyz[None, start:start + 4096]
            dist = np.einsum('qnc,qnc->qn', delta, delta)
            index = dist.argmin(axis=1)
            nearest = dist[np.arange(len(query)), index]
            block_ids = ids[start:start + 4096]
            block_labels = block_ids[index]
            # Equal-distance rows with different predicted IDs are unresolved.
            block_ambiguous = ((np.abs(dist - nearest[:, None]) <= 1e-12)
                               & (block_ids[None] != block_labels[:, None])).any(axis=1)
            closer = nearest < best - 1e-12
            tied = np.abs(nearest - best) <= 1e-12
            ambiguous = np.where(closer, block_ambiguous,
                                 ambiguous | (tied & (block_ambiguous | (labels != block_labels))))
            labels = np.where(closer, block_labels, labels)
            best = np.minimum(best, nearest)
        accepted = (best <= radius ** 2) & ~ambiguous
        result[begin:begin + len(query)] = np.where(accepted, labels, -1)
    return result


def status_separated_nms(grasps, geometry_valid, geometry_known, translation=.03, rotation=np.pi / 6):
    """Return indices after greedy pose NMS within each geometry status, using source order to
    break score ties.
    """
    rows = _grasp_rows(grasps)
    valid = _bool_rows(geometry_valid, len(rows), 'geometry_valid')
    known = _bool_rows(geometry_known, len(rows), 'geometry_known')
    translation = _positive(translation, 'NMS translation threshold')
    rotation = _positive(rotation, 'NMS rotation threshold')
    status = np.where(known, np.where(valid, 1, 0), 2)
    order = np.argsort(-rows[:, 0], kind='stable')
    rotations = rows[:, 4:13].astype(np.float64).reshape(-1, 3, 3)
    centers = rows[:, 13:16].astype(np.float64)
    chosen = []
    # Use the spatial index to shortlist poses for the distance and angle tests.
    tree = None
    if len(rows) >= 128:
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            pass
        else:
            tree = cKDTree(centers)
    if tree is not None:
        active = np.ones(len(rows), dtype=bool)
        pad = 32 * np.finfo(np.float64).eps * (1. + np.max(np.abs(centers)))
        radius = np.nextafter(translation + pad, np.inf)
        for index in order:
            if not active[index]:
                continue
            chosen.append(index)
            active[index] = False
            neighbors = np.asarray(tree.query_ball_point(centers[index], radius,
                p=2, eps=0, workers=1), dtype=np.intp)
            neighbors = neighbors[active[neighbors] & (status[neighbors] == status[index])]
            if not len(neighbors):
                continue
            neighbors = neighbors[np.linalg.norm(centers[neighbors] - centers[index], axis=1) < translation]
            if len(neighbors):
                trace = np.einsum('nij,ij->n', rotations[neighbors], rotations[index])
                angle = np.arccos(np.clip((trace - 1.) / 2., -1., 1.))
                active[neighbors[angle < rotation]] = False
        return np.asarray(chosen, dtype=np.int64)
    while len(order):
        index, rest = order[0], order[1:]
        chosen.append(index)
        if not len(rest):
            break
        near = (np.linalg.norm(centers[rest] - centers[index], axis=1) < translation)
        same = status[rest] == status[index]
        compare = near & same
        suppress = np.zeros(len(rest), bool)
        if compare.any():
            trace = np.einsum('nij,ij->n', rotations[rest[compare]], rotations[index])
            angle = np.arccos(np.clip((trace - 1.) / 2., -1., 1.))
            suppress[compare] = angle < rotation
        order = rest[~suppress]
    return np.asarray(chosen, dtype=np.int64)


def build_geometry_pool(decoded, scene, collision_mask, *, center_keep=None,
                        local_features=None, candidate_max_distance=.02,
                        instance_max_distance=.002, nms_translation=.03,
                        nms_rotation=np.pi / 6):
    """Filter decoded grasp centers, label their geometry, and apply pose NMS within each status."""
    rows = _grasp_rows(decoded)
    collision = _bool_rows(collision_mask, len(rows), 'collision_mask')
    center_keep = (scene_center_mask(rows, scene, candidate_max_distance) if center_keep is None
                   else _bool_rows(center_keep, len(rows), 'center_keep'))
    indices = np.flatnonzero(center_keep)
    good = ~collision[indices]
    known = np.ones(len(indices), dtype=bool)
    selected = status_separated_nms(rows[indices], good, known, nms_translation, nms_rotation)
    indices = indices[selected]
    result = {'grasps': rows[indices].copy(),
              'grasp_geometry_valid': ~collision[indices],
              'grasp_geometry_known': np.ones(len(indices), dtype=bool),
              'grasp_object_ids': associate_predicted_instances(rows[indices, 13:16], scene,
                                                               instance_max_distance),
              'grasp_decoded_indices': indices}
    if local_features is not None:
        features = _local_feature_rows(local_features, len(rows))
        result['grasp_local_features'] = features[indices].copy()
        result['grasp_local_mask'] = np.ones(len(indices), dtype=bool)
    return result


@lru_cache(maxsize=4)
def _cpu_postprocessing_types(gsnet_root):
    """Load the GSNet CPU collision detector and GraspGroup type."""
    root = Path(gsnet_root).expanduser().resolve()
    path = root / 'utils/collision_detector.py'
    if not path.is_file():
        raise FileNotFoundError(f'GSNet collision detector source missing: {path}')
    name = 'grasla._gsnet_cpu_collision_' + hashlib.sha256(
        str(path).encode()).hexdigest()[:16]
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f'Cannot load GSNet CPU collision detector: {path}')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return module.ModelFreeCollisionDetector, importlib.import_module('graspnetAPI').GraspGroup


def postprocess_inference(payload, scene: PreparedProposalInput, gsnet_root, *,
                          collision_chunk_size=64):
    """Postprocess one view on CPU and return its grasp candidates, predicted foreground, and
    diagnostics.
    """
    import time
    started = time.perf_counter()
    if type(collision_chunk_size) is not int or collision_chunk_size < 1:
        raise ValueError('collision_chunk_size must be a positive integer')
    if not isinstance(payload, dict) or payload.get('schema_version') != 1:
        raise ValueError('Expected GSNet CPU inference payload schema_version=1')
    decoded = _grasp_rows(payload['decoded'])
    status = payload['network_status']
    if status not in {'complete', 'no_graspable_seeds', 'no_eligible_observed_geometry'}:
        raise ValueError('Unknown GSNet inference status')
    names = ('network_voxel', 'collision_voxel', 'collision_threshold',
             'approach_distance', 'candidate_max_distance', 'instance_max_distance',
             'nms_translation', 'nms_rotation')
    raw_options = payload['options']
    options = {name: _positive(raw_options[name], name) for name in names}
    local_features = payload['local_features']
    if raw_options['return_local_features']:
        local_features = _local_feature_rows(local_features, len(decoded))
    elif local_features is not None:
        raise ValueError('Unexpected GSNet local features for a disabled crop export')
    foreground = payload['foreground']
    xyz = np.asarray(foreground['xyz'])
    foreground_mask = _bool_rows(foreground['foreground_mask'], len(xyz), 'foreground_mask')
    source_indices = np.asarray(foreground['source_indices'])
    if (xyz.shape != scene.proposal_xyz.shape or not np.isfinite(xyz).all()
            or source_indices.shape != scene.source_indices.shape
            or source_indices.dtype.kind not in 'iu'
            or not np.array_equal(source_indices, scene.source_indices)
            or not np.array_equal(xyz, scene.proposal_xyz)):
        raise ValueError('Inference payload foreground does not match its source scene')
    filtered_at = time.perf_counter()
    center_keep = scene_center_mask(decoded, scene, options['candidate_max_distance'])
    timings = {'center_filter_seconds': time.perf_counter() - filtered_at}
    collision = np.zeros(len(decoded), dtype=bool)
    indices = np.flatnonzero(center_keep)
    collision_at = time.perf_counter()
    if len(indices):
        detector_type, group_type = _cpu_postprocessing_types(str(
            Path(gsnet_root).expanduser().resolve()))
        detector = detector_type(scene.collision_xyz, voxel_size=options['collision_voxel'])
        for offset in range(0, len(indices), collision_chunk_size):
            chunk = indices[offset:offset + collision_chunk_size]
            collision[chunk] = detector.detect(group_type(decoded[chunk]),
                approach_dist=options['approach_distance'],
                collision_thresh=options['collision_threshold'])
    timings['collision_seconds'] = time.perf_counter() - collision_at
    pooled_at = time.perf_counter()
    result = build_geometry_pool(decoded, scene, collision, center_keep=center_keep,
        local_features=local_features, candidate_max_distance=options['candidate_max_distance'],
        instance_max_distance=options['instance_max_distance'],
        nms_translation=options['nms_translation'], nms_rotation=options['nms_rotation'])
    timings['geometry_pool_seconds'] = time.perf_counter() - pooled_at
    timings['total_seconds'] = time.perf_counter() - started
    diagnostics = {**payload['model_info'], 'network_status': status,
        'decoded': len(decoded), 'center_eligible': int(center_keep.sum()),
        'known_good_before_nms': int((center_keep & ~collision).sum()),
        'known_bad_before_nms': int((center_keep & collision).sum()),
        'known_good_after_nms': int(result['grasp_geometry_valid'].sum()),
        'known_bad_after_nms': int((~result['grasp_geometry_valid']).sum()),
        'foreground_points_for_grouping': int(foreground_mask.sum()),
        'object_id_source': scene.object_id_source,
        'predicted_instance_candidates': int((result['grasp_object_ids'] >= 0).sum())}
    return {'result': result, 'foreground': foreground, 'diagnostics': diagnostics,
            'timings': timings}


class GSNetProposal:
    """Generate proposals and crop descriptors for calibrated views with frozen GSNet."""
    def __init__(self, gsnet_root, checkpoint, *, device='cuda',
                 return_local_features=False, network_voxel=.005, collision_voxel=.005,
                 collision_threshold=.01, approach_distance=.05,
                 candidate_max_distance=.02, instance_max_distance=.002,
                 nms_translation=.03, nms_rotation=np.pi / 6):
        root = Path(gsnet_root).expanduser().resolve()
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not (root / 'models/graspnet.py').is_file():
            raise FileNotFoundError(f'GSNet source missing: {root}/models/graspnet.py')
        if not checkpoint.is_file():
            raise FileNotFoundError(f'GSNet checkpoint missing: {checkpoint}')
        for name, value in [('network_voxel', network_voxel), ('collision_voxel', collision_voxel),
                            ('collision_threshold', collision_threshold), ('approach_distance', approach_distance),
                            ('candidate_max_distance', candidate_max_distance),
                            ('instance_max_distance', instance_max_distance),
                            ('nms_translation', nms_translation), ('nms_rotation', nms_rotation)]:
            setattr(self, name, _positive(value, name))
        sys.path[:0] = [str(root), str(root / 'models'), str(root / 'utils'), str(root / 'pointnet2')]
        for package in ('models', 'dataset'):
            module = sys.modules.get(package)
            if module is not None:
                paths = [Path(p).resolve() for p in getattr(module, '__path__', [])]
                if not paths or any(not p.is_relative_to(root) for p in paths):
                    raise ImportError(f'{package} is already imported from outside GSNet; use an isolated process')
        import torch
        if not str(device).startswith('cuda') or not torch.cuda.is_available():
            raise RuntimeError('GSNet point operators require a configured CUDA device')
        network = importlib.import_module('models.graspnet')
        self._collate = importlib.import_module('dataset.graspnet_dataset').minkowski_collate_fn
        self._decode, self._torch, self._network = network.pred_decode, torch, network
        self.gsnet_root = str(root)
        self.device = torch.device(device)
        self.model = network.GraspNet(seed_feat_dim=512, is_training=False).to(self.device).float().eval()
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.model.load_state_dict(saved['model_state_dict'], strict=True)
        self.model.requires_grad_(False)
        self.return_local_features = bool(return_local_features)
        self.model_info = {'network': 'GSNet', 'checkpoint': str(checkpoint),
                           'checkpoint_epoch': int(saved.get('epoch', -1))}
        self.last_diagnostics = {}
        self.last_foreground = None
        self.last_batch_report = {}

    def infer_scene(self, scene: PreparedProposalInput):
        """Run proposal inference for one camera view."""
        return self.infer_scenes([scene])[0]

    def _cpu_payload(self, scene, status, *, decoded=None, features=None,
                     foreground_mask=None):
        if decoded is None:
            decoded = np.empty((0, 17), dtype=np.float32)
        if self.return_local_features and features is None:
            features = np.empty((0, GSNET_LOCAL_FEATURE_DIM), dtype=np.float32)
        if foreground_mask is None:
            foreground_mask = np.zeros(len(scene.proposal_xyz), dtype=bool)
        return {'schema_version': 1, 'decoded': decoded, 'local_features': features,
            'foreground': {'xyz': scene.proposal_xyz.copy(),
                'foreground_mask': foreground_mask,
                'source_indices': scene.source_indices.copy()},
            'network_status': status,
            'options': {name: getattr(self, name) for name in
                ('network_voxel', 'collision_voxel', 'collision_threshold',
                 'approach_distance', 'candidate_max_distance', 'instance_max_distance',
                 'nms_translation', 'nms_rotation', 'return_local_features')},
            'model_info': dict(self.model_info)}

    def _infer_same_point_batch(self, scenes):
        """Encode a batch of views and decode grasps for those with foreground seeds."""
        torch, network, model = self._torch, self._network, self.model
        count, point_count = len(scenes), len(scenes[0].proposal_xyz)
        if any(len(scene.proposal_xyz) != point_count for scene in scenes):
            raise ValueError('Internal GSNet batch must have equal point counts')
        started = perf_counter()
        batch = self._collate([{'point_clouds': scene.proposal_xyz,
            'coors': scene.proposal_xyz / self.network_voxel,
            'feats': np.ones_like(scene.proposal_xyz)} for scene in scenes])
        collated = perf_counter()
        batch = {key: value.to(self.device) for key, value in batch.items()}
        transferred = perf_counter()
        seed_xyz = batch['point_clouds']
        if seed_xyz.shape != (count, point_count, 3) or seed_xyz.dtype != torch.float32:
            raise RuntimeError('GSNet collation must preserve FP32 [B,N,3] input')
        sparse = network.ME.SparseTensor(batch['feats'], coordinates=batch['coors'])
        seed_features = model.backbone(sparse).F
        seed_features = seed_features[batch['quantize2original']].view(
            count, point_count, -1).transpose(1, 2)
        end_points = model.graspable(seed_features, batch)
        objectness = end_points['objectness_score']
        graspness = end_points['graspness_score']
        if graspness.shape == (count, 1, point_count):
            graspness = graspness[:, 0]
        if objectness.shape != (count, 2, point_count) or graspness.shape != (count, point_count):
            raise RuntimeError('Unexpected GSNet graspable score layout')
        foreground = objectness.argmax(1) == 1
        graspable = foreground & (graspness > network.GRASPNESS_THRESHOLD)
        active = graspable.any(dim=1).nonzero(as_tuple=False).flatten().cpu().tolist()
        gated = perf_counter()
        packed = None
        if active:
            seed_features_flipped = seed_features.transpose(1, 2)
            selected_features, selected_xyz = [], []
            for index in active:
                mask = graspable[index]
                cur_xyz = seed_xyz[index][mask].unsqueeze(0)
                cur_features = seed_features_flipped[index][mask]
                fps_indices = network.furthest_point_sample(cur_xyz, model.M_points)
                selected_xyz.append(network.gather_operation(
                    cur_xyz.transpose(1, 2).contiguous(), fps_indices).transpose(
                        1, 2).squeeze(0).contiguous())
                selected_features.append(network.gather_operation(
                    cur_features.unsqueeze(0).transpose(1, 2).contiguous(),
                    fps_indices).squeeze(0).contiguous())
            xyz_graspable = torch.stack(selected_xyz, 0)
            features_graspable = torch.stack(selected_features, 0)
            # Rebuild collation metadata for the active views.
            active_points = {'point_clouds': seed_xyz[active],
                'objectness_score': objectness[active],
                'graspness_score': graspness[active],
                'xyz_graspable': xyz_graspable,
                'graspable_count_stage1': graspable[active].sum() / len(active)}
            active_points, residual = model.rotation(features_graspable, active_points)
            features_graspable = features_graspable + residual
            crop = model.crop(xyz_graspable.contiguous(), features_graspable.contiguous(),
                              active_points['grasp_top_view_rot'])
            if crop.shape != (len(active), GSNET_LOCAL_FEATURE_DIM, model.M_points):
                raise RuntimeError('Expected GSNet crop [B,256,K] aligned with graspable seeds')
            active_points = model.swad(crop, active_points)
            decoded_batches = self._decode(active_points)
            if len(decoded_batches) != len(active):
                raise RuntimeError('GSNet decoder must return one result per active frame')
            if any(value.shape != (model.M_points, 17) for value in decoded_batches):
                raise RuntimeError('GSNet decode/crop seed counts are not aligned')
            pieces = [torch.stack(decoded_batches, 0).float()]
            if self.return_local_features:
                pieces.append(crop.transpose(1, 2).float())
            pieces.append(xyz_graspable.float())
            packed = torch.cat(pieces, dim=2)
        dispatched = perf_counter()
        packed_cpu = None if packed is None else packed.detach().cpu().numpy()
        foreground_cpu = foreground.detach().cpu().numpy()
        downloaded = perf_counter()
        active_rows = {index: row for row, index in enumerate(active)}
        payloads = []
        for index, scene in enumerate(scenes):
            foreground_mask = foreground_cpu[index] & scene.candidate_mask
            if index not in active_rows:
                payloads.append(self._cpu_payload(scene, 'no_graspable_seeds',
                                                 foreground_mask=foreground_mask))
                continue
            row = packed_cpu[active_rows[index]]
            decoded = _grasp_rows(row[:, :17]).copy()
            features = (_local_feature_rows(row[:, 17:17 + GSNET_LOCAL_FEATURE_DIM],
                        len(decoded)).copy() if self.return_local_features else None)
            if not np.array_equal(decoded[:, 13:16], row[:, -3:]):
                raise RuntimeError('GSNet pred_decode changed crop seed row order')
            payloads.append(self._cpu_payload(scene, 'complete', decoded=decoded,
                features=features, foreground_mask=foreground_mask))
        finished = perf_counter()
        return payloads, {'actual_batch_size': count, 'point_count': point_count,
            'graspable_batch_size': len(active),
            'timings': {'collation_s': collated - started,
                'host_to_device_s': transferred - collated,
                'backbone_graspable_validity_s': gated - transferred,
                'seed_crop_decode_dispatch_s': dispatched - gated,
                'result_transfer_s': downloaded - dispatched,
                'payload_pack_s': finished - downloaded, 'total_s': finished - started}}

    def infer_scenes(self, scenes, *, frame_seeds=None):
        """Batch views with equal point counts and return CPU payloads in input order. Split
        batches that exceed GPU memory.
        """
        scenes = list(scenes)
        seeds = [None] * len(scenes) if frame_seeds is None else list(frame_seeds)
        if len(seeds) != len(scenes):
            raise ValueError('frame_seeds must have one item per input scene')
        if any(seed is not None and (isinstance(seed, (bool, np.bool_))
                or not isinstance(seed, (int, np.integer)) or seed < 0) for seed in seeds):
            raise ValueError('frame_seeds must contain nonnegative integers or None')
        seeds = [None if seed is None else int(seed) for seed in seeds]
        if any(not isinstance(scene, PreparedProposalInput) for scene in scenes):
            raise TypeError('infer_scenes expects PreparedProposalInput values')
        started = perf_counter()
        report = {'status': 'running',
            'requested_frames': len(scenes), 'eligible_frames': 0,
            'skipped_ineligible_frames': 0, 'successful_batches': [],
            'oom_attempts': [], 'oom_split_retries': 0,
            'precision': 'float32'}
        self.last_batch_report = report
        results = [None] * len(scenes)
        groups = {}
        for index, scene in enumerate(scenes):
            if scene.has_candidates:
                groups.setdefault(len(scene.proposal_xyz), []).append(index)
                report['eligible_frames'] += 1
            else:
                payload = self._cpu_payload(scene, 'no_eligible_observed_geometry')
                payload['inference_execution'] = {
                    'source_input_index': index, 'frame_seed': seeds[index],
                    'actual_batch_size': 0, 'graspable_batch_size': 0,
                    'oom_split_depth': 0, 'precision': 'float32'}
                results[index] = payload
                report['skipped_ineligible_frames'] += 1

        def run_group(indices, requested_size, depth=0):
            attempt_started = perf_counter()
            oom_message = None
            try:
                payloads, execution = self._infer_same_point_batch([scenes[i] for i in indices])
            except RuntimeError as error:
                oom_type = getattr(self._torch.cuda, 'OutOfMemoryError', ())
                is_oom = isinstance(error, oom_type) or 'CUDA out of memory' in str(error)
                if not is_oom:
                    raise
                report['oom_attempts'].append({'batch_size': len(indices),
                    'point_count': len(scenes[indices[0]].proposal_xyz),
                    'split_depth': depth, 'wall_s': perf_counter() - attempt_started})
                if len(indices) == 1:
                    raise
                oom_message = str(error)
                # Release the failed forward's tensors before splitting the batch.
                error.__traceback__ = None
            if oom_message is not None:
                gc.collect()
                with self._torch.cuda.device(self.device):
                    self._torch.cuda.empty_cache()
                report['oom_split_retries'] += 1
                split = len(indices) // 2
                run_group(indices[:split], requested_size, depth + 1)
                run_group(indices[split:], requested_size, depth + 1)
                return
            execution.update({
                'requested_batch_size': requested_size, 'oom_split_depth': depth,
                'precision': 'float32'})
            report['successful_batches'].append(dict(execution))
            for index, payload in zip(indices, payloads):
                payload['inference_execution'] = {**execution,
                    'source_input_index': index, 'frame_seed': seeds[index]}
                results[index] = payload

        try:
            self.model.eval()
            with self._torch.inference_mode(), self._torch.autocast(
                    device_type='cuda', enabled=False):
                for indices in groups.values():
                    run_group(indices, len(indices))
            if any(payload is None for payload in results):
                raise RuntimeError('GSNet batch inference failed to return every input frame')
            report['status'] = 'complete'
            return results
        except BaseException:
            report['status'] = 'failed'
            raise
        finally:
            report['total_wall_s'] = perf_counter() - started

    def predict_scene(self, scene: PreparedProposalInput):
        """Predict and postprocess grasps for one view."""
        completed = postprocess_inference(self.infer_scene(scene), scene, self.gsnet_root)
        self.last_foreground = completed['foreground']
        self.last_diagnostics = completed['diagnostics']
        return completed['result']
