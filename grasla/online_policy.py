"""Online observation adapter with an isolated GSNet process."""
from __future__ import annotations

import argparse
import copy
import io
import json
import os
from pathlib import Path
import random
import select
import struct
import subprocess
import sys
import time
import traceback

import numpy as np


_MAX_PACKET = 64 * 1024 * 1024
_SETTING_KEYS = (
    'camera_names', 'proposal_camera', 'resolution', 'robot_mask', 'support_mask',
    'proposal_max_points', 'candidate_max_distance', 'object_instances',
    'grouping_voxel_size', 'grouping_connection_radius', 'grouping_min_points',
)
_VIEW_KEYS = ('point_xyz', 'point_rgb', 'world_T_camera', 'robot_points', 'support_points')
_FEATURE_DIM = 256


def seed_rng(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed % 2**64)


def _require_hidden_features(candidates):
    """Return 256-D crop features for every grasp, including an empty observation."""
    count = len(candidates['grasps'])
    if count == 0 and 'grasp_local_features' not in candidates:
        candidates['grasp_local_features'] = np.empty((0, _FEATURE_DIM), np.float32)
        candidates['grasp_local_mask'] = np.empty((0,), bool)
    features = np.asarray(candidates.get('grasp_local_features'))
    mask = np.asarray(candidates.get('grasp_local_mask'))
    if (features.shape != (count, _FEATURE_DIM) or features.dtype.kind != 'f'
            or not np.isfinite(features).all() or mask.shape != (count,)
            or mask.dtype != np.bool_ or not mask.all()):
        raise ValueError('Every candidate requires a finite, aligned 256D producer crop feature')
    return candidates


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Cannot encode {type(value).__name__}')


def _encode_packet(metadata, arrays=None):
    arrays = {} if arrays is None else arrays
    if '__metadata__' in arrays:
        raise ValueError('Reserved packet field')
    payload = io.BytesIO()
    values = {key: np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype.hasobject for value in values.values()):
        raise ValueError('Object arrays are forbidden in proposal IPC')
    np.savez_compressed(payload, __metadata__=np.asarray(json.dumps(
        metadata, default=_json_default, sort_keys=True)), **values)
    data = payload.getvalue()
    if not 0 < len(data) <= _MAX_PACKET:
        raise ValueError('Proposal IPC packet exceeds the fixed limit')
    return struct.pack('!Q', len(data)) + data


def _decode_packet(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if '__metadata__' not in archive.files:
            raise ValueError('Missing proposal IPC metadata')
        metadata = json.loads(str(archive['__metadata__'].item()))
        arrays = {key: archive[key].copy() for key in archive.files if key != '__metadata__'}
    if not isinstance(metadata, dict) or any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError('Invalid proposal IPC packet')
    return metadata, arrays


def _read_exact(stream, size):
    pieces = []
    while size:
        data = stream.read(size)
        if not data:
            raise EOFError('Proposal IPC closed unexpectedly')
        pieces.append(data)
        size -= len(data)
    return b''.join(pieces)


def _worker_read(stream):
    size, = struct.unpack('!Q', _read_exact(stream, 8))
    if not 0 < size <= _MAX_PACKET:
        raise ValueError('Invalid proposal IPC packet length')
    return _decode_packet(_read_exact(stream, size))


class _ProposalWorker:
    """Run GSNet proposals in a dedicated child process."""

    def __init__(self, python, settings, *, timeout_seconds, log_path=None):
        self.timeout = float(timeout_seconds)
        if self.timeout <= 0:
            raise ValueError('Proposal timeout must be positive')
        self.failed = False
        self.process = None
        self.log_stream = None
        try:
            if log_path is not None:
                path = Path(log_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                self.log_stream = path.open('ab', buffering=0)
            command = [str(python), str(Path(__file__).resolve()), '--proposal-worker',
                       '--worker-config', json.dumps(settings, sort_keys=True)]
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self.log_stream, bufsize=0,
                env=os.environ.copy())
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
            metadata, arrays = self._read_packet(time.monotonic() + self.timeout)
            if metadata.get('status') != 'ready' or arrays:
                raise RuntimeError(f'GSNet worker initialization failed: {metadata}')
            self.model_info = metadata['model_info']
        except BaseException:
            self.failed = True
            self.close()
            raise

    def _read_bytes(self, size, deadline):
        result = bytearray()
        descriptor = self.process.stdout.fileno()
        while len(result) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([descriptor], [], [], remaining)[0]:
                raise TimeoutError('GSNet worker response timed out')
            chunk = os.read(descriptor, size - len(result))
            if not chunk:
                raise EOFError(f'GSNet worker exited (return code {self.process.poll()})')
            result.extend(chunk)
        return bytes(result)

    def _read_packet(self, deadline):
        size, = struct.unpack('!Q', self._read_bytes(8, deadline))
        if not 0 < size <= _MAX_PACKET:
            raise ValueError('Invalid GSNet worker response length')
        return _decode_packet(self._read_bytes(size, deadline))

    def request(self, metadata, arrays=None):
        if self.failed or self.process is None or self.process.poll() is not None:
            raise RuntimeError('GSNet worker is unavailable')
        deadline = time.monotonic() + self.timeout
        try:
            packet = memoryview(_encode_packet(metadata, arrays))
            descriptor = self.process.stdin.fileno()
            while packet:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([], [descriptor], [], remaining)[1]:
                    raise TimeoutError('GSNet worker request timed out')
                size = os.write(descriptor, packet)
                if size <= 0:
                    raise EOFError('GSNet worker request pipe closed')
                packet = packet[size:]
            response, result = self._read_packet(deadline)
            if response.get('status') != 'ok':
                raise RuntimeError(f'GSNet worker failed: {response.get("error", response)}')
            return response, result
        except BaseException:
            self.failed = True
            self.close()
            raise

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if process.stdout is not None:
                process.stdout.close()
        if self.log_stream is not None:
            self.log_stream.close()
            self.log_stream = None


class OnlineGraSLAPolicy:
    """Predict a twelve-step action chunk from a live LIBERO observation."""

    def __init__(self, checkpoint, device='cuda:0', *, gsnet_root=None, gsnet_checkpoint=None,
                 proposal_python=None, proposal_runtime_paths=None, weights='ema', seed=7,
                 start_worker=True, worker_log=None, timeout_seconds=180):
        import torch
        from grasla.resources import resource_path
        from grasla.runtime import ChunkPolicy, load_checkpoint
        from grasla.proposal_views import resolve_proposal_view_ids

        torch.cuda.set_device(torch.device(device))
        model, normalizer, payload = load_checkpoint(checkpoint, device, weights=weights)
        self.config = model.config
        self.policy = ChunkPolicy(model, normalizer, device)
        self.sample_config = copy.deepcopy(self.config)
        self.sample_config.data.grasp_selection_cache_dir = ''
        self.device = device
        self.observation_config = json.loads(Path(__file__).with_name('observation.json').read_text())
        self.observation_config['proposal_seed'] = int(seed)
        self.camera_names = tuple(self.observation_config['camera_names'])
        self.proposal_view_ids = resolve_proposal_view_ids(self.camera_names, self.observation_config['proposal_camera'])
        self.resolution = self.observation_config['resolution']
        self.checkpoint_info = dict(payload['load_info'], checkpoint_step=payload['step'])
        self.last_diagnostics = None
        self.worker = None
        del payload
        if start_worker:
            paths = os.environ.get('GRASLA_PROPOSAL_RUNTIME_PATHS', '').split(os.pathsep)
            settings = {
                'project_root': str(Path(__file__).resolve().parent.parent),
                'gsnet_root': str(gsnet_root or resource_path('${GRASLA_GSNET_ROOT}')),
                'gsnet_checkpoint': str(gsnet_checkpoint or resource_path('${GRASLA_GSNET_CHECKPOINT}')),
                'runtime_paths': list(map(str, proposal_runtime_paths if proposal_runtime_paths is not None else filter(None, paths))),
                'device': str(device), 'observation_config': self.observation_config,
            }
            python = proposal_python or os.environ.get('GRASLA_PROPOSAL_PYTHON', sys.executable)
            self.worker = _ProposalWorker(python, settings, timeout_seconds=timeout_seconds, log_path=worker_log)
            self.checkpoint_info['proposal'] = self.worker.model_info

    def _capture_views(self, env, observation):
        import robosuite.macros as macros
        import robosuite.utils.camera_utils as camera_utils
        from grasla.libero_rgbd import (
            optical_images, simulator_mask_geometry, render_geometry_ids, _unproject_view,
        )
        masks = simulator_mask_geometry(env, robot=True, support=True)
        views = []
        for camera in self.camera_names:
            rgb, buffer = optical_images(observation[f'{camera}_image'],
                observation[f'{camera}_depth'], macros.IMAGE_CONVENTION)
            if rgb.shape != (self.resolution, self.resolution, 3) or buffer.shape != (self.resolution, self.resolution):
                raise ValueError(f'{camera}: render size differs from configured observation resolution')
            depth = camera_utils.get_real_depth_map(env.sim, buffer).astype(np.float32)
            intrinsic = camera_utils.get_camera_intrinsic_matrix(
                env.sim, camera, self.resolution, self.resolution)
            # The wrist camera moves after every controller step.
            transform = camera_utils.get_camera_extrinsic_matrix(env.sim, camera)
            dense = _unproject_view(rgb, depth, intrinsic, transform)
            ids = render_geometry_ids(env.sim, camera, self.resolution)
            robot_image = np.isin(ids, masks['robot_geom_ids'])
            support_image = np.isin(ids, masks['support_geom_ids'])
            rr, cc = dense['point_pixel_rc'].T
            views.append({'dense': dense, 'rgb': rgb, 'depth_metres': depth,
                'intrinsics': intrinsic, 'world_T_camera': transform,
                'geometry_ids': ids, 'robot_image_mask': robot_image,
                'support_image_mask': support_image,
                'robot_points': robot_image[rr, cc],
                'support_points': support_image[rr, cc]})
        return views

    def predict_chunk(self, env, observation, instruction):
        import torch
        from robosuite.utils.transform_utils import quat2axisangle
        from grasla.data import _spatial_sample, collate_samples
        from grasla.libero_rgbd import _combine_policy_clouds

        if self.worker is None:
            raise RuntimeError('Online policy has been closed')
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('LIBERO task instruction must be nonempty')
        started = time.monotonic()
        views = self._capture_views(env, observation)
        captured = time.monotonic()
        request_arrays = {}
        for index in self.proposal_view_ids:
            view = views[index]
            for name in _VIEW_KEYS:
                request_arrays[f'v{index}_{name}'] = (
                    view['dense'][name] if name in ('point_xyz', 'point_rgb') else view[name])
        response, candidates = self.worker.request({'operation': 'predict'}, request_arrays)
        _require_hidden_features(candidates)
        proposed = time.monotonic()
        cloud = _combine_policy_clouds(views, self.config.data.max_points)
        sample = _spatial_sample({**cloud, **candidates,
            'camera_names': np.asarray(self.camera_names),
            'proposal_camera': np.asarray(self.observation_config['proposal_camera']),
            'proposal_cameras': np.asarray([self.observation_config['proposal_camera']])}, self.sample_config)
        state = np.concatenate((observation['robot0_eef_pos'],
            quat2axisangle(observation['robot0_eef_quat']), observation['robot0_gripper_qpos']))
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError('LIBERO observation must provide finite eef3/axisangle3/gripper2 state')
        sample.update(instruction=instruction, state=torch.from_numpy(state.astype(np.float32)))
        batch = collate_samples([sample])
        prepared = time.monotonic()
        actions = self.policy.predict_chunk(batch, state_normalized=False,
            gripper_mode='libero')[0].detach().cpu().numpy().astype(np.float32, copy=False)
        if actions.shape != (12, 7) or not np.isfinite(actions).all():
            raise ValueError('Policy did not return a finite [12,7] controller action chunk')
        if not np.isin(actions[:, -1], (-1., 1.)).all():
            raise ValueError('LIBERO boundary gripper outputs must be +/-1')
        finished = time.monotonic()
        self.last_diagnostics = {
            'capture_seconds': captured-started,
            'proposal_worker_round_trip_seconds': proposed-captured,
            'sample_preparation_seconds': prepared-proposed,
            'policy_forward_seconds': finished-prepared,
            'total_seconds': finished-started,
            'dense_points_per_view': [len(view['dense']['point_xyz']) for view in views],
            'policy_points': len(sample['point_xyz']),
            'candidate_pool_rows': len(candidates['grasps']),
            'selected_candidate_rows': len(sample['grasps']),
            'proposal': response['diagnostics'],
            'proposal_compute_seconds': response['compute_seconds'],
        }
        return actions

    def set_proposal_seed(self, seed):
        """Reset proposal sampling at the start of a task."""
        if self.worker is None:
            raise RuntimeError('Online policy has been closed')
        seed = int(seed)
        response, arrays = self.worker.request({'operation': 'seed', 'seed': seed})
        if arrays or response.get('seed') != seed:
            raise ValueError('Proposal worker did not acknowledge the seed')
        self.observation_config['proposal_seed'] = seed

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

def _proposal_worker_main(settings):
    # Reserve a pipe for binary IPC and direct SDK output to the worker log.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        import torch
        import MinkowskiEngine  # noqa: F401 -- resolves in isolated runtime, before extra paths.
        torch.cuda.set_device(torch.device(settings['device']))
        root = str(Path(settings['project_root']).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        for path in settings['runtime_paths']:
            if not Path(path).is_dir():
                raise FileNotFoundError(f'Proposal runtime path missing: {path}')
            if path not in sys.path:
                sys.path.append(path)
        from grasla.gsnet_proposal import GSNetProposal
        from grasla.libero_rgbd import _collect_view_proposals
        from grasla.proposal_views import resolve_proposal_view_ids
        obs_config = settings['observation_config']
        def seed_proposal(seed):
            obs_config['proposal_seed'] = int(seed)
            seed_rng(obs_config['proposal_seed'])
        seed_proposal(obs_config['proposal_seed'])
        options = obs_config['gsnet_options']
        proposal = GSNetProposal(settings['gsnet_root'], settings['gsnet_checkpoint'],
                                 device=settings['device'], **options)
        proposal_view_ids = resolve_proposal_view_ids(obs_config['camera_names'], obs_config['proposal_camera'])
        seed_proposal(obs_config['proposal_seed'])
        protocol.write(_encode_packet({'status': 'ready', 'model_info': proposal.model_info}))
        while True:
            try:
                request, arrays = _worker_read(sys.stdin.buffer)
            except EOFError:
                return 0
            if request.get('operation') == 'seed':
                if arrays:
                    raise ValueError('Proposal RNG reset must contain no observation arrays')
                seed_proposal(request.get('seed'))
                protocol.write(_encode_packet({'status': 'ok', 'seed': request['seed']}))
                continue
            if request.get('operation') != 'predict':
                raise ValueError('Unknown proposal IPC operation')
            expected_fields = {f'v{i}_{key}' for i in proposal_view_ids for key in _VIEW_KEYS}
            if set(arrays) != expected_fields:
                raise ValueError('Proposal IPC view arrays differ from configured cameras')
            views = [None] * len(obs_config['camera_names'])
            for index in proposal_view_ids:
                values = {key: arrays[f'v{index}_{key}'] for key in _VIEW_KEYS}
                views[index] = {'dense': {key: values.pop(key) for key in ('point_xyz', 'point_rgb')}, **values}
            start = time.monotonic()
            candidates, diagnostics = _collect_view_proposals(views, obs_config['camera_names'],
                proposal_fn=proposal, **{key: obs_config[key] for key in _SETTING_KEYS
                    if key not in ('camera_names', 'resolution')})
            _require_hidden_features(candidates)
            protocol.write(_encode_packet({'status': 'ok', 'diagnostics': diagnostics,
                'compute_seconds': time.monotonic()-start}, candidates))
    except BaseException as error:
        traceback.print_exc(file=sys.stderr)
        try:
            protocol.write(_encode_packet({'status': 'error',
                'error': f'{type(error).__name__}: {error}'}))
        except BaseException:
            pass
        return 1
    finally:
        protocol.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--proposal-worker', action='store_true')
    parser.add_argument('--worker-config')
    args = parser.parse_args()
    if not args.proposal_worker or not args.worker_config:
        parser.error('This module is imported by the evaluation harness; only --proposal-worker is executable')
    return _proposal_worker_main(json.loads(args.worker_config))


if __name__ == '__main__':
    raise SystemExit(main())
