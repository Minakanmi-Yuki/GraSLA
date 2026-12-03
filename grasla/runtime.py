"""Shared training, checkpoint, and inference utilities."""
from pathlib import Path
from contextlib import contextmanager
import os
import pickle
import random
import shutil
import tempfile
import numpy as np
import torch

from .config import GraSLAConfig
from .data import Normalizer
from .model import GraSLAPolicy
from .ema import validate_ema_checkpoint


# Torch versions report different exceptions for truncated pickle opcodes.
_READ_ERRORS = (OSError, EOFError, RuntimeError, pickle.UnpicklingError,
                IndexError, KeyError, ValueError, AttributeError)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_device(batch, device):
    non_blocking = torch.device(device).type == 'cuda'
    return {key: value.to(device, non_blocking=non_blocking) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def configure_optimizer_execution(optimizer):
    """Configure fused FP32 AdamW and place its step counters on the target CUDA device."""
    parameters = [parameter for group in optimizer.param_groups for parameter in group['params']]
    if (not parameters or any(parameter.device.type != 'cuda' or parameter.dtype != torch.float32
                              or parameter.layout != torch.strided for parameter in parameters)
            or any(group.get('differentiable', False) for group in optimizer.param_groups)):
        return {'mode': 'preserved', 'step_tensors_moved': 0}
    pending, moved = [], 0
    for parameter in parameters:
        state = optimizer.state.get(parameter)
        if not state:
            continue
        step = state.get('step')
        if not isinstance(step, torch.Tensor) or step.numel() != 1:
            raise ValueError('Initialized AdamW state requires a singleton step tensor')
        if step.device != parameter.device or step.dtype != torch.float32:
            pending.append((state, step.to(device=parameter.device, dtype=torch.float32)))
            moved += 1
    for group in optimizer.param_groups:
        group['fused'], group['foreach'] = True, False
    for state, step in pending:
        state['step'] = step
    optimizer._step_supports_amp_scaling = True
    return {'mode': 'fused_cuda_fp32', 'step_tensors_moved': moved}


def validate_precision(config, device):
    """Check whether the selected device supports the configured precision."""
    config.train.validate()
    config.point.validate_resolution()
    device = torch.device(device)
    point_bf16 = config.point.backbone_precision == 'bf16'
    if point_bf16 and config.train.precision != 'fp32':
        raise ValueError('Utonia-only BF16 requires train.precision=fp32 for the surrounding policy')
    if config.train.precision == 'bf16' or point_bf16:
        setting = 'point.backbone_precision=bf16' if point_bf16 else 'train.precision=bf16'
        if device.type != 'cuda':
            raise ValueError(f'{setting} requires a CUDA device; CPU BF16 is not supported')
        if not torch.cuda.is_available():
            raise ValueError(f'{setting} requires available CUDA hardware')
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError(f'{setting} requires native CUDA BF16 support (Ampere or newer)')


@contextmanager
def precision_context(config, device):
    """Set the forward-pass precision for training and inference and restore the previous backend
    settings on exit.
    """
    validate_precision(config, device)
    device = torch.device(device)
    before_matmul = torch.get_float32_matmul_precision()
    before_cudnn_sdp = torch.backends.cuda.cudnn_sdp_enabled()
    change_matmul = before_matmul != config.train.float32_matmul_precision
    change_cudnn = config.train.disable_cudnn_sdp and before_cudnn_sdp
    try:
        if change_matmul:
            torch.set_float32_matmul_precision(config.train.float32_matmul_precision)
        if change_cudnn:
            torch.backends.cuda.enable_cudnn_sdp(False)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=config.train.precision == 'bf16'):
            yield
    finally:
        if change_cudnn:
            torch.backends.cuda.enable_cudnn_sdp(before_cudnn_sdp)
        if change_matmul:
            torch.set_float32_matmul_precision(before_matmul)


def optimizer_groups(model, config):
    regular, backbone = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if '.backbone.' in name else regular).append(parameter)
    groups = []
    if regular:
        groups.append({'params': regular, 'lr': config.train.lr, 'name': 'policy'})
    if backbone:
        groups.append({'params': backbone, 'lr': config.train.lr * config.train.backbone_lr_scale,
                       'name': 'pretrained_backbones'})
    if not groups:
        raise ValueError('No trainable parameters; enable a component in the configuration')
    if config.train.weight_decay_exclude_norm_bias_1d:
        # Exclude biases, normalization weights, and one-dimensional parameters from weight decay.
        exempt = {id(parameter) for name, parameter in model.named_parameters()
                  if parameter.ndim <= 1 or name.lower().endswith('.bias')
                  or 'norm' in name.lower()}
        split_groups = []
        for group in groups:
            for no_decay in (False, True):
                parameters = [parameter for parameter in group['params']
                              if (id(parameter) in exempt) == no_decay]
                if parameters:
                    split_groups.append({**group, 'params': parameters,
                        'weight_decay': 0.0 if no_decay else config.train.weight_decay,
                        'decay_policy': 'no_decay' if no_decay else 'decay'})
        groups = split_groups
    return groups


def capture_rng_state(device='cpu'):
    """Capture RNG state for the CPU and the selected CUDA device."""
    state = np.random.get_state()
    device = torch.device(device)
    return {'python': random.getstate(),
            'numpy': {'name': state[0], 'keys': torch.as_tensor(state[1].astype(np.int64)),
                      'position': state[2], 'has_gauss': state[3], 'cached_gaussian': state[4]},
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
            'device_type': device.type}


def restore_rng_state(state, device='cpu'):
    device = torch.device(device)
    random.setstate(state['python'])
    numpy = state['numpy']
    np.random.set_state((numpy['name'], numpy['keys'].numpy().astype(np.uint32),
                         numpy['position'], numpy['has_gauss'], numpy['cached_gaussian']))
    torch.set_rng_state(state['torch_cpu'])
    if device.type == 'cuda' and state.get('torch_cuda') is not None:
        torch.cuda.set_rng_state(state['torch_cuda'], device)


def checkpoint_config(checkpoint):
    return GraSLAConfig.from_dict(checkpoint['config'])


def previous_checkpoint_path(path):
    path = Path(path)
    return path.with_name('previous.pt' if path.name == 'latest.pt' else path.stem + '.previous' + path.suffix)


def _validate_checkpoint(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get('format_version') not in (1, 2):
        raise ValueError('Unsupported checkpoint format')
    for key in ('config', 'model', 'normalizer', 'step'):
        if key not in checkpoint:
            raise ValueError(f'Checkpoint is missing {key}')
    if not isinstance(checkpoint['step'], int) or checkpoint['step'] < 0:
        raise ValueError('Checkpoint step must count completed optimizer updates')
    validate_ema_checkpoint(checkpoint)


def read_checkpoint(path, *, fallback=True):
    """Load the checkpoint, trying its predecessor if deserialization fails."""
    path = Path(path)
    if path.is_dir():
        path = path / 'latest.pt'
    requested = path
    fallback_error = None
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    except _READ_ERRORS as error:
        previous = previous_checkpoint_path(path)
        if not fallback or path.name != 'latest.pt' or not previous.is_file():
            raise
        fallback_error = f'{type(error).__name__}: {error}'
        path = previous
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    _validate_checkpoint(checkpoint)
    checkpoint['load_info'] = {'requested': str(requested.resolve()), 'source': str(path.resolve()),
                               'fallback': fallback_error is not None, 'read_error': fallback_error}
    return checkpoint


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def retain_step_checkpoint(path, step, *, keep_existing=False):
    """Save an independent, atomically published copy of a step checkpoint."""
    if type(step) is not int or step < 1:
        raise ValueError('Numbered checkpoints require a positive completed-update step')
    path = Path(path)
    target = path.with_name(f'checkpoint_{step:06d}.pt')
    if keep_existing and target.is_file() and not target.is_symlink():
        return {'path': str(target.resolve()), 'created': False}
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f'.checkpoint_{step:06d}.', suffix='.tmp', dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'wb') as destination, path.open('rb') as source:
            shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, target)
        _fsync_directory(path.parent)
        return {'path': str(target.resolve()), 'created': True}
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path, model, optimizer, config, normalizer, step, *, training_state=None, ema=None):
    """Atomically save a checkpoint and keep its last readable predecessor."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    previous = previous_checkpoint_path(path)
    previous_temporary = previous.with_name(previous.name + f'.tmp.{os.getpid()}')
    device = next(model.parameters()).device
    rng = capture_rng_state(device)
    payload = {'format_version': 2, 'config': config.to_dict(), 'model': model.state_dict(),
               'optimizer': optimizer.state_dict(), 'normalizer': normalizer.to_dict(), 'step': step,
               'torch_rng': rng['torch_cpu'], 'rng_state': rng, 'training_state': training_state}
    if (ema is None) != (config.train.ema_decay is None):
        raise ValueError('Checkpoint EMA tracking must match the configured recipe')
    if ema is not None:
        if ema.decay != config.train.ema_decay:
            raise ValueError('Checkpoint EMA decay differs from the configured recipe')
        ema.validate(step)
        payload.update(ema_model_state_dict=ema.model_state_dict(model),
                       ema_decay=ema.decay, ema_num_updates=ema.num_updates)
    if getattr(model, 'fusion_initialization', None) is not None:
        payload['fusion_initialization'] = model.fusion_initialization
    try:
        with temporary.open('wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            try:
                old = read_checkpoint(path, fallback=False)
                del old
                valid_previous = True
            except _READ_ERRORS:
                valid_previous = False
            if valid_previous:
                previous_temporary.unlink(missing_ok=True)
                os.link(path, previous_temporary)
                os.replace(previous_temporary, previous)
                _fsync_directory(path.parent)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)
        previous_temporary.unlink(missing_ok=True)


def load_checkpoint(path, device='cpu', *, weights='auto'):
    if weights not in ('auto', 'raw', 'ema'):
        raise ValueError('weights must be auto, raw or ema')
    checkpoint = read_checkpoint(path)
    # Version 1 checkpoints can omit the geometry-status embedding.
    config = checkpoint_config(checkpoint)
    validate_precision(config, device)
    normalizer = Normalizer(checkpoint['normalizer'])
    model = GraSLAPolicy(config)
    has_ema = config.train.ema_decay is not None
    selected = ('ema' if has_ema else 'raw') if weights == 'auto' else weights
    if selected == 'ema':
        if not has_ema:
            raise ValueError('The checkpoint does not contain EMA weights')
        validate_ema_checkpoint(checkpoint, check_finite=True)
    model.load_state_dict(checkpoint['ema_model_state_dict' if selected == 'ema' else 'model'], strict=True)
    checkpoint['load_info']['weights'] = selected
    if has_ema:
        checkpoint['load_info'].update(ema_decay=checkpoint['ema_decay'],
                                       ema_updates=checkpoint['ema_num_updates'])
    model.fusion_initialization = checkpoint.get('fusion_initialization')
    model.to(device).eval()
    return model, normalizer, checkpoint


class ChunkPolicy:
    """Predict denormalized action chunks from observations in a common metric frame. LIBERO mode
    maps gripper commands to -1 or +1.
    """
    def __init__(self, model, normalizer, device='cpu'):
        self.config = getattr(model, 'config', None)
        if self.config is not None:
            validate_precision(self.config, device)
        self.model = model.to(device).eval()
        self.normalizer = normalizer
        self.device = device

    @classmethod
    def from_checkpoint(cls, path, device='cpu', *, weights='auto'):
        model, normalizer, _ = load_checkpoint(path, device, weights=weights)
        return cls(model, normalizer, device)

    @torch.inference_mode()
    def predict_chunk(self, batch, state_normalized=False, gripper_mode='continuous'):
        if gripper_mode not in {'continuous', 'libero'}:
            raise ValueError('gripper_mode must be continuous or libero')
        batch = dict(batch)
        if not state_normalized:
            batch['state'] = self.normalizer.normalize_state(batch['state'])
        batch = to_device(batch, self.device)
        if self.config is None:
            prediction = self.model(batch)
        else:
            with precision_context(self.config, self.device):
                prediction = self.model(batch)
        # Denormalize controller outputs in FP32.
        if prediction.dtype == torch.bfloat16:
            prediction = prediction.float()
        actions = self.normalizer.denormalize_actions(prediction).clone()
        if gripper_mode == 'libero':
            actions[..., -1] = torch.where(prediction[..., -1] >= 0, 1., -1.)
        return actions
