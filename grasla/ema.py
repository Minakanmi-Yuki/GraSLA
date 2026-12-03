"""Exponential moving averages of trainable policy parameters."""
from contextlib import contextmanager
import math

import torch


def validate_ema_checkpoint(checkpoint, *, check_finite=False):
    """Require a complete, step-aligned EMA when the saved recipe enables it."""
    decay = checkpoint['config'].get('train', {}).get('ema_decay')
    fields = ('ema_model_state_dict', 'ema_decay', 'ema_num_updates')
    if decay is None:
        if any(key in checkpoint for key in fields):
            raise ValueError('EMA payload is present but the saved recipe does not enable EMA')
        return False
    if (isinstance(decay, bool) or not isinstance(decay, (float, int))
            or not math.isfinite(decay) or not 0 < decay < 1):
        raise ValueError('Invalid checkpoint EMA decay')
    if any(key not in checkpoint for key in fields):
        raise ValueError('EMA-enabled checkpoint is missing its EMA state or metadata')
    updates = checkpoint['ema_num_updates']
    if (type(updates) is not int or updates != checkpoint['step']
            or checkpoint['ema_decay'] != decay):
        raise ValueError('Checkpoint EMA decay/update count does not match its recipe/step')
    raw, averaged = checkpoint['model'], checkpoint['ema_model_state_dict']
    if not isinstance(averaged, dict) or averaged.keys() != raw.keys():
        raise ValueError('EMA state must contain exactly the full raw model state keys')
    for name, value in averaged.items():
        original = raw[name]
        if (not isinstance(value, torch.Tensor) or not isinstance(original, torch.Tensor)
                or value.shape != original.shape or value.dtype != original.dtype):
            raise ValueError(f'EMA state shape/dtype mismatch: {name}')
        if check_finite and value.is_floating_point() and not torch.isfinite(value).all():
            raise FloatingPointError(f'Nonfinite EMA state: {name}')
    return True


class ModelEMA:
    """Average trainable floating-point parameters after each optimizer step."""

    def __init__(self, model, decay):
        self.decay = decay
        self.num_updates = 0
        self.parameters = {name: value for name, value in model.named_parameters()
                           if value.requires_grad and value.is_floating_point()}
        self.shadow = {name: value.detach().clone() for name, value in self.parameters.items()}
        self.use_foreach = True

    def _update_groups(self):
        """Group independent FP32 and FP64 tensors for batched updates."""
        groups, shadow_storages, parameter_storages = {}, set(), set()
        for name, parameter in self.parameters.items():
            shadow = self.shadow[name]
            if (shadow.layout != torch.strided or parameter.layout != torch.strided
                    or shadow.dtype not in (torch.float32, torch.float64)
                    or shadow.device != parameter.device or shadow.dtype != parameter.dtype):
                return None
            # Shared-storage tensors use individual updates.
            if shadow.numel():
                storage = (shadow.device, shadow.untyped_storage().data_ptr())
                if storage in shadow_storages:
                    return None
                shadow_storages.add(storage)
            if parameter.numel():
                parameter_storages.add((parameter.device, parameter.untyped_storage().data_ptr()))
            shadows, parameters = groups.setdefault((shadow.device, shadow.dtype), ([], []))
            shadows.append(shadow)
            parameters.append(parameter)
        if shadow_storages & parameter_storages:
            return None
        return groups.values()

    @torch.no_grad()
    def update(self):
        groups = self._update_groups() if self.use_foreach else None
        if groups is None:
            for name, parameter in self.parameters.items():
                self.shadow[name].mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)
        else:
            for shadows, parameters in groups:
                torch._foreach_mul_(shadows, self.decay)
                torch._foreach_add_(shadows, parameters, alpha=1.0 - self.decay)
        self.num_updates += 1

    def validate(self, step):
        if self.num_updates != step:
            raise ValueError('EMA updates must equal completed optimizer updates')
        for name, value in self.shadow.items():
            if not torch.isfinite(value).all():
                raise FloatingPointError(f'Nonfinite EMA parameter: {name}')

    def model_state_dict(self, model):
        # Frozen parameters and buffers come from the current model.
        result = dict(model.state_dict())
        result.update(self.shadow)
        return result

    def state_dict(self):
        return {'decay': self.decay, 'num_updates': self.num_updates, 'shadow': self.shadow}

    @torch.no_grad()
    def restore(self, checkpoint):
        if not validate_ema_checkpoint(checkpoint, check_finite=True):
            raise ValueError('Cannot initialize EMA history from a raw-only checkpoint')
        if checkpoint['ema_decay'] != self.decay:
            raise ValueError('Resume EMA decay differs from the configured decay')
        saved = checkpoint['ema_model_state_dict']
        for name, value in self.shadow.items():
            source = saved[name]
            if source.shape != value.shape or source.dtype != value.dtype:
                raise ValueError(f'Resume EMA parameter shape/dtype mismatch: {name}')
            value.copy_(source)
        self.num_updates = checkpoint['ema_num_updates']

    @contextmanager
    def apply(self):
        """Use averaged parameters during validation and restore the training weights on exit."""
        originals = {name: value.detach().clone() for name, value in self.parameters.items()}
        try:
            with torch.no_grad():
                for name, parameter in self.parameters.items():
                    parameter.copy_(self.shadow[name])
            yield
        finally:
            with torch.no_grad():
                for name, parameter in self.parameters.items():
                    parameter.copy_(originals[name])


def create_ema(model, config, checkpoint=None):
    if config.train.ema_decay is None:
        return None
    ema = ModelEMA(model, config.train.ema_decay)
    if checkpoint is not None:
        ema.restore(checkpoint)
    return ema
