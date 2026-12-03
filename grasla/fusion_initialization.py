"""Initialize the spatial-language fusion layers and text projection from GroundingDINO."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from .resources import resource_path
from typing import Any

import torch
from torch import nn


_PREFIXES = (
    ("fusion.fusion_layers.", "transformer.encoder.fusion_layers."),
    ("fusion.text_layers.", "transformer.encoder.text_layers."),
    ("text_encoder.projection.", "feat_map."),
)


def _checkpoint_state(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("Unsupported initialization checkpoint: expected a state mapping")
    for wrapper in ("model_state_dict", "model", "state_dict"):
        if isinstance(payload.get(wrapper), Mapping):
            payload = payload[wrapper]
            break
    state = {}
    for key, value in payload.items():
        if not isinstance(key, str):
            raise ValueError("Initialization checkpoint state keys must be strings")
        normalized = key[7:] if key.startswith("module.") else key
        if normalized in state:
            raise ValueError(f"Ambiguous initialization checkpoint key after module prefix removal: {normalized}")
        state[normalized] = value
    return state


def _target_state(model: nn.Module) -> dict[str, torch.Tensor]:
    config = getattr(getattr(model, "config", None), "fusion", None)
    if getattr(config, "architecture", None) != "grasla":
        raise ValueError("Pretrained fusion initialization requires fusion.architecture='grasla'")
    fusion = getattr(model, "fusion", None)
    for name in ("fusion_layers", "text_layers", "grasp_layers"):
        if not isinstance(getattr(fusion, name, None), nn.ModuleList):
            raise ValueError(f"Pretrained fusion initialization requires fusion.{name} to be a ModuleList")
    if not len(fusion.fusion_layers) or len(fusion.fusion_layers) != len(fusion.text_layers):
        raise ValueError("Expected matching interaction and text layers.")
    projection = getattr(getattr(model, "text_encoder", None), "projection", None)
    if not isinstance(projection, nn.Linear) or projection.bias is None:
        raise ValueError("Pretrained fusion initialization requires a linear text projection with bias")
    state = model.state_dict(keep_vars=True)
    targets = {key: value for key, value in state.items()
               if any(key.startswith(target_prefix) for target_prefix, _ in _PREFIXES)}
    for target_prefix, _ in _PREFIXES:
        if not any(key.startswith(target_prefix) for key in targets):
            raise ValueError(f"Pretrained fusion initialization found no target tensors under {target_prefix}")
    if any(value.device.type != "cpu" for value in targets.values()):
        raise ValueError("Initialize pretrained fusion on CPU before moving the model to CUDA")
    return targets


def initialize_turbo_fusion(model: nn.Module, checkpoint_path: str) -> dict[str, Any]:
    """Load the fusion and text projection weights and return summary metadata."""
    targets = _target_state(model)
    path = Path(resource_path(checkpoint_path, 'GRASLA_FUSION_CHECKPOINT')).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained fusion initialization checkpoint not found: {path}")
    source = _checkpoint_state(torch.load(path, map_location="cpu", weights_only=True))

    prepared = {}
    errors = []
    for target_key, target in targets.items():
        target_prefix, source_prefix = next(
            pair for pair in _PREFIXES if target_key.startswith(pair[0]))
        suffix = target_key[len(target_prefix):]
        source_key = source_prefix + suffix
        tensor = source.get(source_key)
        if tensor is None:
            errors.append(f"missing {source_key} -> {target_key}")
            continue
        if not isinstance(tensor, torch.Tensor):
            errors.append(f"non-tensor {source_key} -> {target_key}")
            continue
        if tensor.shape != target.shape:
            errors.append(f"shape mismatch {source_key} {tuple(tensor.shape)} -> "
                          f"{target_key} {tuple(target.shape)}")
            continue
        if tensor.layout != torch.strided or not tensor.is_floating_point():
            errors.append(f"expected a dense floating-point tensor: {source_key}")
            continue
        if not torch.isfinite(tensor).all():
            errors.append(f"non-finite tensor: {source_key}")
            continue
        converted = tensor.detach().to(device="cpu", dtype=target.dtype).clone()
        if not torch.isfinite(converted).all():
            errors.append(f"non-finite tensor after conversion to {target.dtype}: {source_key}")
            continue
        prepared[target_key] = converted
    if errors:
        raise ValueError("Incomplete or incompatible pretrained fusion initialization; model unchanged: "
                         + "; ".join(errors))

    with torch.no_grad():
        for key, tensor in prepared.items():
            targets[key].copy_(tensor)
    named_parameters = dict(model.named_parameters())
    groups = {}
    for target_prefix, _ in _PREFIXES:
        keys = [key for key in prepared if key.startswith(target_prefix)]
        groups[target_prefix.rstrip(".")] = {
            "mapped_tensors": len(keys),
            "mapped_parameters": sum(named_parameters[key].numel() for key in keys if key in named_parameters),
        }
    return {
        "status": "initialized",
        "source_path": str(path),
        "mapped_tensors": len(prepared),
        "mapped_parameters": sum(named_parameters[key].numel() for key in prepared if key in named_parameters),
        "groups": groups,
    }
