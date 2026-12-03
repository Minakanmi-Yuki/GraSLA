# Grounding DINO, Copyright (c) 2023 IDEA. All Rights Reserved.
# Original DETR transformer portions: Copyright (c) Facebook, Inc. and affiliates;
# Copyright (c) Aishwarya Kamath & Nicolas Carion.
# Licensed under the Apache License, Version 2.0. Adapted for TurboVLA and GraSLA.
"""Bidirectional cross-attention for spatial, language, and grasp tokens."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


def _clean_tokens(tokens, valid, name):
    if tokens.ndim != 3 or valid.shape != tokens.shape[:2] or valid.dtype != torch.bool:
        raise ValueError(f"{name} requires tokens [B,N,D] and a boolean valid mask [B,N]")
    if tokens.device != valid.device:
        raise ValueError(f"{name} tokens and mask must be on the same device")
    clean = tokens.masked_fill(~valid.unsqueeze(-1), 0)
    if not torch.isfinite(clean).all():
        raise ValueError(f"{name} has non-finite values in valid tokens")
    return clean


class DropPath(nn.Module):
    """Apply stochastic depth independently to each example."""

    def __init__(self, probability=0.0):
        super().__init__()
        if not 0 <= probability < 1:
            raise ValueError("DropPath probability must be in [0,1)")
        self.drop_prob = float(probability)

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor.div_(keep_prob)


class _BiMasks(NamedTuple):
    keys_v: torch.Tensor
    keys_l: torch.Tensor
    any_key_v: torch.Tensor
    any_key_l: torch.Tensor
    present_v: torch.Tensor
    present_l: torch.Tensor
    inactive_v: torch.Tensor
    inactive_l: torch.Tensor
    invalid_v: torch.Tensor
    invalid_l: torch.Tensor


def _prepare_bi_masks(v_valid, l_valid, heads, has_v=None, has_l=None):
    """Prepare attention masks shared across fusion layers."""
    if has_v is None:
        has_v = v_valid.any(dim=1, keepdim=True)
    if has_l is None:
        has_l = l_valid.any(dim=1, keepdim=True)

    def keys(valid):
        return valid[:, None, None, :].expand(-1, heads, 1, -1).flatten(0, 1)

    def present_heads(has):
        return has[:, None, None, :].expand(-1, heads, 1, -1).flatten(0, 1)

    return _BiMasks(keys(v_valid), keys(l_valid), present_heads(has_v), present_heads(has_l),
                    has_v.unsqueeze(-1), has_l.unsqueeze(-1),
                    ~(v_valid & has_l).unsqueeze(-1), ~(l_valid & has_v).unsqueeze(-1),
                    ~v_valid.unsqueeze(-1), ~l_valid.unsqueeze(-1))


def _text_padding(valid, has_valid=None):
    padding = (~valid).clone()
    if valid.shape[1]:
        if has_valid is None:
            has_valid = valid.any(dim=1, keepdim=True)
        padding[:, 0] &= has_valid[:, 0]
    return padding


def _masked_softmax(logits, valid_keys, has_key=None):
    """Softmax with exact zero output for rows that have no valid keys."""
    masked = logits.masked_fill(~valid_keys, float("-inf"))
    if has_key is None:
        has_key = valid_keys.any(dim=-1, keepdim=True)
    safe = torch.where(has_key, masked, 0.0)
    return safe.softmax(dim=-1).masked_fill(~valid_keys, 0)


class BiMultiHeadAttention(nn.Module):
    """One shared similarity matrix, normalized in both directions."""

    def __init__(self, v_dim, l_dim, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("Bi-attention inner width must be divisible by its head count")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = dropout
        self.v_proj = nn.Linear(v_dim, embed_dim)
        self.l_proj = nn.Linear(l_dim, embed_dim)
        self.values_v_proj = nn.Linear(v_dim, embed_dim)
        self.values_l_proj = nn.Linear(l_dim, embed_dim)
        self.out_v_proj = nn.Linear(embed_dim, v_dim)
        self.out_l_proj = nn.Linear(embed_dim, l_dim)
        for layer in (self.v_proj, self.l_proj, self.values_v_proj,
                      self.values_l_proj, self.out_v_proj, self.out_l_proj):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _shape(self, value):
        batch, length, _ = value.shape
        return value.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, v, l, v_valid, l_valid, masks=None):
        batch, v_length, _ = v.shape
        l_length = l.shape[1]
        if not v_length or not l_length:
            return torch.zeros_like(v), torch.zeros_like(l)
        if masks is None:
            masks = _prepare_bi_masks(v_valid, l_valid, self.num_heads)
        shape = (batch * self.num_heads, -1, self.head_dim)
        query = self._shape(self.v_proj(v) * self.scale).view(*shape)
        key = self._shape(self.l_proj(l)).view(*shape)
        value_v = self._shape(self.values_v_proj(v)).view(*shape)
        value_l = self._shape(self.values_l_proj(l)).view(*shape)
        weights = torch.bmm(query, key.transpose(1, 2))
        weights = (weights - weights.max()).clamp(min=-50000, max=50000)
        reverse = weights.transpose(1, 2)
        reverse = (reverse - reverse.max(dim=-1, keepdim=True).values).clamp(-50000, 50000)
        prob_v = F.dropout(_masked_softmax(weights, masks.keys_l, masks.any_key_l), self.dropout, self.training)
        prob_l = F.dropout(_masked_softmax(reverse, masks.keys_v, masks.any_key_v), self.dropout, self.training)
        output_v = torch.bmm(prob_v, value_l).view(batch, self.num_heads, v_length, self.head_dim)
        output_l = torch.bmm(prob_l, value_v).view(batch, self.num_heads, l_length, self.head_dim)
        output_v = self.out_v_proj(output_v.transpose(1, 2).reshape(batch, v_length, self.embed_dim))
        output_l = self.out_l_proj(output_l.transpose(1, 2).reshape(batch, l_length, self.embed_dim))
        return (output_v.masked_fill(masks.inactive_v, 0),
                output_l.masked_fill(masks.inactive_l, 0))


class BiAttentionBlock(nn.Module):
    """Update two token streams with bidirectional attention and normalized residuals."""

    def __init__(self, width, inner_dim, num_heads, dropout=0.0, drop_path=0.0,
                 residual_style="normalized"):
        super().__init__()
        if residual_style not in ("normalized", "pre_norm"):
            raise ValueError("Unsupported bi-attention residual style")
        self.layer_norm_v = nn.LayerNorm(width)
        self.layer_norm_l = nn.LayerNorm(width)
        self.attn = BiMultiHeadAttention(width, width, inner_dim, num_heads, dropout)
        self.drop_path = DropPath(drop_path)
        self.gamma_v = nn.Parameter(torch.full((width,), 1e-4))
        self.gamma_l = nn.Parameter(torch.full((width,), 1e-4))
        self.residual_style = residual_style

    def forward(self, v, l, v_valid, l_valid, masks=None):
        if masks is None:
            masks = _prepare_bi_masks(v_valid, l_valid, self.attn.num_heads)
        residual_v, residual_l = v, l
        normalized_v, normalized_l = self.layer_norm_v(v), self.layer_norm_l(l)
        delta_v, delta_l = self.attn(normalized_v, normalized_l, v_valid, l_valid, masks)
        if self.residual_style == "normalized":
            base_v, base_l = normalized_v, normalized_l
        else:
            base_v, base_l = residual_v, residual_l
        new_v = base_v + self.drop_path(self.gamma_v * delta_v)
        new_l = base_l + self.drop_path(self.gamma_l * delta_l)
        new_v = torch.where(masks.present_l, new_v, residual_v)
        new_l = torch.where(masks.present_v, new_l, residual_l)
        return (new_v.masked_fill(masks.invalid_v, 0),
                new_l.masked_fill(masks.invalid_l, 0))

