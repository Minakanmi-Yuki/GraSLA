# Adapted from TurboVLA, Apache-2.0. See THIRD_PARTY_NOTICES.md.
"""Project spatial features through a residual visual adapter."""
import torch
from torch import nn


class VisionProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        hidden_dim = max(out_dim * 4, in_dim // 2)
        self.input_norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim, bias=False)
        self.output_norm = nn.LayerNorm(out_dim)

    def forward(self, tokens):
        tokens = tokens.to(dtype=self.skip.weight.dtype)
        return self.output_norm(self.skip(tokens) + self.mlp(self.input_norm(tokens)))

    def project_views(self, rows, *, clone_dropout_inputs=True):
        """Batch the projections while applying dropout separately to each view."""
        if not isinstance(rows, (list, tuple)):
            raise TypeError('rows must be a list/tuple of [tokens, channels] tensors')
        if not isinstance(clone_dropout_inputs, bool):
            raise TypeError('clone_dropout_inputs must be boolean')
        if len(self.mlp) != 4 or not isinstance(self.mlp[2], nn.Dropout):
            raise ValueError('project_views requires the residual four-stage MLP layout')
        if not rows:
            return []
        for row in rows:
            if not isinstance(row, torch.Tensor) or row.ndim != 2 or row.shape[-1] != self.skip.in_features:
                raise ValueError(f'Each view must be a [tokens,{self.skip.in_features}] Tensor')
            if row.device != self.skip.weight.device:
                raise ValueError('All views must use the projection parameter device')
        lengths = [row.shape[0] for row in rows]
        tokens = torch.cat([row.to(dtype=self.skip.weight.dtype) for row in rows], dim=0)
        shortcut = self.skip(tokens)
        hidden = self.mlp[1](self.mlp[0](self.input_norm(tokens)))
        dropped = []
        for row in hidden.split(lengths, dim=0):
            if clone_dropout_inputs:
                row = row.clone(memory_format=torch.contiguous_format)
            dropped.append(self.mlp[2](row))
        output = self.output_norm(shortcut + self.mlp[3](torch.cat(dropped, dim=0)))
        return list(output.split(lengths, dim=0))
