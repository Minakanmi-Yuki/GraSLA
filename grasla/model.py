"""Predict continuous action chunks from spatial, language, and grasp tokens."""
from __future__ import annotations

import torch
from torch import nn

from .config import ActionConfig, FusionConfig, GraSLAConfig
from .encoders import PointEncoder
from .grasp import GSNetGraspEncoder
from .vision_projection import VisionProjection
from .text_encoder import GraSLATextEncoder
from .fusion import GraSLAFusion


def _valid_tokens(tokens: torch.Tensor, valid: torch.Tensor, name: str) -> torch.Tensor:
    if tokens.ndim != 3 or valid.shape != tokens.shape[:2] or valid.dtype != torch.bool:
        raise ValueError(f"{name} requires tokens [B,N,D] and a boolean valid mask [B,N]")
    if not torch.isfinite(tokens[valid]).all():
        raise ValueError(f"{name} has non-finite values in valid tokens")
    # Multiplying by zero would preserve NaNs in padding.
    return tokens.masked_fill(~valid.unsqueeze(-1), 0)

class StateProjection(nn.Module):
    def __init__(self, config: ActionConfig, width: int):
        super().__init__()
        self.state_dim = config.state_dim
        self.num_tokens = config.num_state_tokens
        self.width = width
        hidden_dim = config.mlp_hidden_dim if config.state_hidden_dim is None else config.state_hidden_dim
        self.net = nn.Sequential(
            nn.LayerNorm(config.state_dim), nn.Linear(config.state_dim, hidden_dim),
            nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(hidden_dim, self.num_tokens * width),
        )
        self.position = nn.Parameter(torch.randn(1, self.num_tokens, width) * 0.02)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, state):
        # Use the latest state from the observation history.
        if state.ndim == 3:
            if state.shape[1] == 0:
                raise ValueError("state history must contain at least one timestep")
            state = state[:, -1]
        if state.ndim != 2 or state.shape[-1] != self.state_dim:
            raise ValueError(f"state must be [B,{self.state_dim}] or [B,T,{self.state_dim}]")
        if not torch.isfinite(state).all():
            raise ValueError("state must be finite")
        tokens = self.net(state).view(state.shape[0], self.num_tokens, self.width)
        return self.output_norm(tokens + self.position.to(tokens))


class DirectActionHead(nn.Module):
    """Decode normalized 7D actions from learned horizon queries, the robot state, and fused
    tokens.
    """

    def __init__(self, config: ActionConfig, fusion: FusionConfig):
        super().__init__()
        config.validate()
        self.state_projection = StateProjection(config, fusion.hidden_dim)
        self.action_queries = nn.Embedding(config.horizon, fusion.hidden_dim)
        decoder_dim_feedforward = (fusion.dim_feedforward if config.decoder_dim_feedforward is None
                                   else config.decoder_dim_feedforward)
        layer = nn.TransformerDecoderLayer(
            d_model=fusion.hidden_dim, nhead=fusion.nheads,
            dim_feedforward=decoder_dim_feedforward, dropout=config.dropout,
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=config.num_layers)
        activation = nn.ReLU if config.mlp_activation == 'relu' else nn.GELU
        self.action_projection = nn.Sequential(
            nn.Linear(fusion.hidden_dim, config.mlp_hidden_dim), activation(),
            nn.Linear(config.mlp_hidden_dim, config.mlp_hidden_dim), activation(),
            nn.Linear(config.mlp_hidden_dim, config.action_dim),
        )

    def forward(self, memory, memory_valid, state):
        memory = _valid_tokens(memory, memory_valid, "action memory")
        state_tokens = self.state_projection(state.to(memory))
        if state_tokens.shape[0] != memory.shape[0]:
            raise ValueError("state and memory batch sizes must match")
        valid_state = torch.ones(state_tokens.shape[:2], device=memory.device, dtype=torch.bool)
        memory = torch.cat([memory, state_tokens], dim=1)
        valid = torch.cat([memory_valid, valid_state], dim=1)
        queries = self.action_queries.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)
        hidden = self.decoder(tgt=queries, memory=memory, memory_key_padding_mask=~valid)
        return torch.tanh(self.action_projection(hidden))


class GraSLAPolicy(nn.Module):
    def __init__(self, config: GraSLAConfig):
        super().__init__()
        self.config = config
        width = config.fusion.hidden_dim
        self.point_encoder = PointEncoder(config.point, width, projection_factory=VisionProjection)
        if self.point_encoder.view_embedding is not None:
            nn.init.trunc_normal_(self.point_encoder.view_embedding.weight, std=0.02)
        self.text_encoder = GraSLATextEncoder(config.text, width)
        self.grasp_encoder = GSNetGraspEncoder(config.grasp, width)
        self.fusion = GraSLAFusion(config.fusion)
        self.fusion_initialization = None
        self.action_head = DirectActionHead(config.action, config.fusion)
        self._frozen_modules = []
        for module, frozen in ((self.grasp_encoder, config.grasp.frozen),
                               (self.fusion, config.fusion.frozen),
                               (self.action_head, config.action.frozen)):
            if frozen:
                module.requires_grad_(False)
                self._frozen_modules.append(module)
        self.train(self.training)

    def initialize_pretrained_fusion(self):
        """Initialize the fusion weights for a new training run."""
        if self.config.fusion.init_checkpoint:
            from .fusion_initialization import initialize_turbo_fusion
            self.fusion_initialization = initialize_turbo_fusion(self, self.config.fusion.init_checkpoint)
        return self.fusion_initialization

    def train(self, mode: bool = True):
        super().train(mode)
        for module in self._frozen_modules:
            module.eval()
        return self

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        points, _, point_valid = self.point_encoder(batch)
        text, text_valid, attention = self.text_encoder(batch['instructions'], device=points.device)
        grasps, grasp_valid = self.grasp_encoder(batch)
        memory, valid = self.fusion(points, point_valid, text, text_valid, grasps, grasp_valid,
                                    text_self_attention_masks=attention)
        return self.action_head(memory, valid, batch['state'])


def masked_action_loss(prediction: torch.Tensor, actions: torch.Tensor,
                       mask: torch.Tensor | None = None) -> torch.Tensor:
    """Compute mean absolute action error over valid timesteps."""
    if prediction.shape != actions.shape or prediction.ndim != 3 or prediction.shape[-1] != 7:
        raise ValueError("prediction and actions must have equal shape [B,H,7]")
    if mask is None:
        mask = torch.ones(prediction.shape[:2], dtype=torch.bool, device=prediction.device)
    if mask.shape != prediction.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("action mask must be boolean [B,H] with True = valid")
    if mask.device != prediction.device or actions.device != prediction.device:
        raise ValueError("prediction, actions and mask must be on the same device")
    if not mask.any():
        raise ValueError("An action batch must contain at least one valid timestep")
    if not torch.isfinite(prediction[mask]).all() or not torch.isfinite(actions[mask]).all():
        raise ValueError("Valid predictions and action targets must be finite")
    invalid = ~mask.unsqueeze(-1)
    difference = prediction.masked_fill(invalid, 0) - actions.masked_fill(invalid, 0)
    return difference.abs().sum() / (mask.sum() * prediction.shape[-1])
