"""Six rounds of spatial–language attention, grasp interaction, and text enhancement."""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.nn import functional as F

from .turbo_fusion import BiAttentionBlock, _clean_tokens, _prepare_bi_masks


def _query_aware_masks(v_keys, l_keys, heads, *, v_queries=None, l_queries=None):
    """Retain key masking while allowing a separate set of output queries."""
    v_queries = v_keys if v_queries is None else v_queries
    l_queries = l_keys if l_queries is None else l_queries
    masks = _prepare_bi_masks(v_keys, l_keys, heads)
    has_v = v_keys.any(dim=1, keepdim=True)
    has_l = l_keys.any(dim=1, keepdim=True)
    return masks._replace(
        inactive_v=~(v_queries & has_l).unsqueeze(-1),
        inactive_l=~(l_queries & has_v).unsqueeze(-1),
        invalid_v=~v_queries.unsqueeze(-1),
        invalid_l=~l_queries.unsqueeze(-1),
    )


def _expand_text_mask(mask, tokens, heads):
    batch, length = tokens.shape[:2]
    if mask.dtype != torch.bool or mask.device != tokens.device or mask.shape != (batch, length, length):
        raise ValueError("text_self_attention_masks must be boolean [B,T,T] on the text device")
    if not mask.any(dim=-1).all():
        raise ValueError("Every text self-attention query must have an allowed key")
    return (~mask).repeat(heads, 1, 1)


class GraSLATextEnhancer(nn.Module):
    """Apply post-norm self-attention and a feed-forward network to the language tokens."""

    def __init__(self, width, num_heads, inner_dim, dropout=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, num_heads, dropout=dropout)
        self.linear1 = nn.Linear(width, inner_dim)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(inner_dim, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, tokens, text_self_attention_masks=None, *, attention_mask=None):
        if not tokens.shape[1]:
            return tokens
        if text_self_attention_masks is not None:
            batch, length = tokens.shape[:2]
            heads = self.self_attn.num_heads
            mask = text_self_attention_masks
            if heads > 1 and mask.dtype == torch.bool and mask.shape == (batch * heads, length, length):
                attention_mask = mask
            else:
                attention_mask = _expand_text_mask(mask, tokens, heads)
        src = tokens.transpose(0, 1)
        delta = self.self_attn(src, src, value=src, attn_mask=attention_mask,
                               need_weights=True, average_attn_weights=False)[0]
        src = self.norm1(src + self.dropout1(delta))
        delta = self.linear2(self.dropout(F.relu(self.linear1(src))))
        return self.norm2(src + self.dropout2(delta)).transpose(0, 1)


class GraSLAFusion(nn.Module):
    """P↔T, G↔[P,T], text-enhancement stages with normalized residuals."""

    def __init__(self, config):
        super().__init__()
        config.validate()
        width = config.hidden_dim
        heads = max(1, config.nheads // 2)
        if width % heads or config.enhancer_inner_dim % heads:
            raise ValueError("Fusion widths must be divisible by nheads // 2")
        if config.num_layers < 1:
            raise ValueError("GraSLAFusion requires at least one interaction layer")
        self.hidden_dim = width
        self.num_heads = heads
        point_text = BiAttentionBlock(width, config.enhancer_inner_dim, heads,
                                      config.fusion_dropout, config.fusion_droppath, "normalized")
        grasp = BiAttentionBlock(width, config.enhancer_inner_dim, heads,
                                 config.fusion_dropout, config.fusion_droppath, "normalized")
        text = GraSLATextEnhancer(width, heads, config.enhancer_inner_dim, config.text_dropout)
        self.fusion_layers = nn.ModuleList([copy.deepcopy(point_text)
                                           for _ in range(config.num_layers)])
        self.grasp_layers = nn.ModuleList([copy.deepcopy(grasp)
                                          for _ in range(config.num_layers)])
        self.text_layers = nn.ModuleList([copy.deepcopy(text)
                                         for _ in range(config.num_layers)])

    def forward(self, point_tokens, point_valid, text_tokens, text_valid,
                grasp_tokens, grasp_valid, text_self_attention_masks=None):
        point_tokens = _clean_tokens(point_tokens, point_valid, "points")
        grasp_tokens = _clean_tokens(grasp_tokens, grasp_valid, "grasps")
        if (text_valid.shape != text_tokens.shape[:2] or text_valid.dtype != torch.bool
                or text_valid.device != text_tokens.device):
            raise ValueError("text requires a boolean key-valid mask [B,T] on the text device")
        # BERT padding features are real queries and decoder-memory tokens.
        text_queries = torch.ones_like(text_valid)
        text_tokens = _clean_tokens(text_tokens, text_queries, "text")
        sets = [point_tokens, text_tokens, grasp_tokens]
        if any(tokens.shape[0] != point_tokens.shape[0] or tokens.shape[-1] != self.hidden_dim
               for tokens in sets):
            raise ValueError("All modalities must share batch size and hidden dimension")
        if any(tokens.device != point_tokens.device for tokens in sets):
            raise ValueError("All modalities must be on the same device")
        p = point_tokens
        t, g = text_tokens, grasp_tokens
        point_length = p.shape[1]
        context_keys = torch.cat([point_valid, text_valid], dim=1)
        context_queries = torch.cat([point_valid, text_queries], dim=1)
        point_text_masks = _query_aware_masks(point_valid, text_valid, self.num_heads,
                                             l_queries=text_queries)
        grasp_context_masks = _query_aware_masks(grasp_valid, context_keys, self.num_heads,
                                                l_queries=context_queries)
        expanded_text_mask = None
        if text_self_attention_masks is not None:
            expanded_text_mask = _expand_text_mask(text_self_attention_masks, t, self.num_heads)
        for sl_layer, grasp_layer, text_layer in zip(self.fusion_layers, self.grasp_layers, self.text_layers):
            p, t = sl_layer(p, t, point_valid, text_valid, point_text_masks)
            g, context = grasp_layer(g, torch.cat([p, t], dim=1), grasp_valid, context_keys, grasp_context_masks)
            p, t = context[:, :point_length], context[:, point_length:]
            t = text_layer(t, attention_mask=expanded_text_mask)
        memory = torch.cat([p, t, g], dim=1)
        valid = torch.cat([point_valid, text_queries, grasp_valid], dim=1)
        return memory.masked_fill(~valid.unsqueeze(-1), 0), valid
