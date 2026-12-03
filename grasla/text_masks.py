# Derived from TurboVLA / Grounding DINO, Apache-2.0.
# Copyright (c) 2023 IDEA. All Rights Reserved.
# See licenses/TurboVLA-Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
"""Construct LIBERO attention masks and position IDs for instruction subsegments."""
from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn


class BertModelWarper(nn.Module):
    """Run BERT with an explicit three-dimensional attention mask."""

    def __init__(self, bert_model):
        super().__init__()
        if bert_model.config.model_type != 'bert' or bert_model.config.is_decoder:
            raise ValueError('GraSLA requires encoder-only BERT')
        self.config = bert_model.config
        self.embeddings = bert_model.embeddings
        self.encoder = bert_model.encoder
        self.pooler = bert_model.pooler

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.ndim == 2:
            extended = attention_mask[:, None, None, :]
        elif attention_mask.ndim == 3:
            extended = attention_mask[:, None, :, :]
        else:
            raise ValueError('BERT attention mask must be [B,L] or [B,L,L]')
        embedding = self.embeddings(input_ids=input_ids, token_type_ids=token_type_ids,
                                    position_ids=position_ids)
        extended = (1.0 - extended.to(dtype=embedding.dtype)) * torch.finfo(embedding.dtype).min
        encoded = self.encoder(embedding, attention_mask=extended, use_cache=False,
                               output_attentions=False, output_hidden_states=False, return_dict=True)
        sequence = encoded[0]
        return SimpleNamespace(last_hidden_state=sequence,
                               pooler_output=self.pooler(sequence) if self.pooler is not None else None)


def generate_masks_with_special_tokens(tokenized, special_tokens_list, tokenizer=None):
    """Build the attention mask and position IDs for each span between special tokens."""
    input_ids = tokenized['input_ids']
    batch_size, length = input_ids.shape
    special_tokens_mask = torch.zeros((batch_size, length), device=input_ids.device).bool()
    for special_token in special_tokens_list:
        special_tokens_mask |= input_ids == special_token
    indexes = torch.nonzero(special_tokens_mask)
    attention_mask = torch.eye(length, device=input_ids.device).bool().unsqueeze(0).repeat(batch_size, 1, 1)
    position_ids = torch.zeros((batch_size, length), device=input_ids.device)
    previous_column = 0
    for row, column in indexes:
        if (column == 0) or (column == length - 1):
            attention_mask[row, column, column] = True
            position_ids[row, column] = 0
        else:
            attention_mask[row, previous_column + 1:column + 1,
                           previous_column + 1:column + 1] = True
            position_ids[row, previous_column + 1:column + 1] = torch.arange(
                0, column - previous_column, device=input_ids.device)
        previous_column = column
    return attention_mask, position_ids.to(torch.long)
