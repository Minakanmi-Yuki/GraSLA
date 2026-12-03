# Derived from TurboVLA / Grounding DINO, Apache-2.0.
# Copyright (c) 2023 IDEA. All Rights Reserved.
# See licenses/TurboVLA-Apache-2.0.txt and THIRD_PARTY_NOTICES.md.
"""Frozen BERT with instruction-specific LIBERO padding."""

from collections import defaultdict, OrderedDict

import torch
from torch import nn

from .encoders import _BackboneEncoder
from .resources import resource_path
from .text_masks import BertModelWarper, generate_masks_with_special_tokens


class GraSLATextEncoder(_BackboneEncoder):
    """Encode language instructions with a BERT backbone and learned projection."""

    def __init__(self, config, hidden_dim):
        super().__init__()
        self.config = config
        try:
            from transformers import AutoTokenizer, BertModel
        except ImportError as error:
            raise ImportError('BERT backend requires transformers') from error
        model_path = resource_path(config.model_name_or_path, 'GRASLA_BERT_DIR', allow_model_name=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=config.local_files_only,
                                                       use_fast=True)
        bert = BertModel.from_pretrained(model_path, local_files_only=config.local_files_only)
        if config.max_length > bert.config.max_position_embeddings:
            raise ValueError('text.max_length exceeds the BERT positional embedding limit')
        self.backbone = BertModelWarper(bert)
        width = bert.config.hidden_size
        self.projection = nn.Linear(width, hidden_dim)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.special_tokens = self.tokenizer.convert_tokens_to_ids(['[CLS]', '[SEP]', '.', '?'])
        self._configure(config)
        self._frozen_hidden_cache_enabled = config.backend == 'bert'
        self._frozen_hidden_cache_capacity = 4096
        self._frozen_hidden_cache = OrderedDict()
        self._frozen_hidden_cache_signature = None
        self._frozen_hidden_cache_hits = 0
        self._frozen_hidden_cache_misses = 0

    def set_frozen_hidden_cache(self, enabled=True, *, max_entries=4096):
        """Cache frozen BERT hidden states by tokenized inputs and padding layout."""
        if not isinstance(enabled, bool):
            raise ValueError('Frozen hidden cache enabled must be boolean')
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError('Frozen hidden cache capacity must be positive')
        self.clear_frozen_hidden_cache()
        self._frozen_hidden_cache_enabled = enabled
        self._frozen_hidden_cache_capacity = max_entries
        return self

    def clear_frozen_hidden_cache(self):
        self._frozen_hidden_cache = OrderedDict()
        self._frozen_hidden_cache_signature = None
        self._frozen_hidden_cache_hits = 0
        self._frozen_hidden_cache_misses = 0

    def frozen_hidden_cache_info(self):
        # Count reused or recomputed rows by padding group.
        return {'enabled': self._frozen_hidden_cache_enabled,
                'entries': len(self._frozen_hidden_cache),
                'capacity': self._frozen_hidden_cache_capacity,
                'hits': self._frozen_hidden_cache_hits,
                'misses': self._frozen_hidden_cache_misses}

    def train(self, mode=True):
        if hasattr(self, '_frozen_hidden_cache') and mode != self.training:
            self.clear_frozen_hidden_cache()
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        if hasattr(self, '_frozen_hidden_cache'):
            self.clear_frozen_hidden_cache()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        if hasattr(self, '_frozen_hidden_cache'):
            self.clear_frozen_hidden_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def _prepare_frozen_hidden_cache(self, device):
        eligible = (self._frozen_hidden_cache_enabled
                    and self.config.backend == 'bert'
                    and self.config.padding_length is not None
                    and not any(module.training for module in self.backbone.modules())
                    and not self.backbone_trainable
                    and not any(p.requires_grad for p in self.backbone.parameters()))
        if not eligible:
            if self._frozen_hidden_cache:
                self.clear_frozen_hidden_cache()
            return False
        device = torch.device(device)
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        signature = (str(device), self.config.max_length, self.config.padding_length,
            tuple(sorted((self.config.padding_length_by_instruction or {}).items())),
            self.config.sub_sentence_present, tuple(self.special_tokens or ()),
            torch.is_autocast_enabled(device.type), torch.get_autocast_dtype(device.type))
        if signature != self._frozen_hidden_cache_signature:
            self.clear_frozen_hidden_cache()
            self._frozen_hidden_cache_signature = signature
        return True

    @staticmethod
    def _normal_frozen_clone(value):
        # Store tensors usable by the trainable projection during backpropagation.
        with torch.inference_mode(False), torch.no_grad():
            return value.detach().clone()

    def _encode_group_cached(self, instructions, device, padding_length):
        tokenized = self.tokenizer(list(instructions), padding='max_length',
            truncation=True, max_length=padding_length, return_tensors='pt')
        group_size = len(instructions)
        keys = [(instruction, padding_length, group_size, index,
                 tuple((name, tuple(value[index].shape),
                        tuple(value[index].reshape(-1).tolist()))
                       for name, value in sorted(tokenized.items())))
                for index, instruction in enumerate(instructions)]
        entries = [self._frozen_hidden_cache.get(key) for key in keys]
        missing = [index for index, value in enumerate(entries) if value is None]
        if missing:
            self._frozen_hidden_cache_misses += group_size
            # Recompute a whole padding group on a cache miss.
            encoded = self._encode_group(instructions, device, padding_length)
            for index in range(group_size):
                entry = tuple(self._normal_frozen_clone(value[index]) for value in encoded[:3])
                entries[index] = entry
                self._frozen_hidden_cache[keys[index]] = entry
                self._frozen_hidden_cache.move_to_end(keys[index])
                while len(self._frozen_hidden_cache) > self._frozen_hidden_cache_capacity:
                    self._frozen_hidden_cache.popitem(last=False)
        else:
            self._frozen_hidden_cache_hits += group_size
        result = tuple(torch.stack([entry[index] for entry in entries]) for index in range(3))
        for key in keys:
            if key in self._frozen_hidden_cache:
                self._frozen_hidden_cache.move_to_end(key)
        return result

    def _tokenize_group(self, instructions, device, padding_length):
        tokenized = self.tokenizer(list(instructions),
            padding='max_length' if padding_length is not None else 'longest', truncation=True,
            max_length=padding_length or self.config.max_length, return_tensors='pt').to(device)
        self_attention, position_ids = generate_masks_with_special_tokens(
            tokenized, self.special_tokens, self.tokenizer)
        return tokenized, self_attention, position_ids

    def _encode_group(self, instructions, device, padding_length):
        encoded = self._tokenize_group(instructions, device, padding_length)
        tokenized, self_attention, position_ids = encoded[:3]
        if self.config.sub_sentence_present:
            inputs = {key: value for key, value in tokenized.items() if key != 'attention_mask'}
            inputs['attention_mask'] = self_attention
            inputs['position_ids'] = position_ids
        else:
            inputs = tokenized
        with self._context():
            hidden = self.backbone(**inputs).last_hidden_state
        return hidden, tokenized['attention_mask'].bool(), self_attention

    def encode_bert_hidden(self, instructions, device):
        if not isinstance(instructions, (list, tuple)) or not instructions or not all(
                isinstance(value, str) for value in instructions):
            raise ValueError('instructions must be a nonempty sequence of strings')
        output_length = self.config.padding_length
        layout = self.config.padding_length_by_instruction
        encode_group = (self._encode_group_cached if self._prepare_frozen_hidden_cache(device)
                        else self._encode_group)
        if not layout:
            return encode_group(instructions, device, output_length)
        if output_length is None:
            raise ValueError('text.padding_length is required when instruction-specific lengths are configured')
        groups = defaultdict(list)
        for index, instruction in enumerate(instructions):
            groups[int(layout.get(instruction, output_length))].append(index)
        hidden = None
        valid = torch.zeros((len(instructions), output_length), device=device, dtype=torch.bool)
        self_attention = torch.eye(output_length, device=device, dtype=torch.bool).expand(
            len(instructions), -1, -1).clone()
        for length, indexes in groups.items():
            if length > output_length:
                raise ValueError(f'instruction padding length {length} exceeds output length {output_length}')
            encoded = encode_group([instructions[index] for index in indexes], device, length)
            group_hidden, group_valid, group_attention = encoded[:3]
            if hidden is None:
                hidden = group_hidden.new_zeros((len(instructions), output_length, group_hidden.shape[-1]))
            hidden[indexes, :length] = group_hidden
            valid[indexes, :length] = group_valid
            self_attention[indexes, :length, :length] = group_attention
        return hidden, valid, self_attention

    def forward(self, instructions, device):
        encoded = self.encode_bert_hidden(instructions, device)
        hidden, valid, self_attention = encoded[:3]
        tokens = self.projection(hidden.to(dtype=self.projection.weight.dtype))
        if self.config.zero_padded_tokens:
            tokens = tokens.masked_fill(~valid.unsqueeze(-1), 0)
        return tokens, valid, self_attention
