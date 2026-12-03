"""Fused 3D RoPE for training."""

from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import torch
from torch.autograd.function import once_differentiable


@lru_cache(maxsize=1)
def load_rope_cuda():
    from torch.utils.cpp_extension import load

    files = [Path(__file__).with_suffix(".cpp"), Path(__file__).with_suffix(".cu")]
    flags = ["-O3", "--fmad=false", "--ftz=false"]
    identity = (
        b"".join(p.read_bytes() for p in files)
        + repr((flags, torch.__version__, torch.version.cuda, sys.version_info[:2])).encode()
    )
    return load(
        name="grasla_rope_" + hashlib.sha256(identity).hexdigest()[:16],
        sources=[str(p) for p in files],
        extra_cflags=["-O3"],
        extra_cuda_cflags=flags,
        verbose=False,
    )


class _TrainingRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, xyz, frequency):
        if xyz.requires_grad or frequency.requires_grad:
            raise ValueError("Fused training RoPE requires fixed coordinates/frequencies")
        result = load_rope_cuda().rope_qkv(qkv, xyz, frequency)
        ctx.save_for_backward(xyz, frequency)
        ctx.qkv_dtype = qkv.dtype
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        xyz, frequency = ctx.saved_tensors
        gradient = load_rope_cuda().rope_qkv_backward(grad_output.contiguous(), xyz, frequency, ctx.qkv_dtype)
        return gradient, None, None


def rope_qkv_training(qkv, xyz, frequency):
    return _TrainingRoPE.apply(qkv, xyz, frequency)


class _IndexedTrainingRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat_qkv, xyz, frequency, order, heads):
        if xyz.requires_grad or frequency.requires_grad:
            raise ValueError("Fused training RoPE requires fixed coordinates/frequencies")
        if type(heads) is not int or heads < 1 or flat_qkv.ndim != 2 or flat_qkv.shape[1] % (3 * heads):
            raise ValueError("Expected flat QKV [N,3*H*D] and a positive integer H")
        dim = flat_qkv.shape[1] // (3 * heads)
        qkv = flat_qkv.reshape(len(flat_qkv), 3, heads, dim)
        result = load_rope_cuda().rope_qkv_indexed(qkv, xyz, frequency, order)
        ctx.save_for_backward(xyz[order].clone(), frequency, order)
        ctx.input_shape, ctx.input_dtype = flat_qkv.shape, flat_qkv.dtype
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        xyz, frequency, order = ctx.saved_tensors
        gradient = load_rope_cuda().rope_qkv_backward(
            grad_output.contiguous(), xyz, frequency, ctx.input_dtype
        )
        result = torch.zeros(ctx.input_shape, dtype=ctx.input_dtype, device=gradient.device)
        # Use indexed accumulation for repeated QKV rows.
        result = torch.ops.aten._index_put_impl_(
            result, [order], gradient.reshape(len(order), ctx.input_shape[1]), True, True
        )
        return result, None, None, None, None


def rope_qkv_indexed_training(flat_qkv, xyz, frequency, order, heads):
    return _IndexedTrainingRoPE.apply(flat_qkv, xyz, frequency, order, heads)
