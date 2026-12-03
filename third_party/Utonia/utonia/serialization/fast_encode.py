"""Optional integer Morton/Hilbert encoding matching Utonia's bit layout.

The Hilbert transform is the integer form of the Skilling transform used in
``hilbert.py``. It avoids expanding each point into a [3,64] byte/bit matrix.
Coordinates are masked to their low ``depth`` bits, including negative values.
Only integer serialization is changed; sorting, inverse indices, shuffling and
all point features remain the caller's responsibility.

Import and CPU execution never discover a toolkit, initialize CUDA or build an
extension. ``preload_fast_encode_cuda`` explicitly prepares the optional CUDA
path. Compiler/kernel errors propagate; unsupported metadata returns ``None``
from ``encode_orders`` so its caller can use the original implementation.

Derived from the Apache-2.0 Utonia Hilbert implementation and its documented
Skilling algorithm; retain the licenses/notices accompanying this subtree.
"""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess

import torch


_ORDER_IDS = {'z': 0, 'z-trans': 1, 'hilbert': 2, 'hilbert-trans': 3}
DEFAULT_ORDERS = ('z', 'z-trans', 'hilbert', 'hilbert-trans')

_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor encode_orders_cuda(torch::Tensor grid, torch::Tensor batch,
                                 int64_t depth, int64_t order_bits,
                                 int64_t order_count);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <limits>

namespace {
constexpr int kThreads = 256;

__device__ __forceinline__ uint64_t interleave3(uint64_t x, uint64_t y,
                                              uint64_t z, int depth) {
  uint64_t result = 0;
  for (int bit = depth - 1; bit >= 0; --bit) {
    result = (result << 3) | (((x >> bit) & 1ULL) << 2)
                          | (((y >> bit) & 1ULL) << 1)
                          | ((z >> bit) & 1ULL);
  }
  return result;
}

__device__ __forceinline__ uint64_t hilbert3(uint64_t x, uint64_t y,
                                           uint64_t z, int depth) {
  uint64_t axes[3] = {x, y, z};
  // q==0 has P==0 and cannot change any axis. It is omitted exactly.
  for (int bit = depth - 1; bit > 0; --bit) {
    const uint64_t q = 1ULL << bit;
    const uint64_t p = q - 1ULL;
    #pragma unroll
    for (int dim = 0; dim < 3; ++dim) {
      if (axes[dim] & q) {
        axes[0] ^= p;
      } else {
        const uint64_t exchange = (axes[0] ^ axes[dim]) & p;
        axes[0] ^= exchange;
        axes[dim] ^= exchange;
      }
    }
  }
  uint64_t binary = interleave3(axes[0], axes[1], axes[2], depth);
  for (int shift = 1; shift < 3 * depth; shift <<= 1) binary ^= binary >> shift;
  return binary;
}

template<typename GridT, typename BatchT>
__global__ void encode_kernel(const GridT* grid, const BatchT* batch,
                              int64_t points, int depth, uint64_t order_bits,
                              int order_count, int64_t* output) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= points) return;
  const uint64_t mask = (1ULL << depth) - 1ULL;
  const uint64_t x = static_cast<uint64_t>(grid[index * 3]) & mask;
  const uint64_t y = static_cast<uint64_t>(grid[index * 3 + 1]) & mask;
  const uint64_t z = static_cast<uint64_t>(grid[index * 3 + 2]) & mask;
  // Unsigned shift defines two's-complement wrap for negative/high batch IDs.
  const uint64_t batch_bits = static_cast<uint64_t>(batch[index]) << (3 * depth);
  uint64_t values[4] = {0, 0, 0, 0};
  unsigned int ready = 0;
  for (int row = 0; row < order_count; ++row) {
    const int order = (order_bits >> (2 * row)) & 3ULL;
    if (!(ready & (1U << order))) {
      if (order == 0) values[order] = interleave3(x, y, z, depth);
      else if (order == 1) values[order] = interleave3(y, x, z, depth);
      else if (order == 2) values[order] = hilbert3(x, y, z, depth);
      else values[order] = hilbert3(y, x, z, depth);
      ready |= 1U << order;
    }
    output[static_cast<int64_t>(row) * points + index] =
        static_cast<int64_t>(batch_bits | values[order]);
  }
}

template<typename GridT, typename BatchT>
void launch(const torch::Tensor& grid, const torch::Tensor& batch,
            torch::Tensor& output, int depth, uint64_t order_bits,
            int order_count, c10::cuda::CUDAStream stream) {
  const unsigned int blocks = static_cast<unsigned int>((grid.size(0) + kThreads - 1) / kThreads);
  encode_kernel<GridT, BatchT><<<blocks, kThreads, 0, stream>>>(
      grid.data_ptr<GridT>(), batch.data_ptr<BatchT>(), grid.size(0), depth,
      order_bits, order_count, output.data_ptr<int64_t>());
}
} // namespace

torch::Tensor encode_orders_cuda(torch::Tensor grid, torch::Tensor batch,
                                 int64_t depth, int64_t order_bits,
                                 int64_t order_count) {
  TORCH_CHECK(grid.is_cuda() && batch.is_cuda(), "fast encoding requires CUDA tensors");
  TORCH_CHECK(grid.device() == batch.device(), "grid and batch devices differ");
  TORCH_CHECK(grid.dim() == 2 && grid.size(1) == 3 && batch.dim() == 1 &&
              grid.size(0) == batch.size(0), "expected [N,3] grid and [N] batch");
  TORCH_CHECK(grid.is_contiguous() && batch.is_contiguous(), "fast encoding requires contiguous inputs");
  TORCH_CHECK((grid.scalar_type() == torch::kInt32 || grid.scalar_type() == torch::kInt64) &&
              (batch.scalar_type() == torch::kInt32 || batch.scalar_type() == torch::kInt64),
              "fast encoding requires int32/int64 grid and batch");
  TORCH_CHECK(depth >= 1 && depth <= 16, "fast encoding depth must be 1..16");
  TORCH_CHECK(order_count >= 1 && order_count <= 4 && order_bits >= 0 && order_bits < 256,
              "fast encoding expects 1..4 packed two-bit orders");
  TORCH_CHECK(grid.size(0) <= std::numeric_limits<int32_t>::max(), "too many points for fast encoding");
  const c10::cuda::CUDAGuard guard(grid.device());
  auto output = torch::empty({order_count, grid.size(0)}, grid.options().dtype(torch::kInt64));
  if (grid.size(0) == 0) return output;
  const auto stream = c10::cuda::getCurrentCUDAStream(grid.get_device());
  c10::cuda::CUDACachingAllocator::recordStream(grid.storage().data_ptr(), stream);
  c10::cuda::CUDACachingAllocator::recordStream(batch.storage().data_ptr(), stream);
  if (grid.scalar_type() == torch::kInt32) {
    if (batch.scalar_type() == torch::kInt32)
      launch<int32_t, int32_t>(grid, batch, output, depth, order_bits, order_count, stream);
    else launch<int32_t, int64_t>(grid, batch, output, depth, order_bits, order_count, stream);
  } else {
    if (batch.scalar_type() == torch::kInt32)
      launch<int64_t, int32_t>(grid, batch, output, depth, order_bits, order_count, stream);
    else launch<int64_t, int64_t>(grid, batch, output, depth, order_bits, order_count, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
"""


def _normalized_orders(orders):
    try:
        values = tuple(orders)
    except TypeError:
        return None
    if not 1 <= len(values) <= 4 or any(not isinstance(value, str) or value not in _ORDER_IDS for value in values):
        return None
    return values


def _metadata_supported(grid_coord, batch, depth, orders, *, allow_small=False, allow_no_batch=False):
    if type(depth) is not int or not 1 <= depth <= 16 or _normalized_orders(orders) is None:
        return False
    if (not isinstance(grid_coord, torch.Tensor) or grid_coord.dtype not in (torch.int32, torch.int64)
            or grid_coord.ndim != 2 or grid_coord.shape[1] != 3 or not grid_coord.is_contiguous()
            or grid_coord.device.type not in {'cpu', 'cuda'} or grid_coord.shape[0] > 2**31 - 1):
        return False
    if not allow_small and len(grid_coord) <= 1:
        return False
    if batch is None:
        return allow_no_batch
    return (isinstance(batch, torch.Tensor) and batch.dtype in (torch.int32, torch.int64)
            and batch.ndim == 1 and len(batch) == len(grid_coord) and batch.is_contiguous()
            and batch.device == grid_coord.device)


def _interleave_torch(axes, depth):
    code = torch.zeros_like(axes[0])
    for bit in range(depth - 1, -1, -1):
        code = (code << 3) | (((axes[0] >> bit) & 1) << 2) | (((axes[1] >> bit) & 1) << 1) | ((axes[2] >> bit) & 1)
    return code


def _hilbert_torch(axes, depth):
    axes = list(axes)
    for bit in range(depth - 1, 0, -1):
        q, p = 1 << bit, (1 << bit) - 1
        for dim in range(3):
            active = (axes[dim] & q) != 0
            exchange = torch.where(active, 0, (axes[0] ^ axes[dim]) & p)
            axes[0] = axes[0] ^ torch.where(active, p, exchange)
            if dim != 0:
                axes[dim] = axes[dim] ^ exchange
    binary = _interleave_torch(axes, depth)
    shift = 1
    while shift < 3 * depth:
        binary = binary ^ (binary >> shift)
        shift <<= 1
    return binary


@torch.inference_mode()
def encode_orders_torch(grid_coord, batch, depth, orders=DEFAULT_ORDERS):
    """Integer reference returning [orders,N], including N=0/1 and batch=None.

    It is intended for CPU equivalence tests, not as a fast CUDA fallback.
    Small no-batch Hilbert outputs are normalized to rows here; the production
    dispatch conservatively leaves N<=1 to the original squeeze behavior.
    """
    orders = _normalized_orders(orders)
    if not _metadata_supported(grid_coord, batch, depth, orders, allow_small=True, allow_no_batch=True):
        raise ValueError('Expected contiguous int32/int64 [N,3] grid, optional same-device [N] batch, depth1..16 and 1..4 valid orders')
    mask = (1 << depth) - 1
    axes = tuple(grid_coord[:, dim].long() & mask for dim in range(3))
    values = {}
    for order in orders:
        if order not in values:
            current = (axes[1], axes[0], axes[2]) if order.endswith('-trans') else axes
            value = _hilbert_torch(current, depth) if order.startswith('hilbert') else _interleave_torch(current, depth)
            if batch is not None:
                value = (batch.long() << (3 * depth)) | value
            values[order] = value
    return torch.stack([values[order] for order in orders], dim=0)


def _check_toolchain():
    expected = torch.version.cuda
    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if not expected or not cuda_home:
        raise RuntimeError('Set CUDA_HOME to a toolkit matching torch.version.cuda before compiling fast serialization')
    nvcc = Path(cuda_home) / 'bin/nvcc'
    if not nvcc.is_file():
        raise RuntimeError(f'Fast serialization CUDA_HOME has no nvcc: {nvcc}')
    result = subprocess.run([str(nvcc), '--version'], check=True, capture_output=True, text=True)
    match = re.search(r'release\s+(\d+\.\d+)', result.stdout + result.stderr)
    if not match or match.group(1) != expected:
        found = match.group(1) if match else 'unknown'
        raise RuntimeError(f'Fast serialization nvcc {found} does not match PyTorch CUDA {expected}')


@lru_cache(maxsize=1)
def _get_extension():
    _check_toolchain()
    from torch.utils.cpp_extension import load_inline
    digest = hashlib.sha256((_CPP_SOURCE + _CUDA_SOURCE + str(torch.__version__) +
                             str(torch.version.cuda)).encode()).hexdigest()[:12]
    previous_path = os.environ.get('PATH')
    toolkit_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    toolkit_bin = Path(toolkit_home) / 'bin' if toolkit_home else None
    add_toolkit = (shutil.which('ninja') is None and toolkit_bin is not None
                   and (toolkit_bin / 'ninja').is_file())
    if add_toolkit:
        os.environ['PATH'] = str(toolkit_bin) + os.pathsep + (previous_path or '')
    try:
        return load_inline(name=f'grasla_serialization_cuda_{digest}',
                           cpp_sources=_CPP_SOURCE, cuda_sources=_CUDA_SOURCE,
                           functions=['encode_orders_cuda'], extra_cflags=['-O3'],
                           extra_cuda_cflags=['-O3'], with_cuda=True, verbose=False)
    finally:
        if add_toolkit:
            if previous_path is None:
                os.environ.pop('PATH', None)
            else:
                os.environ['PATH'] = previous_path


def preload_fast_encode_cuda():
    """Preload and compile the optional CUDA serialization extension."""
    return _get_extension()


@torch.inference_mode()
def encode_orders(grid_coord, batch, depth, orders=DEFAULT_ORDERS):
    """Return exact [orders,N] int64 codes or None for unsupported metadata.

    Supported: N>1, contiguous int32/int64 grid[N,3] and batch[N] on one CPU or
    CUDA device, Python-int depth1..16, 1..4 orders (duplicates allowed). N<=1,
    batch=None, other dtypes/layouts/depths retain the caller's original path.
    """
    orders = _normalized_orders(orders)
    if not _metadata_supported(grid_coord, batch, depth, orders):
        return None
    if grid_coord.device.type == 'cpu':
        return encode_orders_torch(grid_coord, batch, depth, orders)
    packed = sum(_ORDER_IDS[order] << (2 * index) for index, order in enumerate(orders))
    return _get_extension().encode_orders_cuda(grid_coord, batch, depth, packed, len(orders))
