"""CUDA farthest-point sampling for packed batches with caller-supplied initial indices."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil

import torch


class NonFiniteFPSInput(ValueError):
    """The fused sampler cannot accept NaN/Inf coordinates or padding."""


_CPP_SOURCE = r"""
#include <torch/extension.h>

int64_t fps_validate_cuda(torch::Tensor coords, torch::Tensor lengths,
                          torch::Tensor initial, int64_t maximum);
torch::Tensor fps_sample_cuda(torch::Tensor coords, torch::Tensor lengths,
                              torch::Tensor initial, int64_t maximum);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <limits>

namespace {
constexpr int kThreads = 512;

void check_inputs(const torch::Tensor& coords, const torch::Tensor& lengths,
                  const torch::Tensor& initial, int64_t maximum) {
  TORCH_CHECK(coords.is_cuda() && lengths.is_cuda() && initial.is_cuda(),
              "fused FPS requires CUDA inputs");
  TORCH_CHECK(coords.device() == lengths.device() && coords.device() == initial.device(),
              "fused FPS inputs must use the same CUDA device");
  TORCH_CHECK(coords.scalar_type() == torch::kFloat32 &&
              lengths.scalar_type() == torch::kInt64 && initial.scalar_type() == torch::kInt64,
              "fused FPS requires float32 coords and int64 lengths/initial");
  TORCH_CHECK(coords.dim() == 3 && coords.size(2) == 3 && lengths.dim() == 1 && initial.dim() == 1,
              "fused FPS input shapes must be [B,N,3], [B], [B]");
  TORCH_CHECK(lengths.size(0) == coords.size(0) && initial.size(0) == coords.size(0),
              "fused FPS batch dimensions differ");
  TORCH_CHECK(coords.is_contiguous() && lengths.is_contiguous() && initial.is_contiguous(),
              "fused FPS inputs must be contiguous");
  TORCH_CHECK(maximum >= 0 && maximum <= coords.size(1), "invalid fused FPS sample count");
  TORCH_CHECK(coords.size(0) <= std::numeric_limits<int32_t>::max() &&
              coords.size(1) <= std::numeric_limits<int32_t>::max(),
              "fused FPS dimensions exceed supported indexing range");
}

__global__ void validate_kernel(const float* coords, const int64_t* lengths,
                                const int64_t* initial, int64_t points,
                                int64_t maximum, int32_t* status) {
  const int64_t batch = blockIdx.x;
  if (threadIdx.x == 0) {
    const int64_t length = lengths[batch];
    if (length < 1 || length > points || maximum > length) atomicOr(status, 1);
    if (initial[batch] < 0 || initial[batch] >= length) atomicOr(status, 2);
  }
  const float* row = coords + batch * points * 3;
  for (int64_t i = threadIdx.x; i < points * 3; i += blockDim.x) {
    if (!isfinite(row[i])) atomicOr(status, 4);
  }
}

__device__ __forceinline__ bool better(float value, int64_t index,
                                       float best, int64_t best_index) {
  return value > best || (value == best && index < best_index);
}

__global__ void sample_kernel(const float* coords, const int64_t* lengths,
                              const int64_t* initial, int64_t points,
                              int64_t maximum, float* scratch, int64_t* output) {
  const int64_t batch = blockIdx.x;
  const int64_t length = lengths[batch];
  const float* row = coords + batch * points * 3;
  float* nearest = scratch + batch * points;
  int64_t* selected = output + batch * maximum;
  __shared__ float maxima[kThreads / 32];
  __shared__ int indexes[kThreads / 32];
  __shared__ int64_t farthest;
  __shared__ float center[3];

  for (int64_t i = threadIdx.x; i < length; i += blockDim.x) nearest[i] = INFINITY;
  if (threadIdx.x == 0) farthest = initial[batch];
  __syncthreads();

  for (int64_t step = 0; step < maximum; ++step) {
    if (threadIdx.x == 0) {
      selected[step] = farthest;
      center[0] = row[farthest * 3];
      center[1] = row[farthest * 3 + 1];
      center[2] = row[farthest * 3 + 2];
    }
    __syncthreads();
    float best = -INFINITY;
    int best_index = INT_MAX;
    for (int64_t i = threadIdx.x; i < length; i += blockDim.x) {
      const float dx = __fsub_rn(row[i * 3], center[0]);
      const float dy = __fsub_rn(row[i * 3 + 1], center[1]);
      const float dz = __fsub_rn(row[i * 3 + 2], center[2]);
      const float xx = __fmul_rn(dx, dx);
      const float yy = __fmul_rn(dy, dy);
      const float zz = __fmul_rn(dz, dz);
      // PyTorch 2.5 and 2.11 use two x-lanes for a contiguous length-3
      // float32 sum: lane zero combines x and z, then adds lane one's y.
      const float distance = __fadd_rn(__fadd_rn(xx, zz), yy);
      float value = fminf(nearest[i], distance);
      // Earlier selected rows retain -1 through min(nonnegative_distance).
      // Current selection is excluded even when coordinates are identical.
      if (i == farthest) value = -1.0f;
      nearest[i] = value;
      if (better(value, i, best, best_index)) {
        best = value;
        best_index = static_cast<int>(i);
      }
    }
    for (int offset=16; offset>0; offset/=2) {
      const float other = __shfl_down_sync(0xffffffff, best, offset);
      const int other_index = __shfl_down_sync(0xffffffff, best_index, offset);
      if (better(other, other_index, best, best_index)) { best=other; best_index=other_index; }
    }
    const int lane=threadIdx.x % 32, warp=threadIdx.x / 32;
    if (lane==0) { maxima[warp]=best; indexes[warp]=best_index; }
    __syncthreads();
    if (warp==0) {
      best = lane<kThreads/32 ? maxima[lane] : -INFINITY;
      best_index = lane<kThreads/32 ? indexes[lane] : INT_MAX;
      for (int offset=16; offset>0; offset/=2) {
        const float other=__shfl_down_sync(0xffffffff,best,offset);
        const int other_index=__shfl_down_sync(0xffffffff,best_index,offset);
        if (better(other,other_index,best,best_index)) { best=other; best_index=other_index; }
      }
      if (lane==0) farthest=best_index;
    }
    __syncthreads();
  }
}
} // namespace

int64_t fps_validate_cuda(torch::Tensor coords, torch::Tensor lengths,
                          torch::Tensor initial, int64_t maximum) {
  check_inputs(coords, lengths, initial, maximum);
  if (coords.size(0) == 0 || maximum == 0) return 0;
  const c10::cuda::CUDAGuard guard(coords.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(coords.get_device());
  auto status = torch::zeros({}, coords.options().dtype(torch::kInt32));
  validate_kernel<<<static_cast<unsigned int>(coords.size(0)), kThreads, 0, stream>>>(
      coords.data_ptr<float>(), lengths.data_ptr<int64_t>(), initial.data_ptr<int64_t>(),
      coords.size(1), maximum, status.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // A single small preflight readback. Sampling itself stays asynchronous.
  return status.item<int32_t>();
}

torch::Tensor fps_sample_cuda(torch::Tensor coords, torch::Tensor lengths,
                              torch::Tensor initial, int64_t maximum) {
  check_inputs(coords, lengths, initial, maximum);
  const c10::cuda::CUDAGuard guard(coords.device());
  auto output = torch::empty({coords.size(0), maximum}, coords.options().dtype(torch::kInt64));
  if (coords.size(0) == 0 || maximum == 0) return output;
  auto scratch = torch::empty({coords.size(0), coords.size(1)}, coords.options());
  const auto stream = c10::cuda::getCurrentCUDAStream(coords.get_device());
  // Inputs may have been allocated on a different stream and released as soon
  // as this asynchronous call returns. Preserve their allocator lifetimes.
  c10::cuda::CUDACachingAllocator::recordStream(coords.storage().data_ptr(), stream);
  c10::cuda::CUDACachingAllocator::recordStream(lengths.storage().data_ptr(), stream);
  c10::cuda::CUDACachingAllocator::recordStream(initial.storage().data_ptr(), stream);
  sample_kernel<<<static_cast<unsigned int>(coords.size(0)), kThreads, 0, stream>>>(
      coords.data_ptr<float>(), lengths.data_ptr<int64_t>(), initial.data_ptr<int64_t>(),
      coords.size(1), maximum, scratch.data_ptr<float>(), output.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
"""

_CUDA_FLAGS = ("-O3", "--fmad=false", "--ftz=false")


def _check_toolchain():
    from torch.utils.cpp_extension import CUDA_HOME

    if not CUDA_HOME:
        raise RuntimeError("CUDA toolkit was not found")
    nvcc = Path(CUDA_HOME) / "bin" / "nvcc"
    if not nvcc.is_file():
        raise RuntimeError(f"Fused FPS CUDA_HOME has no nvcc: {nvcc}")


def _build_extension(name):
    from torch.utils.cpp_extension import load_inline

    previous_path = os.environ.get("PATH")
    toolkit_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    toolkit_bin = Path(toolkit_home) / "bin" if toolkit_home else None
    add_toolkit = (
        shutil.which("ninja") is None and toolkit_bin is not None and (toolkit_bin / "ninja").is_file()
    )
    if add_toolkit:
        os.environ["PATH"] = str(toolkit_bin) + os.pathsep + (previous_path or "")
    try:
        return load_inline(
            name=name,
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["fps_validate_cuda", "fps_sample_cuda"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=list(_CUDA_FLAGS),
            with_cuda=True,
            verbose=False,
        )
    finally:
        if add_toolkit:
            if previous_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = previous_path


@lru_cache(maxsize=1)
def _get_extension():
    _check_toolchain()
    identity = _CPP_SOURCE + _CUDA_SOURCE + repr(_CUDA_FLAGS) + torch.__version__ + str(torch.version.cuda)
    digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
    return _build_extension(f"grasla_fps_cuda_{digest}")


def preload_fps_cuda():
    """Lazily compile/load the optional extension before benchmark timing."""
    return _get_extension()


def _check_metadata(coords, lengths, initial_farthest, maximum):
    if isinstance(maximum, bool) or not isinstance(maximum, int):
        raise TypeError("maximum must be an integer")
    for name, value in (("coords", coords), ("lengths", lengths), ("initial_farthest", initial_farthest)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a Tensor")
        if not value.is_cuda:
            raise ValueError(f"{name} must be on CUDA")
        if not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if coords.dtype != torch.float32 or lengths.dtype != torch.int64 or initial_farthest.dtype != torch.int64:
        raise TypeError("coords must be float32 and lengths/initial_farthest must be int64")
    if coords.ndim != 3 or coords.shape[2] != 3 or lengths.ndim != 1 or initial_farthest.ndim != 1:
        raise ValueError("input shapes must be [B,N,3], [B], [B]")
    batch, points, _ = coords.shape
    if lengths.shape[0] != batch or initial_farthest.shape[0] != batch:
        raise ValueError("input batch dimensions must agree")
    if coords.device != lengths.device or coords.device != initial_farthest.device:
        raise ValueError("inputs must use the same CUDA device")
    if maximum < 0 or maximum > points:
        raise ValueError("maximum must be between zero and padded point count")
    if batch > 2**31 - 1 or points > 2**31 - 1:
        raise ValueError("input dimensions exceed fused FPS indexing range")
    return batch, points


@torch.no_grad()
def sample_fps_cuda(coords, lengths, initial_farthest, maximum):
    """Return greedy FPS indices [B,K] for finite, padded CUDA float32 point clouds. Equal distances select the lowest row index."""
    batch, _ = _check_metadata(coords, lengths, initial_farthest, maximum)
    if batch == 0 or maximum == 0:
        return torch.empty((batch, maximum), device=coords.device, dtype=torch.int64)
    extension = _get_extension()
    status = extension.fps_validate_cuda(coords, lengths, initial_farthest, maximum)
    if status & 1:
        raise ValueError("lengths must be positive, no larger than N, and at least maximum")
    if status & 2:
        raise ValueError("initial_farthest must lie inside each valid row")
    if status & 4:
        raise NonFiniteFPSInput("fused FPS requires finite coords and padding")
    if status:
        raise RuntimeError(f"Unexpected fused FPS validation status: {status}")
    return extension.fps_sample_cuda(coords, lengths, initial_farthest, maximum)
