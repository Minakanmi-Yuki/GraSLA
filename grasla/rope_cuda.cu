#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

// Apply 3D RoPE in FP32 and cast Q, K, V to BF16 for FlashAttention.
template <typename scalar_t>
__global__ void rope_qkv_kernel(const scalar_t* qkv, const float* xyz,
                               const float* frequency, at::BFloat16* output,
                               int64_t total, int heads, int dim, const int64_t* order, int64_t source_rows) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int d = i % dim;
  const int h = (i / dim) % heads;
  const int64_t destination = i / (dim * heads);
  int64_t n = order ? order[destination] : destination;
  if (n < 0) n += source_rows;
  CUDA_KERNEL_ASSERT(n >= 0 && n < source_rows);
  const int chunk = dim / 3, half = chunk / 2;
  const int axis = d / chunk, local = d % chunk;
  const int paired = axis * chunk + (local < half ? local + half : local - half);
  const float angle = __fmul_rn(xyz[n * 3 + axis], frequency[local % half]);
  const float cosine = cosf(angle), sine = sinf(angle);
  const int64_t base = n * 3 * heads * dim + h * dim;
  const int64_t destination_base = destination * 3 * heads * dim + h * dim;
  #pragma unroll
  for (int component = 0; component < 2; ++component) {
    const int64_t offset = base + component * heads * dim;
    float rotated = static_cast<float>(qkv[offset + paired]);
    if (local < half) rotated = -rotated;
    const float first = __fmul_rn(static_cast<float>(qkv[offset + d]), cosine);
    const float second = __fmul_rn(rotated, sine);
    output[destination_base + component * heads * dim + d] = at::BFloat16(__fadd_rn(first, second));
  }
  output[destination_base + 2 * heads * dim + d] = at::BFloat16(static_cast<float>(qkv[base + 2 * heads * dim + d]));
}

torch::Tensor rope_qkv_impl(torch::Tensor qkv, torch::Tensor xyz, torch::Tensor frequency, torch::Tensor order) {
  TORCH_CHECK(qkv.is_cuda() && xyz.is_cuda() && frequency.is_cuda(), "RoPE requires CUDA tensors");
  TORCH_CHECK(qkv.device() == xyz.device() && qkv.device() == frequency.device(), "RoPE device mismatch");
  TORCH_CHECK(qkv.is_contiguous() && xyz.is_contiguous() && frequency.is_contiguous(), "RoPE requires contiguous inputs");
  TORCH_CHECK(qkv.dim() == 4 && qkv.size(1) == 3 && qkv.size(2) > 0 && qkv.size(3) > 0 && qkv.size(3) % 6 == 0,
              "RoPE expects [N, 3, H, D] with D divisible by six");
  TORCH_CHECK(xyz.scalar_type() == at::kFloat && xyz.dim() == 2 && xyz.size(0) == qkv.size(0) && xyz.size(1) == 3,
              "RoPE expects FP32 [N, 3] coordinates");
  TORCH_CHECK(frequency.scalar_type() == at::kFloat && frequency.dim() == 1 && frequency.size(0) == qkv.size(3) / 6,
              "RoPE frequency shape/dtype mismatch");
  TORCH_CHECK(qkv.scalar_type() == at::kFloat || qkv.scalar_type() == at::kHalf || qkv.scalar_type() == at::kBFloat16,
              "RoPE supports FP32, FP16 and BF16 QKV");
  c10::cuda::CUDAGuard guard(qkv.device());
  if (order.defined()) {
    TORCH_CHECK(order.device() == qkv.device() && order.is_contiguous() && order.scalar_type() == at::kLong && order.dim() == 1,
                "RoPE order must be contiguous CUDA int64 [M]");
  }
  const int64_t rows = order.defined() ? order.numel() : qkv.size(0);
  auto output = torch::empty({rows,3,qkv.size(2),qkv.size(3)}, qkv.options().dtype(at::kBFloat16));
  const int64_t total = rows * qkv.size(2) * qkv.size(3);
  if (total == 0) return output;
  auto stream = at::cuda::getCurrentCUDAStream(qkv.get_device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, qkv.scalar_type(), "rope_qkv", [&] {
    rope_qkv_kernel<scalar_t><<<(total + 255) / 256, 256, 0, stream>>>(
        qkv.data_ptr<scalar_t>(), xyz.data_ptr<float>(), frequency.data_ptr<float>(),
        output.data_ptr<at::BFloat16>(), total, qkv.size(2), qkv.size(3),
        order.defined() ? order.data_ptr<int64_t>() : nullptr, qkv.size(0));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

torch::Tensor rope_qkv_cuda(torch::Tensor qkv, torch::Tensor xyz, torch::Tensor frequency) {
  return rope_qkv_impl(qkv,xyz,frequency,torch::Tensor());
}
torch::Tensor rope_qkv_indexed_cuda(torch::Tensor qkv, torch::Tensor xyz, torch::Tensor frequency, torch::Tensor order) {
  return rope_qkv_impl(qkv,xyz,frequency,order);
}

// Each promoted FP32 multiply in Point3DRoPE casts its own input gradient
// back to the input dtype BEFORE the two autograd paths are added. Combining
// in FP32 and casting once would change BF16/FP16 training gradients.
template <typename scalar_t>
__global__ void rope_qkv_backward_kernel(const at::BFloat16* grad,
    const float* xyz, const float* frequency, scalar_t* output,
    int64_t total, int heads, int dim) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int d = i % dim, h = (i / dim) % heads;
  const int64_t n = i / (dim * heads);
  const int chunk = dim / 3, half = chunk / 2;
  const int axis = d / chunk, local = d % chunk;
  const int paired = axis * chunk + (local < half ? local + half : local - half);
  const float angle = __fmul_rn(xyz[n * 3 + axis], frequency[local % half]);
  const float cosine = cosf(angle), sine = sinf(angle);
  const int64_t base = n * 3 * heads * dim + h * dim;
  #pragma unroll
  for (int component = 0; component < 2; ++component) {
    const int64_t offset = base + component * heads * dim;
    const scalar_t first = scalar_t(__fmul_rn(float(grad[offset + d]), cosine));
    const scalar_t second = scalar_t(__fmul_rn(float(grad[offset + paired]), sine));
    const float signed_second = local < half ? float(second) : -float(second);
    output[offset + d] = scalar_t(__fadd_rn(float(first), signed_second));
  }
  output[base + 2 * heads * dim + d] = scalar_t(float(grad[base + 2 * heads * dim + d]));
}

torch::Tensor rope_qkv_backward_cuda(torch::Tensor grad, torch::Tensor xyz,
                                    torch::Tensor frequency, at::ScalarType dtype) {
  TORCH_CHECK(grad.is_cuda() && xyz.is_cuda() && frequency.is_cuda(), "RoPE backward requires CUDA");
  TORCH_CHECK(grad.device() == xyz.device() && grad.device() == frequency.device(), "RoPE backward device mismatch");
  TORCH_CHECK(grad.is_contiguous() && xyz.is_contiguous() && frequency.is_contiguous(), "RoPE backward requires contiguous inputs");
  TORCH_CHECK(grad.scalar_type() == at::kBFloat16 && grad.dim() == 4 && grad.size(1) == 3
      && grad.size(2) > 0 && grad.size(3) > 0 && grad.size(3) % 6 == 0, "Invalid RoPE output gradient");
  TORCH_CHECK(xyz.scalar_type() == at::kFloat && xyz.dim() == 2 && xyz.size(0) == grad.size(0) && xyz.size(1) == 3,
      "Invalid RoPE backward coordinates");
  TORCH_CHECK(frequency.scalar_type() == at::kFloat && frequency.dim() == 1 && frequency.numel() == grad.size(3) / 6,
      "Invalid RoPE backward frequencies");
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf || dtype == at::kBFloat16, "Invalid RoPE input dtype");
  c10::cuda::CUDAGuard guard(grad.device());
  auto output = torch::empty(grad.sizes(), grad.options().dtype(dtype));
  const int64_t total = grad.size(0) * grad.size(2) * grad.size(3);
  if (total == 0) return output;
  auto stream = at::cuda::getCurrentCUDAStream(grad.get_device());
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dtype, "rope_qkv_backward", [&] {
    rope_qkv_backward_kernel<scalar_t><<<(total + 255) / 256, 256, 0, stream>>>(
        grad.data_ptr<at::BFloat16>(), xyz.data_ptr<float>(), frequency.data_ptr<float>(),
        output.data_ptr<scalar_t>(), total, grad.size(2), grad.size(3));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
