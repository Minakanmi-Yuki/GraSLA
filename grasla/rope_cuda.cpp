#include <torch/extension.h>

torch::Tensor rope_qkv_cuda(torch::Tensor qkv, torch::Tensor xyz, torch::Tensor frequency);
torch::Tensor rope_qkv_indexed_cuda(torch::Tensor qkv, torch::Tensor xyz, torch::Tensor frequency, torch::Tensor order);
torch::Tensor rope_qkv_backward_cuda(torch::Tensor grad, torch::Tensor xyz, torch::Tensor frequency, at::ScalarType dtype);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rope_qkv", &rope_qkv_cuda);
  m.def("rope_qkv_indexed", &rope_qkv_indexed_cuda);
  m.def("rope_qkv_backward", &rope_qkv_backward_cuda);
}
