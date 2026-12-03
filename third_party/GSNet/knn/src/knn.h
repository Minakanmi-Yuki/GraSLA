#pragma once
#include "cpu/vision.h"

#ifdef WITH_CUDA
#include "cuda/vision.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#endif



int knn(at::Tensor& ref, at::Tensor& query, at::Tensor& idx)
{

    TORCH_CHECK(ref.dim() == 3 && query.dim() == 3 && idx.dim() == 3, "expected batched (B,C,N) tensors");
    TORCH_CHECK(ref.is_contiguous() && query.is_contiguous() && idx.is_contiguous(), "KNN tensors must be contiguous");
    TORCH_CHECK(ref.scalar_type() == at::kFloat && query.scalar_type() == at::kFloat && idx.scalar_type() == at::kLong, "KNN expects float32 inputs and int64 output");
    TORCH_CHECK(ref.device() == query.device() && ref.device() == idx.device(), "KNN tensors must share device");
    TORCH_CHECK(ref.size(0) == query.size(0) && ref.size(0) == idx.size(0) && ref.size(1) == query.size(1) && query.size(2) == idx.size(2), "inconsistent KNN tensor shapes");
    TORCH_CHECK(idx.size(1) > 0 && idx.size(1) <= ref.size(2), "KNN k must fit reference count");
    long batch, ref_nb, query_nb, dim, k;
    batch = ref.size(0);
    dim = ref.size(1);
    k = idx.size(1);
    ref_nb = ref.size(2);
    query_nb = query.size(2);

    float *ref_dev = ref.data_ptr<float>();
    float *query_dev = query.data_ptr<float>();
    long *idx_dev = idx.data_ptr<long>();




  if (ref.is_cuda()) {
#ifdef WITH_CUDA
    // TODO raise error if not compiled with CUDA
    c10::cuda::CUDAGuard device_guard(ref.device());
    auto distances = at::empty({ref_nb, query_nb}, ref.options());
    float *dist_dev = distances.data_ptr<float>();

    for (int b = 0; b < batch; b++)
    {
    // knn_device(ref_dev + b * dim * ref_nb, ref_nb, query_dev + b * dim * query_nb, query_nb, dim, k,
    //   dist_dev, idx_dev + b * k * query_nb, THCState_getCurrentStream(state));
      knn_device(ref_dev + b * dim * ref_nb, ref_nb, query_dev + b * dim * query_nb, query_nb, dim, k,
      dist_dev, idx_dev + b * k * query_nb, c10::cuda::getCurrentCUDAStream());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return 1;
#else
    AT_ERROR("Not compiled with GPU support");
#endif
  }


    float *dist_dev = (float*)malloc(ref_nb * query_nb * sizeof(float));
    long *ind_buf = (long*)malloc(ref_nb * sizeof(long));
    for (int b = 0; b < batch; b++) {
    knn_cpu(ref_dev + b * dim * ref_nb, ref_nb, query_dev + b * dim * query_nb, query_nb, dim, k,
      dist_dev, idx_dev + b * k * query_nb, ind_buf);
    }

    free(dist_dev);
    free(ind_buf);

    return 1;

}
