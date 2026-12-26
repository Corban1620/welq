// exp152: zero-spill mapped-host PCIe expert blob fetch kernel (gfx1201).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <cstdint>

__global__ void __launch_bounds__(256) fetch_blobs_kernel(
        uint8_t* __restrict__ dst,
        const uint8_t* __restrict__ src_dev_mapped,
        const int64_t* __restrict__ dst_offs,
        const int64_t* __restrict__ src_offs,
        const int64_t* __restrict__ nbytes,
        int n, int frac_num, int frac_den) {
  int blk = blockIdx.x;
  if (blk >= n) return;
  if (frac_den > 0 && (blk % frac_den) >= frac_num) return;
  int64_t nb = nbytes[blk];
  int64_t dof = dst_offs[blk];
  int64_t sof = src_offs[blk];
  int64_t nvec = nb >> 4;
  uint4* d4 = reinterpret_cast<uint4*>(dst + dof);
  const uint4* s4 = reinterpret_cast<const uint4*>(src_dev_mapped + sof);
  for (int64_t i = threadIdx.x; i < nvec; i += blockDim.x) {
    d4[i] = s4[i];
  }
  for (int64_t i = (nvec << 4) + threadIdx.x; i < nb; i += blockDim.x) {
    dst[dof + i] = src_dev_mapped[sof + i];
  }
}

void fetch_blobs(torch::Tensor dst, int64_t src_mapped_ptr, torch::Tensor dst_offs,
                 torch::Tensor src_offs, torch::Tensor nbytes, int64_t n,
                 int64_t frac_num, int64_t frac_den, int64_t stream_ptr) {
  if (n <= 0) return;
  hipStream_t st = (hipStream_t)(uintptr_t)stream_ptr;
  if (!st) st = at::cuda::getCurrentCUDAStream().stream();
  fetch_blobs_kernel<<<(int)n, 256, 0, st>>>(
      (uint8_t*)dst.data_ptr(), (const uint8_t*)(uintptr_t)src_mapped_ptr,
      (const int64_t*)dst_offs.data_ptr(), (const int64_t*)src_offs.data_ptr(),
      (const int64_t*)nbytes.data_ptr(), (int)n, (int)frac_num, (int)frac_den);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fetch_blobs", &fetch_blobs);
}
