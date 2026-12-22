// exp143 Phase 12A: offload subsystem HIP helpers.
// Pinned host arena (hipHostMalloc / hipHostRegister fallback), async H2D/D2H copies on a
// caller stream, and incremental owner-table patch kernels.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>

static std::unordered_map<int64_t, bool> g_arena_reg;
static std::unordered_map<int64_t, int64_t> g_arena_sizes;

__global__ void patch_i32_kernel(int32_t* table, int64_t base, const int32_t* idx,
                                 const int32_t* val, int n){
  int j = threadIdx.x;
  if (j < n) table[base + (int64_t)idx[j]] = val[j];
}

__global__ void patch_i64_kernel(int64_t* table, int64_t base, const int32_t* idx,
                                 const int64_t* val, int n){
  int j = threadIdx.x;
  if (j < n) table[base + (int64_t)idx[j]] = val[j];
}

static int64_t arena_alloc_impl(int64_t nbytes){
  void* p = nullptr;
  bool reg = false;
  hipError_t e = hipHostMalloc(&p, (size_t)nbytes, hipHostMallocDefault);
  if (e != hipSuccess || p == nullptr){
    p = std::malloc((size_t)nbytes);
    if (!p) throw std::bad_alloc();
    e = hipHostRegister(p, (size_t)nbytes, hipHostRegisterDefault);
    if (e != hipSuccess){
      std::free(p);
      throw std::runtime_error(std::string("hipHostMalloc/hipHostRegister failed: ") + hipGetErrorString(e));
    }
    reg = true;
  }
  int64_t key = (int64_t)(uintptr_t)p;
  g_arena_reg[key] = reg;
  g_arena_sizes[key] = nbytes;
  return key;
}

static void arena_free_impl(int64_t ptr){
  if (!ptr) return;
  void* p = (void*)(uintptr_t)ptr;
  bool reg = false;
  auto it = g_arena_reg.find(ptr);
  if (it != g_arena_reg.end()){ reg = it->second; g_arena_reg.erase(it); g_arena_sizes.erase(ptr); }
  if (reg){
    hipHostUnregister(p);
    std::free(p);
  } else {
    hipHostFree(p);
  }
}

void launch_copy_h2d(torch::Tensor dst, int64_t dst_off, int64_t src_ptr, int64_t nbytes, int64_t stream){
  hipError_t e = hipMemcpyAsync((char*)dst.data_ptr() + dst_off, (const void*)(uintptr_t)src_ptr,
                                (size_t)nbytes, hipMemcpyHostToDevice, (hipStream_t)(uintptr_t)stream);
  if (e != hipSuccess) throw std::runtime_error(std::string("hipMemcpyAsync H2D: ") + hipGetErrorString(e));
}

void launch_copy_d2h(torch::Tensor src, int64_t src_off, int64_t dst_ptr, int64_t nbytes, int64_t stream){
  hipError_t e = hipMemcpyAsync((void*)(uintptr_t)dst_ptr, (const char*)src.data_ptr() + src_off,
                                (size_t)nbytes, hipMemcpyDeviceToHost, (hipStream_t)(uintptr_t)stream);
  if (e != hipSuccess) throw std::runtime_error(std::string("hipMemcpyAsync D2H: ") + hipGetErrorString(e));
}

void launch_patch_i32(torch::Tensor table, int64_t layer, torch::Tensor idx, torch::Tensor val, int64_t stride){
  int n = (int)idx.numel();
  patch_i32_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      (int32_t*)table.data_ptr(), layer * stride, (const int32_t*)idx.data_ptr(),
      (const int32_t*)val.data_ptr(), n);
}

void launch_patch_i64(torch::Tensor table, int64_t layer, torch::Tensor idx, torch::Tensor val, int64_t stride){
  int n = (int)idx.numel();
  patch_i64_kernel<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      (int64_t*)table.data_ptr(), layer * stride, (const int32_t*)idx.data_ptr(),
      (const int64_t*)val.data_ptr(), n);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("arena_alloc", &arena_alloc_impl);
  m.def("arena_free", &arena_free_impl);
  m.def("hip_copy_h2d", &launch_copy_h2d);
  m.def("hip_copy_d2h", &launch_copy_d2h);
  m.def("patch_i32", &launch_patch_i32);
  m.def("patch_i64", &launch_patch_i64);
}
