#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <cstdint>
template<int MODE>
__global__ void test_kernel(const uint32_t* in, uint32_t* out, int n){
  int lane=threadIdx.x&31;
  uint32_t cur=in[threadIdx.x];
  uint32_t prev=0;
  if (MODE==0){ prev=(lane==0)?0u:(uint32_t)__builtin_amdgcn_ds_bpermute(((lane-1)&31)<<2, cur); }
  else if (MODE==1){ prev=(lane==0)?0u:__builtin_amdgcn_ds_bpermute(((lane-1)&31)*4u, cur); }
  else if (MODE==2){
    uint32_t addr=((lane-1)&31)<<2;
    uint32_t res;
    asm volatile("ds_bpermute_b32 %0, %1, %2" : "=v"(res) : "v"(addr), "v"(cur));
    prev=(lane==0)?0u:res;
  }
  else if (MODE==3){ // unconditional bpermute then select after
    uint32_t addr=((lane-1)&31)<<2;
    uint32_t res=__builtin_amdgcn_ds_bpermute(addr, cur);
    prev=(lane==0)?0u:res;
  }
  else if (MODE==5){ prev=(lane==0)?0u:__builtin_amdgcn_ds_bpermute(((lane-1)&31)<<2, cur+1); }
  else if (MODE==6){ // byte address using threadIdx directly
    uint32_t tid=threadIdx.x;
    uint32_t addr=((tid-1)&31)<<2;
    uint32_t res=__builtin_amdgcn_ds_bpermute(addr, cur);
    prev=(lane==0)?0u:res;
  }
  out[threadIdx.x]=prev;
}
torch::Tensor run(torch::Tensor in, int64_t mode){
  int n=in.numel();
  auto out=torch::empty_like(in);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const uint32_t* ip=(const uint32_t*)in.data_ptr(); uint32_t* op=(uint32_t*)out.data_ptr();
  if(mode==0){ test_kernel<0><<<1,32,0,st>>>(ip,op,n); }
  else if(mode==1){ test_kernel<1><<<1,32,0,st>>>(ip,op,n); }
  else if(mode==2){ test_kernel<2><<<1,32,0,st>>>(ip,op,n); }
  else if(mode==3){ test_kernel<3><<<1,32,0,st>>>(ip,op,n); }
  else if(mode==4){ test_kernel<4><<<1,32,0,st>>>(ip,op,n); }
  else if(mode==5){ test_kernel<5><<<1,32,0,st>>>(ip,op,n); }
  else { test_kernel<6><<<1,32,0,st>>>(ip,op,n); }
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){ m.def("run",&run); }
