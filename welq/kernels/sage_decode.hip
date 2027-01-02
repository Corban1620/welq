// Sage-A1.5 (Qwen3.5-MoE) native decode helpers (exp168).
// Auxiliary kernels only: INT8 dense GEMV / MoE / WELQ experts / routing / sampling
// are reused from qwen4_decode.hip (gemv_int8, gemv_int8_mr, gemv_bf16, moe_*,
// router_topk, rmsnorm, argmax, sample_row, ...).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

#define DEV __device__ __forceinline__
static inline hipStream_t cur_stream(){ return at::cuda::getCurrentCUDAStream(); }
DEV float b2f(uint16_t b){ uint32_t u=((uint32_t)b)<<16; return __uint_as_float(u); }
DEV float sigmoidf(float x){ return 1.0f/(1.0f+__expf(-x)); }
DEV float siluf(float x){ return x/(1.0f+__expf(-x)); }
DEV float softplusf(float x){ return x>20.0f?x:log1pf(expf(x)); }
DEV float warp_sum_down(float v){ for(int o=16;o>0;o>>=1) v+=__shfl_down(v,o); return v; }
DEV float warp_all_sum(float v){ for(int o=16;o>0;o>>=1) v+=__shfl_xor(v,o); return v; }

__global__ void __launch_bounds__(256) sage_add_kernel(float* __restrict__ h,
        const float* __restrict__ x, int n){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n) h[i]+=x[i];
}
__global__ void __launch_bounds__(256) sage_add_scaled_kernel(float* __restrict__ h,
        const float* __restrict__ x, const float* __restrict__ gate, int n){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n) h[i]+=x[i]*sigmoidf(gate[0]);
}
__global__ void __launch_bounds__(256) sage_shared_act_kernel(const float* __restrict__ g,
        const float* __restrict__ u, float* __restrict__ out, int n){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n) out[i]=siluf(g[i])*u[i];
}
__global__ void __launch_bounds__(32) sage_step_end_kernel(int32_t* __restrict__ pos, int n){
  if(threadIdx.x==0) pos[0]+=n;
}

// GDN recurrent + gated RMSNorm (Sage: weight direct, output = norm(o)*w*silu(z))
__global__ void __launch_bounds__(256) sage_gdn_recurrent2_kernel(
        const float* __restrict__ qkv_conv, const float* __restrict__ z,
        const float* __restrict__ b, const float* __restrict__ a,
        const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
        const uint16_t* __restrict__ norm_w, float* __restrict__ state, float* __restrict__ out,
        float eps){
  int h=blockIdx.x, tid=threadIdx.x;
  int i=tid&127, grp=tid>>7;
  int lane=tid&31, warp=tid>>5;
  int kh=h>>1;
  __shared__ float redq[8], redk[8], redo[8];
  __shared__ float sqs[128], sks[128], skv[256];
  float qraw=0.f, kraw=0.f;
  if(grp==0){
    qraw=qkv_conv[kh*128+i];
    kraw=qkv_conv[2048+kh*128+i];
  }
  float sq=warp_sum_down(qraw*qraw);
  float sk=warp_sum_down(kraw*kraw);
  if(lane==0 && warp<4){ redq[warp]=sq; redk[warp]=sk; }
  __syncthreads();
  if(grp==0){
    float sumq=redq[0]+redq[1]+redq[2]+redq[3];
    float sumk=redk[0]+redk[1]+redk[2]+redk[3];
    sqs[i]=qraw*rsqrtf(sumq+eps)*rsqrtf(128.0f);
    sks[i]=kraw*rsqrtf(sumk+eps);
  }
  float vval=qkv_conv[4096+h*128+i];
  float beta=sigmoidf(b[h]);
  float Alog=b2f(A_log[h]);
  float dtb=b2f(dt_bias[h]);
  float g=-expf(Alog)*softplusf(a[h]+dtb);
  float decay=expf(g);
  __syncthreads();
  float* S=state+(size_t)h*128*128;
  int k0=grp*64, k1=k0+64;
  float kv0=0.f,kv1=0.f,kv2=0.f,kv3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    kv0 += S[(size_t)(kk+0)*128+i]*sks[kk+0];
    kv1 += S[(size_t)(kk+1)*128+i]*sks[kk+1];
    kv2 += S[(size_t)(kk+2)*128+i]*sks[kk+2];
    kv3 += S[(size_t)(kk+3)*128+i]*sks[kk+3];
  }
  float kv=(kv0+kv1)+(kv2+kv3);
  skv[tid]=kv;
  __syncthreads();
  float kv_tot=skv[i]+skv[128+i];
  float delta=(vval-kv_tot*decay)*beta;
  float o0=0.f,o1=0.f,o2=0.f,o3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    float ns0=S[(size_t)(kk+0)*128+i]*decay + sks[kk+0]*delta;
    float ns1=S[(size_t)(kk+1)*128+i]*decay + sks[kk+1]*delta;
    float ns2=S[(size_t)(kk+2)*128+i]*decay + sks[kk+2]*delta;
    float ns3=S[(size_t)(kk+3)*128+i]*decay + sks[kk+3]*delta;
    S[(size_t)(kk+0)*128+i]=ns0; S[(size_t)(kk+1)*128+i]=ns1;
    S[(size_t)(kk+2)*128+i]=ns2; S[(size_t)(kk+3)*128+i]=ns3;
    o0 += ns0*sqs[kk+0]; o1 += ns1*sqs[kk+1];
    o2 += ns2*sqs[kk+2]; o3 += ns3*sqs[kk+3];
  }
  float o=(o0+o1)+(o2+o3);
  skv[tid]=o;
  __syncthreads();
  float o_tot=skv[i]+skv[128+i];
  if(grp==0){
    float so=warp_sum_down(o_tot*o_tot);
    if(lane==0 && warp<4) redo[warp]=so;
  }
  __syncthreads();
  if(grp==0){
    float sumo=redo[0]+redo[1]+redo[2]+redo[3];
    float rstd=rsqrtf(sumo/128.0f+eps);
    float wv=b2f(norm_w[i]);
    float zv=z[h*128+i];
    out[h*128+i]=(o_tot*rstd)*wv*(zv*sigmoidf(zv));
  }
}

// Partial-RoPE (64 dims, cos/sin 32 pairs) full-attention prep.
// q_proj layout: [head 0..15][query 256 | gate 256].
__global__ void __launch_bounds__(32) sage_attn_prep_q_kernel(
        const float* __restrict__ qproj, const uint16_t* __restrict__ qnorm_w,
        const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
        const int32_t* __restrict__ pos_ptr, float* __restrict__ qbuf,
        float* __restrict__ gatebuf, float eps){
  int h=blockIdx.x, lane=threadIdx.x;
  const float* qp=qproj+(size_t)h*512;
  float q[8]; float ss=0.f;
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    q[j]=qp[d];
    ss+=q[j]*q[j];
  }
  ss=warp_all_sum(ss);
  float rstd=rsqrtf(ss/256.0f+eps);
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    q[j]=q[j]*rstd*(1.0f+b2f(qnorm_w[d]));
  }
  // rotary on first 64 dims: lane is pair index 0..31, q[0] = dim lane, q[1] = dim lane+32
  {
    int pos=pos_ptr[0];
    float c=cos_tab[(size_t)pos*32+lane];
    float s=sin_tab[(size_t)pos*32+lane];
    float q0=q[0], q1=q[1];
    q[0]=q0*c - q1*s;
    q[1]=q1*c + q0*s;
  }
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    qbuf[h*256+d]=q[j];
    gatebuf[h*256+d]=qp[256+d];
  }
}

__global__ void __launch_bounds__(32) sage_attn_prep_kv_kernel(
        const float* __restrict__ kproj, const float* __restrict__ vproj,
        const uint16_t* __restrict__ knorm_w,
        const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
        const int32_t* __restrict__ pos_ptr, float* __restrict__ kbuf,
        float* __restrict__ vbuf, float eps){
  int h=blockIdx.x, lane=threadIdx.x;
  const float* kp=kproj+(size_t)h*256;
  const float* vp=vproj+(size_t)h*256;
  float k[8]; float ss=0.f;
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    k[j]=kp[d];
    ss+=k[j]*k[j];
  }
  ss=warp_all_sum(ss);
  float rstd=rsqrtf(ss/256.0f+eps);
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    k[j]=k[j]*rstd*(1.0f+b2f(knorm_w[d]));
  }
  {
    int pos=pos_ptr[0];
    float c=cos_tab[(size_t)pos*32+lane];
    float s=sin_tab[(size_t)pos*32+lane];
    float k0=k[0], k1=k[1];
    k[0]=k0*c - k1*s;
    k[1]=k1*c + k0*s;
  }
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    kbuf[h*256+d]=k[j];
    vbuf[h*256+d]=vp[d];
  }
}

__global__ void __launch_bounds__(256) sage_kv_store_fp32_kernel(
        const float* __restrict__ kbuf, const float* __restrict__ vbuf,
        float* __restrict__ kc, float* __restrict__ vc,
        const int32_t* __restrict__ pos_ptr, int64_t max_seq){
  int h=blockIdx.x, d=threadIdx.x;
  int pos=pos_ptr[0];
  int64_t off=((int64_t)h*max_seq+pos)*256+d;
  kc[off]=kbuf[h*256+d];
  vc[off]=vbuf[h*256+d];
}

__global__ void __launch_bounds__(128) sage_kv_store_int4_kernel(
        const float* __restrict__ kbuf, const float* __restrict__ vbuf,
        uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
        float* __restrict__ ks, float* __restrict__ vs,
        const int32_t* __restrict__ pos_ptr, int64_t max_seq){
  int h=blockIdx.x, tid=threadIdx.x;
  int pos=pos_ptr[0];
  int d0=tid*2, d1=d0+1;
  float k0=kbuf[h*256+d0], k1=kbuf[h*256+d1];
  float v0=vbuf[h*256+d0], v1=vbuf[h*256+d1];
  __shared__ float sk[128], sv[128];
  sk[tid]=fmaxf(fabsf(k0),fabsf(k1)); sv[tid]=fmaxf(fabsf(v0),fabsf(v1));
  __syncthreads();
  for(int off=64;off>0;off>>=1){
    if(tid<off){ sk[tid]=fmaxf(sk[tid],sk[tid+off]); sv[tid]=fmaxf(sv[tid],sv[tid+off]); }
    __syncthreads();
  }
  float scale_k=fmaxf(sk[0]/7.0f,1e-12f), scale_v=fmaxf(sv[0]/7.0f,1e-12f);
  auto qz=[&](float x,float s)->int{ int q=(int)lrintf(x/s); return max(-7,min(7,q)); };
  int qk0=qz(k0,scale_k), qk1=qz(k1,scale_k);
  int qv0=qz(v0,scale_v), qv1=qz(v1,scale_v);
  int64_t base=((int64_t)h*max_seq+pos)*128;
  kc[base+tid]=(uint8_t)((qk0 & 0xF) | ((qk1 & 0xF)<<4));
  vc[base+tid]=(uint8_t)((qv0 & 0xF) | ((qv1 & 0xF)<<4));
  if(tid==0){ ks[(int64_t)h*max_seq+pos]=scale_k; vs[(int64_t)h*max_seq+pos]=scale_v; }
}

template<int MODE, int NS>
__global__ void __launch_bounds__(256) sage_attn_split_kernel(
        const float* __restrict__ qbuf,
        const float* __restrict__ kc, const float* __restrict__ vc,
        const float* __restrict__ ksc, const float* __restrict__ vsc,
        float* __restrict__ part, float* __restrict__ pm, float* __restrict__ pl,
        const int32_t* __restrict__ pos_ptr, int64_t max_seq){
  int kvh=blockIdx.x, split=blockIdx.y;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int h=kvh*8+warp;
  int pos=pos_ptr[0];
  int total=pos+1;
  int chunk=(total+NS-1)/NS;
  int t0=split*chunk;
  int t1=t0+chunk; if(t1>total) t1=total;
  float qv[8];
  #pragma unroll
  for(int j=0;j<8;j++) qv[j]=qbuf[h*256+lane+32*j];
  float m=-1e30f, l=0.f;
  float acc[8];
  #pragma unroll
  for(int j=0;j<8;j++) acc[j]=0.f;
  __shared__ float sk[16][256];
  __shared__ float sv[16][256];
  const float inv=0.0625f;
  for(int base=t0; base<t1; base+=16){
    int n=16<t1-base?16:t1-base;
    if(MODE==0){
      for(int i=tid;i<n*256;i+=256){
        int tt=i>>8, dd=i&255;
        int64_t off=((int64_t)kvh*max_seq+(base+tt))*256+dd;
        sk[tt][dd]=kc[off];
        sv[tt][dd]=vc[off];
      }
    } else {
      const uint8_t* kcb=reinterpret_cast<const uint8_t*>(kc);
      const uint8_t* vcb=reinterpret_cast<const uint8_t*>(vc);
      for(int i=tid;i<n*256;i+=256){
        int tt=i>>8, dd=i&255;
        int64_t boff=((int64_t)kvh*max_seq+(base+tt))*128+(dd>>1);
        int64_t soff=(int64_t)kvh*max_seq+(base+tt);
        uint8_t kb=kcb[boff], vb=vcb[boff];
        int kn=(dd&1)?((kb>>4)&0xF):(kb&0xF); if(kn>=8) kn-=16;
        int vn=(dd&1)?((vb>>4)&0xF):(vb&0xF); if(vn>=8) vn-=16;
        sk[tt][dd]=(float)kn*ksc[soff];
        sv[tt][dd]=(float)vn*vsc[soff];
      }
    }
    __syncthreads();
    for(int tt=0;tt<n;tt++){
      float dot=0.f;
      #pragma unroll
      for(int j=0;j<8;j++) dot+=qv[j]*sk[tt][lane+32*j];
      dot=warp_all_sum(dot);
      float sc=dot*inv;
      float mn=fmaxf(m,sc);
      float alpha=__expf(m-mn);
      float p=__expf(sc-mn);
      l=l*alpha+p;
      #pragma unroll
      for(int j=0;j<8;j++) acc[j]=acc[j]*alpha+p*sv[tt][lane+32*j];
      m=mn;
    }
    __syncthreads();
  }
  if(lane==0 && t0<t1){ pm[h*NS+split]=m; pl[h*NS+split]=l; }
  else if(lane==0){ pm[h*NS+split]=-1e30f; pl[h*NS+split]=0.f; }
  float* pp=part+((size_t)h*NS+split)*256;
  if(t0<t1){
    #pragma unroll
    for(int j=0;j<8;j++) pp[lane+32*j]=acc[j];
  } else {
    #pragma unroll
    for(int j=0;j<8;j++) pp[lane+32*j]=0.f;
  }
}

template<int NS>
__global__ void __launch_bounds__(256) sage_attn_combine_gate_kernel(
        const float* __restrict__ part, const float* __restrict__ pm,
        const float* __restrict__ pl, const float* __restrict__ gatebuf,
        float* __restrict__ out){
  int h=blockIdx.x, d=threadIdx.x;
  float mg=-1e30f;
  for(int s=0;s<NS;s++){ float v=pm[h*NS+s]; if(v>mg) mg=v; }
  float den=0.f, num=0.f;
  for(int s=0;s<NS;s++){
    float mm=pm[h*NS+s];
    float w=(mm<=-1e29f)?0.f:__expf(mm-mg);
    den+=pl[h*NS+s]*w;
    num+=part[((size_t)h*NS+s)*256+d]*w;
  }
  float o=(den>0.f)?num/den:0.f;
  float g=gatebuf[h*256+d];
  out[h*256+d]=o*sigmoidf(g);
}

// launchers
void launch_sage_add(torch::Tensor h, torch::Tensor x, int64_t n){
  sage_add_kernel<<<(int)((n+255)/256),256,0,cur_stream()>>>(h.data_ptr<float>(),x.data_ptr<float>(),(int)n);
}
void launch_sage_add_scaled(torch::Tensor h, torch::Tensor x, torch::Tensor gate, int64_t n){
  sage_add_scaled_kernel<<<(int)((n+255)/256),256,0,cur_stream()>>>(h.data_ptr<float>(),x.data_ptr<float>(),gate.data_ptr<float>(),(int)n);
}
void launch_sage_shared_act(torch::Tensor g, torch::Tensor u, torch::Tensor out, int64_t n){
  sage_shared_act_kernel<<<(int)((n+255)/256),256,0,cur_stream()>>>(g.data_ptr<float>(),u.data_ptr<float>(),out.data_ptr<float>(),(int)n);
}
void launch_sage_step_end(torch::Tensor pos, int64_t n){
  sage_step_end_kernel<<<1,32,0,cur_stream()>>>(pos.data_ptr<int32_t>(),(int)n);
}
void launch_sage_gdn_recurrent(torch::Tensor qkv, torch::Tensor z, torch::Tensor b, torch::Tensor a,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw, torch::Tensor state,
    torch::Tensor out, double eps){
  sage_gdn_recurrent2_kernel<<<32,256,0,cur_stream()>>>(qkv.data_ptr<float>(),z.data_ptr<float>(),
    b.data_ptr<float>(),a.data_ptr<float>(),(const uint16_t*)A_log.data_ptr(),
    (const uint16_t*)dt_bias.data_ptr(),(const uint16_t*)nw.data_ptr(),
    state.data_ptr<float>(),out.data_ptr<float>(),(float)eps);
}
void launch_sage_attn_prep_q(torch::Tensor qproj, torch::Tensor qnorm_w,
    torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor pos,
    torch::Tensor qbuf, torch::Tensor gatebuf, double eps){
  sage_attn_prep_q_kernel<<<16,32,0,cur_stream()>>>(qproj.data_ptr<float>(),
    (const uint16_t*)qnorm_w.data_ptr(),cos_tab.data_ptr<float>(),sin_tab.data_ptr<float>(),
    pos.data_ptr<int32_t>(),qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),(float)eps);
}
void launch_sage_attn_prep_kv(torch::Tensor kproj, torch::Tensor vproj, torch::Tensor knorm_w,
    torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor pos,
    torch::Tensor kbuf, torch::Tensor vbuf, double eps){
  sage_attn_prep_kv_kernel<<<2,32,0,cur_stream()>>>(kproj.data_ptr<float>(),vproj.data_ptr<float>(),
    (const uint16_t*)knorm_w.data_ptr(),cos_tab.data_ptr<float>(),sin_tab.data_ptr<float>(),
    pos.data_ptr<int32_t>(),kbuf.data_ptr<float>(),vbuf.data_ptr<float>(),(float)eps);
}
void launch_sage_kv_store_fp32(torch::Tensor kbuf, torch::Tensor vbuf,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, int64_t max_seq){
  sage_kv_store_fp32_kernel<<<2,256,0,cur_stream()>>>(kbuf.data_ptr<float>(),vbuf.data_ptr<float>(),
    kc.data_ptr<float>(),vc.data_ptr<float>(),pos.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_kv_store_int4(torch::Tensor kbuf, torch::Tensor vbuf,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor pos, int64_t max_seq){
  sage_kv_store_int4_kernel<<<2,128,0,cur_stream()>>>(kbuf.data_ptr<float>(),vbuf.data_ptr<float>(),
    (uint8_t*)kc.data_ptr(),(uint8_t*)vc.data_ptr(),ks.data_ptr<float>(),vs.data_ptr<float>(),
    pos.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_attn_fp32(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor part, torch::Tensor pm, torch::Tensor pl, torch::Tensor pos, int64_t max_seq){
  dim3 g(2,16);
  sage_attn_split_kernel<0,16><<<g,256,0,cur_stream()>>>(qbuf.data_ptr<float>(),
    kc.data_ptr<float>(),vc.data_ptr<float>(),nullptr,nullptr,
    part.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),pos.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_attn_int4(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor part, torch::Tensor pm, torch::Tensor pl,
    torch::Tensor pos, int64_t max_seq){
  dim3 g(2,32);
  sage_attn_split_kernel<3,32><<<g,256,0,cur_stream()>>>(qbuf.data_ptr<float>(),
    reinterpret_cast<const float*>(kc.data_ptr()),reinterpret_cast<const float*>(vc.data_ptr()),
    ks.data_ptr<float>(),vs.data_ptr<float>(),
    part.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),pos.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_attn_combine16(torch::Tensor part, torch::Tensor pm, torch::Tensor pl,
    torch::Tensor gatebuf, torch::Tensor out){
  sage_attn_combine_gate_kernel<16><<<16,256,0,cur_stream()>>>(part.data_ptr<float>(),
    pm.data_ptr<float>(),pl.data_ptr<float>(),gatebuf.data_ptr<float>(),out.data_ptr<float>());
}
void launch_sage_attn_combine32(torch::Tensor part, torch::Tensor pm, torch::Tensor pl,
    torch::Tensor gatebuf, torch::Tensor out){
  sage_attn_combine_gate_kernel<32><<<16,256,0,cur_stream()>>>(part.data_ptr<float>(),
    pm.data_ptr<float>(),pl.data_ptr<float>(),gatebuf.data_ptr<float>(),out.data_ptr<float>());
}

// ==================== exp168 MR batched verify helpers ====================
__global__ void __launch_bounds__(256) sage_copy_f32_kernel(const float* __restrict__ src,
        float* __restrict__ dst, int n){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n) dst[i]=src[i];
}
__global__ void __launch_bounds__(256) sage_embed_mr_kernel(
        const uint16_t* __restrict__ emb, const int32_t* __restrict__ tok,
        float* __restrict__ out, int H){
  int t=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
  if(i>=H) return;
  out[(size_t)t*H+i]=b2f(emb[(size_t)tok[t]*H+i]);
}
__global__ void __launch_bounds__(256) sage_add_mr_kernel(float* __restrict__ h,
        const float* __restrict__ x, int n){
  int t=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
  if(i<n) h[(size_t)t*n+i]+=x[(size_t)t*n+i];
}
__global__ void __launch_bounds__(256) sage_shared_act_mr_kernel(const float* __restrict__ g,
        const float* __restrict__ u, float* __restrict__ out, int n){
  int t=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
  if(i<n) out[(size_t)t*n+i]=siluf(g[(size_t)t*n+i])*u[(size_t)t*n+i];
}
__global__ void __launch_bounds__(128) sage_moe_combine_mr_kernel(
        const float* __restrict__ ypart, const float* __restrict__ shared_down,
        const float* __restrict__ router_out, float* __restrict__ h){
  int t=blockIdx.y, row=blockIdx.x*128+threadIdx.x;
  if(row>=2048) return;
  float s=0.f;
  #pragma unroll
  for(int ae=0;ae<8;ae++) s+=ypart[((size_t)t*8+ae)*2048+row];
  float g=sigmoidf(router_out[(size_t)t*257+256]);
  h[(size_t)t*2048+row]+=s+g*shared_down[(size_t)t*2048+row];
}
__global__ void __launch_bounds__(1024) sage_prewht2048_mr_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        float* __restrict__ out){
  __shared__ float s[2048];
  int t=blockIdx.x, tid=threadIdx.x;
  const float* xr=x+(size_t)t*2048;
  float* orow=out+(size_t)t*2048;
  for(int i=tid;i<2048;i+=1024) s[i]=xr[i]*din[i];
  __syncthreads();
  for(int step=1;step<2048;step<<=1){
    for(int i=tid;i<2048;i+=1024){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(2048.0f);
  for(int i=tid;i<2048;i+=1024) orow[i]=s[i]*sc;
}
__global__ void __launch_bounds__(256) sage_gdn_conv_mr_kernel(
        const float* __restrict__ xall, const uint16_t* __restrict__ w,
        float* __restrict__ state, float* __restrict__ outall, int C, int M){
  int c=blockIdx.x*256+threadIdx.x;
  if(c>=C) return;
  const uint16_t* wc=w+(size_t)c*4;
  float s0=state[0*C+c], s1=state[1*C+c], s2=state[2*C+c];
  float w0=b2f(wc[0]), w1=b2f(wc[1]), w2=b2f(wc[2]), w3=b2f(wc[3]);
  for(int t=0;t<M;t++){
    float x=xall[(size_t)t*C+c];
    float acc=w0*s0 + w1*s1 + w2*s2 + w3*x;
    outall[(size_t)t*C+c]=siluf(acc);
    s0=s1; s1=s2; s2=x;
  }
  state[0*C+c]=s0; state[1*C+c]=s1; state[2*C+c]=s2;
}
DEV void sage_gdn_step(float* S, const float* qkv, const float* z,
        const uint16_t* A_log, const uint16_t* dt_bias, const uint16_t* norm_w,
        float* out, int h, int tid, float eps, float* redq, float* redk, float* redo,
        float* sqs, float* sks, float* skv, const float* ba){
  int i=tid&127, grp=tid>>7;
  int lane=tid&31, warp=tid>>5;
  int kh=h>>1;
  float qraw=0.f, kraw=0.f;
  if(grp==0){
    qraw=qkv[kh*128+i];
    kraw=qkv[2048+kh*128+i];
  }
  float sq=warp_sum_down(qraw*qraw);
  float sk=warp_sum_down(kraw*kraw);
  if(lane==0 && warp<4){ redq[warp]=sq; redk[warp]=sk; }
  __syncthreads();
  if(grp==0){
    float sumq=redq[0]+redq[1]+redq[2]+redq[3];
    float sumk=redk[0]+redk[1]+redk[2]+redk[3];
    sqs[i]=qraw*rsqrtf(sumq+eps)*rsqrtf(128.0f);
    sks[i]=kraw*rsqrtf(sumk+eps);
  }
  float vval=qkv[4096+h*128+i];
  float beta=sigmoidf(ba[h]);
  float Alog=b2f(A_log[h]);
  float dtb=b2f(dt_bias[h]);
  float g=-expf(Alog)*softplusf(ba[32+h]+dtb);
  float decay=expf(g);
  __syncthreads();
  int k0=grp*64, k1=k0+64;
  float kv0=0.f,kv1=0.f,kv2=0.f,kv3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    kv0 += S[(size_t)(kk+0)*128+i]*sks[kk+0];
    kv1 += S[(size_t)(kk+1)*128+i]*sks[kk+1];
    kv2 += S[(size_t)(kk+2)*128+i]*sks[kk+2];
    kv3 += S[(size_t)(kk+3)*128+i]*sks[kk+3];
  }
  float kv=(kv0+kv1)+(kv2+kv3);
  skv[tid]=kv;
  __syncthreads();
  float kv_tot=skv[i]+skv[128+i];
  float delta=(vval-kv_tot*decay)*beta;
  float o0=0.f,o1=0.f,o2=0.f,o3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    float ns0=S[(size_t)(kk+0)*128+i]*decay + sks[kk+0]*delta;
    float ns1=S[(size_t)(kk+1)*128+i]*decay + sks[kk+1]*delta;
    float ns2=S[(size_t)(kk+2)*128+i]*decay + sks[kk+2]*delta;
    float ns3=S[(size_t)(kk+3)*128+i]*decay + sks[kk+3]*delta;
    S[(size_t)(kk+0)*128+i]=ns0; S[(size_t)(kk+1)*128+i]=ns1;
    S[(size_t)(kk+2)*128+i]=ns2; S[(size_t)(kk+3)*128+i]=ns3;
    o0 += ns0*sqs[kk+0]; o1 += ns1*sqs[kk+1];
    o2 += ns2*sqs[kk+2]; o3 += ns3*sqs[kk+3];
  }
  float o=(o0+o1)+(o2+o3);
  skv[tid]=o;
  __syncthreads();
  float o_tot=skv[i]+skv[128+i];
  if(grp==0){
    float so=warp_sum_down(o_tot*o_tot);
    if(lane==0 && warp<4) redo[warp]=so;
  }
  __syncthreads();
  if(grp==0){
    float sumo=redo[0]+redo[1]+redo[2]+redo[3];
    float rstd=rsqrtf(sumo/128.0f+eps);
    float wv=b2f(norm_w[i]);
    float zv=z[h*128+i];
    out[h*128+i]=(o_tot*rstd)*wv*(zv*sigmoidf(zv));
  }
}
__global__ void __launch_bounds__(256) sage_gdn_recurrent_mr_kernel(
        const float* __restrict__ qkv_all, const float* __restrict__ z_all,
        const float* __restrict__ ba_all,
        const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
        const uint16_t* __restrict__ norm_w, float* __restrict__ state,
        float* __restrict__ out_all, int M, float eps){
  int h=blockIdx.x;
  __shared__ float redq[8], redk[8], redo[8];
  __shared__ float sqs[128], sks[128], skv[256];
  float* S=state+(size_t)h*128*128;
  for(int t=0;t<M;t++){
    sage_gdn_step(S, qkv_all+(size_t)t*8192, z_all+(size_t)t*4096,
                  A_log, dt_bias, norm_w, out_all+(size_t)t*4096, h,
                  threadIdx.x, eps, redq, redk, redo, sqs, sks, skv,
                  ba_all+(size_t)t*64);
    __syncthreads();
  }
}
__global__ void __launch_bounds__(256) sage_gdn_conv_rb_kernel(
        float* __restrict__ rec_x, const int64_t* __restrict__ w_ptrs,
        const int64_t* __restrict__ state_ptrs, int M, int k){
  int layer=blockIdx.y, c=blockIdx.x*256+threadIdx.x;
  if(c>=8192) return;
  const uint16_t* w=reinterpret_cast<const uint16_t*>(w_ptrs[layer]);
  float* state=reinterpret_cast<float*>(state_ptrs[layer]);
  const uint16_t* wc=w+(size_t)c*4;
  float s0=state[0*8192+c], s1=state[1*8192+c], s2=state[2*8192+c];
  float w0=b2f(wc[0]), w1=b2f(wc[1]), w2=b2f(wc[2]), w3=b2f(wc[3]);
  float* base=rec_x+((size_t)layer*8)*8192;
  for(int t=0;t<k;t++){
    float x=base[(size_t)t*8192+c];
    float acc=w0*s0 + w1*s1 + w2*s2 + w3*x;
    base[(size_t)t*8192+c]=siluf(acc);
    s0=s1; s1=s2; s2=x;
  }
  state[0*8192+c]=s0; state[1*8192+c]=s1; state[2*8192+c]=s2;
}
__global__ void __launch_bounds__(256) sage_gdn_recurrent_rb_kernel(
        const float* __restrict__ conv_all, const float* __restrict__ z_all,
        const float* __restrict__ ba_all,
        const int64_t* __restrict__ alog_ptrs, const int64_t* __restrict__ dtb_ptrs,
        const int64_t* __restrict__ normw_ptrs, const int64_t* __restrict__ state_ptrs,
        int M, int k, float eps){
  int layer=blockIdx.y, h=blockIdx.x;
  int tid=threadIdx.x, i=tid&127, grp=tid>>7;
  int lane=tid&31, warp=tid>>5;
  int kh=h>>1;
  const uint16_t* A_log=reinterpret_cast<const uint16_t*>(alog_ptrs[layer]);
  const uint16_t* dt_bias=reinterpret_cast<const uint16_t*>(dtb_ptrs[layer]);
  float* S=reinterpret_cast<float*>(state_ptrs[layer])+(size_t)h*128*128;
  __shared__ float redq[8], redk[8];
  __shared__ float sqs[128], sks[128], skv[256];
  float Alog=b2f(A_log[h]);
  float dtb=b2f(dt_bias[h]);
  int k0=grp*64, k1=k0+64;
  for(int t=0;t<k;t++){
    const float* qkv=conv_all+((size_t)layer*8+t)*8192;
    const float* ba=ba_all+((size_t)layer*8+t)*64;
    float qraw=0.f, kraw=0.f;
    if(grp==0){ qraw=qkv[kh*128+i]; kraw=qkv[2048+kh*128+i]; }
    float sq=warp_sum_down(qraw*qraw);
    float sk=warp_sum_down(kraw*kraw);
    if(lane==0 && warp<4){ redq[warp]=sq; redk[warp]=sk; }
    __syncthreads();
    if(grp==0){
      float sumq=redq[0]+redq[1]+redq[2]+redq[3];
      float sumk=redk[0]+redk[1]+redk[2]+redk[3];
      sqs[i]=qraw*rsqrtf(sumq+eps)*rsqrtf(128.0f);
      sks[i]=kraw*rsqrtf(sumk+eps);
    }
    float vval=qkv[4096+h*128+i];
    float beta=sigmoidf(ba[h]);
    float g=-expf(Alog)*softplusf(ba[32+h]+dtb);
    float decay=expf(g);
    __syncthreads();
    float kv0=0.f,kv1=0.f,kv2=0.f,kv3=0.f;
    for(int kk=k0;kk<k1;kk+=4){
      kv0 += S[(size_t)(kk+0)*128+i]*sks[kk+0];
      kv1 += S[(size_t)(kk+1)*128+i]*sks[kk+1];
      kv2 += S[(size_t)(kk+2)*128+i]*sks[kk+2];
      kv3 += S[(size_t)(kk+3)*128+i]*sks[kk+3];
    }
    float kv=(kv0+kv1)+(kv2+kv3);
    skv[tid]=kv;
    __syncthreads();
    float kv_tot=skv[i]+skv[128+i];
    float delta=(vval-kv_tot*decay)*beta;
    float o0=0.f,o1=0.f,o2=0.f,o3=0.f;
    for(int kk=k0;kk<k1;kk+=4){
      float ns0=S[(size_t)(kk+0)*128+i]*decay + sks[kk+0]*delta;
      float ns1=S[(size_t)(kk+1)*128+i]*decay + sks[kk+1]*delta;
      float ns2=S[(size_t)(kk+2)*128+i]*decay + sks[kk+2]*delta;
      float ns3=S[(size_t)(kk+3)*128+i]*decay + sks[kk+3]*delta;
      S[(size_t)(kk+0)*128+i]=ns0; S[(size_t)(kk+1)*128+i]=ns1;
      S[(size_t)(kk+2)*128+i]=ns2; S[(size_t)(kk+3)*128+i]=ns3;
      o0 += ns0*sqs[kk+0]; o1 += ns1*sqs[kk+1];
      o2 += ns2*sqs[kk+2]; o3 += ns3*sqs[kk+3];
    }
    float o=(o0+o1)+(o2+o3);
    skv[tid]=o;
    __syncthreads();
  }
}
__global__ void __launch_bounds__(32) sage_attn_prep_q_mr_kernel(
        const float* __restrict__ qproj, const uint16_t* __restrict__ qnorm_w,
        const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
        const int32_t* __restrict__ pos_base, float* __restrict__ qbuf,
        float* __restrict__ gatebuf, float eps){
  int h=blockIdx.x, t=blockIdx.y, lane=threadIdx.x;
  const float* qp=qproj+(size_t)t*8192+(size_t)h*512;
  float q[8]; float ss=0.f;
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    q[j]=qp[d];
    ss+=q[j]*q[j];
  }
  ss=warp_all_sum(ss);
  float rstd=rsqrtf(ss/256.0f+eps);
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    q[j]=q[j]*rstd*(1.0f+b2f(qnorm_w[d]));
  }
  {
    int pos=pos_base[0]+t;
    float c=cos_tab[(size_t)pos*32+lane];
    float s=sin_tab[(size_t)pos*32+lane];
    float q0=q[0], q1=q[1];
    q[0]=q0*c - q1*s;
    q[1]=q1*c + q0*s;
  }
  float* qb=qbuf+(size_t)t*4096+(size_t)h*256;
  float* gb=gatebuf+(size_t)t*4096+(size_t)h*256;
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    qb[d]=q[j];
    gb[d]=qp[256+d];
  }
}
__global__ void __launch_bounds__(32) sage_attn_prep_kv_mr_kernel(
        const float* __restrict__ kproj, const float* __restrict__ vproj,
        const uint16_t* __restrict__ knorm_w,
        const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
        const int32_t* __restrict__ pos_base, float* __restrict__ kbuf,
        float* __restrict__ vbuf, float eps){
  int h=blockIdx.x, t=blockIdx.y, lane=threadIdx.x;
  const float* kp=kproj+(size_t)t*512+(size_t)h*256;
  const float* vp=vproj+(size_t)t*512+(size_t)h*256;
  float k[8]; float ss=0.f;
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    k[j]=kp[d];
    ss+=k[j]*k[j];
  }
  ss=warp_all_sum(ss);
  float rstd=rsqrtf(ss/256.0f+eps);
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    k[j]=k[j]*rstd*(1.0f+b2f(knorm_w[d]));
  }
  {
    int pos=pos_base[0]+t;
    float c=cos_tab[(size_t)pos*32+lane];
    float s=sin_tab[(size_t)pos*32+lane];
    float k0=k[0], k1=k[1];
    k[0]=k0*c - k1*s;
    k[1]=k1*c + k0*s;
  }
  float* kb=kbuf+(size_t)t*512+(size_t)h*256;
  float* vb=vbuf+(size_t)t*512+(size_t)h*256;
  #pragma unroll
  for(int j=0;j<8;j++){
    int d=lane+32*j;
    kb[d]=k[j];
    vb[d]=vp[d];
  }
}
__global__ void __launch_bounds__(256) sage_kv_store_fp32_mr_kernel(
        const float* __restrict__ kbuf, const float* __restrict__ vbuf,
        float* __restrict__ kc, float* __restrict__ vc,
        const int32_t* __restrict__ pos_base, int64_t max_seq){
  int h=blockIdx.x, t=blockIdx.y, d=threadIdx.x;
  int pos=pos_base[0]+t;
  int64_t off=((int64_t)h*max_seq+pos)*256+d;
  const float* kb=kbuf+(size_t)t*512+(size_t)h*256;
  const float* vb=vbuf+(size_t)t*512+(size_t)h*256;
  kc[off]=kb[d];
  vc[off]=vb[d];
}
__global__ void __launch_bounds__(128) sage_kv_store_int4_mr_kernel(
        const float* __restrict__ kbuf, const float* __restrict__ vbuf,
        uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
        float* __restrict__ ks, float* __restrict__ vs,
        const int32_t* __restrict__ pos_base, int64_t max_seq){
  int h=blockIdx.x, t=blockIdx.y, tid=threadIdx.x;
  int pos=pos_base[0]+t;
  int d0=tid*2, d1=d0+1;
  const float* kb=kbuf+(size_t)t*512+(size_t)h*256;
  const float* vb=vbuf+(size_t)t*512+(size_t)h*256;
  float k0=kb[d0], k1=kb[d1];
  float v0=vb[d0], v1=vb[d1];
  __shared__ float sk[128], sv[128];
  sk[tid]=fmaxf(fabsf(k0),fabsf(k1)); sv[tid]=fmaxf(fabsf(v0),fabsf(v1));
  __syncthreads();
  for(int off=64;off>0;off>>=1){
    if(tid<off){ sk[tid]=fmaxf(sk[tid],sk[tid+off]); sv[tid]=fmaxf(sv[tid],sv[tid+off]); }
    __syncthreads();
  }
  float scale_k=fmaxf(sk[0]/7.0f,1e-12f), scale_v=fmaxf(sv[0]/7.0f,1e-12f);
  auto qz=[&](float x,float s)->int{ int q=(int)lrintf(x/s); return max(-7,min(7,q)); };
  int qk0=qz(k0,scale_k), qk1=qz(k1,scale_k);
  int qv0=qz(v0,scale_v), qv1=qz(v1,scale_v);
  int64_t base=((int64_t)h*max_seq+pos)*128;
  kc[base+tid]=(uint8_t)((qk0 & 0xF) | ((qk1 & 0xF)<<4));
  vc[base+tid]=(uint8_t)((qv0 & 0xF) | ((qv1 & 0xF)<<4));
  if(tid==0){ ks[(int64_t)h*max_seq+pos]=scale_k; vs[(int64_t)h*max_seq+pos]=scale_v; }
}
template<int MODE, int NS>
__global__ void __launch_bounds__(256) sage_attn_split_mr_kernel(
        const float* __restrict__ qbuf,
        const float* __restrict__ kc, const float* __restrict__ vc,
        const float* __restrict__ ksc, const float* __restrict__ vsc,
        float* __restrict__ part, float* __restrict__ pm, float* __restrict__ pl,
        const int32_t* __restrict__ pos_base, int64_t max_seq){
  int kvh=blockIdx.x, split=blockIdx.y, t=blockIdx.z;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int h=kvh*8+warp;
  int pos=pos_base[0]+t;
  int total=pos+1;
  int chunk=(total+NS-1)/NS;
  int t0=split*chunk;
  int t1=t0+chunk; if(t1>total) t1=total;
  float qv[8];
  const float* qrow=qbuf+(size_t)t*4096;
  #pragma unroll
  for(int j=0;j<8;j++) qv[j]=qrow[h*256+lane+32*j];
  float m=-1e30f, l=0.f;
  float acc[8];
  #pragma unroll
  for(int j=0;j<8;j++) acc[j]=0.f;
  __shared__ float sk[16][256];
  __shared__ float sv[16][256];
  const float inv=0.0625f;
  for(int base=t0; base<t1; base+=16){
    int n=16<t1-base?16:t1-base;
    if(MODE==0){
      for(int i=tid;i<n*256;i+=256){
        int tt=i>>8, dd=i&255;
        int64_t off=((int64_t)kvh*max_seq+(base+tt))*256+dd;
        sk[tt][dd]=kc[off];
        sv[tt][dd]=vc[off];
      }
    } else {
      const uint8_t* kcb=reinterpret_cast<const uint8_t*>(kc);
      const uint8_t* vcb=reinterpret_cast<const uint8_t*>(vc);
      for(int i=tid;i<n*256;i+=256){
        int tt=i>>8, dd=i&255;
        int64_t boff=((int64_t)kvh*max_seq+(base+tt))*128+(dd>>1);
        int64_t soff=(int64_t)kvh*max_seq+(base+tt);
        uint8_t kb=kcb[boff], vb=vcb[boff];
        int kn=(dd&1)?((kb>>4)&0xF):(kb&0xF); if(kn>=8) kn-=16;
        int vn=(dd&1)?((vb>>4)&0xF):(vb&0xF); if(vn>=8) vn-=16;
        sk[tt][dd]=(float)kn*ksc[soff];
        sv[tt][dd]=(float)vn*vsc[soff];
      }
    }
    __syncthreads();
    for(int tt=0;tt<n;tt++){
      float dot=0.f;
      #pragma unroll
      for(int j=0;j<8;j++) dot+=qv[j]*sk[tt][lane+32*j];
      dot=warp_all_sum(dot);
      float sc=dot*inv;
      float mn=fmaxf(m,sc);
      float alpha=__expf(m-mn);
      float p=__expf(sc-mn);
      l=l*alpha+p;
      #pragma unroll
      for(int j=0;j<8;j++) acc[j]=acc[j]*alpha+p*sv[tt][lane+32*j];
      m=mn;
    }
    __syncthreads();
  }
  size_t row=(size_t)t*16+h;
  if(lane==0 && t0<t1){ pm[row*NS+split]=m; pl[row*NS+split]=l; }
  else if(lane==0){ pm[row*NS+split]=-1e30f; pl[row*NS+split]=0.f; }
  float* pp=part+(row*NS+split)*256;
  if(t0<t1){
    #pragma unroll
    for(int j=0;j<8;j++) pp[lane+32*j]=acc[j];
  } else {
    #pragma unroll
    for(int j=0;j<8;j++) pp[lane+32*j]=0.f;
  }
}
template<int NS>
__global__ void __launch_bounds__(256) sage_attn_combine_gate_mr_kernel(
        const float* __restrict__ part, const float* __restrict__ pm,
        const float* __restrict__ pl, const float* __restrict__ gatebuf,
        float* __restrict__ out){
  int h=blockIdx.x, t=blockIdx.y, d=threadIdx.x;
  size_t row=(size_t)t*16+h;
  float mg=-1e30f;
  for(int s=0;s<NS;s++){ float v=pm[row*NS+s]; if(v>mg) mg=v; }
  float den=0.f, num=0.f;
  for(int s=0;s<NS;s++){
    float mm=pm[row*NS+s];
    float w=(mm<=-1e29f)?0.f:__expf(mm-mg);
    den+=pl[row*NS+s]*w;
    num+=part[(row*NS+s)*256+d]*w;
  }
  float o=(den>0.f)?num/den:0.f;
  float g=gatebuf[(size_t)t*4096+h*256+d];
  out[(size_t)t*4096+h*256+d]=o*sigmoidf(g);
}

// MR launchers
void launch_sage_copy_f32(torch::Tensor src, torch::Tensor dst, int64_t n){
  sage_copy_f32_kernel<<<(int)(((int64_t)n+255)/256),256,0,cur_stream()>>>(
      src.data_ptr<float>(),dst.data_ptr<float>(),(int)n);
}
void launch_sage_embed_mr(torch::Tensor emb, torch::Tensor tok, torch::Tensor out,
    int64_t H, int64_t M){
  dim3 g((int)((H+255)/256),(int)M);
  sage_embed_mr_kernel<<<g,256,0,cur_stream()>>>((const uint16_t*)emb.data_ptr(),
    tok.data_ptr<int32_t>(),out.data_ptr<float>(),(int)H);
}
void launch_sage_add_mr(torch::Tensor h, torch::Tensor x, int64_t M, int64_t n){
  dim3 g((int)((n+255)/256),(int)M);
  sage_add_mr_kernel<<<g,256,0,cur_stream()>>>(h.data_ptr<float>(),x.data_ptr<float>(),(int)n);
}
void launch_sage_shared_act_mr(torch::Tensor g, torch::Tensor u, torch::Tensor out, int64_t M, int64_t n){
  dim3 gd((int)((n+255)/256),(int)M);
  sage_shared_act_mr_kernel<<<gd,256,0,cur_stream()>>>(g.data_ptr<float>(),u.data_ptr<float>(),out.data_ptr<float>(),(int)n);
}
void launch_sage_moe_combine_mr(torch::Tensor ypart, torch::Tensor shared_down,
    torch::Tensor router_out, torch::Tensor h, int64_t M){
  dim3 g(16,(int)M);
  sage_moe_combine_mr_kernel<<<g,128,0,cur_stream()>>>(ypart.data_ptr<float>(),
    shared_down.data_ptr<float>(),router_out.data_ptr<float>(),h.data_ptr<float>());
}
void launch_sage_prewht2048_mr(torch::Tensor x, torch::Tensor din, torch::Tensor out, int64_t M){
  sage_prewht2048_mr_kernel<<<(int)M,1024,0,cur_stream()>>>(x.data_ptr<float>(),
    din.data_ptr<float>(),out.data_ptr<float>());
}
void launch_sage_gdn_conv_mr(torch::Tensor x, torch::Tensor w, torch::Tensor state,
    torch::Tensor out, int64_t C, int64_t M){
  sage_gdn_conv_mr_kernel<<<(int)((C+255)/256),256,0,cur_stream()>>>(x.data_ptr<float>(),
    (const uint16_t*)w.data_ptr(),state.data_ptr<float>(),out.data_ptr<float>(),(int)C,(int)M);
}
void launch_sage_gdn_recurrent_mr(torch::Tensor qkv, torch::Tensor z, torch::Tensor ba,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw, torch::Tensor state,
    torch::Tensor out, int64_t M, double eps){
  sage_gdn_recurrent_mr_kernel<<<32,256,0,cur_stream()>>>(qkv.data_ptr<float>(),
    z.data_ptr<float>(),ba.data_ptr<float>(),(const uint16_t*)A_log.data_ptr(),
    (const uint16_t*)dt_bias.data_ptr(),(const uint16_t*)nw.data_ptr(),
    state.data_ptr<float>(),out.data_ptr<float>(),(int)M,(float)eps);
}
void launch_sage_gdn_conv_rb(torch::Tensor rec_x, torch::Tensor w_ptrs,
    torch::Tensor state_ptrs, int64_t M, int64_t k){
  int nl=(int)w_ptrs.numel();
  dim3 g(32,nl);
  sage_gdn_conv_rb_kernel<<<g,256,0,cur_stream()>>>(rec_x.data_ptr<float>(),
    w_ptrs.data_ptr<int64_t>(),state_ptrs.data_ptr<int64_t>(),(int)M,(int)k);
}
void launch_sage_gdn_recurrent_rb(torch::Tensor conv, torch::Tensor z, torch::Tensor ba,
    torch::Tensor alog_ptrs, torch::Tensor dtb_ptrs, torch::Tensor normw_ptrs,
    torch::Tensor state_ptrs, int64_t M, int64_t k, double eps){
  int nl=(int)alog_ptrs.numel();
  dim3 g(32,nl);
  sage_gdn_recurrent_rb_kernel<<<g,256,0,cur_stream()>>>(conv.data_ptr<float>(),
    z.data_ptr<float>(),ba.data_ptr<float>(),alog_ptrs.data_ptr<int64_t>(),
    dtb_ptrs.data_ptr<int64_t>(),normw_ptrs.data_ptr<int64_t>(),state_ptrs.data_ptr<int64_t>(),
    (int)M,(int)k,(float)eps);
}
void launch_sage_attn_prep_q_mr(torch::Tensor qproj, torch::Tensor qnorm_w,
    torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor pos_base,
    torch::Tensor qbuf, torch::Tensor gatebuf, double eps, int64_t M){
  dim3 g(16,(int)M);
  sage_attn_prep_q_mr_kernel<<<g,32,0,cur_stream()>>>(qproj.data_ptr<float>(),
    (const uint16_t*)qnorm_w.data_ptr(),cos_tab.data_ptr<float>(),sin_tab.data_ptr<float>(),
    pos_base.data_ptr<int32_t>(),qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),(float)eps);
}
void launch_sage_attn_prep_kv_mr(torch::Tensor kproj, torch::Tensor vproj, torch::Tensor knorm_w,
    torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor pos_base,
    torch::Tensor kbuf, torch::Tensor vbuf, double eps, int64_t M){
  dim3 g(2,(int)M);
  sage_attn_prep_kv_mr_kernel<<<g,32,0,cur_stream()>>>(kproj.data_ptr<float>(),vproj.data_ptr<float>(),
    (const uint16_t*)knorm_w.data_ptr(),cos_tab.data_ptr<float>(),sin_tab.data_ptr<float>(),
    pos_base.data_ptr<int32_t>(),kbuf.data_ptr<float>(),vbuf.data_ptr<float>(),(float)eps);
}
void launch_sage_kv_store_fp32_mr(torch::Tensor kbuf, torch::Tensor vbuf,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor pos_base, int64_t max_seq, int64_t M){
  dim3 g(2,(int)M);
  sage_kv_store_fp32_mr_kernel<<<g,256,0,cur_stream()>>>(kbuf.data_ptr<float>(),vbuf.data_ptr<float>(),
    kc.data_ptr<float>(),vc.data_ptr<float>(),pos_base.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_kv_store_int4_mr(torch::Tensor kbuf, torch::Tensor vbuf,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor pos_base, int64_t max_seq, int64_t M){
  dim3 g(2,(int)M);
  sage_kv_store_int4_mr_kernel<<<g,128,0,cur_stream()>>>(kbuf.data_ptr<float>(),vbuf.data_ptr<float>(),
    (uint8_t*)kc.data_ptr(),(uint8_t*)vc.data_ptr(),ks.data_ptr<float>(),vs.data_ptr<float>(),
    pos_base.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_attn_fp32_mr(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor part, torch::Tensor pm, torch::Tensor pl, torch::Tensor pos_base,
    int64_t max_seq, int64_t M){
  dim3 g(2,16,(int)M);
  sage_attn_split_mr_kernel<0,16><<<g,256,0,cur_stream()>>>(qbuf.data_ptr<float>(),
    kc.data_ptr<float>(),vc.data_ptr<float>(),nullptr,nullptr,
    part.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),
    pos_base.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_attn_int4_mr(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor part, torch::Tensor pm, torch::Tensor pl,
    torch::Tensor pos_base, int64_t max_seq, int64_t M){
  dim3 g(2,32,(int)M);
  sage_attn_split_mr_kernel<3,32><<<g,256,0,cur_stream()>>>(qbuf.data_ptr<float>(),
    reinterpret_cast<const float*>(kc.data_ptr()),reinterpret_cast<const float*>(vc.data_ptr()),
    ks.data_ptr<float>(),vs.data_ptr<float>(),
    part.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),
    pos_base.data_ptr<int32_t>(),(int64_t)max_seq);
}
void launch_sage_attn_combine16_mr(torch::Tensor part, torch::Tensor pm, torch::Tensor pl,
    torch::Tensor gatebuf, torch::Tensor out, int64_t M){
  dim3 g(16,(int)M);
  sage_attn_combine_gate_mr_kernel<16><<<g,256,0,cur_stream()>>>(part.data_ptr<float>(),
    pm.data_ptr<float>(),pl.data_ptr<float>(),gatebuf.data_ptr<float>(),out.data_ptr<float>());
}
void launch_sage_attn_combine32_mr(torch::Tensor part, torch::Tensor pm, torch::Tensor pl,
    torch::Tensor gatebuf, torch::Tensor out, int64_t M){
  dim3 g(16,(int)M);
  sage_attn_combine_gate_mr_kernel<32><<<g,256,0,cur_stream()>>>(part.data_ptr<float>(),
    pm.data_ptr<float>(),pl.data_ptr<float>(),gatebuf.data_ptr<float>(),out.data_ptr<float>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("add_inplace",&launch_sage_add);
  m.def("add_gated",&launch_sage_add_scaled);
  m.def("shared_act",&launch_sage_shared_act);
  m.def("step_end",&launch_sage_step_end);
  m.def("gdn_recurrent",&launch_sage_gdn_recurrent);
  m.def("attn_prep_q",&launch_sage_attn_prep_q);
  m.def("attn_prep_kv",&launch_sage_attn_prep_kv);
  m.def("kv_store_fp32",&launch_sage_kv_store_fp32);
  m.def("kv_store_int4",&launch_sage_kv_store_int4);
  m.def("attn_fp32",&launch_sage_attn_fp32);
  m.def("attn_int4",&launch_sage_attn_int4);
  m.def("attn_combine16",&launch_sage_attn_combine16);
  m.def("attn_combine32",&launch_sage_attn_combine32);
  m.def("copy_f32",&launch_sage_copy_f32);
  m.def("embed_mr",&launch_sage_embed_mr);
  m.def("add_mr",&launch_sage_add_mr);
  m.def("shared_act_mr",&launch_sage_shared_act_mr);
  m.def("moe_combine_mr",&launch_sage_moe_combine_mr);
  m.def("prewht2048_mr",&launch_sage_prewht2048_mr);
  m.def("gdn_conv_mr",&launch_sage_gdn_conv_mr);
  m.def("gdn_recurrent_mr",&launch_sage_gdn_recurrent_mr);
  m.def("gdn_conv_rb",&launch_sage_gdn_conv_rb);
  m.def("gdn_recurrent_rb",&launch_sage_gdn_recurrent_rb);
  m.def("attn_prep_q_mr",&launch_sage_attn_prep_q_mr);
  m.def("attn_prep_kv_mr",&launch_sage_attn_prep_kv_mr);
  m.def("kv_store_fp32_mr",&launch_sage_kv_store_fp32_mr);
  m.def("kv_store_int4_mr",&launch_sage_kv_store_int4_mr);
  m.def("attn_fp32_mr",&launch_sage_attn_fp32_mr);
  m.def("attn_int4_mr",&launch_sage_attn_int4_mr);
  m.def("attn_combine16_mr",&launch_sage_attn_combine16_mr);
  m.def("attn_combine32_mr",&launch_sage_attn_combine32_mr);
}
