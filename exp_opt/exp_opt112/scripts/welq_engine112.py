"""exp111 Step3: real end-to-end Qwen3-8B B=1 packed Col256-Par-v5 decode engine (welq_col256_v111.pt) on gfx1201."""
import sys,os,json,time,torch
sys.path[:0]=['../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from torch.utils.cpp_extension import load
from safetensors import safe_open
WORK=Path('../exp_opt112/work')
_EXT=None
def get_ext():
    global _EXT
    if _EXT is None:
        _EXT=load(name='welqengine112',sources=[str(Path('../exp_opt112/scripts/welqengine112.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(Path('../exp_opt112/work/extbuildengine112')),verbose=False)
    return _EXT
class WelqEngine:
    def __init__(self, ckpt_path=None, model_dir=None, Tmax=2304, device='cuda:0'):
        self.dev=torch.device(device); self.ext=get_ext()
        ckpt_path=Path(ckpt_path) if ckpt_path else WORK/'welq_col256_v112.pt'
        model_dir=Path(model_dir) if model_dir else WORK/'model_v112'
        ck=torch.load(str(ckpt_path),weights_only=False,map_location='cpu')
        assert ck['variant']=='V2-L14-ICDF' and len(ck['matrices'])==252
        # shared pieces
        self.lut=ck['icdf_lut_u32'].to(self.dev).contiguous()
        self.din4096=torch.as_tensor(ck['sign_tables']['4096'],dtype=torch.float32,device=self.dev).contiguous()
        self.din12288=torch.as_tensor(ck['sign_tables']['12288'],dtype=torch.float32,device=self.dev).contiguous()
        dout_cache={n:torch.as_tensor(ck['sign_tables'][str(n)],dtype=torch.float32,device=self.dev).contiguous() for n in (1024,4096,12288)}
        mats=ck['matrices']
        def build_bucket(L,spec):
            pshape=None; ntot=0; Mtot=0; N=0; rows=[]
            for suffix in spec:
                e=mats[f'model.layers.{L}.{suffix}']; M=int(e['rows']); N=int(e['cols']); ntr=M//256
                rows.append((suffix,M,N,ntr)); ntot+=ntr; Mtot+=M
            packed=torch.empty((ntot,N//8,32,4),dtype=torch.uint32,device=self.dev)
            su=torch.empty(Mtot,dtype=torch.float32,device=self.dev)
            sv=torch.empty(len(spec),N,dtype=torch.float32,device=self.dev)
            dout=torch.empty(Mtot,dtype=torch.float32,device=self.dev)
            off=0; roff=0; nsplits=[]
            for i,(suffix,M,N2,ntr) in enumerate(rows):
                assert N2==N
                e=mats[f'model.layers.{L}.{suffix}']; Delta=float(e['Delta_star'])
                packed[off:off+ntr].copy_(e['packed_u4'].to(self.dev))
                su[roff:roff+M].copy_((e['su'].float()*Delta).to(self.dev))
                sv[i].copy_(e['sv'].float().to(self.dev))
                dout[roff:roff+M].copy_(dout_cache[M])
                off+=ntr; roff+=M; nsplits.append(off)
            return dict(packed=packed,su=su,sv=sv,dout=dout,M=Mtot,N=N,nsplit1=nsplits[0],nsplit2=(nsplits[1] if len(nsplits)>1 else nsplits[0]))
        self.cfg={'qkv':(4,16,2),'o':(8,16,0),'gu':(4,16,0),'down':(8,32,0)}
        self.layers=[]
        for L in range(36):
            qkv=build_bucket(L,['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'])
            o=build_bucket(L,['self_attn.o_proj'])
            gu=build_bucket(L,['mlp.gate_proj','mlp.up_proj'])
            dn=build_bucket(L,['mlp.down_proj'])
            self.layers.append(dict(qkv=qkv,o=o,gu=gu,down=dn))
        self.partials={
            'qkv':torch.empty((16,self.layers[0]['qkv']['M']),dtype=torch.float32,device=self.dev),
            'o':torch.empty((16,self.layers[0]['o']['M']),dtype=torch.float32,device=self.dev),
            'gu':torch.empty((16,self.layers[0]['gu']['M']),dtype=torch.float32,device=self.dev),
            'down':torch.empty((32,self.layers[0]['down']['M']),dtype=torch.float32,device=self.dev),
        }
        del ck, mats
        # static buffers
        z=lambda n: torch.zeros(n,dtype=torch.float32,device=self.dev)
        self.h=z(4096); self.hn=z(4096); self.xrot=z(4096); self.xrot12=z(12288)
        self.y_qkv=z(6144); self.y_o=z(4096); self.y_gu=z(24576); self.act=z(12288); self.y_down=z(4096)
        self.attn_out=z(4096)
        self.qbuf=self.y_qkv[:4096]; self.kbuf=self.y_qkv[4096:5120]; self.vbuf=self.y_qkv[5120:6144]
        # per-layer BF16 KV caches
        self.kcache=[torch.zeros((Tmax,8,128),dtype=torch.bfloat16,device=self.dev) for _ in range(36)]
        self.vcache=[torch.zeros((Tmax,8,128),dtype=torch.bfloat16,device=self.dev) for _ in range(36)]
        self.Tmax=Tmax
        self.Nsplits=max(8,(Tmax+63)//64)
        self.part_o=torch.zeros((self.Nsplits,32,128),dtype=torch.float32,device=self.dev)
        self.part_m=torch.full((self.Nsplits,32),-1e30,dtype=torch.float32,device=self.dev)
        self.part_l=torch.zeros((self.Nsplits,32),dtype=torch.float32,device=self.dev)
        self.pos_buf=torch.zeros(1,dtype=torch.int32,device=self.dev)
        self.ids=torch.zeros(1,dtype=torch.int64,device=self.dev)
        self.next_tok=torch.zeros(1,dtype=torch.int64,device=self.dev)
        self.xb=torch.zeros(1,4096,dtype=torch.bfloat16,device=self.dev)
        self.logits_buf=torch.zeros(1,151936,dtype=torch.float32,device=self.dev)
        # load HF weights needed: norms, embed, lm_head
        wm=json.load(open(model_dir/'model.safetensors.index.json'))['weight_map']
        fhs={sh:safe_open(str(model_dir/sh),framework='pt') for sh in sorted(set(wm.values()))}
        def rd(name):
            return fhs[wm[name+'.weight']].get_tensor(name+'.weight')
        ln0=[]; ln1=[]; qn=[]; kn=[]
        for L in range(36):
            ln0.append(rd(f'model.layers.{L}.input_layernorm').float().to(self.dev).contiguous())
            ln1.append(rd(f'model.layers.{L}.post_attention_layernorm').float().to(self.dev).contiguous())
            qn.append(rd(f'model.layers.{L}.self_attn.q_norm').float().to(self.dev).contiguous())
            kn.append(rd(f'model.layers.{L}.self_attn.k_norm').float().to(self.dev).contiguous())
        self.ln0=ln0; self.ln1=ln1; self.qnorm=qn; self.knorm=kn
        self.norm_final=rd('model.norm').float().to(self.dev).contiguous()
        self.embed_w=rd('model.embed_tokens').to(self.dev).contiguous()
        assert self.embed_w.dtype==torch.bfloat16
        # stream lm_head bf16 (CPU) -> per-row symmetric INT8 + fp16 row scale on GPU (lossless; frees 622 MB vs bf16)
        lm_cpu=rd('lm_head')
        V=lm_cpu.shape[0]; H=lm_cpu.shape[1]; assert V==151936 and H==4096
        self.lm_q=torch.empty((V,H),dtype=torch.int8,device=self.dev)
        self.lm_scale=torch.empty(V,dtype=torch.float16,device=self.dev)
        CH=8192
        for r0 in range(0,V,CH):
            r1=min(V,r0+CH)
            f=lm_cpu[r0:r1].to(self.dev).float()
            sc=(f.abs().amax(dim=1)/127.0).clamp_min(1e-12).to(torch.float16)
            q=torch.round(f/sc.float().unsqueeze(1)).clamp_(-127,127).to(torch.int8)
            self.lm_q[r0:r1].copy_(q); self.lm_scale[r0:r1].copy_(sc)
            del f,sc,q
        del lm_cpu
        del fhs
        # rope inv_freq (head_dim=128, theta=1e6)
        self.invfreq=(1.0/(1000000.0**(torch.arange(0,128,2,dtype=torch.float32,device=self.dev)/128.0))).contiguous()
        self.eps=1e-6; self.attn_scale=128.0**-0.5
        self.ext.embed(self.embed_w,self.ids,self.h,4096)
        self.graph=None
    def decode_step(self):
        ext=self.ext
        ext.embed(self.embed_w,self.ids,self.h,4096)
        for L in range(36):
            lay=self.layers[L]
            qkv,o,gu,dn=lay['qkv'],lay['o'],lay['gu'],lay['down']
            ext.norm_prewht(self.h,self.ln0[L],self.din4096,self.xrot,self.eps)
            W,SK,SF=self.cfg['qkv']; ext.colmat(qkv['packed'],qkv['su'],self.xrot,qkv['sv'],qkv['dout'],self.partials['qkv'],qkv['M'],qkv['N'],W,SK,SF,qkv['nsplit1'],qkv['nsplit2'],self.lut)
            ext.epilogue(self.partials['qkv'],qkv['su'],qkv['dout'],self.y_qkv,6144,16)
            ext.qk_rope_kv(self.y_qkv,self.qnorm[L],self.knorm[L],self.invfreq,self.kcache[L],self.vcache[L],self.pos_buf,self.eps)
            ext.attn(self.qbuf,self.kcache[L],self.vcache[L],self.attn_out,self.part_o,self.part_m,self.part_l,self.pos_buf,self.Nsplits,self.attn_scale)
            ext.prewht(self.attn_out,self.din4096,self.xrot)
            W,SK,SF=self.cfg['o']; ext.colmat(o['packed'],o['su'],self.xrot,o['sv'],o['dout'],self.partials['o'],o['M'],o['N'],W,SK,SF,o['nsplit1'],o['nsplit2'],self.lut)
            ext.epilogue_add(self.partials['o'],o['su'],o['dout'],self.h,4096,16)
            ext.norm_prewht(self.h,self.ln1[L],self.din4096,self.xrot,self.eps)
            W,SK,SF=self.cfg['gu']; ext.colmat(gu['packed'],gu['su'],self.xrot,gu['sv'],gu['dout'],self.partials['gu'],gu['M'],gu['N'],W,SK,SF,gu['nsplit1'],gu['nsplit2'],self.lut)
            ext.epilogue(self.partials['gu'],gu['su'],gu['dout'],self.y_gu,24576,16)
            ext.silu_mul(self.y_gu,self.y_gu[12288:],self.act,12288)
            ext.prewht(self.act,self.din12288,self.xrot12)
            W,SK,SF=self.cfg['down']; ext.colmat(dn['packed'],dn['su'],self.xrot12,dn['sv'],dn['dout'],self.partials['down'],dn['M'],dn['N'],W,SK,SF,dn['nsplit1'],dn['nsplit2'],self.lut)
            ext.epilogue_add(self.partials['down'],dn['su'],dn['dout'],self.h,4096,32)
        ext.rmsnorm(self.h,self.norm_final,self.hn,4096,self.eps)
        self.xb.copy_(self.hn)
        ext.lmhead_int8(self.xb,self.lm_q,self.lm_scale,self.logits_buf,151936,4096)
        self.next_tok.copy_(torch.argmax(self.logits_buf,dim=-1))
    def advance_device(self):
        self.ids.copy_(self.next_tok)
        self.pos_buf.add_(1)
    def set_pos(self,p): self.pos_buf.fill_(int(p))
    def set_token(self,t): self.ids.fill_(int(t))
    def resize_cache(self,Tmax):
        Tmax=int(Tmax)
        if Tmax<=self.Tmax: return
        old=self.Tmax
        for L in range(36):
            for arr in (self.kcache,self.vcache):
                nn=torch.zeros((Tmax,8,128),dtype=torch.bfloat16,device=self.dev)
                nn[:old].copy_(arr[L]); arr[L]=nn
        self.Tmax=Tmax
        self.Nsplits=max(8,(Tmax+63)//64)
        self.part_o=torch.zeros((self.Nsplits,32,128),dtype=torch.float32,device=self.dev)
        self.part_m=torch.full((self.Nsplits,32),-1e30,dtype=torch.float32,device=self.dev)
        self.part_l=torch.zeros((self.Nsplits,32),dtype=torch.float32,device=self.dev)
        self.graph=None
    def capture_graph(self,warm=2):
        for _ in range(warm):
            self.decode_step()
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.decode_step()
            self.ids.copy_(self.next_tok)
            self.pos_buf.add_(1)
        torch.cuda.synchronize()
        self.graph=g
        return g
