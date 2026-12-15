"""exp111 Step3 throughput: full-model Qwen3-8B B=1 packed HIP-Graph vs eager decode at ctx=128 and ctx=2048 + component breakdown + VRAM."""
import sys,os,json,time,statistics,torch,argparse
sys.path[:0]=['../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
RES=Path('../exp_opt111/results')
def heat():
    a=torch.randn(2048,2048,device='cuda:0'); b=torch.randn(2048,2048,device='cuda:0'); c=torch.empty(2048,2048,device='cuda:0')
    for _ in range(30): torch.mm(a,b,out=c)
    torch.cuda.synchronize()
    del a,b,c
def time_graph(fn,n=10):
    torch.cuda.synchronize()
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); e.synchronize()
    return s.elapsed_time(e)/n
def capture(step_fn,warm=2):
    for _ in range(warm): step_fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): step_fn()
    torch.cuda.synchronize()
    return g
def main():
    from transformers import AutoTokenizer
    from welq_engine import WelqEngine
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1')),use_fast=False) if False else None
    from diag73 import SRC
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    torch.cuda.reset_peak_memory_stats()
    t_init=time.time(); eng=WelqEngine(); torch.cuda.synchronize()
    init_s=time.time()-t_init
    init_vram=torch.cuda.max_memory_allocated()/1e9
    lf=open(RES/'engine111.jsonl','a')
    def log(rec):
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    log(dict(kind='init',load_s=round(init_s,2),vram_after_load_gb=round(init_vram,3)))
    log(dict(kind='bf16_ref',locked_bf16_ms_per_tok=24.26,measured_bf16_linear_floor_ms=22.39,note='BF16 Qwen3-8B ~16.4 GB weights; measured standalone fused BF16 linear floor from exp110; full BF16 model does not co-reside with packed engine on 16GB card'))
    text=("The quick brown fox jumps over the lazy dog. In a distant land, engineers build efficient inference engines. ")*80
    base_ids=tok.encode(text,add_special_tokens=False)
    assert len(base_ids)>0
    base_ids=(base_ids*(2048//len(base_ids)+2))
    for ctx in (128,2048):
        prompt=base_ids[:ctx]
        # prefilling via captured advance-graph (capture once per process: do capture once)
        if eng.graph is None:
            eng.capture_graph(warm=2)
        g=eng.graph
        # prefill ctx tokens: reset pos=0, ids=prompt[0]; replay ctx times (each replay processes one position and advances)
        eng.set_pos(0); eng.set_token(prompt[0])
        torch.cuda.synchronize()
        t_p=time.time()
        for _ in range(ctx): g.replay()
        torch.cuda.synchronize()
        prefill_s=time.time()-t_p
        # snapshot cache+state for eager run
        ksnap=[x.clone() for x in eng.kcache]; vsnap=[x.clone() for x in eng.vcache]; ids_snap=eng.ids.clone(); pos_snap=int(eng.pos_buf.item())
        assert pos_snap==ctx
        heat()
        # --- graph benchmark ---
        torch.cuda.synchronize(); s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(128): g.replay()
        e.record(); e.synchronize()
        ms_graph=s.elapsed_time(e)/128.0
        pos_after_graph=int(eng.pos_buf.item())
        log(dict(kind='bench',ctx=ctx,mode='graph',ms_per_tok=round(ms_graph,3),tok_s=round(1000.0/ms_graph,1),n_tokens=128,prefill_s=round(prefill_s,2),pos_after=pos_after_graph))
        # restore state for eager benchmark
        for _L in range(36): eng.kcache[_L].copy_(ksnap[_L]); eng.vcache[_L].copy_(vsnap[_L])
        eng.ids.copy_(ids_snap); eng.pos_buf.fill_(ctx)
        heat()
        torch.cuda.synchronize(); s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(128):
            eng.decode_step(); eng.advance_device()
        e.record(); e.synchronize()
        ms_eager=s.elapsed_time(e)/128.0
        log(dict(kind='bench',ctx=ctx,mode='eager',ms_per_tok=round(ms_eager,3),tok_s=round(1000.0/ms_eager,1),n_tokens=128))
        del ksnap,vsnap; torch.cuda.empty_cache()
    # ---- component breakdown (captured subgraphs, ctx=128 and 2048 attention) ----
    ext=eng.ext
    def linear_step():
        for L in range(36):
            lay=eng.layers[L]; qkv,o,gu,dn=lay['qkv'],lay['o'],lay['gu'],lay['down']
            ext.norm_prewht(eng.h,eng.ln0[L],eng.din4096,eng.xrot,eng.eps)
            W,SK,SF=eng.cfg['qkv']; ext.colmat(qkv['packed'],qkv['su'],eng.xrot,qkv['sv'],qkv['dout'],eng.partials['qkv'],qkv['M'],qkv['N'],W,SK,SF,qkv['nsplit1'],qkv['nsplit2'],eng.lut)
            ext.epilogue(eng.partials['qkv'],qkv['su'],qkv['dout'],eng.y_qkv,6144,16)
            ext.prewht(eng.attn_out,eng.din4096,eng.xrot)
            W,SK,SF=eng.cfg['o']; ext.colmat(o['packed'],o['su'],eng.xrot,o['sv'],o['dout'],eng.partials['o'],o['M'],o['N'],W,SK,SF,o['nsplit1'],o['nsplit2'],eng.lut)
            ext.epilogue_add(eng.partials['o'],o['su'],o['dout'],eng.h,4096,16)
            ext.norm_prewht(eng.h,eng.ln1[L],eng.din4096,eng.xrot,eng.eps)
            W,SK,SF=eng.cfg['gu']; ext.colmat(gu['packed'],gu['su'],eng.xrot,gu['sv'],gu['dout'],eng.partials['gu'],gu['M'],gu['N'],W,SK,SF,gu['nsplit1'],gu['nsplit2'],eng.lut)
            ext.epilogue(eng.partials['gu'],gu['su'],gu['dout'],eng.y_gu,24576,16)
            ext.prewht(eng.act,eng.din12288,eng.xrot12)
            W,SK,SF=eng.cfg['down']; ext.colmat(dn['packed'],dn['su'],eng.xrot12,dn['sv'],dn['dout'],eng.partials['down'],dn['M'],dn['N'],W,SK,SF,dn['nsplit1'],dn['nsplit2'],eng.lut)
            ext.epilogue_add(eng.partials['down'],dn['su'],dn['dout'],eng.h,4096,32)
    def attn_step():
        for L in range(36): ext.attn(eng.qbuf,eng.kcache[L],eng.vcache[L],eng.attn_out,eng.pos_buf,eng.attn_scale)
    def norms_step():
        for L in range(36):
            ext.qk_rope_kv(eng.y_qkv,eng.qnorm[L],eng.knorm[L],eng.invfreq,eng.kcache[L],eng.vcache[L],eng.pos_buf,eng.eps)
            ext.silu_mul(eng.y_gu,eng.y_gu[12288:],eng.act,12288)
    def lmhead_step():
        torch.mm(eng.xb,eng.lm_t,out=eng.logits_buf); eng.next_tok.copy_(torch.argmax(eng.logits_buf,dim=-1))
    def embed_step():
        ext.embed(eng.embed_w,eng.ids,eng.h,4096)
    for ctx in (128,2048):
        eng.set_pos(ctx)
        heat()
        comps={}
        env_gl={}
        for name,fn,nrep in [('linear',linear_step,20),('attn',attn_step,20),('norms_rope_silu',norms_step,20),('lm_head',lmhead_step,50),('embed',embed_step,100)]:
            gg=capture(fn,warm=2)
            torch.cuda.synchronize(); s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(nrep): gg.replay()
            e.record(); e.synchronize()
            ms=s.elapsed_time(e)/nrep
            comps[name]=ms
            log(dict(kind='component',ctx=ctx,comp=name,ms_per_tok=round(ms,3)))
            del gg; torch.cuda.empty_cache()
        log(dict(kind='component_summary',ctx=ctx,components=comps))
    peak=torch.cuda.max_memory_allocated()/1e9
    log(dict(kind='vram',peak_alloc_gb=round(peak,3),init_after_load_gb=round(init_vram,3),
             note='vs BF16 Qwen3-8B ~16.4 GB weights; locked BF16 linear floor 24.26 ms/tok, measured standalone fused BF16 linear 22.39 ms/tok (exp110)'))
    lf.close()
    print('BENCH_ENGINE111 DONE',flush=True)
if __name__=='__main__': main()
