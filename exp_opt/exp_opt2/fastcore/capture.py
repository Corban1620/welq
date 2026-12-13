"""fastcore.capture: WMMA (bf16 matmul -> fp32 accumulate) gram capture, single-pass hooks."""
import sys,os,time,gc,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
DEV='cuda:0'
def _run_hooks(model,mods,batches,specs):
    grams={}
    def mk(gk):
        def hook(mod,inp,out):
            x=inp[0].detach().reshape(-1,inp[0].shape[-1]).to(torch.bfloat16)
            g=(x.T@x).float().cpu()
            grams[gk]=g if gk not in grams else grams[gk]+g
        return hook
    hs=[mods[name].register_forward_hook(mk(gk)) for gk,name in specs]
    for b in batches:
        with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
    for h in hs: h.remove()
    return grams
def capture_attn_o_mlp(model,batches,layers=range(36)):
    """One pass: attn (q hook), o, mlp (gate hook) grams for all layers. Returns {layer: {attn,o,mlp}} normalized later by caller ntok."""
    mods=dict(model.named_modules())
    specs=[]
    for L in layers:
        specs.append((f'attn{L}',f'model.layers.{L}.self_attn.q_proj'))
        specs.append((f'o{L}',f'model.layers.{L}.self_attn.o_proj'))
        specs.append((f'mlp{L}',f'model.layers.{L}.mlp.gate_proj'))
    g=_run_hooks(model,mods,batches,specs)
    out={}
    for L in layers:
        out[L]={pre:g[f'{pre}{L}'] for pre in ('attn','o','mlp')}
    return out
def capture_down_grouped(model,batches,group=6,layers=range(36)):
    """Down grams in groups of `group` layers (GPU-friendly), bf16-WMMA + fp32 CPU accumulate."""
    mods=dict(model.named_modules())
    out={}
    for g0 in range(min(layers),max(layers)+1,group):
        specs=[(f'down{L}',f'model.layers.{L}.mlp.down_proj') for L in range(g0,min(g0+group,max(layers)+1))]
        g=_run_hooks(model,mods,batches,specs)
        for L in range(g0,min(g0+group,max(layers)+1)):
            out[L]=g[f'down{L}']
        del g; gc.collect(); torch.cuda.empty_cache()
    return out
def batches_of(windows,batch=4):
    return [torch.cat(windows[i:i+batch],dim=0) for i in range(0,len(windows),batch)]
