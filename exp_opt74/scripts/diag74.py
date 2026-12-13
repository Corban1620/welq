"""exp74 Stage 1: 10-module diagnostic of bcd_v74_packed with hard pack-reload parity gate.
Metrics strictly on W_unpacked. Checkpointed: work/grams74.pt, results/diag74.jsonl."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt71/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, profile_exl3 as P41
from diag73 import build_windows, get_w, sq_metrics, SRC, DEV
from packed74 import iter0_packed, decode_engine, bcd_v74_packed
from fastbcd66 import build_balanced_ivf
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt74/work'); RES=Path('../exp_opt74/results'); V73=Path('../exp_opt73/work/model_v73')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
MODULES=['model.layers.0.self_attn.q_proj','model.layers.0.self_attn.k_proj',
 'model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj','model.layers.1.mlp.gate_proj',
 'model.layers.2.mlp.gate_proj','model.layers.3.mlp.gate_proj',
 'model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj','model.layers.35.mlp.down_proj']
REFIT_SET={'model.layers.0.self_attn.k_proj','model.layers.1.self_attn.k_proj','model.layers.1.self_attn.q_proj'}

def capture_keys(keys,cal,evl):
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); m.eval()
    grams={k:{'cal':None,'evl':None} for k in keys}; phase=['cal']
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=(x.float().T@x.float()).cpu()
            grams[k][phase[0]]=g if grams[k][phase[0]] is None else grams[k][phase[0]]+g
        return hook
    hs=[]
    for name,mod in m.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    assert len(hs)==len(keys),(len(hs),keys)
    for w in cal:
        with torch.inference_mode(): m.model(input_ids=w.to(DEV),use_cache=False)
    phase[0]='evl'
    for w in evl:
        with torch.inference_mode(): m.model(input_ids=w.to(DEV),use_cache=False)
    for h in hs: h.remove()
    del m; gc.collect(); torch.cuda.empty_cache()
    out={}
    for k in keys:
        Hc=(grams[k]['cal']/(len(cal)*1024)); He=(grams[k]['evl']/(len(evl)*1024))
        out[k]=dict(Hcal=((Hc+Hc.T)/2).float(),Heval=((He+He.T)/2).float())
    return out

def pack16(pk,idx=None,su2=None,sv2=None):
    return dict(idx=(pk['idx'] if idx is None else idx).to(torch.uint16),
                su2=(pk['su2'] if su2 is None else su2).half().float(),
                sv2=(pk['sv2'] if sv2 is None else sv2).half().float(),
                Dc=(None if pk['Dc'] is None else pk['Dc'].half().float()),
                din=pk['din'],dout=pk['dout'])

def run_variant(tag,Wt,Whf,Hc,He,C,ivf,pk0,refit_after=-1):
    idx1,su2f,sv2f,trig,sec=bcd_v74_packed(Wt,Hc,C,ivf,pk0,refit_after_pass=refit_after)
    Cf=C.float()
    W_bcd=decode_engine(idx1,Cf,su2f,sv2f,pk0['Dc'],pk0['din'],pk0['dout']).cpu()
    pk16=pack16(pk0,idx=idx1,su2=su2f,sv2=sv2f)
    W_unp=decode_engine(pk16['idx'].long(),Cf,pk16['su2'],pk16['sv2'],pk16['Dc'],pk16['din'],pk16['dout']).cpu()
    parity=float((W_unp-W_bcd).abs().max())
    Whf_=Whf
    m=dict(cal=sq_metrics(Whf_,W_unp.T.contiguous(),Hc),evl=sq_metrics(Whf_,W_unp.T.contiguous(),He))
    torch.save(dict(idx=pk16['idx'],su2=pk16['su2'].half(),sv2=pk16['sv2'].half(),
                    Dc=(None if pk16['Dc'] is None else pk16['Dc'].half()),
                    din=pk0['din'].to(torch.int8),dout=pk0['dout'].to(torch.int8)),str(WORK/f'packed_{tag}.pt'))
    return dict(trig=trig,bcd_sec=sec,parity_maxd=parity,metrics=m)

def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    only=os.environ.get('ONLY','')
    mods=[k for k in MODULES if only in k] if only else MODULES
    grams={}
    g73=WORK/'grams73_src.pt'
    src73=Path('../exp_opt73/work/grams73.pt')
    if src73.exists():
        g=torch.load(str(src73),weights_only=False)
        for k in mods:
            if k in g: grams[k]=dict(Hcal=g[k]['Hcal'],Heval=g[k]['Heval'])
    g74f=WORK/'grams74.pt'
    if g74f.exists():
        g=torch.load(str(g74f),weights_only=False)
        for k in mods:
            if k in g: grams.setdefault(k,g[k])
    missing=[k for k in mods if k not in grams]
    if missing:
        cal,evl=build_windows()
        by_layer={}
        for k in missing: by_layer.setdefault(k.split('.')[2],[]).append(k)
        for lay,keys in by_layer.items():
            t=time.time(); out=capture_keys(keys,cal,evl); grams.update(out)
            torch.save(grams,str(g74f)); print('captured layer',lay,keys,'%.0fs'%(time.time()-t),flush=True)
    C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,1024,72)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    lf=open(RES/'diag74.jsonl','a')
    done=set()
    if (RES/'diag74.jsonl').exists():
        done={json.loads(l)['key'] for l in open(RES/'diag74.jsonl')}
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in mods:
            if key in done: print('skip done',key,flush=True); continue
            t0=time.time()
            Hc=grams[key]['Hcal']; He=grams[key]['Heval']
            Whf=get_w(SRC,key).float(); Wt=Whf.T.contiguous()
            W0,pk0,info=iter0_packed(Wt,Hc,C,base.get(key,9e9))
            pk0_16=pack16(pk0)
            W_i0=decode_engine(pk0_16['idx'].long(),C.float(),pk0_16['su2'],pk0_16['sv2'],pk0_16['Dc'],pk0['din'],pk0['dout']).cpu()
            rec=dict(key=key,iter0_info=info,iter0_packed_vs_dense_maxd=float((W_i0-W0).abs().max()),
                     iter0_unpacked=dict(cal=sq_metrics(Whf,W_i0.T.contiguous(),Hc),evl=sq_metrics(Whf,W_i0.T.contiguous(),He)))
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            rec['bcd_frozen']=run_variant(tag+'_frozen',Wt,Whf,Hc,He,C,ivf,pk0,refit_after=-1)
            if key in REFIT_SET:
                rec['bcd_refit1']=run_variant(tag+'_refit1',Wt,Whf,Hc,He,C,ivf,pk0,refit_after=0)
            Wimp=get_w(V73,key).float(); Wex=P41.dequant(fx,key).T.contiguous().float()
            rec['imprint73']=dict(cal=sq_metrics(Whf,Wimp,Hc),evl=sq_metrics(Whf,Wimp,He))
            rec['exl3']=dict(cal=sq_metrics(Whf,Wex,Hc),evl=sq_metrics(Whf,Wex,He))
            rec['total_sec']=round(time.time()-t0,1)
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'iter0evl',rec['iter0_unpacked']['evl']['sqnr'],'bcd evl',rec['bcd_frozen']['metrics']['evl'],
                  'parity',rec['bcd_frozen']['parity_maxd'],'sec_bcd',rec['bcd_frozen']['bcd_sec'],
                  'exl3evl',rec['exl3']['evl']['sqnr'],'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('DIAG74 DONE %.0fs'%(time.time()-t00),flush=True)

if __name__=='__main__': main()
