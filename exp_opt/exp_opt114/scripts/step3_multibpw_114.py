"""exp114 Step3: modular welq.quant multi-BPW quality proof on 6 Qwen3-8B modules.

Uses v113 locked recipe (p schedule, mult schedule, su_mode=ridge, gammas P4a)
with the native welq multi-BPW V2-Col256 codec, TriMix cal256 teacher grams,
and evaluation-only H_WT2/H_C4/H_OOD3 grams for SQNR deltas vs Stock EXL3 2.0.
"""
import sys,os,json,time,argparse,gc,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import torch
from welq.quant.codec import Col256Codec
from welq.quant.solver import quantize_col256_module, resolve_v113_recipe, get_w, sq_full_bulk, top8_of, SRC
from welq.codebooks.col256 import cfg
EXP=ROOT/'exp_opt/exp_opt114'; RES=EXP/'results'; WORK=EXP/'work'
EXL3HF=ROOT/'exp_opt'/'exp_opt89'/'work'/'model_exl3_hf'
MODS={
 'L0.q':   ('model.layers.0.self_attn.q_proj','attn0','attn',0,'q'),
 'L1.q':   ('model.layers.1.self_attn.q_proj','attn1','attn',1,'q'),
 'L1.gate':('model.layers.1.mlp.gate_proj','mlp1','mlp',1,'gate'),
 'L1.down':('model.layers.1.mlp.down_proj','down1','down',1,'down'),
 'L21.v':  ('model.layers.21.self_attn.v_proj','attn21','attn',21,'v'),
 'L35.down':('model.layers.35.mlp.down_proj','down35','down',35,'down'),
}
ORDER=['L0.q','L1.q','L1.gate','L1.down','L21.v','L35.down']

def locked_nlut():
    for l in open(RES/'step1_114.jsonl'):
        r=json.loads(l)
        if r.get('kind')=='lut_lock': return int(r['locked_entries'])
    raise RuntimeError('run step1 first for locked LUT')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--modes',default='base')  # base,mult or base,mult
    ap.add_argument('--bpws',default='2.0,2.5,3.0,4.0')
    ap.add_argument('--out',default='step3_114.jsonl')
    ap.add_argument('--modules',default=None)
    args=ap.parse_args()
    bpws=[float(x) for x in args.bpws.split(',')]
    modes=args.modes.split(',')
    mods=args.modules.split(',') if args.modules else ORDER
    n_lut=locked_nlut()
    recipe=json.load(open(ROOT/'exp_opt'/'exp_opt113'/'work'/'lock_recipe113.json'))
    outpath=RES/args.out
    done=set()
    if outpath.exists():
        for l in open(outpath):
            r=json.loads(l)
            if 'module' in r and 'bpw' in r: done.add((r['module'],round(float(r['bpw']),1),r.get('run','base')))
    lf=open(outpath,'a')
    def log(rec):
        lf.write(json.dumps(rec,sort_keys=True)+'\n'); lf.flush(); print(rec,flush=True)
    # evaluation-only grams and EXL3 references
    ev={t:torch.load(str(ROOT/f'exp_opt/exp_opt90/work/grams90/eval{t}.pt'),weights_only=False) if t in ('WT2','C4') else torch.load(str(ROOT/'exp_opt/exp_opt91/work/grams91/evalOOD3.pt'),weights_only=False) for t in ('WT2','C4','OOD3')}
    tops={}; exl={}; whf_cache={}; gram_cache={}
    def metrics(Whf,W,key,gk):
        out={}
        if key not in exl:
            Wx=get_w(EXL3HF,key).float(); exl[key]={}
            for tag,H in ev.items():
                if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
                exl[key][tag]=sq_full_bulk(Whf,Wx,H[gk],tops[(gk,tag)])[0]
            del Wx; gc.collect()
        for tag,H in ev.items():
            if (gk,tag) not in tops: tops[(gk,tag)]=top8_of(H[gk])
            wf=sq_full_bulk(Whf,W,H[gk],tops[(gk,tag)])[0]
            out[f'sqnr_{tag}']=round(wf,3); out[f'delta_{tag}']=round(wf-exl[key][tag],3)
        out['mean3']=round((out['delta_WT2']+out['delta_C4']+out['delta_OOD3'])/3,4)
        return out
    t00=time.time()
    for bpw in bpws:
        codec=Col256Codec(bpw,None,n_lut)
        c=codec.c
        for mod in mods:
            key,gk,fam,L,type_=MODS[mod]
            if key not in whf_cache: whf_cache[key]=get_w(SRC,key).float()
            Whf=whf_cache[key]
            if L not in gram_cache: gram_cache[L]=torch.load(str(ROOT/f'exp_opt/exp_opt92/work/grams92/full/L{L}.pt'),weights_only=False)
            Hraw=gram_cache[L][fam]
            p_base,mult_base,su_base=resolve_v113_recipe(recipe,L,type_)
            runs=[]
            if 'base' in modes:
                runs.append(('base',1.0,p_base,mult_base,su_base))
            if 'mult' in modes:
                # mult tightening check at higher bpw: multiply the recipe mult by scale factors
                for lab,fac in [('tight04',0.04),('tight08',0.08)]:
                    runs.append((lab,1.0,p_base,max(0.80,mult_base-fac),su_base))
            for run,fac_dummy,p,mult,su_mode in runs:
                if (mod,round(bpw,1),run) in done:
                    print('skip done',mod,bpw,run,flush=True); continue
                t0=time.time()
                r=quantize_col256_module(key,Hraw,bpw=bpw,n_lut=n_lut,p_bal=p,mult=mult,su_mode=su_mode,codec=codec)
                st=r['stats']; assert st['bit_error']==0.0 and st['k']==c['k'] and st['L']==c['L'] and st['n_lut']==n_lut
                m=metrics(Whf,r['W'].float(),key,gk)
                rec=dict(kind='step3',module=mod,key=key,gk=gk,fam=fam,type=type_,bpw=bpw,run=run,
                    k=c['k'],L_state=c['L'],n_lut=n_lut,lut_kb=n_lut*2/1024.0,bits_per_step=c['bits_per_step'],
                    p_bal=p,mult=mult,su_mode=su_mode,su_mode_effective=st['su_mode_effective'],su_fallback=st['su_fallback'],
                    Delta_star=st['Delta_star'],damp_star=st['damp_star'],rms=st['rms'],maxd=st['maxd'],
                    bit_error=st['bit_error'],iter0_s=st['iter0_s'],bcd_sec=st['bcd_sec'],pack_s=st['pack_s'],
                    solve_s=st['solve_s'],wall_s=round(time.time()-t0,1),refit_accept=st['refit_accept'],
                    exl3_sqnr={t:round(float(exl[key][t]),3) for t in ('WT2','C4','OOD3')},**m)
                log(rec)
                del r; gc.collect(); torch.cuda.empty_cache()
                print('DONE',mod,bpw,run,'sqnr',rec['sqnr_WT2'],rec['sqnr_C4'],rec['sqnr_OOD3'],'mean3',rec['mean3'],'rms',rec['rms'],'%.0fs'%(time.time()-t00),flush=True)
        del codec; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    print('STEP3 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
