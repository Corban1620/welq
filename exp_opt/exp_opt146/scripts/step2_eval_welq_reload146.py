"""exp146 Step 2B: reload packed WELQ checkpoint from zero-pickle safetensors and evaluate vs teacher."""
from __future__ import annotations
import os, sys, json, time, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common146 as C
from safetensors.torch import load_file
from welq.models.nemochonk import NemoChonkTextConfig, rms_norm, wide_read, decoder_layer_forward
from welq.quant.nemochonk_packed import read_layer_file, decode_layer_state, decode_int6_packed

DEV = torch.device('cuda:0')

@torch.no_grad()
def main():
    t_all = time.time()
    cfg = NemoChonkTextConfig.from_json(C.CKPT / 'config.json')
    _, convs = C.load_eval(); wt2_man, wt2_npz = C.load_wt2(); wt2_tokens = wt2_npz['tokens']
    emb = load_file(str(C.CKPT / 'embed_tokens.safetensors'))['embed_tokens.weight'].to(DEV)
    # local SeqStore (eval + wt2 only)
    eval_t = []
    for c in convs:
        ids = torch.tensor(c['ids'], dtype=torch.long)
        x = F.embedding(ids.to(DEV), emb).to(torch.bfloat16)
        eval_t.append(x.unsqueeze(1).expand(len(c['ids']), cfg.wide_residual_num_streams, cfg.hidden_size).contiguous().cpu())
    wt2_t = []
    for wi in range(16):
        ids = torch.tensor(wt2_tokens[wi], dtype=torch.long)
        x = F.embedding(ids.to(DEV), emb).to(torch.bfloat16)
        wt2_t.append(x.unsqueeze(1).expand(len(ids), cfg.wide_residual_num_streams, cfg.hidden_size).contiguous().cpu())
    del emb; torch.cuda.empty_cache()
    order = sorted(range(len(eval_t)), key=lambda i: (-eval_t[i].shape[0], i))
    def blocks():
        for gi in range(0, len(order), 8):
            idxs = order[gi:gi+8]; lens = [int(eval_t[i].shape[0]) for i in idxs]; Tmax = max(lens)
            buf = torch.zeros((len(idxs), Tmax, 3, cfg.hidden_size), dtype=torch.bfloat16)
            for j,i in enumerate(idxs): buf[j,:lens[j]] = eval_t[i]
            g = buf.to(DEV)
            yield ('eval', gi, g), (lambda new, idxs=idxs, lens=lens: [eval_t.__setitem__(i, new[j,:lens[j]].to('cpu',dtype=torch.bfloat16).contiguous()) for j,i in enumerate(idxs)])
        for a in range(0, len(wt2_t), 16):
            b = min(len(wt2_t), a+16)
            g = torch.stack(wt2_t[a:b], dim=0).to(DEV)
            def wr(new,a=a,b=b):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j in range(b-a): wt2_t[a+j] = nc[j]
            yield ('wt2', a, g), wr
    for L in range(40):
        tL = time.time()
        raw, dense, exp, info = read_layer_file(C.CKPT / f'layer_{L:02d}.safetensors')
        w = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=512, decode_experts=True)
        spec = cfg.layer_specs[L]
        for (kind, idx, g), wr in blocks():
            out = decoder_layer_forward(g, w, cfg, spec); wr(out); del g, out
        del w, raw, dense, exp, info; torch.cuda.empty_cache()
        print(f'[welq_reload] L{L:02d} wall {time.time()-tL:.1f}s total {time.time()-t_all:.1f}s', flush=True)
    fin = load_file(str(C.CKPT / 'final.safetensors'))
    read_logit = fin['wide_residual_readout.read_logit'].to(DEV, dtype=torch.bfloat16)
    norm_w = fin['norm.weight'].to(DEV, dtype=torch.bfloat16)
    lm = load_file(str(C.CKPT / 'lm_head.safetensors'))
    lm_bf16 = decode_int6_packed(lm['lm_head.payload'], lm['lm_head.scales'], out_device='cpu')
    lm_f32 = lm_bf16.to(DEV, dtype=torch.float32); del lm_bf16, lm
    V = C.VOCAB; acc = {}; all_kl = []
    def add_stat(dom, kl_list, nll_t, nll_q, top1, n):
        d = acc.setdefault(dom, dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl=[]))
        d['tokens'] += n; d['kl_sum'] += float(sum(kl_list)); d['nll_t'] += float(nll_t); d['nll_q'] += float(nll_q)
        d['top1'] += int(top1); d['kl'].extend(kl_list)
    def final_hidden(stream):
        T=stream.shape[0]; outs=[]
        for a in range(0,T,4096):
            x=stream[a:a+4096].unsqueeze(0).to(DEV)
            h=rms_norm(wide_read(x,read_logit),norm_w,cfg.rms_norm_eps); outs.append(h[0].to('cpu',dtype=torch.bfloat16))
        return torch.cat(outs,0).contiguous()
    ev_dir = Path('/dev/shm/exp146_teacher_eval'); wt_dir = Path('/tmp/exp146_teacher_wt2')
    for ci,c in enumerate(convs):
        h = final_hidden(eval_t[ci]); tpos=[int(p) for p in c['tpos']]; idx=torch.tensor([p-1 for p in tpos],dtype=torch.long)
        ids=torch.tensor(c['ids'],dtype=torch.long); tgt=ids.index_select(0,torch.tensor(tpos,dtype=torch.long)); ntok=len(tpos)
        tl_mm=np.load(str(ev_dir/f'{c["id"]}.npy'),mmap_mode='r')
        for a in range(0,ntok,128):
            b=min(ntok,a+128); xq=h.index_select(0,idx[a:b]).to(DEV)
            ql=torch.log_softmax(F.linear(xq.float(),lm_f32).float(),dim=-1).cpu()
            tl=torch.from_numpy(np.asarray(tl_mm[a:b],dtype=np.float32))
            per=(torch.exp(tl)*(tl-ql)).sum(-1)
            add_stat(c['domain'],per.tolist(),float(-tl.gather(1,tgt[a:b,None]).sum()),float(-ql.gather(1,tgt[a:b,None]).sum()),int((ql.argmax(-1)==tl.argmax(-1)).sum()),b-a)
            all_kl.extend(per.tolist()); del xq,ql,tl,per; torch.cuda.empty_cache()
        eval_t[ci]=None
    per_domain=[]
    for dom,d in acc.items():
        n=d['tokens']; per_domain.append(dict(domain=dom,tokens=n,mean_kl=d['kl_sum']/n,median_kl=float(np.median(d['kl'])),top1_pct=100.0*d['top1']/n,bf16_ppl=math.exp(d['nll_t']/n),quant_ppl=math.exp(d['nll_q']/n),delta_ppl_pct=100.0*(math.exp(d['nll_q']/n)/math.exp(d['nll_t']/n)-1.0)))
    tot=sum(d['tokens'] for d in acc.values()); nt=sum(d['nll_t'] for d in acc.values()); nq=sum(d['nll_q'] for d in acc.values()); top1=sum(d['top1'] for d in acc.values())
    overall=dict(tokens=tot,mean_kl=sum(d['kl_sum'] for d in acc.values())/tot,median_kl=float(np.median(all_kl)),top1_pct=100.0*top1/tot,bf16_ppl=math.exp(nt/tot),quant_ppl=math.exp(nq/tot),delta_ppl_pct=100.0*(math.exp(nq/tot)/math.exp(nt/tot)-1.0))
    wt_kl=[]; wt_nt=wt_nq=0.0; wt_top=0; wt_tok=0
    for wi in range(16):
        h=final_hidden(wt2_t[wi]); tpos=list(range(1,1024)); idx=torch.tensor([p-1 for p in tpos],dtype=torch.long); tgt=torch.tensor(wt2_tokens[wi,tpos],dtype=torch.long)
        tl_mm=np.load(str(wt_dir/f'wt2_{wi:02d}.npy'),mmap_mode='r')
        for a in range(0,len(tpos),128):
            b=min(len(tpos),a+128); xq=h.index_select(0,idx[a:b]).to(DEV)
            ql=torch.log_softmax(F.linear(xq.float(),lm_f32).float(),dim=-1).cpu()
            tl=torch.from_numpy(np.asarray(tl_mm[a:b],dtype=np.float32)); per=(torch.exp(tl)*(tl-ql)).sum(-1)
            wt_kl.extend(per.tolist()); wt_nt+=float(-tl.gather(1,tgt[a:b,None]).sum()); wt_nq+=float(-ql.gather(1,tgt[a:b,None]).sum()); wt_top+=int((ql.argmax(-1)==tl.argmax(-1)).sum()); wt_tok+=b-a
            del xq,ql,tl,per; torch.cuda.empty_cache()
        wt2_t[wi]=None
    wt_overall=dict(windows=16,scored_tokens=wt_tok,mean_kl=float(sum(wt_kl)/wt_tok),median_kl=float(np.median(wt_kl)),top1_pct=100.0*wt_top/wt_tok,bf16_ppl=math.exp(wt_nt/wt_tok),quant_ppl=math.exp(wt_nq/wt_tok),delta_ppl_pct=100.0*(math.exp(wt_nq/wt_tok)/math.exp(wt_nt/wt_tok)-1.0))
    rec=dict(kind='eval_welq_reload146',model_label='welq_v146_reload',per_domain=per_domain,overall=overall,wt2=wt_overall,wall_s=round(time.time()-t_all,1))
    C.append(C.RES/'step2_eval_welq_reload146.jsonl',rec)
    print('WELQ RELOAD DONE', json.dumps(dict(overall=overall,wt2=wt_overall),sort_keys=True), flush=True)

if __name__=='__main__': main()
