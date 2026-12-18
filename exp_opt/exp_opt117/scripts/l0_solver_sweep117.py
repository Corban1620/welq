"""exp117 Fix3: L0 routed-expert solver micro-sweep (256 experts), with in-memory smoke
L0 output SQNR/norm-ratio evaluation and optional expert-only override dump for KL."""
from __future__ import annotations
import sys, os, json, time, argparse, gc, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
from welq.quant.moe_quant import quantize_welq_batch
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
from welq.quant.calib import load_dense, down_gdiag, expert_H_gateup_cal, expert_H_down_cal, load_expert_gateup_mmap, load_expert_down_mmap
from qwen4_stream117 import Qwen4StreamModel
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'; HESS = WORK / 'cal512_hess'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
IN_CACHE = EXP115 / 'work/qwen4_smoke_inputs.json'
DEV = 'cuda:0'

def load_base_layer0_experts():
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    out = {}
    for rel in ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']:
        k = f'model.language_model.layers.0.{rel}'
        with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as f:
            out[rel] = f.get_tensor(k)
    return out

def build_smoke_inputs():
    m, convs, df = load_manifest(DEFAULT_MANIFEST, None)
    sel = select_convs(m, convs, smoke=True)
    raw, encoded = load_input_cache(str(IN_CACHE), sel)
    model = Qwen4StreamModel(str(BASE), device=DEV, dtype=torch.bfloat16,
                             compact_engram_dir=str(EXP115 / 'work/engram_compact_smoke115'))
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > 16000 or len(cand) > 8): batches.append(cur); cur = [it]
        else: cur = cand
    if cur: batches.append(cur)
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(BASE / model.weight_map[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=DEV, dtype=torch.bfloat16)
    eos = int(getattr(model.config, 'eos_token_id', 248044)); eos = eos[0] if isinstance(eos, list) else eos
    binfo = []
    with torch.no_grad():
        for batch in batches:
            Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((len(batch), Tmax), eos, dtype=torch.long)
            am = torch.zeros((len(batch), Tmax), dtype=torch.long)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
            ids = ids.to(DEV); am = am.to(DEV); emb = F.embedding(ids, Wemb)
            h = emb.repeat(1, 1, model.config.hc_count).contiguous().to(torch.bfloat16).cpu()
            conv = create_recurrent_attention_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            ple = torch.where(conv.bool(), ids, torch.full_like(ids, eos)) if conv is not None else ids
            comp = create_compression_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            pos = model.rotary_emb(emb, torch.arange(Tmax, device=DEV).view(1, 1, -1).expand(4, len(batch), -1)[1:])
            binfo.append(dict(ids=ids.cpu(), ple=ple.cpu(), conv=conv, comp=comp, pos=pos, am=am.cpu(), h=h, Tmax=Tmax))
            del emb
        del Wemb; gc.collect(); torch.cuda.empty_cache()
    return binfo

def run_layer0(layer, binfo, out_base=None):
    outs = []
    with torch.no_grad():
        for info in binfo:
            h = info['h'].to(DEV); ids = info['ids'].to(DEV)
            o = layer(h, position_embeddings=info['pos'], attention_mask=info['comp'],
                      conv_mask=info['conv'], cache=None, ple_input_ids=info['ple'].to(DEV))
            outs.append(o.to(torch.bfloat16).cpu()); del h, ids, o
    return outs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--p-bal', type=float, default=1.0)
    ap.add_argument('--mult', type=float, default=1.08)
    ap.add_argument('--n-prior', type=float, default=2048.0)
    ap.add_argument('--down-floor-scale', type=float, default=1.0)
    ap.add_argument('--su-modes', default='none,ridge,blend05')
    ap.add_argument('--su-selected', default='ridge')
    ap.add_argument('--rate', type=float, default=2.0)
    ap.add_argument('--L', type=int, default=None)
    ap.add_argument('--spine-dir', default=str(WORK / 'spine117' / 'hybrid_match'))
    ap.add_argument('--out', default=str(RES / 'l0_sweep117.jsonl'))
    ap.add_argument('--save-mode', default=None)
    ap.add_argument('--save-expert-dir', default=None)
    ap.add_argument('--save-all-dir', default=None)
    ap.add_argument('--skip-eval', action='store_true')
    args = ap.parse_args()
    t0 = time.time(); modes = [m.strip() for m in args.su_modes.split(',') if m.strip()]
    dense = load_dense(HESS, 0)
    mmap_g = load_expert_gateup_mmap(HESS, 0)
    mmap_d = load_expert_down_mmap(HESS, 0)
    gdiag = down_gdiag(dense, mmap_d)
    base_ex = load_base_layer0_experts()
    Wgu = base_ex['mlp.experts.gate_up_proj']; Wdn = base_ex['mlp.experts.down_proj']
    codec = Col256Codec(args.rate, args.L, rate_n_lut(args.rate))
    # storage per mode: full [256,1024,2048] gate_up, [256,2048,512] down (bf16 CPU)
    store = {m: dict(gu=torch.empty((256, 1024, 2048), dtype=torch.bfloat16),
                     dn=torch.empty((256, 2048, 512), dtype=torch.bfloat16)) for m in modes}
    total_b = 0; total_wall_q = 0.0; group_recs = []
    for b0 in range(0, 256, 32):
        sub = list(range(b0, b0 + 32)); E = len(sub)
        Hg = expert_H_gateup_cal(dense, mmap_g, sub, n_prior=args.n_prior, p_bal=args.p_bal,
                                 jitter=1e-6, device=DEV).repeat_interleave(2, dim=0).contiguous()
        W64 = torch.stack([Wgu[sub, :512, :], Wgu[sub, 512:, :]], dim=1).reshape(E * 2, 512, 2048).to(torch.float32)
        t1 = time.time()
        r = quantize_welq_batch(W64, Hg, bpw=args.rate, n_lut=rate_n_lut(args.rate), L=args.L, mult=args.mult,
                                codec=codec, blk=2048, blk_out=128, p_bal=1.0,
                                su_mode=args.su_selected, return_su_modes=modes, mode_reencode=True)
        st = r['stats']; assert st['bit_error_max'] == 0.0
        total_b += int(st['stored_bytes']); total_wall_q += time.time() - t1
        for m in modes:
            Wm = r['su_modes'][m]['W']  # float cpu [64,512,2048]
            for i, e in enumerate(sub):
                store[m]['gu'][e, :512, :] = Wm[2*i].to(torch.bfloat16)
                store[m]['gu'][e, 512:, :] = Wm[2*i+1].to(torch.bfloat16)
            del Wm
        group_recs.append(dict(kind='l0_quant_group', tag=args.tag, group='gateup', n_experts=E,
                               rate=args.rate, stored_bytes=int(st['stored_bytes']),
                               rms_mean=float(np.mean(st['rms'])), rms_max=float(max(st['rms'])),
                               wall_s=round(time.time()-t1,2)))
        print(f'{args.tag} gu {b0}-{b0+E} {time.time()-t1:.1f}s', flush=True)
        del Hg, W64, r; gc.collect(); torch.cuda.empty_cache()
    for b0 in range(0, 256, 8):
        sub = list(range(b0, b0 + 8)); E = len(sub)
        Hd = expert_H_down_cal(dense, mmap_d, sub, gdiag, floor_scale=args.down_floor_scale,
                               jitter=2e-5, p_bal=args.p_bal, device=DEV)
        Wd_in = Wdn[sub].to(torch.float32)
        t1 = time.time()
        r = quantize_welq_batch(Wd_in, Hd, bpw=args.rate, n_lut=rate_n_lut(args.rate), L=args.L, mult=args.mult,
                                codec=codec, blk=512, blk_out=128, p_bal=1.0,
                                su_mode=args.su_selected, return_su_modes=modes, mode_reencode=True)
        st = r['stats']; assert st['bit_error_max'] == 0.0
        total_b += int(st['stored_bytes']); total_wall_q += time.time() - t1
        for m in modes:
            Wm = r['su_modes'][m]['W']
            for i, e in enumerate(sub):
                store[m]['dn'][e] = Wm[i].to(torch.bfloat16)
            del Wm
        group_recs.append(dict(kind='l0_quant_group', tag=args.tag, group='down', n_experts=E,
                               rate=args.rate, stored_bytes=int(st['stored_bytes']),
                               rms_mean=float(np.mean(st['rms'])), rms_max=float(max(st['rms'])),
                               wall_s=round(time.time()-t1,2)))
        print(f'{args.tag} dn {b0}-{b0+E} {time.time()-t1:.1f}s', flush=True)
        del Hd, Wd_in, r; gc.collect(); torch.cuda.empty_cache()
    qrec = dict(kind='l0_solver_quant', tag=args.tag, p_bal=args.p_bal, mult=args.mult,
                n_prior=args.n_prior, down_floor_scale=args.down_floor_scale, rate=args.rate,
                L=int(codec.L), n_lut=int(codec.n_lut), expert_bytes=int(total_b),
                bit_error_max=0.0, mode_reencode=True, quant_wall_s=round(total_wall_q,2), wall_s=round(time.time()-t0,1),
                gdiag=round(float(gdiag),4), su_modes=','.join(modes), su_selected=args.su_selected)
    evals = []
    if not args.skip_eval:
        binfo = build_smoke_inputs()
        model_b = Qwen4StreamModel(str(BASE), device=DEV, dtype=torch.bfloat16,
                                   compact_engram_dir=str(EXP115 / 'work/engram_compact_smoke115'))
        layer_b = model_b._make_layer(0)
        base_out = run_layer0(layer_b, binfo)
        del layer_b; gc.collect(); torch.cuda.empty_cache()
        for m in modes:
            model_q = Qwen4StreamModel(str(BASE), device=DEV, dtype=torch.bfloat16,
                                       override_dir=args.spine_dir)
            layer_q = model_q._make_layer(0)
            with torch.no_grad():
                layer_q.mlp.experts.gate_up_proj.copy_(store[m]['gu'].to(DEV))
                layer_q.mlp.experts.down_proj.copy_(store[m]['dn'].to(DEV))
            t1 = time.time()
            q_out = run_layer0(layer_q, binfo)
            et = 0.0; qt = 0.0; sig = 0.0; maxd = 0.0
            for ob, oq, info in zip(base_out, q_out, binfo):
                mask = info['am'].to(torch.bool)[:, :, None]
                bf = ob.float() * mask; qf = oq.float() * mask
                sig += float(bf.square().sum()); qt += float(qf.square().sum())
                et += float((qf - bf).square().sum()); maxd = max(maxd, float((qf - bf).abs().max()))
            sqnr = 10 * math.log10(sig / max(et, 1e-30)); rms = 100 * math.sqrt(et / max(sig, 1e-30))
            ev = dict(kind='l0_variant_eval', tag=args.tag, su_mode=m, p_bal=args.p_bal, mult=args.mult,
                      n_prior=args.n_prior, down_floor_scale=args.down_floor_scale, rate=args.rate,
                      L=int(codec.L), n_lut=int(codec.n_lut),
                      expert_bytes=int(total_b), bit_error_max=0.0,
                      l0_sqnr_db=round(float(sqnr),4), l0_rms_pct=round(float(rms),4),
                      l0_out_norm_ratio=round(math.sqrt(qt / max(sig, 1e-30)),6),
                      l0_max_abs_diff=round(maxd,6), wall_s=round(time.time()-t1,2))
            evals.append(ev); print('EVAL', ev, flush=True)
            del model_q, layer_q, q_out; gc.collect(); torch.cuda.empty_cache()
        del model_b, base_out, binfo; gc.collect(); torch.cuda.empty_cache()
    if args.save_expert_dir and args.save_mode:
        od = Path(args.save_expert_dir); od.mkdir(parents=True, exist_ok=True)
        m = args.save_mode
        save_file({'mlp.experts.gate_up_proj': store[m]['gu'].contiguous(),
                   'mlp.experts.down_proj': store[m]['dn'].contiguous()},
                  str(od / 'layer0.safetensors'))
        print('saved expert override', od, m, flush=True)
    if args.save_all_dir:
        for m in modes:
            od = Path(args.save_all_dir) / m; od.mkdir(parents=True, exist_ok=True)
            save_file({'mlp.experts.gate_up_proj': store[m]['gu'].contiguous(),
                       'mlp.experts.down_proj': store[m]['dn'].contiguous()},
                      str(od / 'layer0.safetensors'))
            print('saved all expert override', od, flush=True)
    out = Path(args.out)
    old = []
    if out.exists():
        old = [json.loads(l) for l in open(out) if l.strip() and json.loads(l).get('tag') != args.tag]
    with open(out, 'w') as f:
        for r in old + [qrec] + evals + group_recs:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('SWEEP DONE', args.tag, round(time.time()-t0,1), flush=True)

if __name__ == '__main__': main()
