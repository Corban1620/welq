"""exp158 Stage3 KL guard: accept/reject Stage3 block-scale candidates on held-out
calibration-val KL strictly improving (otherwise leave checkpoint untouched and restore).

Evaluates full-model pre-final hidden on clean-cal val windows (5 sources x window27
first256 = 1,280 tokens; 1,275 next-token positions) for the base checkpoint, applies
candidate su/scale updates to layer safetensors (hardlink backup), re-evaluates, and
keeps candidate files only if val KL vs exact BF16 teacher strictly improves; else
restores the exact original layer files via atomic rename."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common158 as C
from safetensors.torch import load_file, save_file
from welq.models.nemochonk import (NemoChonkTextConfig, rms_norm, wide_read, decoder_layer_forward)
from welq.quant.nemochonk_packed import (read_layer_file, decode_layer_state, tensor_nbytes,
                                         decode_int8_packed)

DEV = torch.device('cuda:0')


def load_teacher_pre():
    z = np.load(C.TEACHER / 'cal_val_pre.npy', mmap_mode='r')
    a = np.array(z, dtype=np.uint16).reshape(len(C.SOURCES), C.STAGE3_VA_SEG, C.HIDDEN)
    t = torch.from_numpy(a.view(np.int16)).view(torch.bfloat16).contiguous()
    tc = json.load(open(C.TEACHER / 'manifest158.json'))
    assert tc['cal_val_pre_shape'] == [len(C.SOURCES) * C.STAGE3_VA_SEG, C.HIDDEN]
    return t[:, :C.STAGE3_VA_SEG - 1].to(DEV)


def load_teacher_norm_head():
    from safetensors import safe_open
    with safe_open(str(C.TEACHER / 'lm_head_bf16.safetensors'), framework='pt', device='cpu') as f:
        head = f.get_tensor('lm_head.weight').to(DEV, dtype=torch.float32).contiguous()
        keys = set(f.keys())
        if 'norm.weight' in keys:
            norm = f.get_tensor('norm.weight').to(DEV, dtype=torch.bfloat16).contiguous()
        else:
            norm = None
    return norm, head


@torch.no_grad()
def propagate_prefinal(ckpt: Path, cfg, val_ids: torch.Tensor):
    emb = load_file(str(ckpt / 'embed_tokens.safetensors'))['embed_tokens.weight'].to(DEV, dtype=torch.bfloat16)
    idx = val_ids.to(DEV)
    x = F.embedding(idx, emb).to(torch.bfloat16)  # [S,T,H]
    x = x.unsqueeze(2).expand(x.shape[0], x.shape[1], 3, x.shape[2]).contiguous()
    del emb
    for L in range(C.N_LAYERS):
        raw, dense, exp, info = read_layer_file(ckpt / f'layer_{L:02d}.safetensors')
        w = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=C.N_EXPERTS, decode_experts=True)
        spec = cfg.layer_specs[L]
        x = decoder_layer_forward(x, w, cfg, spec).to(torch.bfloat16).contiguous()
        del w, raw, dense, exp, info
        torch.cuda.empty_cache()
    fin = load_file(str(ckpt / 'final.safetensors'))
    read_logit = fin['wide_residual_readout.read_logit'].to(DEV, dtype=torch.bfloat16).contiguous()
    norm = fin['norm.weight'].to(DEV, dtype=torch.bfloat16).contiguous()
    pre = wide_read(x, read_logit)  # BF16 [S,T,H]
    del x, read_logit, fin
    return pre[:, :pre.shape[1] - 1].contiguous(), norm


@torch.no_grad()
def eval_kl(ckpt, pre_student, norm_student, teacher_pre, teacher_norm, teacher_head, cfg, chunk=64):
    lm = load_file(str(ckpt / 'lm_head.safetensors'))
    q = lm['lm_head.weight']; sc = lm['lm_head.scales']
    w_q = decode_int8_packed(q, sc, out_device='cpu').to(DEV, dtype=torch.float32).contiguous()
    del lm, q, sc
    W_t = teacher_head.to(DEV, dtype=torch.float32)
    if teacher_norm is None:
        fin = load_file(str(ckpt / 'final.safetensors'))
        teacher_norm = fin['norm.weight'].to(DEV, dtype=torch.bfloat16)
        del fin
    # normalize both hidden matrices exactly as model semantics (BF16 input + norm BF16 -> BF16)
    n = pre_student.shape[0] * pre_student.shape[1]
    hs = rms_norm(pre_student.reshape(-1, C.HIDDEN), norm_student, cfg.rms_norm_eps)
    ht = rms_norm(teacher_pre.reshape(-1, C.HIDDEN), teacher_norm, cfg.rms_norm_eps)
    assert hs.shape[0] == ht.shape[0] == n, (hs.shape, ht.shape)
    tot = 0.0; cnt = 0; t0 = time.time()
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        xs = hs[a:b].float(); xt = ht[a:b].float()
        ls = F.linear(xs, w_q).float(); lt = F.linear(xt, W_t).float()
        lpt = torch.log_softmax(lt, dim=-1); lps = torch.log_softmax(ls, dim=-1)
        kl = (lpt.exp() * (lpt - lps)).sum(-1)
        tot += float(kl.sum().item()); cnt += b - a
        del xs, xt, ls, lt, lpt, lps, kl
        if ((a // chunk) % 4) == 0:
            print(f'[klguard] kl chunk {b}/{n} wall={time.time()-t0:.1f}s', flush=True)
    del w_q, W_t, hs, ht
    torch.cuda.empty_cache()
    return tot / max(1, cnt), cnt


def flatten_layer(raw, dense, exp):
    out = {}
    for rel, t in raw.items(): out[f'raw::{rel}'] = t.contiguous().cpu()
    for rel, e in dense.items():
        kind = e['kind']
        if kind == 'welq':
            for f in ('packed', 'su', 'sv', 'Delta'): out[f'dense::{rel}::{f}'] = e[f].contiguous().cpu()
        elif kind == 'int8':
            out[f'dense::{rel}::q'] = e['q'].contiguous().cpu(); out[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        elif kind == 'int6':
            out[f'dense::{rel}::payload'] = e['payload'].contiguous().cpu(); out[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        else: raise ValueError(kind)
    for d in ('w1', 'w2'):
        for rs, grp in exp[d].items():
            for f in ('packed', 'su', 'sv', 'Delta'):
                out[f'experts::{d}::{rs}::{f}'] = grp[f].contiguous().cpu()
    return out


def apply_candidates(ckpt: Path, cand: dict):
    """Apply candidate su/scale updates atomically, keeping .bak hardlinks of originals.
    Returns list of (path, bak_path) actually modified."""
    applied = []
    for Ls, cl in sorted(cand['layers'].items(), key=lambda x: int(x[0])):
        L = int(Ls)
        p = ckpt / f'layer_{L:02d}.safetensors'
        bak = p.with_name(p.name + '.stage3bak')
        if bak.exists(): bak.unlink()
        os.link(p, bak)
        raw, dense, exp, info = read_layer_file(p)
        for rel, upd in cl.get('dense', {}).items():
            e = dense[rel]; field = upd['field']; new_t = upd['tensor']
            old = e[field]
            assert tuple(old.shape) == tuple(new_t.shape), (L, rel, old.shape, new_t.shape)
            e[field] = new_t.to(dtype=old.dtype).contiguous().clone()
        for d, br in cl.get('exp', {}).items():
            for rs, new_su in br.items():
                grp = exp[d][rs]
                assert tuple(grp['su'].shape) == tuple(new_su.shape), (L, d, rs, grp['su'].shape, new_su.shape)
                grp['su'] = new_su.to(dtype=grp['su'].dtype).contiguous().clone()
        tensors = flatten_layer(raw, dense, exp)
        assert sum(tensor_nbytes(t) for t in tensors.values()) == int(info['stored_bytes'])
        tmp = p.with_name(p.name + '.tmp')
        save_file(tensors, str(tmp), metadata={'welq_format': 'nemochonk_layer146',
                                               'layer': str(L), 'info': json.dumps(info, sort_keys=True)})
        os.replace(tmp, p)
        applied.append((p, bak))
        del raw, dense, exp, info, tensors
    return applied


def restore(applied):
    for p, bak in applied:
        if bak.exists():
            os.replace(bak, p)


def commit(applied):
    for p, bak in applied:
        if bak.exists(): bak.unlink()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    args = ap.parse_args()
    tier = args.tier; tag = C.TAG[tier]; ckpt = C.CKPT[tier]
    t0 = time.time()
    cpath = C.WORK / f'stage3_candidates158_{tag}.pt'
    cand = torch.load(str(cpath), map_location='cpu', weights_only=False)
    out = C.RES / f'step3_scales_klguard_{tag}.jsonl'; out.unlink(missing_ok=True)
    cfg = NemoChonkTextConfig.from_json(ckpt / 'config.json')
    cal = C.load_cal()
    val_ids = torch.from_numpy(cal[:, C.VAL_WIN, :C.STAGE3_VA_SEG].astype(np.int64))
    teacher_pre = load_teacher_pre()
    teacher_norm, teacher_head = load_teacher_norm_head()
    if teacher_norm is None:
        fin = load_file(str(ckpt / 'final.safetensors'))
        teacher_norm = fin['norm.weight'].to(DEV, dtype=torch.bfloat16).contiguous(); del fin
    print(f'[klguard:{tier}] base propagation candidate_layers={len(cand["layers"])}', flush=True)
    base_pre, norm_student = propagate_prefinal(ckpt, cfg, val_ids)
    base_kl, ntok = eval_kl(ckpt, base_pre, norm_student, teacher_pre, teacher_norm, teacher_head, cfg)
    print(f'[klguard:{tier}] BASE val KL {base_kl:.8f} tokens={ntok} wall={time.time()-t0:.1f}s', flush=True)
    del base_pre
    torch.cuda.empty_cache()
    applied = apply_candidates(ckpt, cand)
    print(f'[klguard:{tier}] applied layers={len(applied)}; evaluating candidate...', flush=True)
    cand_pre, norm_cand = propagate_prefinal(ckpt, cfg, val_ids)
    cand_kl, ntok2 = eval_kl(ckpt, cand_pre, norm_cand, teacher_pre, teacher_norm, teacher_head, cfg)
    print(f'[klguard:{tier}] CAND val KL {cand_kl:.8f} (base {base_kl:.8f})', flush=True)
    accepted = bool(cand_kl < base_kl)
    if accepted:
        commit(applied)
    else:
        restore(applied)
    # verify no .bak left
    leftovers = [str(p) for p in ckpt.glob('layer_*.stage3bak')]
    assert not leftovers, leftovers
    rec = dict(kind='block_scale_klguard158', tier=tier,
               candidate_layers=len(cand['layers']),
               layers_modified=len(applied),
               base_val_kl=float(base_kl), cand_val_kl=float(cand_kl),
               val_kl_reduction_pct=float(100.0 * (1.0 - cand_kl / max(base_kl, 1e-30))),
               accepted=bool(accepted), val_tokens=int(ntok), val_window=C.VAL_WIN,
               val_seg=C.STAGE3_VA_SEG, candidate_file=str(cpath),
               candidate_sha256=C.sha256_file(cpath),
               gate='keep Stage3 scales iff held-out cal-val KL strictly improves else restore untouched',
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('[klguard158] DONE', json.dumps({k: rec[k] for k in (
        'tier','accepted','base_val_kl','cand_val_kl','val_kl_reduction_pct','layers_modified','wall_s')}, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
