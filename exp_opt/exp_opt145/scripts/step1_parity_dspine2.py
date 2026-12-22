"""exp145 Step 1: packed 4.0-bpw DSpine2 production model vs clean Tencent/DSpine
reference (BF16 weights, same BF16 target vocab), 16 decode steps."""
from __future__ import annotations
import os, sys, json, time, ast, types, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
from exp_opt.exp_opt145.scripts.common145 import (RES, WORK, DSPINE_REF, DSPINE_BF16, DSPINE_PACKED,
                                                   V127, append)
import torch
import torch.nn.functional as F

DEV = torch.device('cuda:0')


def _install_ref_stub():
    if 'sglang' in sys.modules:
        return
    m = types.ModuleType('sglang'); ms = types.ModuleType('sglang.srt')
    ml = types.ModuleType('sglang.srt.layers')
    mlp = types.ModuleType('sglang.srt.layers.logits_processor')
    class LPO: pass
    mlp.LogitsProcessorOutput = LPO
    sys.modules.update({'sglang': m, 'sglang.srt': ms, 'sglang.srt.layers': ml,
                        'sglang.srt.layers.logits_processor': mlp})
    sys.path.insert(0, str(DSPINE_REF))


def load_target_vocab_bf16():
    """Real v127 target BF16 embedding + INT6-decoded BF16 lm_head (shared by both models)."""
    import numpy as np
    ck = V127
    emb_mm = np.memmap(str(ck / 'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
    emb = torch.from_numpy(np.asarray(emb_mm).copy()).view(torch.bfloat16).to(DEV).contiguous()
    del emb_mm
    meta = json.load(open(ck / 'lm_head_meta.json'))
    V, N = int(meta['rows']), int(meta['cols'])
    p = Path(meta['file']) if Path(meta['file']).exists() else (ck / 'lm_head_int6.bin')
    raw = np.memmap(str(p), dtype=np.uint8, mode='r')
    pb = int(meta['payload_bytes']); so = int(meta['scales_offset'])
    payload = torch.from_numpy(np.asarray(raw[:pb]).reshape(V, N * 6 // 8).copy())
    scales = torch.from_numpy(np.asarray(raw[so:so + V * 2]).copy()).view(torch.float16).reshape(V)
    del raw
    W = torch.empty((V, N), dtype=torch.bfloat16, device=DEV)
    ch = 8192
    for a in range(0, V, ch):
        b = min(V, a + ch); r = b - a
        g = payload[a:b].reshape(r, N // 4, 3).to(torch.int16)
        b0, b1, b2 = g[:, :, 0], g[:, :, 1], g[:, :, 2]
        c0 = b0 & 63
        c1 = ((b0 >> 6) & 3) | ((b1 & 15) << 2)
        c2 = ((b1 >> 4) & 15) | ((b2 & 3) << 4)
        c3 = (b2 >> 2) & 63
        q = torch.stack((c0, c1, c2, c3), dim=-1).reshape(r, N).to(torch.int16) - 32
        sf = scales[a:b].float().clamp_min(1e-30)[:, None]
        deq = (q.float() * sf).to(torch.bfloat16).to(DEV)
        if meta.get('had2048') or meta.get('transform') == 'had2048':
            from welq.engine.dspine2_packed import _fwht_rows
            deq = _fwht_rows(deq.float()).to(torch.bfloat16)
        W[a:b] = deq
    return emb, W


def make_state(seed, cb=1):
    g = torch.Generator(device=DEV).manual_seed(int(seed))
    def rn(shape, dt=torch.bfloat16, scale=0.02):
        return (torch.randn(shape, device=DEV, generator=g, dtype=torch.float32) * scale).to(dt)
    kp = {lid: rn((512, 2, 256), scale=0.2) for lid in (23, 27, 31, 35, 39)}
    vp = {lid: rn((512, 2, 256), scale=0.2) for lid in (23, 27, 31, 35, 39)}
    gp = {gl: rn((4, 32, 128, 128), torch.float32, 0.02) for gl in (34, 38)}
    sel = {lid: torch.randint(0, 512, (cb, 2048), device=DEV, generator=g, dtype=torch.int32)
           for lid in (23, 27, 31, 35, 39)}
    cnt = {lid: torch.full((cb,), 128, device=DEV, dtype=torch.int32) for lid in (23, 27, 31, 35, 39)}
    for lid in sel:
        sel[lid][:, 128:] = -1
    ms = torch.arange(cb, device=DEV, dtype=torch.int32)
    bx = {gl: rn((cb, 3, 2048), scale=0.2) for gl in (34, 38)}
    bv = torch.ones((cb, 3), device=DEV, dtype=torch.bool)
    return dict(
        anc_tok=torch.randint(0, 248320, (cb,), device=DEV, generator=g, dtype=torch.int64),
        anc_pos=torch.randint(128, 4096, (cb,), device=DEV, generator=g, dtype=torch.int64),
        valid_prev=torch.ones((cb,), device=DEV, dtype=torch.bool),
        h_prev=rn((cb, 2048), scale=0.2), aux_prev=rn((cb, 5, 2048), scale=0.2),
        qsa_k_pools=kp, qsa_v_pools=vp, qsa_sel_slots=sel, qsa_sel_cnts=cnt,
        gdn_ssm_pools=gp, gdn_mamba_slots=ms, gdn_bnd_x=bx, gdn_bnd_valid=bv,
        sampling_mode='greedy')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--cb', type=int, default=1)
    args = ap.parse_args()
    _install_ref_stub()
    from sglang_dspine.models.qwen4_dspine2 import Qwen4DSpine2DraftModel as RefModel
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel as OurModel
    cfg_dict = json.loads((WORK / 'dspine2_bf16' / 'config.json').read_text())
    hf = types.SimpleNamespace(**cfg_dict)
    torch.manual_seed(7)
    t0 = time.time()
    from welq.engine.dspine2_packed import load_dspine2_packed
    _meta_dec, sd = load_dspine2_packed(DSPINE_PACKED, device=DEV)
    ref = RefModel(hf).to(DEV)
    ref.load_weights(sd.items())
    our = OurModel.from_packed(DSPINE_PACKED, target_engine=None, device=DEV)
    del sd
    ref_load_s = time.time() - t0
    our_load_s = 0.0
    t1 = time.time()
    t2 = time.time()
    emb, head = load_target_vocab_bf16()
    vocab_load_s = time.time() - t2
    ref.bind_target_vocab_and_pack(emb, head, device=DEV, use_fp8=False, max_bs=args.cb)
    our.bind_target_vocab_and_pack(emb, head, device=DEV, use_fp8=False, max_bs=args.cb)
    torch.cuda.synchronize()
    print(f'[parity] loaded ref={ref_load_s:.1f}s packed={our_load_s:.1f}s vocab={vocab_load_s:.1f}s', flush=True)
    cos_vals = []; exact_rows = 0; total_rows = 0; max_tok_diff = 0
    all_ref = []; all_our = []
    with torch.no_grad():
        for step in range(args.steps):
            kw = make_state(1000 + step, cb=args.cb)
            r_out, _, _ = ref.forward_draft_step(**kw)
            o_out, _, _ = our.forward_draft_step(**kw)
            rl = ref.last_p1_logits.float().reshape(-1)
            ol = our.last_p1_logits.float().reshape(-1)
            c = float(F.cosine_similarity(rl, ol, dim=0).item())
            cos_vals.append(c)
            eq = (r_out == o_out).all(dim=1).cpu().tolist()
            exact_rows += sum(bool(x) for x in eq); total_rows += len(eq)
            if not all(eq):
                max_tok_diff = max(max_tok_diff, int((r_out != o_out).sum().item()))
            all_ref.append(rl.cpu()); all_our.append(ol.cpu())
            if step == 0 or step == args.steps - 1:
                print(f'[parity] step {step} cos={c:.7f} row_eq={eq} r={r_out[0,:5].tolist()} o={o_out[0,:5].tolist()}', flush=True)
    allr = torch.cat(all_ref); allo = torch.cat(all_our)
    cos_all = float(F.cosine_similarity(allr, allo, dim=0).item())
    rec = dict(kind='step1_parity_dspine2', steps=args.steps, cb=args.cb,
               logit_cos_min=min(cos_vals), logit_cos_mean=sum(cos_vals)/len(cos_vals),
               logit_cos_all=cos_all, exact_7tok_rows=int(exact_rows), total_rows=int(total_rows),
               pass_argmax=bool(exact_rows >= (args.steps - 1) if args.cb == 1 else exact_rows >= total_rows - 1),
               pass_cos=bool(min(cos_vals) >= 0.999), max_tok_diff=max_tok_diff,
               ref_load_s=round(ref_load_s, 2), packed_load_s=round(our_load_s, 2),
               vocab_load_s=round(vocab_load_s, 2),
               packed_artifact_dir=str(DSPINE_PACKED))
    rec['pass_all'] = bool(rec['pass_argmax'] and rec['pass_cos'])
    print(json.dumps(rec, sort_keys=True), flush=True)
    append(RES / 'step1_parity.jsonl', rec)


if __name__ == '__main__':
    main()
