"""exp147 Step 1: INT8 zero-pickle DSpine2 vs clean BF16 source over 16 real steps."""
from __future__ import annotations
import os, sys, json, time, types, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
import common147 as C
import torch, torch.nn.functional as F
DEV = torch.device('cuda:0')


def install_ref_stub():
    if 'sglang' in sys.modules:
        return
    m = types.ModuleType('sglang'); ms = types.ModuleType('sglang.srt')
    ml = types.ModuleType('sglang.srt.layers')
    mlp = types.ModuleType('sglang.srt.layers.logits_processor')
    class LPO: pass
    mlp.LogitsProcessorOutput = LPO
    sys.modules.update({'sglang': m, 'sglang.srt': ms, 'sglang.srt.layers': ml,
                        'sglang.srt.layers.logits_processor': mlp})
    sys.path.insert(0, str(C.DSPINE_REF))


def load_target_vocab_bf16():
    import numpy as np
    ck = C.V127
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
        deq = (q.float() * sf).to(torch.bfloat16)
        if meta.get('had2048') or meta.get('transform') == 'had2048':
            from welq.engine.dspine2_packed import _fwht_rows
            deq = _fwht_rows(deq.float()).to(torch.bfloat16)
        W[a:b] = deq.to(DEV)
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
    for lid in sel: sel[lid][:, 128:] = -1
    ms = torch.arange(cb, device=DEV, dtype=torch.int32)
    bx = {gl: rn((cb, 3, 2048), scale=0.2) for gl in (34, 38)}
    bv = torch.ones((cb, 3), device=DEV, dtype=torch.bool)
    return dict(anc_tok=torch.randint(0, 248320, (cb,), device=DEV, generator=g, dtype=torch.int64),
                anc_pos=torch.randint(128, 4096, (cb,), device=DEV, generator=g, dtype=torch.int64),
                valid_prev=torch.ones((cb,), device=DEV, dtype=torch.bool),
                h_prev=rn((cb, 2048), scale=0.2), aux_prev=rn((cb, 5, 2048), scale=0.2),
                qsa_k_pools=kp, qsa_v_pools=vp, qsa_sel_slots=sel, qsa_sel_cnts=cnt,
                gdn_ssm_pools=gp, gdn_mamba_slots=ms, gdn_bnd_x=bx, gdn_bnd_valid=bv,
                sampling_mode='greedy')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--out', default=str(C.RES / 'step1_parity_int8.jsonl'))
    args = ap.parse_args()
    install_ref_stub()
    from sglang_dspine.models.qwen4_dspine2 import Qwen4DSpine2DraftModel as RefModel
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel as OurModel
    from safetensors.torch import load_file
    cfg_dict = json.loads((C.DSPINE_BF16 / 'config.json').read_text())
    hf = types.SimpleNamespace(**cfg_dict)
    t0 = time.time()
    sd_bf = load_file(str(C.DSPINE_BF16 / 'model.safetensors'), device='cpu')
    ref = RefModel(hf).to(DEV)
    ref.load_weights(sd_bf.items())
    del sd_bf
    ref_load_s = time.time() - t0
    t1 = time.time()
    our = OurModel.from_int8(C.DSPINE_INT8, target_engine=None, device=DEV)
    our_load_s = time.time() - t1
    t2 = time.time(); emb, head = load_target_vocab_bf16(); vocab_s = time.time() - t2
    ref.bind_target_vocab_and_pack(emb, head, device=DEV, use_fp8=False, max_bs=1)
    our.bind_target_vocab_and_pack(emb, head, device=DEV, use_fp8=False, max_bs=1)
    torch.cuda.synchronize()
    # count runtime weight types
    from welq.engine.dspine2_packed import Int8LinearWeight
    from welq.engine.dspine2_kernels import FP8LinearWeight
    n_i8 = n_bf = 0
    def walk(o):
        nonlocal n_i8, n_bf
        if isinstance(o, Int8LinearWeight): n_i8 += 1
        elif isinstance(o, FP8LinearWeight): n_bf += 1
        elif isinstance(o, dict):
            for v in o.values(): walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o: walk(v)
    for attr in ('aux_down','mtp_eh','si_down','ctx_proj','tail_w_gu','tail_down','tail_w_qkv','tail_pfx_o','innov_down','innov_up','layers_pack','qsp_hops'):
        walk(getattr(our, attr, None))
    cos_vals = []; exact_rows = 0; max_tok_diff = 0; allr = []; allo = []
    with torch.no_grad():
        for step in range(args.steps):
            kw = make_state(1000 + step, cb=1)
            r_out, _, _ = ref.forward_draft_step(**kw)
            o_out, _, _ = our.forward_draft_step(**kw)
            rl = ref.last_p1_logits.float().reshape(-1)
            ol = our.last_p1_logits.float().reshape(-1)
            c = float(F.cosine_similarity(rl, ol, dim=0).item())
            cos_vals.append(c)
            eq = bool((r_out == o_out).all().item())
            exact_rows += int(eq)
            if not eq: max_tok_diff = max(max_tok_diff, int((r_out != o_out).sum().item()))
            allr.append(rl.cpu()); allo.append(ol.cpu())
            print(f'[parity147] step {step} cos={c:.7f} eq={eq} ref={r_out[0].tolist()} our={o_out[0].tolist()}', flush=True)
    ar = torch.cat(allr); ao = torch.cat(allo)
    cos_all = float(F.cosine_similarity(ar, ao, dim=0).item())
    rec = dict(kind='step1_parity_int8', steps=args.steps, cb=1,
               logit_cos_min=min(cos_vals), logit_cos_mean=sum(cos_vals)/len(cos_vals),
               logit_cos_all=cos_all, exact_7tok_rows=exact_rows, total_rows=args.steps,
               pass_cos=bool(min(cos_vals) >= 0.998),
               pass_argmax=bool(exact_rows >= args.steps - 1),
               max_tok_diff=max_tok_diff, ref_load_s=round(ref_load_s,2),
               int8_load_s=round(our_load_s,2), vocab_load_s=round(vocab_s,2),
               n_int8_linears=n_i8, n_bf16_linears=n_bf,
               artifact_dir=str(C.DSPINE_INT8))
    rec['pass_all'] = bool(rec['pass_cos'] and rec['pass_argmax'])
    C.append(Path(args.out), rec)
    print('PARITY143', rec, flush=True)
    if not rec['pass_all']: raise SystemExit(1)

if __name__ == '__main__':
    main()
