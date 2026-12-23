"""exp149 Step 3: full Mia-11 eval of Mia v3 3.0bpw EXL3 via q4_35b ExLlamaV3 runtime,
with sparse>2051 KL and median support for same-harness comparison."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import numpy as np
import torch
import common149 as C
from eval_packed_149 import new_acc, accumulate_item, finalize_acc
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST

MIA30 = C.WORK / 'mia_v3_30bpw'
REPO = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
IN_FULL = C.Q4_INPUTS_FULL


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['smoke', 'full'], default='full')
    ap.add_argument('--model-label', default='mia_v3_30bpw')
    ap.add_argument('--model', default=str(MIA30))
    ap.add_argument('--out', default=str(C.RES / 'step3_eval_mia30_149.jsonl'))
    ap.add_argument('--cache-size', type=int, default=256)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists(): out.unlink()
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = select_convs(m, convs, smoke=(args.split == 'smoke'))
    raw_in, encoded = load_input_cache(str(C.Q4_INPUTS_FULL), sel)
    if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
    import exllamav3
    from exllamav3 import model_init
    import argparse as _argparse
    parser = _argparse.ArgumentParser(); model_init.add_args(parser, cache=True)
    a = parser.parse_args(['-m', str(args.model), '-cs', str(args.cache_size), '-nw'])
    t0 = time.time()
    res = model_init.init(a, quiet=True, progress=False, device=torch.device('cuda:0'))
    model, config, cache, ex_tok = res[:4]
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    import eval_packed118 as E
    acc = new_acc(E.DOMAINS)
    lm = model.modules[model.logit_layer_idx]
    orig_lm_forward = lm.forward
    try:
        for idx, it in enumerate(encoded):
            cid = it['conv']['id']; ids = it['ids']; tpos = it['tpos']
            inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
            captured = {}
            def capture_lm(x, params, out_dtype=None):
                captured['x'] = x.detach()
                return x.new_empty((*x.shape[:-1], 1), dtype=torch.float16)
            lm.forward = capture_lm
            try:
                with torch.inference_mode():
                    dummy_out = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
            finally:
                lm.forward = orig_lm_forward
            del dummy_out
            hidden = captured.pop('x')
            idx_t = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=hidden.device)
            lp_chunks = []
            CH = 128
            for a0 in range(0, len(idx_t), CH):
                ic = idx_t[a0:a0 + CH]
                h_sel = hidden[:, ic, :].contiguous() if hidden.dim() == 3 else hidden[ic, :].contiguous()
                with torch.inference_mode():
                    lg = orig_lm_forward(h_sel, {})
                if lg.dim() == 3: lg = lg[0]
                lp_c = torch.log_softmax(lg.float(), dim=-1).to(torch.float16).cpu().numpy()
                lp_chunks.append(lp_c)
                del ic, h_sel, lg, lp_c
            lp = np.concatenate(lp_chunks, axis=0) if lp_chunks else np.zeros((0, 248320), dtype=np.float16)
            del hidden, idx_t, inp, lp_chunks
            accumulate_item(acc, it, lp, C.TCACHE_FULL)
            del lp
            gc.collect(); torch.cuda.empty_cache()
            if idx % 10 == 0 or idx == len(encoded) - 1:
                print('MIA149', idx + 1, '/', len(encoded), cid, it['conv']['domain'],
                      'nt', len(tpos), '%.0fs' % (time.time() - t0), flush=True)
    finally:
        peak = torch.cuda.max_memory_allocated() / 2**30
        try: model.unload()
        except Exception: pass
        gc.collect(); torch.cuda.empty_cache()
    pd, ov = finalize_acc(acc, E.DOMAINS)
    rec = dict(kind='model_run149', model=args.model_label, model_path=str(args.model),
               model_format='exllamav3_v3_30bpw', zero_pickle_runtime=False, mode=args.split,
               n_conversations=len(sel), manifest=str(DEFAULT_MANIFEST),
               manifest_sha256=hashlib.sha256(Path(DEFAULT_MANIFEST).read_bytes()).hexdigest(),
               data_sha256=m['data_sha256'], teacher_cache=str(C.TCACHE_FULL), is_teacher=False,
               per_domain=pd, overall=ov, wall_s=round(time.time() - t0, 1),
               peak_vram_gib=round(float(peak), 3), load_s=round(load_s, 2),
               input_cache=str(IN_FULL), canonical_assistant_tokens=sum(x['canonical_tokens'] for x in encoded),
               backend='exllamav3-q4_35b-v3-30bpw', sparse_rule='tpos > 2051')
    C.append(out, rec)
    print('MIA149 DONE', json.dumps(ov, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
