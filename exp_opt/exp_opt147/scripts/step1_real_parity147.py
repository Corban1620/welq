"""exp147 Step 1: 16 real-context steps parity INT8 DSpine2-b8 vs clean BF16 reference."""
from __future__ import annotations
import os, sys, json, time, types, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt145/scripts'))
import common147 as C
os.environ.update({k: v for k, v in C.run_env().items() if k != 'PATH'})
import torch, torch.nn.functional as F
DEV = torch.device('cuda:0')


def clone_kw(kw):
    out = {}
    for k, v in kw.items():
        if k in ('qsa_kv_descs', 'sampling_mode', 'anc_embed'):
            continue
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().to('cpu', copy=True)
        elif isinstance(v, dict):
            out[k] = {kk: (vv.detach().to('cpu', copy=True) if isinstance(vv, torch.Tensor) else vv)
                      for kk, vv in v.items()}
        else:
            out[k] = v
    return out


def to_dev(obj, dev=DEV):
    if isinstance(obj, torch.Tensor): return obj.to(dev)
    if isinstance(obj, dict): return {k: to_dev(v, dev) for k, v in obj.items()}
    return obj


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=16)
    ap.add_argument('--out', default=str(C.RES / 'step1_real_parity147.jsonl'))
    args = ap.parse_args()
    from step1_parity_int8 import install_ref_stub, load_target_vocab_bf16
    install_ref_stub()
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
    from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session
    md = resolve_model_dir(None)
    tok = C.load_tok()
    prompt = ("Explain in concise steps how to design a robust message queue consumer in Python, "
              "covering acknowledgement, retries, idempotency and graceful shutdown.")
    ids = [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
    eng = Qwen4Engine(str(C.V127), max_ctx=512, kv_dtype='int4', verbose=False,
                      model_dir=str(md), engram_offload='ram')
    draft = Qwen4DSpine2DraftModel.from_int8(C.DSPINE_INT8, target_engine=None, device=eng.device)
    sess = Qwen4DSpine2Session(eng, draft, spec_mode='dspine2', dspark_thresh=None, verbose=False)
    pending = int(sess.prefill(ids, chunk_size=128, sync=True))
    captured = []; int8_toks = []; int8_logits = []
    orig_prep = sess.adapter.prepare_draft_inputs
    def prep_hook(pending_tok, anc_pos):
        kw = orig_prep(pending_tok, anc_pos)
        captured.append(clone_kw(kw))
        return kw
    sess.adapter.prepare_draft_inputs = prep_hook
    orig_call = sess._draft_call
    def call_hook(kw, **kwargs):
        res = orig_call(kw, **kwargs)
        int8_toks.append([int(x) for x in res[0]])
        int8_logits.append(sess.draft.last_p1_logits.detach().float().cpu().clone())
        return res
    sess._draft_call = call_hook
    t0 = time.time()
    for i in range(args.steps):
        em, rec = sess.step()
        if len(captured) <= i:
            break
    real_steps = len(captured)
    for lid in list(sess.adapter.pool_k):
        pass
    t_capture = time.time() - t0
    # free target engine + int8 draft before loading clean BF16 ref
    del sess, draft, eng, orig_prep, orig_call
    gc.collect(); torch.cuda.empty_cache()
    from safetensors.torch import load_file
    from sglang_dspine.models.qwen4_dspine2 import Qwen4DSpine2DraftModel as RefModel
    cfg_dict = json.loads((C.DSPINE_BF16 / 'config.json').read_text())
    hf = types.SimpleNamespace(**cfg_dict)
    sd_bf = load_file(str(C.DSPINE_BF16 / 'model.safetensors'), device='cpu')
    ref = RefModel(hf).to(DEV); ref.load_weights(sd_bf.items()); del sd_bf
    emb, head = load_target_vocab_bf16()
    ref.bind_target_vocab_and_pack(emb, head, device=DEV, use_fp8=False, max_bs=1)
    torch.cuda.synchronize()
    cos_vals = []; tok_match = 0; total_tok = 0; exact_rows = 0; allr = []; allo = []
    with torch.no_grad():
        for i in range(real_steps):
            kw = to_dev(captured[i]); kw['sampling_mode'] = 'greedy'
            out, _, _ = ref.forward_draft_step(**kw)
            rl = ref.last_p1_logits.float().reshape(-1).cpu()
            ol = int8_logits[i].reshape(-1)
            c = float(F.cosine_similarity(rl, ol, dim=0)); cos_vals.append(c)
            rt = out[0].tolist(); ot = int8_toks[i][:7]
            m = sum(int(a == b) for a, b in zip(rt, ot)); tok_match += m; total_tok += 7
            exact_rows += int(m == 7)
            allr.append(rl); allo.append(ol)
    ar = torch.cat(allr); ao = torch.cat(allo)
    rec = dict(kind='step1_real_parity147', steps=real_steps, capture_s=round(t_capture, 2),
               logit_cos_min=min(cos_vals), logit_cos_mean=sum(cos_vals)/len(cos_vals),
               logit_cos_all=float(F.cosine_similarity(ar, ao, dim=0)),
               token_match=tok_match, token_total=total_tok,
               exact_7tok_rows=int(exact_rows),
               pass_cos=bool(min(cos_vals) >= 0.998),
               pass_argmax=bool(exact_rows >= 15))
    rec['pass_all'] = bool(rec['pass_cos'] and rec['pass_argmax'])
    C.append(Path(args.out), rec)
    print('REAL PARITY147', rec, flush=True)
    if not rec['pass_all']: raise SystemExit(1)

if __name__ == '__main__':
    main()
