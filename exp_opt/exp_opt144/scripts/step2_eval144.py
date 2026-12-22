"""exp144 Step 2: evaluate quantized Qwen3-4B checkpoints on frozen 4-domain suite."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common144 as C
from welq.quant.quantizer import (decode_matrix_tensors, decode_head)
from welq.io.checkpoint import load_struct_safetensors
from welq.quant.config import MATRIX_NAMES


def load_quantized_model(ckpt: Path, snap: Path):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(snap), torch_dtype=torch.bfloat16,
                                                 attn_implementation='sdpa', device_map='cuda:0')
    model.eval()
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    with torch.no_grad():
        model.model.embed_tokens.weight.data.copy_(nl['embed_tokens'].to('cuda:0', dtype=torch.bfloat16))
        model.model.norm.weight.data.copy_(nl['final_norm'].to('cuda:0', dtype=torch.bfloat16))
    del nl
    cfg = json.load(open(ckpt / 'welq_config.json'))
    n_layers = int(cfg['config']['num_hidden_layers'])
    for L in range(n_layers):
        obj = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        meta = obj['meta']['matrix_meta']
        lay = model.model.layers[L]
        mods = {'q_proj': lay.self_attn.q_proj, 'k_proj': lay.self_attn.k_proj,
                'v_proj': lay.self_attn.v_proj, 'o_proj': lay.self_attn.o_proj,
                'gate_proj': lay.mlp.gate_proj, 'up_proj': lay.mlp.up_proj,
                'down_proj': lay.mlp.down_proj}
        with torch.no_grad():
            for k in ('input_layernorm', 'post_attention_layernorm'):
                getattr(lay, k).weight.data.copy_(obj['norms'][k].to('cuda:0', dtype=torch.bfloat16))
            lay.self_attn.q_norm.weight.data.copy_(obj['norms']['q_norm'].to('cuda:0', dtype=torch.bfloat16))
            lay.self_attn.k_norm.weight.data.copy_(obj['norms']['k_norm'].to('cuda:0', dtype=torch.bfloat16))
            for name in MATRIX_NAMES:
                W = decode_matrix_tensors(obj['matrices'][name], meta[name], 'cuda:0',
                                          out_dtype=torch.bfloat16)
                mods[name].weight.data.copy_(W)
                del W
        del obj
        gc.collect(); torch.cuda.empty_cache()
        print(f'[eval144] loaded layer {L+1}/{n_layers}', flush=True)
    head = load_struct_safetensors(ckpt / 'lm_head.safetensors')
    W_head = decode_head(head, 'cuda:0', out_dtype=torch.bfloat16)
    with torch.no_grad():
        model.lm_head.weight = torch.nn.Parameter(W_head.contiguous(), requires_grad=False)
    del head
    gc.collect(); torch.cuda.empty_cache()
    return model, cfg


@torch.no_grad()
def evaluate(ckpt: Path, label: str, snap: Path, out_path: Path):
    t0 = time.time()
    ev_man = json.load(open(C.EVAL / 'manifest144.json'))
    epath = C.EVAL / ev_man['suite_file']
    assert C.sha256_file(epath) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(epath) if l.strip()]
    tman = json.load(open(C.TEACHER / 'CACHE_MANIFEST.json'))
    assert tman['eval_suite_sha256'] == ev_man['suite_sha256']
    tc_sha = tman.get('tail_logprobs_sha256')
    model, qcfg = load_quantized_model(ckpt, snap)
    domains = sorted({c['domain'] for c in convs})
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl_list=[]) for d in domains}
    for i, c in enumerate(convs):
        ids = torch.tensor([c['ids']], dtype=torch.long, device='cuda:0')
        out = model(input_ids=ids, use_cache=False)
        logits = out.logits[0].float()  # [L,V]
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device='cuda:0')
        qsel = logits.index_select(0, idx)
        t_np = np.load(C.TEACHER / f'{c["id"]}.npy', mmap_mode='r')
        assert t_np.shape[0] == len(tpos)
        tgt = torch.tensor([c['ids'][p] for p in tpos], dtype=torch.long, device='cuda:0')
        d = acc[c['domain']]
        CH = 256
        for a in range(0, len(tpos), CH):
            b = min(len(tpos), a + CH)
            ql = torch.log_softmax(qsel[a:b], -1)
            tl = torch.from_numpy(np.asarray(t_np[a:b])).to('cuda:0', dtype=torch.float32)
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl)
            per_kl = (tp * (tl - ql)).sum(-1)
            tt = tgt[a:b]
            d['tokens'] += b - a
            d['kl_sum'] += float(per_kl.sum().item())
            d['kl_list'].extend([float(v) for v in per_kl.cpu().tolist()])
            d['nll_t'] += float(-tl.gather(1, tt.unsqueeze(1)).sum().item())
            d['nll_q'] += float(-ql.gather(1, tt.unsqueeze(1)).sum().item())
            d['top1'] += int((ql.argmax(-1) == tl.argmax(-1)).sum().item())
            del ql, tl, tp, per_kl
        del out, logits, qsel, ids
        gc.collect(); torch.cuda.empty_cache()
        if i % 5 == 0 or i == len(convs) - 1:
            print(f'[eval144] {label} conv {i+1}/{len(convs)} wall {time.time()-t0:.1f}s', flush=True)
    per_domain = []; all_kl = []; toks = nll_t = nll_q = top1 = kl_sum = 0
    for dom in domains:
        d = acc[dom]
        if d['tokens'] == 0: continue
        all_kl.extend(d['kl_list'])
        bf = math.exp(d['nll_t'] / d['tokens']); qp = math.exp(d['nll_q'] / d['tokens'])
        per_domain.append(dict(domain=dom, tokens=d['tokens'], mean_kl=d['kl_sum'] / d['tokens'],
                               median_kl=float(np.median(d['kl_list'])),
                               top1_agreement_pct=100.0 * d['top1'] / d['tokens'],
                               bf16_ppl=bf, quant_ppl=qp, delta_ppl_pct=100.0 * (qp / bf - 1.0)))
        toks += d['tokens']; kl_sum += d['kl_sum']; nll_t += d['nll_t']; nll_q += d['nll_q']; top1 += d['top1']
    overall = dict(tokens=toks, mean_kl=kl_sum / toks, median_kl=float(np.median(all_kl)),
                   top1_agreement_pct=100.0 * top1 / toks,
                   bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0))
    rec = dict(kind='eval144', label=label, mode=qcfg.get('mode'), checkpoint=str(ckpt),
               eval_suite_sha256=ev_man['suite_sha256'], teacher_cache_sha256=tman.get('eval_raw_bytes'),
               n_conversations=len(convs), overall=overall, per_domain=per_domain,
               n_layers=int(qcfg['config']['num_hidden_layers']),
               target_bpw=float(qcfg.get('target_bpw', 2.25)),
               matrix_ceiling_bytes=int(qcfg.get('matrix_ceiling_bytes', 0)),
               total_layer_matrix_bytes=int(qcfg.get('total_layer_matrix_bytes', 0)),
               total_slack_bytes=int(qcfg.get('total_slack_bytes', 0)),
               max_layer_slack_bytes=int(qcfg.get('max_layer_slack_bytes', 0)),
               lm_head_format=qcfg.get('lm_head', {}).get('format'),
               stage3=qcfg.get('stage3'),
               wall_s=round(time.time() - t0, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    C.append(out_path, rec)
    del model
    gc.collect(); torch.cuda.empty_cache()
    print('EVAL144 DONE', label, json.dumps(overall, sort_keys=True), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True,
                    help='comma-separated label=ckpt_path entries')
    ap.add_argument('--out', default=str(C.RES / 'step2_eval144.jsonl'))
    args = ap.parse_args()
    out_path = Path(args.out)
    if out_path.exists() and '--append' not in sys.argv:
        out_path.unlink()
    snap = C.find_snap()
    for item in args.items.split(','):
        label, ckpt = item.split('=', 1)
        evaluate(Path(ckpt), label, snap, out_path)


if __name__ == '__main__':
    main()
