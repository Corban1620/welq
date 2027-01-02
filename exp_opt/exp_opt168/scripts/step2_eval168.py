"""exp168 Step 2: exact 11-domain + WT2 KL/PPL/Top-1 evaluator for packed WELQ
Sage-A1.5 checkpoints (stream layer-by-layer, decode one packed layer at a time)."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig
import common168 as C
from sage_quant_ref import load_layer_from_ckpt

DEV = torch.device('cuda:0')


class QuantSageRunner:
    def __init__(self, ckpt, device=DEV):
        self.ckpt = Path(ckpt); self.device = torch.device(device)
        cfg_root = AutoConfig.from_pretrained(str(self.ckpt), trust_remote_code=True)
        self.config = cfg_root.text_config if hasattr(cfg_root, 'text_config') and cfg_root.text_config is not None else cfg_root
        self.config._attn_implementation = 'eager'
        self.embed = load_file(str(self.ckpt / 'embed_tokens.safetensors'))['embed_tokens.weight'].to(torch.bfloat16)
        self.final_norm = load_file(str(self.ckpt / 'final.safetensors'))['norm.weight'].to(self.device, dtype=torch.bfloat16)
        self.rotary_emb = None
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding
        rot = Qwen3_5MoeTextRotaryEmbedding(self.config)
        rot.inv_freq = rot.inv_freq.to(self.device, dtype=torch.float32)
        rot.original_inv_freq = rot.original_inv_freq.to(self.device, dtype=torch.float32)
        self.rotary_emb = rot
        self.lm_head = None; self.lm_scale = None

    def init_hidden_for_batches(self, batches):
        for bt in batches:
            emb = F.embedding(bt['ids'], self.embed)
            bt['hidden'] = emb.to(torch.bfloat16).contiguous()
        # free CPU embed table
        self.embed = None
        gc.collect()

    def make_geom(self, emb, am):
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
        dev = emb.device; B, T = int(emb.shape[0]), int(emb.shape[1])
        am = am.to(dev, dtype=torch.long)
        pos4 = torch.arange(T, device=dev, dtype=torch.long).view(1, 1, -1).expand(4, B, -1)
        text_pos = pos4[0]; pos_ids = pos4[1:]
        mk = dict(config=self.config, inputs_embeds=emb, attention_mask=am, cache=None, position_ids=text_pos)
        return dict(causal_mask=create_causal_mask(**mk), recurrent_mask=create_recurrent_attention_mask(**mk),
                    position_embeddings=self.rotary_emb(emb, pos_ids), text_position_ids=text_pos)

    def forward_layer(self, layer, hidden, geom, L):
        mask = geom['recurrent_mask'] if self.config.layer_types[L] == 'linear_attention' else geom['causal_mask']
        out = layer(hidden, position_embeddings=geom['position_embeddings'], attention_mask=mask,
                    position_ids=geom['text_position_ids'], cache=None, use_cache=False)
        return out[0] if isinstance(out, tuple) else out

    def norm(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(self.config.rms_norm_eps))
        return (y * (1.0 + self.final_norm.float())).to(torch.bfloat16)

    def ensure_lm_head(self):
        if self.lm_head is not None: return
        d = load_file(str(self.ckpt / 'lm_head.safetensors'))
        q = d['lm_head.weight'].to(self.device)
        s = d['lm_head.scales'].to(self.device, dtype=torch.float32)
        self.lm_head = (q.float() * s[:, None]).to(torch.bfloat16).contiguous()
        del q, s, d; gc.collect(); torch.cuda.empty_cache()

    def logprobs_rows(self, rows_cpu, chunk=32):
        self.ensure_lm_head()
        n = int(rows_cpu.shape[0]); V = int(C.VOCAB)
        out = np.empty((n, V), dtype=np.float16)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            h = self.norm(rows_cpu[a:b].to(self.device).to(torch.bfloat16))
            lg = torch.matmul(h, self.lm_head.t()).float()
            lp = torch.log_softmax(lg, dim=-1).to(torch.float16).cpu().numpy()
            out[a:b] = lp
            del h, lg, lp
        return out


def build_eval_batches(runner):
    recs = [json.loads(l) for l in open(C.EVAL / 'eval_sage_a15_11domain.jsonl') if l.strip()]
    batches = []
    def add_group(name, ids_rows, lengths):
        order = sorted(range(len(ids_rows)), key=lambda i: (-int(lengths[i]), i))
        cur = []; Tmax = 0
        def flush():
            nonlocal cur, Tmax
            if not cur: return
            B = len(cur); T = Tmax
            ids = torch.full((B, T), C.EOS, dtype=torch.long)
            am = torch.zeros((B, T), dtype=torch.long)
            for j, idx in enumerate(cur):
                L = int(lengths[idx]); ids[j, :L] = torch.as_tensor([int(x) for x in ids_rows[idx]], dtype=torch.long)
                am[j, :L] = 1
            items = [(int(idx), j, int(lengths[idx])) for j, idx in enumerate(cur)]
            batches.append(dict(group=name, ids=ids, am=am, items=items, T=T, B=B))
            cur = []; Tmax = 0
        for idx in order:
            L = int(lengths[idx]); cand_B = len(cur) + 1; cand_T = max(Tmax, L)
            if cur and (cand_B > 4 or cand_B * cand_T > 8192 or cand_B * cand_T * cand_T > 25_000_000):
                flush()
            cur.append(idx); Tmax = max(Tmax, L)
        flush()
    add_group('eval', [r['ids'] for r in recs], [len(r['ids']) for r in recs])
    wz = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
    add_group('wt2', [row for row in wz], [C.WINDOW_LEN] * len(wz))
    return batches, recs


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--append', action='store_true')
    ap.add_argument('--skip-wt2', action='store_true')
    ap.add_argument('--limit-eval', type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    runner = QuantSageRunner(args.ckpt)
    batches, recs_all = build_eval_batches(runner)
    if args.limit_eval:
        recs_all = recs_all[:args.limit_eval]
        keep = {f'eval_{i}' for i in range(args.limit_eval)}
        # re-index too complex; limit not supported with B ids; ignore for now
        raise SystemExit('limit-eval unsupported')
    runner.init_hidden_for_batches(batches)
    for L in range(C.N_LAYERS):
        tl = time.time()
        layer = load_layer_from_ckpt(args.ckpt, L, device=str(DEV), dtype=torch.bfloat16, config=runner.config)
        for bt in batches:
            x = bt['hidden'].to(DEV)
            geom = runner.make_geom(x, bt['am'])
            y = runner.forward_layer(layer, x, geom, L)
            bt['hidden'] = y.to('cpu', dtype=torch.bfloat16)
            del x, y, geom
        del layer; gc.collect(); torch.cuda.empty_cache()
        print(f'[eval168 {args.label}] layer {L} wall={time.time()-tl:.1f}s elapsed={time.time()-t0:.0f}s', flush=True)
    # accumulate eval
    domains = sorted({r['domain'] for r in recs_all})
    dom_acc = {d: dict(tokens=0, kl_sum=0.0, kl_list=[], top1=0, nll_t=0.0, nll_q=0.0,
                       worst=[]) for d in domains}
    V = int(C.VOCAB)
    topdiag = []
    for bt in batches:
        if bt['group'] != 'eval': continue
        for cidx, row, L in bt['items']:
            rec = recs_all[cidx]; tpos = list(rec['tpos']); ids = rec['ids']
            pred = [p - 1 for p in tpos]
            rows = bt['hidden'][row, pred]
            qlp = runner.logprobs_rows(rows)
            tlp = np.load(C.TEACHER / 'eval' / f"{rec['id']}.npy", mmap_mode='r')
            assert tlp.shape == qlp.shape, (rec['id'], tlp.shape, qlp.shape)
            t = tlp.astype(np.float32); q = qlp.astype(np.float32)
            # teacher logprobs are log_softmax; exp(t) valid distribution
            per_kl = (np.exp(t) * (t - q)).sum(-1)
            tgt = np.array([ids[p] for p in tpos], dtype=np.int64)
            nll_t = -t[np.arange(len(tgt)), tgt]
            nll_q = -q[np.arange(len(tgt)), tgt]
            top1 = (q.argmax(1) == t.argmax(1))
            d = dom_acc[rec['domain']]
            d['tokens'] += len(tgt); d['kl_sum'] += float(per_kl.sum()); d['kl_list'].extend(per_kl.tolist())
            d['top1'] += int(top1.sum()); d['nll_t'] += float(nll_t.sum()); d['nll_q'] += float(nll_q.sum())
            # top-20 worst diagnostics per conv
            nw = min(20, len(per_kl))
            if nw:
                idxs = np.argsort(-per_kl)[:nw]
                for i in idxs:
                    worst = d['worst']
                    item = dict(conv=rec['id'], pos=int(tpos[int(i)]), kl=float(per_kl[int(i)]),
                                tok_target=int(tgt[int(i)]), t_top=int(t[int(i)].argmax()),
                                q_top=int(q[int(i)].argmax()))
                    if len(worst) < 50:
                        worst.append(item); worst.sort(key=lambda x: -x['kl'])
                    elif item['kl'] > worst[-1]['kl']:
                        worst[-1] = item; worst.sort(key=lambda x: -x['kl'])
            del t, q, per_kl, qlp
    per_domain = []
    all_kl = []; tot_tok = 0; tot_kl = 0.0; tot_top = 0; tot_nt = 0.0; tot_nq = 0.0
    for dom in domains:
        d = dom_acc[dom]
        if d['tokens'] == 0: continue
        per_domain.append(dict(domain=dom, tokens=d['tokens'], mean_kl=d['kl_sum'] / d['tokens'],
                               median_kl=float(np.median(d['kl_list'])),
                               p90_kl=float(np.percentile(d['kl_list'], 90)),
                               top1_pct=100.0 * d['top1'] / d['tokens'],
                               bf16_ppl=math.exp(d['nll_t'] / d['tokens']),
                               quant_ppl=math.exp(d['nll_q'] / d['tokens']),
                               top20_worst=d['worst'][:20]))
        all_kl.extend(d['kl_list']); tot_tok += d['tokens']; tot_kl += d['kl_sum']; tot_top += d['top1']
        tot_nt += d['nll_t']; tot_nq += d['nll_q']
    overall = dict(tokens=tot_tok, mean_kl=tot_kl / max(tot_tok, 1),
                   median_kl=float(np.median(all_kl)) if all_kl else 0.0,
                   p90_kl=float(np.percentile(all_kl, 90)) if all_kl else 0.0,
                   top1_pct=100.0 * tot_top / max(tot_tok, 1),
                   bf16_ppl=math.exp(tot_nt / max(tot_tok, 1)),
                   quant_ppl=math.exp(tot_nq / max(tot_tok, 1)),
                   delta_ppl_pct=100.0 * (math.exp(tot_nq / max(tot_tok, 1)) / math.exp(tot_nt / max(tot_tok, 1)) - 1.0))
    wt2 = None
    if not args.skip_wt2:
        wz = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
        tlp_path = C.TEACHER / 'wt2_logprobs.f16.npy'
        tmm = np.lib.format.open_memmap(str(tlp_path), mode='r', dtype=np.float16, shape=(32, 2047, V))
        wt_kls = []; wt_top = 0; wt_tok = 0; wt_nt = 0.0; wt_nq = 0.0; wt_n = 0
        for bt in batches:
            if bt['group'] != 'wt2': continue
            for widx, row, Lseq in bt['items']:
                hid = bt['hidden'][row, :2047]
                # process chunks matching target rows
                for a in range(0, 2047, 64):
                    b = min(2047, a + 64)
                    qlp = runner.logprobs_rows(hid[a:b])
                    t = tmm[widx, a:b].astype(np.float32); q = qlp.astype(np.float32)
                    per_kl = (np.exp(t) * (t - q)).sum(-1)
                    tgt = wz[widx, a + 1:b + 1].astype(np.int64)
                    nll_t = -t[np.arange(len(tgt)), tgt]
                    nll_q = -q[np.arange(len(tgt)), tgt]
                    wt_kls.extend(per_kl.tolist()); wt_top += int((q.argmax(1) == t.argmax(1)).sum())
                    wt_n += len(tgt); wt_tok += len(tgt); wt_nt += float(nll_t.sum()); wt_nq += float(nll_q.sum())
                    del t, q, per_kl, qlp
        wt2 = dict(windows=32, scored_tokens=int(wt_n), mean_kl=float(np.mean(wt_kls)),
                   median_kl=float(np.median(wt_kls)), p90_kl=float(np.percentile(wt_kls, 90)),
                   top1_pct=100.0 * wt_top / wt_n,
                   bf16_ppl=math.exp(wt_nt / wt_n), quant_ppl=math.exp(wt_nq / wt_n),
                   delta_ppl_pct=100.0 * (math.exp(wt_nq / wt_n) / math.exp(wt_nt / wt_n) - 1.0))
    out = Path(args.out)
    rec = dict(kind='eval168', label=args.label, ckpt=str(Path(args.ckpt).resolve()),
               eval_overall=overall, per_domain=per_domain, wt2=wt2,
               wall_s=round(time.time() - t0, 1), disk_free_gib=C.disk_free_gib())
    if args.append:
        with open(out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    else:
        out.write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n')
    print('EVAL168', args.label, json.dumps(dict(overall={k: round(v, 6) if isinstance(v, float) else v for k, v in overall.items()},
          wt2=({k: round(v, 6) if isinstance(v, float) else v for k, v in wt2.items()} if wt2 else None)), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
