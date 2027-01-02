"""exp168 Step 1 teacher cache: exact BF16 final-norm hidden + full-vocab fp16
teacher logprobs for the 11-domain eval suite, WT2 32x2048, dual-val guards,
and final hidden Hessian H_head for INT8 lm_head quantization."""
from __future__ import annotations
import os, sys, json, time, math, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common168 as C
from welq.models.sage_a15_stream import SageA15StreamModel

DEV = torch.device('cuda:0')


def build_batches(model, tok):
    z = np.load(C.CAL_NPZ)
    chat = z['chat']; prose = z['prose']
    cal_ids = np.concatenate([chat[:, :C.CHAT_H_WIN_PER_SOURCE, :].reshape(-1, C.WINDOW_LEN),
                              prose[:C.PROSE_H_WIN]], axis=0)
    recs = [json.loads(l) for l in open(C.EVAL / 'eval_sage_a15_11domain.jsonl') if l.strip()]
    batches = []
    def add_group(name, ids_rows, lengths, meta=None):
        # right-pad a list of equal or variable rows into batches
        order = sorted(range(len(ids_rows)), key=lambda i: (-int(lengths[i]), i))
        cur = []; Tmax = 0
        def flush():
            nonlocal cur, Tmax
            if not cur: return
            B = len(cur); T = Tmax
            ids = torch.full((B, T), C.EOS, dtype=torch.long)
            am = torch.zeros((B, T), dtype=torch.long)
            valid = torch.zeros((B, T, C.HIDDEN), dtype=torch.bfloat16)
            for j, idx in enumerate(cur):
                L = int(lengths[idx]); ids[j, :L] = torch.as_tensor([int(x) for x in ids_rows[idx]], dtype=torch.long)
                am[j, :L] = 1
            # initialize hidden CPU embeddings
            emb = F.embedding(ids, model.embed_cpu)
            items = [(int(idx), j, int(lengths[idx])) for j, idx in enumerate(cur)]
            batches.append(dict(group=name, ids=ids, am=am, hidden=emb.to(torch.bfloat16).contiguous(),
                                items=items, T=T, B=B, meta=meta))
            cur = []; Tmax = 0
        for idx in order:
            L = int(lengths[idx])
            cand_B = len(cur) + 1; cand_T = max(Tmax, L)
            if cur and (cand_B > 4 or cand_B * cand_T > 8192 or cand_B * cand_T * cand_T > 25_000_000):
                flush()
            cur.append(idx); Tmax = max(Tmax, L)
        flush()
    add_group('cal', [row for row in cal_ids], [C.WINDOW_LEN] * len(cal_ids))
    ev_ids = [r['ids'] for r in recs]; ev_len = [len(r['ids']) for r in recs]
    add_group('eval', ev_ids, ev_len, meta=recs)
    wz = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
    add_group('wt2', [row for row in wz], [C.WINDOW_LEN] * len(wz))
    for nm in ('guard_chat_tr', 'guard_chat_va', 'guard_prose_tr', 'guard_prose_va'):
        arr = z[nm]
        add_group(nm, [row for row in arr], [int(arr.shape[1])] * int(arr.shape[0]))
    return batches, cal_ids, recs


@torch.no_grad()
def main():
    t0 = time.time()
    out = C.RES / 'step1_teacher168.jsonl'
    if out.exists(): out.unlink()
    for d in (C.TEACHER / 'eval', C.TEACHER / 'guards'):
        d.mkdir(parents=True, exist_ok=True)
    tok = C.load_tok(C.SRC_ROOT)
    model = SageA15StreamModel(C.SRC, device=str(DEV), dtype=torch.bfloat16, load_lm_head=False)
    batches, cal_ids, recs = build_batches(model, tok)
    print(f'[teacher168] batches={len(batches)} total_tokens={sum(b["B"]*b["T"] for b in batches)}', flush=True)
    model.embed_cpu = None; gc.collect()
    # stream all layers over all batches
    for L in range(C.N_LAYERS):
        tl = time.time(); layer = model.load_layer(L)
        for bt in batches:
            x = bt['hidden'].to(DEV)
            geom = model.make_batch_geometry(x, bt['am'].to(DEV))
            y = model.forward_layer(layer, x, geom, L)
            bt['hidden'] = y.to('cpu', dtype=torch.bfloat16)
            del x, y, geom
        model.release_layer(layer)
        print(f'[teacher168] layer {L} done wall={time.time()-tl:.1f}s elapsed={time.time()-t0:.0f}s', flush=True)
    # save POST-final-norm hidden stream for MTP quantization (Qwen3.5 MTP consumes the
    # trunk's post-final-norm hidden state) and accumulate H_head in the same pass
    model._ensure_lm_head()
    V = int(C.VOCAB)
    cal_hidden = np.empty((C.H_WINDOWS, C.WINDOW_LEN, C.HIDDEN), dtype=np.uint16)
    H_head = torch.zeros((C.HIDDEN, C.HIDDEN), dtype=torch.float32, device=DEV)
    n_head_tok = 0
    for bt in batches:
        if bt['group'] != 'cal':
            continue
        for j, (idx, row, L) in enumerate(bt['items']):
            h = model.norm(bt['hidden'][row, :L].to(DEV))
            cal_hidden[idx] = h.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
            hf = h.float()
            H_head.add_(hf.T @ hf)
            n_head_tok += int(L)
            del h, hf
    np.save(str(C.TEACHER / 'cal_hidden_final.npy'), cal_hidden)
    del cal_hidden
    print('[teacher168] saved cal_hidden_final post-final-norm', flush=True)
    H_head /= float(n_head_tok)
    np.save(str(C.TEACHER / 'H_head.npy'), H_head.cpu().numpy().astype(np.float32))
    print('[teacher168] H_head saved tokens', n_head_tok, flush=True)
    # helper: compute fp16 logprobs for hidden rows (already selected cpu tensor)
    def logprobs_for_rows(rows_cpu, chunk=32):
        n = int(rows_cpu.shape[0]); out = np.empty((n, V), dtype=np.float16)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            h = model.norm(rows_cpu[a:b].to(DEV))
            lg = model.logits_rows(h, chunk=b - a).float()
            lp = torch.log_softmax(lg, dim=-1).to(torch.float16).cpu().numpy()
            out[a:b] = lp
            del h, lg, lp
        return out
    # eval suite
    ev_dir = C.TEACHER / 'eval'
    # map conv idx -> batch row
    for bt in batches:
        if bt['group'] != 'eval': continue
        for cidx, row, L in bt['items']:
            rec = recs[cidx]; tpos = list(rec['tpos'])
            pred = [p - 1 for p in tpos if p > 0]
            # ensure mapping; mask[0]==0 so all p>0
            assert len(pred) == len(tpos), (cidx, len(pred), len(tpos))
            rows = bt['hidden'][row, pred].to('cpu')
            lp = logprobs_for_rows(rows)
            assert lp.shape == (len(tpos), V)
            np.save(str(ev_dir / f"{rec['id']}.npy"), lp)
            np.save(str(ev_dir / f"{rec['id']}.top1.npy"), lp.argmax(axis=1).astype(np.int32))
            print(f"[teacher168] eval {rec['id']} n={len(tpos)}", flush=True)
    # WT2
    wt2_path = C.TEACHER / 'wt2_logprobs.f16.npy'
    mm = np.lib.format.open_memmap(str(wt2_path), mode='w+', dtype=np.float16, shape=(32, 2047, V))
    wt2_top1 = np.zeros((32, 2047), dtype=np.int32)
    for bt in batches:
        if bt['group'] != 'wt2': continue
        for widx, row, L in bt['items']:
            hid = bt['hidden'][row, :2047]
            # process in chunks of 64 to avoid huge lm_head logits
            for a in range(0, 2047, 64):
                b = min(2047, a + 64)
                h = model.norm(hid[a:b].to(DEV))
                lg = model.logits_rows(h).float()
                lp = torch.log_softmax(lg, dim=-1).to(torch.float16).cpu().numpy()
                mm[widx, a:b] = lp
                wt2_top1[widx, a:b] = lp.argmax(axis=1)
            print('[teacher168] wt2 window', widx, flush=True)
    mm.flush(); del mm
    np.save(str(C.TEACHER / 'wt2_top1.npy'), wt2_top1)
    # guards
    z = np.load(C.CAL_NPZ)
    guard_meta = {}
    for bt in batches:
        g = bt['group']
        if not g.startswith('guard_'): continue
        arr_g = z[g]; nseq, seg = int(arr_g.shape[0]), int(arr_g.shape[1])
        path = C.TEACHER / 'guards' / f'{g}.f16.npy'
        mmg = np.lib.format.open_memmap(str(path), mode='w+', dtype=np.float16, shape=(nseq, seg - 1, V))
        top1g = np.zeros((nseq, seg - 1), dtype=np.int32)
        for seqidx, row, L in bt['items']:
            hid = bt['hidden'][row, :seg - 1]
            for a in range(0, seg - 1, 64):
                b = min(seg - 1, a + 64)
                h = model.norm(hid[a:b].to(DEV))
                lg = model.logits_rows(h).float()
                lp = torch.log_softmax(lg, dim=-1).to(torch.float16).cpu().numpy()
                mmg[seqidx, a:b] = lp; top1g[seqidx, a:b] = lp.argmax(axis=1)
        mmg.flush(); del mmg
        np.save(str(C.TEACHER / 'guards' / f'{g}.top1.npy'), top1g)
        guard_meta[g] = dict(shape=[nseq, seg - 1, V], path=str(path.relative_to(ROOT)), target_positions='token t+1 from hidden t (t=0..seg-2)')
        print('[teacher168] guard', g, nseq, seg, flush=True)
    summary = dict(kind='teacher_cache168', n_layers=C.N_LAYERS, eval_convs=len(recs),
                   eval_target_tokens=sum(len(r['tpos']) for r in recs),
                   wt2_windows=32, wt2_scored_tokens=int(32 * 2047),
                   guards=guard_meta, H_head_shape=[C.HIDDEN, C.HIDDEN],
                   H_head_sha256=C.sha256_file(C.TEACHER / 'H_head.npy'),
                   wt2_path=str(wt2_path.relative_to(ROOT)),
                   eval_suite_sha256=C.sha256_file(C.EVAL / 'eval_sage_a15_11domain.jsonl'),
                   tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
                   wall_s=round(time.time() - t0, 1), disk_free_gib=C.disk_free_gib())
    (C.TEACHER / 'manifest168.json').write_text(json.dumps(summary, indent=2, sort_keys=True))
    C.append(out, summary)
    print('TEACHER168 DONE', json.dumps({k: summary[k] for k in ('eval_target_tokens','wt2_scored_tokens','wall_s','disk_free_gib')}), flush=True)


if __name__ == '__main__':
    main()
