"""exp149 Step 2 Stage3b: disjoint validation-gated tail logit-KL polish.

Uses anchor calibration windows (bucket anchor positions 42/43, disjoint from the
on-policy windows used by tune_block_scales and disjoint from all frozen eval
conversations) as tail train / tail validation sets. Caches exact BF16 teacher
logprobs once for all tiers, computes the quantized final hyper-hidden for each
tier, then tunes only the existing BF16 `fixed_text` final-mixer tensors
(hc_norm.weight, input_mix_weight_down.weight, input_mix_weight_up.weight) for
end-to-end logit KL against the frozen INT6 lm_head, accepting only if held-out
validation KL strictly improves. Tensor shapes/dtypes/bytes are unchanged.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import numpy as np
import torch
import torch.nn.functional as F
import common149 as C
from stream149 import CalScNgramBF16, CalScNgramV2
from stream121 import make_bf16_layer, make_packed_layer, prep_batch, HC, HC_DIM, EOS
import packed118, qwen4_packed118
from decode_v2_127 import decode_layer_state_v2
from eval_packed_149 import load_lm_head_any

packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)
qwen4_packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)

TAIL_TRAIN_LEN = 512
TAIL_VAL_LEN = 256
TRAIN_ANCHOR_IDX = 42
VAL_ANCHOR_IDX = 43
TEACHER_TRAIN = C.WORK / 'teacher' / 'tail149_train_logprobs.npy'
TEACHER_VAL = C.WORK / 'teacher' / 'tail149_val_logprobs.npy'
TEACHER_META = C.WORK / 'teacher' / 'tail149_meta.json'


def get_tail_windows():
    cal = torch.load(str(C.CAL_SC), map_location='cpu', weights_only=False)
    wins = cal['windows']; bks = cal['buckets'].tolist()
    byb = {b: [i for i, x in enumerate(bks) if int(x) == b] for b in range(4)}
    train = [np.asarray(wins[byb[b][TRAIN_ANCHOR_IDX]][:TAIL_TRAIN_LEN].numpy(), dtype=np.int64) for b in range(4)]
    val = [np.asarray(wins[byb[b][VAL_ANCHOR_IDX]][:TAIL_VAL_LEN].numpy(), dtype=np.int64) for b in range(4)]
    return train, val


def make_batch(window, seg):
    ids = torch.tensor(np.asarray(window[:seg], dtype=np.int64))[None, :]
    am = torch.ones_like(ids); valid = torch.ones(ids.numel(), dtype=torch.bool)
    return dict(ids=ids, am=am, valid=valid, valid_np=valid.numpy(), B=1, Tmax=ids.shape[1],
                n_valid=int(ids.numel()), n_tokens=int(ids.numel()), bucket=0, wins=[], lens=[ids.shape[1]])


@torch.no_grad()
def layer_forward(layer, x, inp):
    return layer(x, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                 conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])


@torch.no_grad()
def embed_windows(windows, pt_dir, dev):
    arr = np.memmap(str(Path(pt_dir) / 'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
    X = []
    for w in windows:
        emb_np = np.asarray(arr[w]).copy()
        emb = torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
        X.append(emb.repeat(1, 1, HC).contiguous().to(torch.bfloat16))
        del emb, emb_np
    del arr
    return X


@torch.no_grad()
def compute_teacher_logprobs(windows):
    dev = C.DEV
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(C.BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    ngram_bf = CalScNgramBF16(device=dev)
    batches = [make_batch(w, len(w)) for w in windows]
    inps = [prep_batch(bm, config, rotary, dev) for bm in batches]
    X = embed_windows(windows, C.CKPT_225_PT if C.CKPT_225_PT.exists() else C.V127, dev)
    hidden = [x.to(torch.bfloat16).cpu() for x in X]
    del X; gc.collect(); torch.cuda.empty_cache()
    # layers
    for L in range(40):
        lay = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
        for i in range(len(hidden)):
            h = hidden[i].to(dev)
            o = layer_forward(lay, h, inps[i])
            hidden[i] = o.to(torch.bfloat16).cpu(); del h, o
        del lay; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 7: print(f'[tail149] teacher layer {L+1}/40', flush=True)
    # final mixer (base weights)
    import eval_packed118 as E
    E.apply_mixer_teacher(base_model, hidden, dev)
    # base lm_head
    from safetensors import safe_open
    idx = json.load(open(C.BASE / 'model.safetensors.index.json'))
    wm = idx['weight_map']
    key = 'lm_head.weight' if 'lm_head.weight' in wm else 'model.language_model.embed_tokens.weight'
    with safe_open(str(C.BASE / wm[key]), framework='pt', device='cpu') as fh:
        Wlm = fh.get_tensor(key).to(device=dev, dtype=torch.bfloat16).contiguous()
    outs = []
    for i, h in enumerate(hidden):
        hi = h.to(dev)
        T = hi.shape[1]
        rows = []
        for a in range(0, T - 1, 128):
            b = min(T - 1, a + 128)
            x = hi[0, a:b, :].to(torch.bfloat16)
            lg = F.linear(x, Wlm).float()
            lp = torch.log_softmax(lg, dim=-1).to(torch.float16).cpu().numpy()
            rows.append(lp)
            del x, lg, lp
        outs.append(np.concatenate(rows, axis=0) if rows else np.zeros((0, Wlm.shape[0]), dtype=np.float16))
        del hi
        print(f'[tail149] teacher logprobs window {i+1}/{len(windows)} rows {outs[-1].shape[0]}', flush=True)
    del Wlm, hidden, base_model
    gc.collect(); torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def _win_hash(ws):
    return hashlib.sha256(b''.join(np.asarray(w).tobytes() for w in ws)).hexdigest()


def ensure_teacher_cache(train_windows, val_windows):
    h_train = _win_hash(train_windows); h_val = _win_hash(val_windows)
    if TEACHER_META.exists() and TEACHER_TRAIN.exists() and TEACHER_VAL.exists():
        m = json.load(open(TEACHER_META))
        if m.get('train_tokens_sha256') == h_train and m.get('val_tokens_sha256') == h_val:
            return
    exp_tr = len(train_windows) * (TAIL_TRAIN_LEN - 1)
    exp_va = len(val_windows) * (TAIL_VAL_LEN - 1)
    reuse = False
    if TEACHER_TRAIN.exists() and TEACHER_VAL.exists():
        try:
            shp_tr = list(np.load(str(TEACHER_TRAIN), mmap_mode='r').shape)
            shp_va = list(np.load(str(TEACHER_VAL), mmap_mode='r').shape)
            reuse = (shp_tr[0] == exp_tr and shp_va[0] == exp_va and shp_tr[1] == shp_va[1])
        except Exception:
            reuse = False
    if reuse:
        train_lp = np.load(str(TEACHER_TRAIN), mmap_mode='r')
        val_lp = np.load(str(TEACHER_VAL), mmap_mode='r')
        shp_tr = list(train_lp.shape); shp_va = list(val_lp.shape)
        train_rows_sha = hashlib.sha256(open(str(TEACHER_TRAIN), 'rb').read()).hexdigest()
        val_rows_sha = hashlib.sha256(open(str(TEACHER_VAL), 'rb').read()).hexdigest()
    else:
        train_lp = compute_teacher_logprobs(train_windows)
        val_lp = compute_teacher_logprobs(val_windows)
        np.save(str(TEACHER_TRAIN), train_lp)
        np.save(str(TEACHER_VAL), val_lp)
        shp_tr = list(train_lp.shape); shp_va = list(val_lp.shape)
        train_rows_sha = hashlib.sha256(train_lp.tobytes()).hexdigest()
        val_rows_sha = hashlib.sha256(val_lp.tobytes()).hexdigest()
    meta = dict(kind='tail_teacher149', teacher='Qwen/Qwen4-35B-A3B BF16',
                train_shape=shp_tr, val_shape=shp_va, dtype='float16',
                train_rows_sha256=train_rows_sha, val_rows_sha256=val_rows_sha,
                train_tokens_sha256=h_train, val_tokens_sha256=h_val,
                train_windows=len(train_windows), val_windows=len(val_windows),
                train_len=TAIL_TRAIN_LEN, val_len=TAIL_VAL_LEN,
                source='cal_sc_qwen4 anchor windows 42/43 (disjoint from on-policy stage3 and eval)')
    TEACHER_META.write_text(json.dumps(meta, indent=1, sort_keys=True))
    print('[tail149] teacher cache saved', meta['train_shape'], meta['val_shape'], flush=True)


@torch.no_grad()
def compute_quant_hidden(pt_dir, windows, ngram_v2):
    dev = C.DEV
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(C.BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(C.BASE / 'model.safetensors.index.json'))['weight_map']
    batches = [make_batch(w, len(w)) for w in windows]
    inps = [prep_batch(bm, config, rotary, dev) for bm in batches]
    X = embed_windows(windows, pt_dir, dev)
    for L in range(40):
        ld = torch.load(str(Path(pt_dir) / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay = make_packed_layer(L, ld, config, wm, ngram_module=ngram_v2 if L == 1 else None, device=dev)
        for i in range(len(X)):
            X[i] = layer_forward(lay, X[i], inps[i]).to(torch.bfloat16).contiguous()
        del lay, ld; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 7: print(f'[tail149] quant hidden layer {L+1}/40', flush=True)
    del base_model
    return [x.cpu() for x in X]


@torch.no_grad()
def eval_kl(mixer, W_head, hidden_rows, teacher_lp, idx_groups, bs=128, dev='cuda:0'):
    tot = 0.0; n = 0
    for idx in idx_groups:
        ii = torch.as_tensor(idx, dtype=torch.long, device=dev)
        mixed = mixer(hidden_rows.index_select(0, ii).float()).to(torch.bfloat16)
        lg = F.linear(mixed, W_head).float()
        tl = torch.from_numpy(np.asarray(teacher_lp[idx])).to(device=dev, dtype=torch.float32)
        tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        ql = torch.log_softmax(lg, dim=-1)
        p = torch.exp(tl)
        kl = (p * (tl - ql)).sum(-1)
        tot += float(kl.sum().item()); n += int(kl.numel())
        del ii, mixed, lg, tl, ql, p, kl
    return tot / max(1, n)


def batch_groups(n, bs):
    return [list(range(a, min(n, a + bs))) for a in range(0, n, bs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.25', '3.0'], required=True)
    ap.add_argument('--steps', type=int, default=80)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=149)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    tag = '225' if args.tier == '2.25' else '30'
    pt_dir = C.CKPT_225_PT if args.tier == '2.25' else C.CKPT_30_PT
    out_jsonl = C.RES / f'step3_tail_polish_{tag}.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    t0 = time.time(); dev = C.DEV
    train_windows, val_windows = get_tail_windows()
    ensure_teacher_cache(train_windows, val_windows)
    train_lp = np.load(str(TEACHER_TRAIN), mmap_mode='r')
    val_lp = np.load(str(TEACHER_VAL), mmap_mode='r')
    ngram_v2 = CalScNgramV2(device=dev)
    hidden_cache = C.WORK / 'teacher' / f'tail149_quant_hidden_{tag}.pt'
    if hidden_cache.exists():
        hc = torch.load(str(hidden_cache), map_location='cpu', weights_only=False)
        hidden_train = hc['train']; hidden_val = hc['val']
    else:
        hidden_train = compute_quant_hidden(pt_dir, train_windows, ngram_v2)
        hidden_val = compute_quant_hidden(pt_dir, val_windows, ngram_v2)
        torch.save({'train': hidden_train, 'val': hidden_val}, str(hidden_cache))
    def concat_rows(hs):
        return torch.cat([h[:, :-1, :].reshape(-1, h.shape[-1]).to(torch.bfloat16) for h in hs], dim=0)
    H_train = concat_rows(hidden_train).to(dev)
    H_val = concat_rows(hidden_val).to(dev)
    assert H_train.shape[0] == train_lp.shape[0], (H_train.shape, train_lp.shape)
    assert H_val.shape[0] == val_lp.shape[0], (H_val.shape, val_lp.shape)
    W_head, lm_meta = load_lm_head_any(pt_dir, device=dev, dtype=torch.bfloat16)
    # mixer with trainable fp32 params initialized from checkpoint fixed_text
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(C.BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config = base_model.config
    del base_model
    fixed = torch.load(str(pt_dir / 'fixed_text.pt'), map_location='cpu', weights_only=False)
    mixer = Qwen4MoeTextGatedResidual(config, use_combine=False).to(dev)
    sd = {k: v.to(dev).float() for k, v in fixed['tensors'].items()}
    mixer.load_state_dict(sd, strict=True)
    for nm in ('hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'):
        p = dict(mixer.named_parameters())[nm]
        p.requires_grad_(True)
    params = [p for p in mixer.parameters() if p.requires_grad]
    assert len(params) == 3
    tr_groups = batch_groups(H_train.shape[0], 128)
    va_groups = batch_groups(H_val.shape[0], 128)
    base_tr = eval_kl(mixer, W_head, H_train, train_lp, tr_groups, dev=dev)
    base_va = eval_kl(mixer, W_head, H_val, val_lp, va_groups, dev=dev)
    print(f'[tail149:{tag}] base train KL {base_tr:.6f} val KL {base_va:.6f} tokens {H_train.shape[0]}/{H_val.shape[0]}', flush=True)
    opt = torch.optim.Adam(params, lr=args.lr)
    rng = np.random.default_rng(args.seed)
    N = H_train.shape[0]
    best_va = base_va; best_state = {nm: p.detach().clone() for nm, p in zip(
        ('hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'), params)}
    hist = []
    for st in range(args.steps):
        ii = torch.as_tensor(rng.choice(N, size=min(args.batch, N), replace=False), dtype=torch.long, device=dev)
        mixed = mixer(H_train.index_select(0, ii).float()).to(torch.bfloat16)
        lg = F.linear(mixed, W_head).float()
        tl = torch.from_numpy(np.asarray(train_lp[ii.cpu().numpy()])).to(device=dev, dtype=torch.float32)
        tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        ql = torch.log_softmax(lg, dim=-1)
        p = torch.exp(tl)
        kl = (p * (tl - ql)).sum(-1).mean()
        reg = 1e-4 * sum((p_.detach() - p0).square().mean() for p_, p0 in zip(
            params, best_state.values()))
        loss = kl + reg
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        del ii, mixed, lg, tl, ql, p, kl, loss
        if (st + 1) % 10 == 0 or st == args.steps - 1:
            va = eval_kl(mixer, W_head, H_val, val_lp, va_groups, dev=dev)
            tr = eval_kl(mixer, W_head, H_train, train_lp, tr_groups, dev=dev)
            hist.append(dict(step=st + 1, train_kl=tr, val_kl=va))
            print(f'[tail149:{tag}] step {st+1}/{args.steps} train {tr:.6f} val {va:.6f}', flush=True)
            if va < best_va:
                best_va = va
                best_state = {nm: p.detach().clone() for nm, p in zip(
                    ('hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'), params)}
    # finalize best state and evaluate
    for nm, p in zip(('hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'), params):
        p.data.copy_(best_state[nm])
    after_tr = eval_kl(mixer, W_head, H_train, train_lp, tr_groups, dev=dev)
    after_va = eval_kl(mixer, W_head, H_val, val_lp, va_groups, dev=dev)
    accept = bool(after_va < base_va * (1.0 - 1e-5) and after_tr < base_tr)
    tensors_bytes0 = int(sum(v.numel() * v.element_size() for v in fixed['tensors'].values()))
    if accept and not args.dry_run:
        new_tensors = {}
        for k, v in fixed['tensors'].items():
            t = v.clone()
            if k in best_state:
                t = best_state[k].detach().to(device='cpu', dtype=v.dtype).contiguous()
                assert tuple(t.shape) == tuple(v.shape), (k, t.shape, v.shape)
            new_tensors[k] = t
        new_obj = dict(fixed); new_obj['tensors'] = new_tensors
        p = pt_dir / 'fixed_text.pt'; tmp = pt_dir / '.fixed_text.pt.tmp'
        torch.save(new_obj, str(tmp)); os.replace(tmp, p)
        tensors_bytes1 = int(sum(v.numel() * v.element_size() for v in new_tensors.values()))
        assert tensors_bytes1 == tensors_bytes0 == C.FIXED_BYTES
        # reload verify
        chk = torch.load(str(p), map_location='cpu', weights_only=False)
        for k in best_state:
            assert torch.equal(chk['tensors'][k].view(torch.uint8),
                               new_tensors[k].view(torch.uint8)), k
        del chk, new_obj, new_tensors
    rec = dict(kind='tail_polish149', tier=args.tier, accepted=bool(accept),
               base_train_kl=float(base_tr), after_train_kl=float(after_tr),
               base_val_kl=float(base_va), after_val_kl=float(after_va),
               train_kl_reduction_pct=float(100.0 * (1.0 - after_tr / max(base_tr, 1e-30))),
               val_kl_reduction_pct=float(100.0 * (1.0 - after_va / max(base_va, 1e-30))),
               train_tokens=int(H_train.shape[0]), val_tokens=int(H_val.shape[0]),
               steps=int(args.steps), batch=int(args.batch), lr=float(args.lr),
               params=['hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'],
               fixed_tensor_bytes=int(tensors_bytes0), fixed_bytes_unchanged=True,
               dry_run=bool(args.dry_run), history=hist,
               teacher_train_sha256=C.sha256_file(TEACHER_TRAIN),
               teacher_val_sha256=C.sha256_file(TEACHER_VAL),
               wall_s=round(time.time() - t0, 1),
               stage='polish_tail_kl',
               validation_gate='accept iff val KL < base_val and train KL < base_train')
    C.append(out_jsonl, rec)
    print('[stage3_tail149] DONE', json.dumps({k: rec[k] for k in (
        'tier', 'accepted', 'base_val_kl', 'after_val_kl', 'val_kl_reduction_pct',
        'base_train_kl', 'after_train_kl', 'wall_s')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
