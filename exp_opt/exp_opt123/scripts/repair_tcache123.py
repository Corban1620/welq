"""exp123: repair 17 dangling BF16 teacher logprob symlinks in exp118 tcache_qwen4_full
by writing real .npy files in place (verified exact vs recomputation).
Recomputes exact BF16 teacher logprobs using the original exp118 full batching for only
the batches containing the missing conversations; verifies recomputed existing files match."""
from __future__ import annotations
import sys, os, json, time, gc, argparse, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
from qwen4_stream117 import Qwen4StreamModel
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DOMAINS, DEFAULT_MANIFEST
from packed118 import BASE, WORK
import eval_packed118 as E

TC_FULL = WORK / 'tcache_qwen4_full'
IN_FULL = WORK / 'qwen4_full_inputs.json'
CE_FULL_BF16 = Path('/dev/shm/engram_compact_full_bf16')

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--expected-missing', type=int, default=17)
    ap.add_argument('--out-dir', default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir) if args.out_dir else TC_FULL
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); dev = 'cuda:0'
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = select_convs(m, convs, smoke=False)
    raw, encoded = load_input_cache(str(IN_FULL), sel)
    # identify all missing/broken .npy
    missing = []
    for it in encoded:
        cid = it['conv']['id']
        p = TC_FULL / f'{cid}.npy'
        if not p.exists():
            missing.append(cid)
    print('missing teacher npy', len(missing), missing, flush=True)
    assert len(missing) == args.expected_missing, len(missing)
    batches_full = E.build_batches(encoded, 16000, 8)
    sel_batches = []
    for b in batches_full:
        ids = {it['conv']['id'] for it in b}
        if ids & set(missing):
            sel_batches.append(b)
    print('selected batches', len(sel_batches), [(len(b), max(len(x['ids']) for x in b)) for b in sel_batches], flush=True)
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, compact_engram_dir=str(CE_FULL_BF16))
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(model.model_dir / model.weight_map[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    # Prepare selected batches exactly as eval_packed118.prepare_batches would for full batches
    binfo = []; hidden = []
    eos = int(getattr(model.config, 'eos_token_id', 248044)); eos = eos[0] if isinstance(eos, list) else eos
    with torch.no_grad():
        for batch in sel_batches:
            Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((len(batch), Tmax), eos, dtype=torch.long)
            am = torch.zeros((len(batch), Tmax), dtype=torch.long)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
            ids = ids.to(dev); am = am.to(dev)
            emb = torch.nn.functional.embedding(ids, Wemb)
            h = emb.repeat(1, 1, model.config.hc_count).contiguous().to(torch.bfloat16).cpu()
            hidden.append(h)
            conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            ple_input_ids = torch.where(conv_mask.bool(), ids, torch.full_like(ids, eos)) if conv_mask is not None else ids
            comp_mask = create_compression_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            pos = model.rotary_emb(emb, torch.arange(Tmax, device=dev).view(1,1,-1).expand(4,len(batch),-1)[1:])
            binfo.append(dict(batch=batch, Tmax=Tmax, ids=ids, ple_input_ids=ple_input_ids,
                              conv_mask=conv_mask, comp_mask=comp_mask, pos=pos))
            del emb
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    for li in range(model.config.num_hidden_layers):
        layer = model._make_layer(li)
        for bi, info in enumerate(binfo):
            h = hidden[bi].to(dev)
            with torch.no_grad():
                out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                            conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
        del layer; gc.collect(); torch.cuda.empty_cache()
        if li % 4 == 3 or li == 39:
            print('teacher repair layer', li, '%.1fs' % (time.time()-t0), flush=True)
    E.apply_mixer_teacher(model, hidden, dev)
    SW = 'lm_head.weight'
    with safe_open(str(model.model_dir / model.weight_map[SW]), framework='pt', device='cpu') as fh:
        Wlm = fh.get_tensor(SW).to(device=dev, dtype=torch.bfloat16)
    n_written = 0; checks = []
    for bi, info in enumerate(binfo):
        batch = info['batch']
        lps = E.logprobs_hidden_batch(hidden[bi], [it['tpos'] for it in batch], Wlm, dev)
        for it, lp in zip(batch, lps):
            cid = it['conv']['id']; lp16 = lp.astype(np.float16)
            p = TC_FULL / f'{cid}.npy'
            if cid in missing:
                if p.is_symlink(): p.unlink()
                if out_dir == TC_FULL:
                    np.save(p, lp16)
                    assert p.exists() and not p.is_symlink(), p
                else:
                    op = out_dir / f'{cid}.npy'
                    np.save(op, lp16)
                    if p.exists() or p.is_symlink(): p.unlink()
                    os.symlink(str(op), str(p))
                    assert p.exists() and p.is_symlink(), p
                n_written += 1
                print('wrote', cid, lp16.shape, 't', round(time.time()-t0,1), flush=True)
            else:
                # verify existing cached file equals recomputed value exactly
                old = np.load(p, mmap_mode='r')
                eq = old.shape == lp16.shape and np.array_equal(np.asarray(old), lp16)
                checks.append((cid, bool(eq), float(np.abs(np.asarray(old, dtype=np.float32)-lp16.astype(np.float32)).max()) if old.shape == lp16.shape else -1))
                print('verify existing', cid, 'equal', eq, 'maxdiff', checks[-1][2], flush=True)
        del lps
    print('REPAIR DONE written', n_written, 'checks', checks, 'wall', round(time.time()-t0,1), flush=True)
    assert n_written == args.expected_missing
    assert all(eq for _, eq, _ in checks), checks
if __name__ == '__main__': main()
