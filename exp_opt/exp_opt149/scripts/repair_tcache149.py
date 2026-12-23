"""exp149: repair the 17 dangling BF16 teacher-logprob symlinks in the frozen
exp118 full teacher cache by exact recomputation (non-compact base PLE reads)."""
from __future__ import annotations
import sys, os, json, time, gc, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt117/scripts'),
                str(ROOT / 'exp_opt/exp_opt118/scripts'),
                str(ROOT / 'exp_opt/exp_opt149/scripts')]
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
from qwen4_stream117 import Qwen4StreamModel
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST
import common149 as C
import eval_packed118 as E

TC_FULL = C.TCACHE_FULL
IN_FULL = C.Q4_INPUTS_FULL


@torch.no_grad()
def main():
    t0 = time.time(); dev = 'cuda:0'
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = select_convs(m, convs, smoke=False)
    raw, encoded = load_input_cache(str(IN_FULL), sel)
    missing = [it['conv']['id'] for it in encoded if not (TC_FULL / f"{it['conv']['id']}.npy").exists()]
    print('missing teacher npy', len(missing), missing, flush=True)
    assert len(missing) == 17, missing
    batches_full = E.build_batches(encoded, 16000, 8)
    ids_missing = set(missing)
    sel_batches = [b for b in batches_full if {it['conv']['id'] for it in b} & ids_missing]
    print('selected batches', len(sel_batches), [(len(b), max(len(x['ids']) for x in b)) for b in sel_batches], flush=True)
    model = Qwen4StreamModel(str(C.BASE), device=dev, dtype=torch.bfloat16, compact_engram_dir=None)
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(model.model_dir / model.weight_map[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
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
            pos = model.rotary_emb(emb, torch.arange(Tmax, device=dev).view(1, 1, -1).expand(4, len(batch), -1)[1:])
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
            print('teacher repair layer', li, '%.1fs' % (time.time() - t0), flush=True)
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
            if cid in ids_missing:
                if p.is_symlink(): p.unlink()
                np.save(str(p), lp16)
                assert p.exists() and not p.is_symlink(), p
                n_written += 1
                rec = dict(kind='tcache_repair149', cid=cid, shape=list(lp16.shape),
                           sha256=C.sha256_file(p))
                C.append(C.RES / 'step3_tcache_repair149.jsonl', rec)
                print('wrote', cid, lp16.shape, 't', round(time.time() - t0, 1), flush=True)
            else:
                if p.exists():
                    old = np.load(p, mmap_mode='r')
                    eq = old.shape == lp16.shape and np.array_equal(np.asarray(old), lp16)
                    checks.append((cid, bool(eq)))
                    if not eq:
                        raise RuntimeError(f'existing teacher cache mismatch {cid}')
        del lps
    print('REPAIR149 DONE written', n_written, 'verified existing', len(checks), 'all_equal', all(x[1] for x in checks), 'wall', round(time.time() - t0, 1), flush=True)
    assert n_written == 17


if __name__ == '__main__':
    main()
