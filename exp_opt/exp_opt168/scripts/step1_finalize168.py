"""exp168 Step 1 finalize: non-layer weights, INT8 lm_head, BF16 vision package,
checkpoint metadata, SHA256SUMS, byte ceilings and integrity report."""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, math, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts'),
                str(ROOT / 'exp_opt/exp_opt162/scripts'),
                str(ROOT / 'exp_opt/exp_opt149/scripts')]
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file
import common168 as C
from int8_dense162 import prep_chol, int8_ldlq_bcd_rows
from welq.models.sage_a15_stream import load_vision_state_dict

DEV = torch.device('cuda:0')
Q2K_BYTES = 13_247_184_128
Q3KS_BYTES = 15_547_036_928


def copy_or_link(src, dst):
    src = Path(src); dst = Path(dst)
    if dst.exists() or dst.is_symlink(): dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def load_src_tensor(key):
    wm = json.load(open(C.SRC / 'model.safetensors.index.json'))['weight_map']
    sh = wm[key]
    with safe_open(str(C.SRC / sh), framework='pt', device='cpu') as fh:
        return fh.get_tensor(key).clone()


def quantize_lm_head(H_head, V=248320, N=2048, chunk=4096, passes=2):
    lm = load_src_tensor('lm_head.weight').to(torch.bfloat16).contiguous()
    assert tuple(lm.shape) == (V, N), lm.shape
    H = torch.from_numpy(np.ascontiguousarray(H_head, dtype=np.float32)).to(DEV)
    chol = prep_chol(H, damp=1e-3)
    q_all = torch.empty((V, N), dtype=torch.int8)
    s_all = torch.empty((V,), dtype=torch.float16)
    t0 = time.time()
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        W = lm[r0:r1].to(DEV, dtype=torch.float32)
        q, s = int8_ldlq_bcd_rows(W, H, passes=passes, damp=1e-3, chol=chol)
        q_all[r0:r1] = q; s_all[r0:r1] = s
        del W, q, s; torch.cuda.empty_cache()
        if (r0 // chunk) % 8 == 0:
            print(f'[finalize168] lm_head rows {r1}/{V} wall={time.time()-t0:.0f}s', flush=True)
    rec = dict(rows=V, cols=N, bytes=int(q_all.numel() + s_all.numel() * 2),
               wall_s=round(time.time() - t0, 1), method='H-weighted INT8 LDLQ(2)+BCD(2)')
    return q_all.contiguous(), s_all.contiguous(), rec, lm


def save_vision(dst, shared_cache):
    if dst.resolve() == shared_cache.resolve():
        shared_cache = dst
    elif shared_cache.exists():
        copy_or_link(shared_cache, dst); return dict(bytes=int(dst.stat().st_size), cached=True)
    t0 = time.time()
    sd = load_vision_state_dict(C.SRC, prefix='model.visual.')
    # strip possible prefix if keys already relative
    out = {}
    for k, v in sd.items():
        kk = k[len('visual.'):] if k.startswith('visual.') else k
        out[kk] = v.to(torch.bfloat16).contiguous() if v.dtype.is_floating_point else v.contiguous()
    cfg = json.load(open(C.SRC / 'config.json'))
    md = {'format': 'welq_sage_a15_vision_v1', 'vision_config': json.dumps(cfg['vision_config'], sort_keys=True)}
    save_file(out, str(dst), metadata=md)
    if shared_cache.resolve() != dst.resolve():
        copy_or_link(dst, shared_cache)
    return dict(bytes=int(dst.stat().st_size), n_tensors=len(out), wall_s=round(time.time() - t0, 1), cached=False)


def main():
    t0 = time.time()
    out = C.RES / 'step1_finalize168.jsonl'
    if out.exists(): out.unlink()
    H_head = np.load(str(C.TEACHER / 'H_head.npy')).astype(np.float32)
    assert H_head.shape == (C.HIDDEN, C.HIDDEN)
    lm_q, lm_s, lm_rec, lm_bf16 = quantize_lm_head(H_head)
    del lm_bf16
    embed = load_src_tensor('model.language_model.embed_tokens.weight').to(torch.bfloat16).contiguous()
    norm = load_src_tensor('model.language_model.norm.weight').to(torch.bfloat16).contiguous()
    assert tuple(embed.shape) == (248320, 2048)
    C.TMP.mkdir(parents=True, exist_ok=True)
    # shared finalize artifacts inside work (hardlinked into each checkpoint)
    shared_dir = C.WORK / 'shared_final'
    shared_dir.mkdir(parents=True, exist_ok=True)
    save_file({'embed_tokens.weight': embed}, str(shared_dir / 'embed_tokens.safetensors'),
              metadata={'format': 'welq_sage_a15_embed_v1'})
    save_file({'norm.weight': norm}, str(shared_dir / 'final.safetensors'),
              metadata={'format': 'welq_sage_a15_final_v1'})
    save_file({'lm_head.weight': lm_q, 'lm_head.scales': lm_s},
              str(shared_dir / 'lm_head.safetensors'),
              metadata={'format': 'welq_sage_a15_lm_head_int8_v1', 'rows': str(C.VOCAB), 'cols': str(C.HIDDEN),
                        'quant_recipe': 'LDLQ2_BCD2_hweighted'})
    vis_info = save_vision(shared_dir / 'vision.safetensors', shared_dir / 'vision.safetensors')
    # optional MTP quantized file produced by step1_mtp168
    mtp_src = C.WORK / 'mtp' / 'mtp.safetensors'
    have_mtp = mtp_src.exists()
    cfg_src = json.load(open(C.SRC / 'config.json'))
    # gather per-layer byte stats from metadata
    layers_meta = {}
    for tier in C.TIERS:
        d = C.CKPT[tier]
        n_layers = 0; layer_bytes = 0; dense_b = 0; raw_b = 0; exp_b = 0
        rates = {}
        for L in range(C.N_LAYERS):
            fp = d / f'layer_{L:02d}.safetensors'
            if not fp.exists():
                raise FileNotFoundError(fp)
            with safe_open(str(fp), framework='pt', device='cpu') as fh:
                md = dict(fh.metadata() or {})
            info = json.loads(md['info'])
            meta = info['meta']
            n_layers += 1; layer_bytes += int(fp.stat().st_size)
            dense_b += int(meta['dense_bytes']); raw_b += int(meta['raw_bytes'])
            exp_b += int(meta['expert_bytes'])
            for r, cnt in meta['rate_counts'].items():
                rates[str(r)] = rates.get(str(r), 0) + int(cnt)
        layers_meta[tier] = dict(n_layers=n_layers, layer_bytes=layer_bytes,
                                 dense_bytes=dense_b, raw_bytes=raw_b, expert_bytes=exp_b,
                                 rate_counts=rates)
    # populate checkpoints
    report = []
    for tier in C.TIERS:
        d = C.CKPT[tier]; d.mkdir(parents=True, exist_ok=True)
        for fn in ('embed_tokens.safetensors', 'final.safetensors', 'lm_head.safetensors', 'vision.safetensors'):
            copy_or_link(shared_dir / fn, d / fn)
        if have_mtp:
            copy_or_link(mtp_src, d / 'mtp.safetensors')
        for fn in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
                   'preprocessor_config.json', 'processor_config.json', 'video_preprocessor_config.json'):
            srcf = C.SRC_ROOT / fn
            if srcf.exists():
                copy_or_link(srcf, d / fn)
        cfg = dict(format='welq_sage_a15_v1', model_family='sage_a15', architecture='qwen3_5_moe',
                   base_model='InternScience/Sage-A1.5', tier=tier,
                   n_layers=C.N_LAYERS, hidden_size=C.HIDDEN, vocab_size=C.VOCAB,
                   n_experts=C.N_EXPERTS, top_k=C.TOP_K, moe_intermediate_size=C.MOE_INTER,
                   shared_expert_intermediate_size=C.SHARED_INTER,
                   embed_file='embed_tokens.safetensors', final_file='final.safetensors',
                   lm_head_file='lm_head.safetensors', vision_file='vision.safetensors',
                   mtp_file=('mtp.safetensors' if have_mtp else None),
                   tokenizer_subdir='.', chat_format='sage_a15_qwen3_5_canonical_168',
                   source_revision='0e3205cf441cf01df0c0d238cc4738d0e43b4ca7',
                   quant_recipe='dense8+lm8 INT8 H-LDLQ+BCD; routed experts WELQ Col256 P2B16; MTP q4.0/int8'
                   )
        (d / 'welq_config.json').write_text(json.dumps(cfg, indent=2, sort_keys=True))
        # sizes & ceilings (text bytes exclude vision tower)
        files = sorted([f for f in d.iterdir() if f.is_file() and f.name not in ('SHA256SUMS',)])
        text_files = [f for f in files if f.name != 'vision.safetensors']
        text_bytes = sum(int(f.stat().st_size) for f in text_files)
        total_bytes = sum(int(f.stat().st_size) for f in files)
        vision_bytes = int((d / 'vision.safetensors').stat().st_size)
        ceiling = Q2K_BYTES if tier == '2.25' else Q3KS_BYTES
        meta = dict(kind='finalize168', tier=tier, text_bytes=text_bytes,
                    total_with_vision_bytes=total_bytes, vision_bytes=vision_bytes,
                    competitor_file_bytes=ceiling, competitor='Q2_K' if tier == '2.25' else 'Q3_K_S',
                    text_margin_bytes=int(ceiling - text_bytes),
                    text_under_competitor=bool(text_bytes < ceiling),
                    lm_head=lm_rec, vision=vis_info, mtp_included=bool(have_mtp),
                    layers=layers_meta[tier], n_files=len(files),
                    disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 1))
        # write checkpoint_meta then SHA256SUMS over all files including checkpoint_meta
        meta['sha256sums_entries'] = len(files) + 1
        (d / 'checkpoint_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True))
        files = sorted([f for f in d.iterdir() if f.is_file() and f.name != 'SHA256SUMS'])
        lines = []
        for f in files:
            h = hashlib.sha256()
            with open(f, 'rb') as fh:
                while True:
                    b = fh.read(32 * 2**20)
                    if not b: break
                    h.update(b)
            lines.append(f'{h.hexdigest()}  {f.name}')
        (d / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
        C.append(out, meta)
        report.append(meta)
        print('[finalize168]', tier, 'text_bytes', text_bytes, 'margin', meta['text_margin_bytes'],
              'vision', vision_bytes, 'total', total_bytes, 'under', meta['text_under_competitor'], flush=True)
    print('FINALIZE168 DONE', round(time.time() - t0, 1), flush=True)
    assert all(r['text_under_competitor'] for r in report), [(r['tier'], r['text_bytes'], r['competitor_file_bytes']) for r in report]


if __name__ == '__main__':
    main()
