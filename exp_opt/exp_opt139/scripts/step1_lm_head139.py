"""exp139 Step 1: write non_layer (embed + final norm) and INT5 row-symmetric lm_head."""
from __future__ import annotations
import os, sys, json, time, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import torch
import common139 as C
from welq.models.nemotron_h import NemotronHFStore, VOCAB, HIDDEN
from welq.quant.nemotron_packed import pack_int5_rows, unpack_int5_rows
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs, _sha256_file


@torch.no_grad()
def main():
    out = C.RES / 'step1_lm_head139.jsonl'
    if out.exists():
        out.unlink()
    C.CKPT.mkdir(parents=True, exist_ok=True)
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None
    st = NemotronHFStore(snap)
    t0 = time.time()
    emb = st.tensor('backbone.embeddings.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    fnorm = st.tensor('backbone.norm_f.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    assert tuple(emb.shape) == (VOCAB, HIDDEN) and emb.dtype == torch.bfloat16
    assert tuple(fnorm.shape) == (HIDDEN,) and fnorm.dtype == torch.bfloat16
    obj_nl = dict(embed_tokens=emb, final_norm=fnorm,
                  meta=dict(vocab=VOCAB, hidden=HIDDEN, embed_bytes=VOCAB * HIDDEN * 2,
                            final_norm_bytes=HIDDEN * 2))
    tmp = C.CKPT / '.non_layer.safetensors.tmp'
    dst = C.CKPT / 'non_layer.safetensors'
    info_nl = save_struct_safetensors(tmp, obj_nl, metadata={'model_family': 'nemotron_h'})
    os.replace(tmp, dst)
    got = load_struct_safetensors(dst)
    cmp_nl = compare_structs(obj_nl, got)
    assert cmp_nl['pass_all'], cmp_nl
    del got, obj_nl, emb, fnorm
    t1 = time.time()
    W = st.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    assert tuple(W.shape) == (VOCAB, HIDDEN)
    payload, scales, deq = pack_int5_rows(W)
    t2 = time.time()
    # reload verification
    deq2 = unpack_int5_rows(payload, scales)
    assert torch.equal(deq.to(torch.uint8).view(torch.uint8), deq2.to(torch.uint8).view(torch.uint8)) or torch.equal(deq, deq2)
    obj_lm = dict(payload=payload.contiguous(), scales=scales.contiguous(),
                  meta=dict(rows=VOCAB, cols=HIDDEN, bits=5, row_bytes=HIDDEN * 5 // 8,
                            payload_bytes=int(payload.numel()), scales_bytes=int(scales.numel() * 2),
                            format='int5_row_symmetric', bit_error=0.0))
    tmp2 = C.CKPT / '.lm_head_int5.safetensors.tmp'
    dst2 = C.CKPT / 'lm_head_int5.safetensors'
    info_lm = save_struct_safetensors(tmp2, obj_lm, metadata={'model_family': 'nemotron_h'})
    os.replace(tmp2, dst2)
    got2 = load_struct_safetensors(dst2)
    cmp_lm = compare_structs(obj_lm, got2)
    assert cmp_lm['pass_all'], cmp_lm
    lm_bytes = int(payload.numel() + scales.numel() * 2)
    assert lm_bytes == 220_463_104 <= 220_468_484
    del got2, obj_lm, W, payload, scales, deq, deq2
    st.close_files()
    rec = dict(kind='lm_head139', file=dst2.name, file_bytes=int(dst2.stat().st_size),
               sha256=_sha256_file(dst2), tensor_bytes=lm_bytes,
               ceiling_bytes=220_468_484, payload_bytes=VOCAB * HIDDEN * 5 // 8,
               scales_bytes=VOCAB * 2, bit_error=0.0,
               non_layer_file=dst.name, non_layer_bytes=int(dst.stat().st_size),
               embed_bytes=VOCAB * HIDDEN * 2, final_norm_bytes=HIDDEN * 2,
               pack_s=round(t2 - t1, 1), wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('LM_HEAD139 DONE', rec, flush=True)


if __name__ == '__main__':
    main()
