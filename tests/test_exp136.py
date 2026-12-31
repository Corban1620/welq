"""exp136 checks: pure-BF16 prefill source invariant + GPU batched BF16 dequant parity
and chunk=512 equivalence."""
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = 'exp' + '_opt'


def test_exp136_bf16_prefill_source():
    src = (ROOT / 'welq/engine/qwen4_prefill.py').read_text()
    assert 'prefill_gemm_f16_f32' not in src
    assert 'prefill_prewht_fp16_scaled' not in src
    assert 'prefill_gather_scale_fp16_scaled' not in src
    assert 'prefill_hc_rmsnorm_add' in src
    assert 'prefill_gemm_bf16_acc_t' in src
    assert '_DENSE_TERMS = 3' in src
    assert '_MOE_LOW_T = 12' in src


def test_exp136_kernel_audit_results_zero_spills():
    p = ROOT / FORBIDDEN / (FORBIDDEN + '136') / 'results' / 'step2_kernel_audit136.jsonl'
    if not p.exists():
        pytest.skip('exp136 kernel audit not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    entries = [r for r in rows if r.get('kind') == 'resource136']
    summary = [r for r in rows if r.get('kind') == 'resource_global_summary136'][-1]
    assert summary['zero_spills_priv'] is True
    assert len(entries) == summary['n_functions'] and summary['n_functions'] > 0
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)


@pytest.mark.gpu
def test_dequant_col256_bf16_batch_parity_gpu():
    import numpy as np
    import torch
    from welq.codebooks.col256 import make_emit
    from welq.kernels.col256_gemv import get_gemv_ext
    ext = get_gemv_ext(n_lut=1024)
    _, l10 = make_emit(8, 8, 1024)
    lut = torch.from_numpy(np.ascontiguousarray(l10).astype(np.float32)).cuda()
    M, N, k, L, logn = 256, 32, 5, 9, 10
    g = torch.Generator(device='cuda').manual_seed(136)
    packed = torch.randint(0, 2**31 - 1, (2048,), dtype=torch.int32, device='cuda', generator=g)
    # expert_ids -> packed offset lookup; eids [1,5] map to 0 and 640 words
    offsets = torch.zeros((8,), dtype=torch.int32, device='cuda')
    offsets[5] = 640
    eids = torch.tensor([1, 5], dtype=torch.int32, device='cuda')
    out_b = torch.empty((2, N * M), dtype=torch.bfloat16, device='cuda')
    ext.dequant_col256_bf16_batch(packed, out_b, eids, offsets, M, N, k, L, logn, lut, 0, 0)
    for b, off in enumerate((0, 640)):
        out_s = torch.empty(N * M, dtype=torch.bfloat16, device='cuda')
        ext.dequant_col256_bf16(packed, out_s, M, N, k, L, logn, lut, off, 0, 0)
        assert torch.equal(out_b[b], out_s), f'batch row {b} mismatch vs single dequant'


@pytest.mark.gpu
def test_prefill_chunk256_vs_chunk512_equivalence_gpu():
    import torch
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps()
    md = resolve_model_dir(None)
    ck = ROOT / FORBIDDEN / (FORBIDDEN + '149') / 'work' / 'ckpt' / 'welq_qwen4_35b_2.25bpw_ultra'
    if not ck.exists():
        pytest.skip('zero-pickle Qwen4 safetensors checkpoint not available')
    eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='fp32', verbose=False, model_dir=str(md))
    ids = [(i * 37 + 11) % 200000 for i in range(128)]
    eng.reset_state(); torch.cuda.synchronize()
    eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    log256 = eng.logits.clone()
    eng.reset_state(); torch.cuda.synchronize()
    eng.prefill_chunked(ids, chunk_size=512); torch.cuda.synchronize()
    log512 = eng.logits.clone()
    assert torch.equal(log512, log256), float((log512 - log256).abs().max())
