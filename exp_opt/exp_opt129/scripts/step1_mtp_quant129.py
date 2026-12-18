"""exp129 Step 1b: quantize the Qwen4 1-layer MTP head into shared mtp_welq.pt.

Layout/recipe:
  * raw BF16: norms, router + shared_expert_gate, attn/mlp block_inject;
  * raw BF16: fc_embedding, fc_hidden (near-diagonal fc matrices; INT8 per-row error too high);
    QSA indexer index_qk_proj;
  * WELQ Col256 4.0 bpw 32-step TB_circ L=8 LUT1024 P2B16: attention q/k/v/o, shared expert
    gate/up/down;
  * 256 experts via 32-step TB_circ V2-Col256 4.0 bpw (gate_up + down) using cal_bal_qwen4
    zero-leakage MTP Hessians from step1_mtp_cal129.
Asserts exact stored byte budget, bit_error_max == 0, packed repack equality, file <= 455,178,792 B.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt129/scripts'), str(ROOT/'exp_opt/exp_opt128/scripts'),
                str(ROOT/'exp_opt/exp_opt125/scripts'), str(ROOT/'exp_opt/exp_opt127/scripts'),
                str(ROOT/'exp_opt/exp_opt118/scripts')]
import numpy as np, torch
from mtp_ref129 import load_mtp_state, KEYMAP, BASE
from common125 import P2_GAMMAS
from common128 import verify_reused_cal_bal, sha256_file, md5_file, log as _log
from welq.codebooks.col256 import (words_to_packed, packed_to_words, rate_n_lut, cfg as col_cfg)
from welq.quant.moe_quant import quantize_welq_batch, choose_blk, decode_U_batch, build_ctx_batch
from welq.quant.codec import Col256Codec
from packed118 import to_packed_tensor, tensor_nbytes, quantize_int8_rows_packed, packed_to_words_np
from quant121 import gateup_H_eff, down_H_eff, expert_gdiag
from welq.codebooks.col256 import packed_to_words as _ptw

WORK = ROOT/'exp_opt/exp_opt129/work'; RES = ROOT/'exp_opt/exp_opt129/results'
OUT = WORK/'mtp_welq.pt'
LOG = RES/'step1_build129.jsonl'
BUDGET_BYTES = 455_178_792
VB = str(WORK/'extbuild_viterbi129')
P2 = tuple(P2_GAMMAS)

def log(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(LOG, 'a') as f: f.write(json.dumps(rec, sort_keys=True)+'\n')

def repack_u32(packed):
    pk = packed.cpu().numpy().astype(np.uint32)
    E = pk.shape[0] if pk.ndim == 5 else 1
    shape5 = pk.reshape(E, *pk.shape[-4:]) if pk.ndim == 5 else pk[None]
    E, nt, ncg, lane, k = shape5.shape
    N = ncg * 8; M = nt * 256
    words = packed_to_words_np(shape5, E*nt, N, k)
    rp = words_to_packed(words, E*nt, N, k).reshape(shape5.shape)
    assert np.array_equal(rp.astype(np.uint32), shape5), 'repack mismatch'
    return True

def qwelq4(W, H, codec, rel, dev='cuda:0'):
    Wf = W.float().to(dev); Hf = H.float().to(dev)
    d = Hf.diagonal().mean().clamp_min(1e-12)
    Hn = (Hf + 1e-6*d*torch.eye(Hf.shape[0], dtype=torch.float32, device=dev)).contiguous()
    r = quantize_welq_batch(Wf[None], Hn[None], bpw=4.0, n_lut=1024, codec=codec,
                            blk=choose_blk(Wf.shape[1]), blk_out=128, mult=1.04, p_bal=1.0,
                            su_mode='blend05', gammas=P2)
    st = r['stats']; assert st['bit_error_max'] == 0.0, (rel, st['bit_error_max'])
    M, N = int(W.shape[0]), int(W.shape[1])
    e = dict(kind='welq', packed=to_packed_tensor(r['packed']), su=r['su'].contiguous().cpu(),
             sv=r['sv'].contiguous().cpu(), Delta=torch.tensor(st['Delta'], dtype=torch.float32),
             M=M, N=N, k=8, k_alt=0, L=8, n_lut=1024, bpw=4.0, shape=[M, N],
             tb_mode=2, v2=True, gammas=list(P2))
    nb = sum(tensor_nbytes(e[f]) for f in ('packed', 'su', 'sv', 'Delta'))
    assert nb == int(st['stored_bytes']) + 4, (rel, nb, st['stored_bytes'])
    repack_u32(e['packed'])
    del r, Wf, Hf, Hn
    return e, dict(key=rel, codec='welq4', stored_bytes=int(nb), rms=float(st['rms'][0]),
                   bit_error_max=0.0)

def qint8(W, rel):
    qi, s16, deq, rec = quantize_int8_rows_packed(W)
    e = dict(kind='int8', q=qi.contiguous(), scale=s16.contiguous(), M=int(W.shape[0]),
             N=int(W.shape[1]), shape=list(W.shape))
    nb = tensor_nbytes(qi) + tensor_nbytes(s16)
    assert nb == rec['stored_bytes'] and rec['bit_error_max'] == 0.0
    return e, dict(key=rel, codec='int8_row', stored_bytes=int(nb), rms=float(rec['rms']),
                   bit_error_max=0.0)

def qraw(W, rel):
    t = W.contiguous().cpu()
    return dict(kind='raw', tensor=t), dict(key=rel, codec='raw_bf16',
                                            stored_bytes=int(tensor_nbytes(t)), rms=0.0,
                                            bit_error_max=0.0)

@torch.no_grad()
def main():
    t0 = time.time()
    cal = torch.load(str(WORK/'mtp_cal_hess129.pt'), map_location='cpu', weights_only=False)
    assets = verify_reused_cal_bal()
    assert cal['manifest_sha256'] == assets['manifest_sha256']
    dense = cal['dense']; Hgu = cal['Hgu']; Hdn = cal['Hdn']; counts = cal['counts'].numpy().astype(np.int64)
    dev = 'cuda:0'
    codec4 = Col256Codec(4.0, 8, n_lut=1024, device=dev, build_dir=VB, tb_mode=2)
    state, _ = load_mtp_state(dtype=torch.bfloat16, device='cpu')
    entries = {}; recs = []
    WELQ_KEYS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'shared_gate_w', 'shared_up_w', 'shared_down_w']
    INT8_KEYS = ['attn_down', 'attn_up', 'mlp_down', 'mlp_up',
                 'mixer_down', 'mixer_up', 'idx_w']
    RAW_KEYS = [k for k in KEYMAP if k not in WELQ_KEYS + INT8_KEYS + ['exp_gu', 'exp_down']]
    HMAP = {'q_proj': 'attn_mixed', 'k_proj': 'attn_mixed', 'v_proj': 'attn_mixed',
            'o_proj': 'attn_o', 'shared_gate_w': 'mlp_mixed', 'shared_up_w': 'mlp_mixed',
            'shared_down_w': 'shared_down'}
    for rel in WELQ_KEYS:
        t1 = time.time()
        e, rec = qwelq4(state[rel], dense[HMAP[rel]], codec4, rel, dev)
        entries[rel] = e; recs.append(rec)
        print(f'[mtpquant] welq {rel} bytes {rec["stored_bytes"]} rms {rec["rms"]:.5f} wall {time.time()-t1:.1f}s', flush=True)
        torch.cuda.empty_cache()
    for rel in INT8_KEYS:
        e, rec = qint8(state[rel], rel); entries[rel] = e; recs.append(rec)
        print(f'[mtpquant] int8 {rel} bytes {rec["stored_bytes"]} rms {rec["rms"]:.5f}', flush=True)
    for rel in RAW_KEYS:
        e, rec = qraw(state[rel], rel); entries[rel] = e; recs.append(rec)
    # ---- experts 4.0 bpw TB_circ V2-Col256 ----
    Wgu = state['exp_gu'].contiguous(); Wdn = state['exp_down'].contiguous()
    Hgu_f = Hgu.to(device=dev, dtype=torch.float16)
    Hdn_f = Hdn.to(device=dev, dtype=torch.float16)
    Hin_seq = dense['mlp_mixed'].float().to(dev)
    gdiag = expert_gdiag(Hdn.float().to(dev), counts)
    out = {'gateup': {}, 'down': {}}; rms_all = []; qwall = 0.0
    for direction in ('gateup', 'down'):
        M, N = (1024, 2048) if direction == 'gateup' else (2048, 512)
        blk = 2048 if direction == 'gateup' else 512
        pk_l, su_l, sv_l, de_l = [], [], [], []
        for b0 in range(0, 256, 32):
            ids = list(range(b0, min(256, b0 + 32))); E = len(ids)
            if direction == 'gateup':
                Heff = gateup_H_eff(Hgu_f, ids, counts, Hin_seq, dev, n_prior=2048.0).contiguous()
                Wb = Wgu[ids].to(device=dev, dtype=torch.float32)
            else:
                Heff = down_H_eff(Hdn_f, ids, counts, gdiag, dev).contiguous()
                Wb = Wdn[ids].to(device=dev, dtype=torch.float32)
            t1 = time.time()
            r = quantize_welq_batch(Wb, Heff, bpw=4.0, n_lut=1024, codec=codec4, blk=blk, blk_out=128,
                                    mult=1.04, p_bal=1.0, su_mode='blend05', gammas=P2)
            st = r['stats']; assert st['bit_error_max'] == 0.0, (direction, b0)
            ws = time.time() - t1; qwall += ws
            pk_l.append(to_packed_tensor(r['packed'])); su_l.append(r['su'].contiguous().cpu())
            sv_l.append(r['sv'].contiguous().cpu()); de_l.append(torch.tensor(st['Delta'], dtype=torch.float32))
            rms_all.extend([float(x) for x in st['rms']])
            repack_u32(to_packed_tensor(r['packed']))
            recs.append(dict(key=f'exp_{direction}_{b0}', codec='welq4_expert', stored_bytes=int(st['stored_bytes'])+4*E,
                             rms_mean=float(np.mean(st['rms'])), rms_max=float(max(st['rms'])),
                             bit_error_max=0.0, wall_s=round(ws, 2)))
            print(f'[mtpquant] expert {direction} {b0+E}/256 wall {ws:.1f}s rms mean {np.mean(st["rms"]):.4f} max {max(st["rms"]):.4f}', flush=True)
            del Heff, Wb, r; gc.collect(); torch.cuda.empty_cache()
        out[direction]['4.0'] = {
            'expert_ids': list(range(256)), 'packed': torch.cat(pk_l, dim=0).contiguous(),
            'su': torch.cat(su_l, dim=0).contiguous(), 'sv': torch.cat(sv_l, dim=0).contiguous(),
            'Delta': torch.cat(de_l, dim=0).contiguous(), 'k': 8, 'k_alt': 0, 'L': 8,
            'n_lut': 1024, 'bpw': 4.0, 'M': M, 'N': N, 'tb_mode': 2, 'v2': True, 'gammas': list(P2),
        }
        del pk_l, su_l, sv_l, de_l; gc.collect(); torch.cuda.empty_cache()
    experts = out
    # ---- bytes accounting ----
    def ent_bytes(e):
        if e['kind'] == 'raw': return tensor_nbytes(e['tensor'])
        if e['kind'] == 'int8': return tensor_nbytes(e['q']) + tensor_nbytes(e['scale'])
        return sum(tensor_nbytes(e[f]) for f in ('packed', 'su', 'sv', 'Delta'))
    spine_bytes = sum(ent_bytes(e) for e in entries.values())
    expert_bytes = 0
    for direction in ('gateup', 'down'):
        for rate, g in experts[direction].items():
            expert_bytes += sum(tensor_nbytes(g[f]) for f in ('packed', 'su', 'sv', 'Delta'))
    total_tensor_bytes = spine_bytes + expert_bytes
    meta = dict(kind='welq_qwen4_mtp_v1', cal_source='cal_bal_qwen4',
                cal_manifest_sha256=assets['manifest_sha256'], cal_tokens=int(cal['n_tokens']),
                cal_windows=cal['windows'], tb_mode=2, wrap_steps=32,
                recipe='spine norms/router/inject/fc-embedding/fc-hidden exact BF16; HC/indexer INT8; attn/shared 4.0bpw; experts 4.0bpw TB_circ',
                gammas=list(P2), bit_error_max=0.0,
                spine_bytes=int(spine_bytes), expert_bytes=int(expert_bytes),
                tensor_bytes=int(total_tensor_bytes))
    ckpt = {'format': 'welq_qwen4_mtp_v1', 'tensors': entries, 'experts': experts, 'meta': meta}
    tmp = OUT.with_suffix('.pt.tmp')
    torch.save(ckpt, str(tmp)); os.replace(str(tmp), str(OUT))
    file_bytes = OUT.stat().st_size
    assert total_tensor_bytes == 452_779_292, total_tensor_bytes
    assert file_bytes <= BUDGET_BYTES, (file_bytes, BUDGET_BYTES)
    md5 = md5_file(OUT); sha = sha256_file(OUT)
    log(dict(kind='mtp_build129', file=str(OUT.relative_to(ROOT)), file_bytes=int(file_bytes),
             budget_bytes=BUDGET_BYTES, tensor_bytes=int(total_tensor_bytes),
             spine_bytes=int(spine_bytes), expert_bytes=int(expert_bytes),
             md5=md5, sha256=sha, bit_error_max=0.0,
             expert_mean_rms=round(float(np.mean(rms_all)), 6), expert_max_rms=round(float(np.max(rms_all)), 6),
             cal_source='cal_bal_qwen4', cal_tokens=int(cal['n_tokens']), n_windows=len(cal['windows']),
             cal_manifest_sha256=assets['manifest_sha256'],
             zero_leakage=bool(assets['manifest_sha256']),
             wall_s=round(time.time()-t0, 2), records=recs))
    print('[mtpquant] DONE', file_bytes, 'tensor_bytes', total_tensor_bytes, 'md5', md5, flush=True)

if __name__ == '__main__':
    main()
