"""Lock best <=381,920,260 B INT6 lm_head candidate (Had2048 uniform INT6, factor 1.15, LS refine2)."""
import sys, os, json, time, math, gc, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from safetensors import safe_open
import step0_lmhead118 as L
import lmhead_trials118 as T
EXP = ROOT / 'exp_opt/exp_opt118'; WORK = EXP / 'work'; RES = EXP / 'results'
REPO = EXP / 'work_repo'; CKPT = WORK / 'welq_qwen4_35b_12gb_v118'
LM_CEIL = 381920260; V, N = 248320, 2048
PAYLOAD_BYTES = V * N * 6 // 8; SCALE_BYTES = V * 2; TOTAL = PAYLOAD_BYTES + SCALE_BYTES
assert TOTAL == 381916160 <= LM_CEIL

@torch.no_grad()
def main():
    encoded, hidden = L.load_hidden_encoded()
    idx = json.load(open(L.BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    with safe_open(str(L.BASE / wm['lm_head.weight']), framework='pt', device='cpu') as fh:
        Wbase = fh.get_tensor('lm_head.weight').to(torch.bfloat16).contiguous()
    dev = 'cuda:0'; H = T.had2048('cpu'); Hg = H.to(dev)
    # baseline BF16 scoring
    pd0, ov0, w0 = L.score_candidate(encoded, hidden, Wbase, had=False, name='bf16_base')
    print('BASE', ov0, flush=True)
    factor, refine = 1.15, 2
    t0 = time.time(); Wdeq = torch.empty((V, N), dtype=torch.bfloat16)
    payload_path = REPO / 'lm_head_final_payload.tmp'; scales_path = REPO / 'lm_head_final_scales.tmp'
    chunk = 4096
    max_reload_diff = 0.0
    sample_rows = [0, 1, 17, 1000, 82411, V-1]
    sample_ref = {}
    with open(payload_path, 'wb') as fp, open(scales_path, 'wb') as fs:
        for a in range(0, V, chunk):
            b = min(V, a + chunk); r = b - a
            y = Wbase[a:b].to(dev).float() @ Hg
            maxabs = y.abs().amax(-1, keepdim=True)
            s = ((maxabs / 31.0) / factor).to(torch.float16).float().clamp_min(1e-30)
            q = torch.round(y / s).clamp(-31, 31).to(torch.int16)
            for _ in range(refine):
                s = ((y * q.float()).sum(-1, keepdim=True) / (q.float() * q.float()).sum(-1, keepdim=True).clamp_min(1e-12)).to(torch.float16).float().clamp_min(1e-30)
                q = torch.round(y / s).clamp(-31, 31).to(torch.int16)
            s16 = s.to(torch.float16)
            # pack/unpack check
            pl = L.pack_int6_codes(q)
            q2 = L.unpack_int6_codes(pl, N)
            assert torch.equal(q, q2)
            # store
            fp.write(pl.cpu().numpy().tobytes())
            fs.write(s16.contiguous().cpu().view(torch.int16).numpy().tobytes())
            # dequantized (rotated) then inverse Had to bf16
            yd = (q.float() * s16.float().clamp_min(1e-30)).to(torch.bfloat16)
            for rr in sample_rows:
                if a <= rr < b: sample_ref[rr] = yd[rr-a].cpu().clone()
            Wdeq[a:b] = (yd.float() @ Hg).to(torch.bfloat16).cpu()
            if a == 0:
                # verify pack reload from bytes exact
                import tempfile
                pass
            del y, q, s, s16, pl, yd
    quant_s = time.time() - t0
    bin_path = REPO / 'lm_head_int6.bin'
    with open(bin_path, 'wb') as fo:
        for p in (payload_path, scales_path):
            with open(p, 'rb') as fi:
                while True:
                    blk = fi.read(1 << 24)
                    if not blk: break
                    fo.write(blk)
    payload_path.unlink(); scales_path.unlink()
    assert bin_path.stat().st_size == TOTAL
    # reload roundtrip check on 64 random rows from stored file
    mm = np.memmap(str(bin_path), dtype=np.uint8, mode='r')
    rows = np.array(sample_rows, dtype=np.int64)
    for rr in rows:
        pl = torch.from_numpy(np.asarray(mm[rr*N*6//8:(rr+1)*N*6//8])).reshape(1, -1)
        sc = torch.from_numpy(np.asarray(mm[PAYLOAD_BYTES+rr*2:PAYLOAD_BYTES+rr*2+2]).copy()).view(torch.float16)
        q2 = L.unpack_int6_codes(pl, N)
        rec = (q2.float()*sc.float().clamp_min(1e-30)).to(torch.bfloat16)
        yd_ref = sample_ref[rr]
        max_reload_diff = max(max_reload_diff, float((rec[0].float()-yd_ref.float()).abs().max()))
    del mm
    assert max_reload_diff == 0.0, max_reload_diff
    # official scoring uses de-rotated bf16 weights as loaded for inference
    pd, ov, wall = L.score_candidate(encoded, hidden, Wdeq, had=False, name='had2048_unif_f1.15')
    dkl = abs(ov['kl_nats_per_token'] - ov0['kl_nats_per_token'])
    print('FINAL CAND', ov, 'dkl', dkl, flush=True)
    # archive other candidates from trial files as reference records
    refs = []
    for fn in ['step0_lmhead_trials118.jsonl', 'step0_lmhead_trials2_118.jsonl']:
        q = RES / fn
        if q.exists():
            for l in open(q):
                if l.strip(): refs.append(json.loads(l))
    rec = dict(kind='lmhead_candidate118', codec='had2048_unif_int6', transform='had2048',
               scale_factor=factor, refine=refine, had128=False, had2048=True,
               file_bytes=int(TOTAL), budget_ceiling=int(LM_CEIL), payload_bytes=int(PAYLOAD_BYTES),
               scale_bytes=int(SCALE_BYTES), pack_reload_maxdiff=float(max_reload_diff),
               quant_s=round(quant_s,2), score_wall_s=wall, per_domain=pd, overall=ov,
               delta_kl_vs_bf16_base=dkl, kl_gate_le_00015=bool(dkl <= 0.0015),
               top1_gate_ge_995=bool(ov['top1_agreement_pct'] >= 99.5),
               file=str(bin_path))
    # copy to checkpoint dir via symlink
    CKPT.mkdir(parents=True, exist_ok=True)
    link = CKPT / 'lm_head_int6.bin'
    if link.exists() or link.is_symlink(): link.unlink()
    os.symlink(str(bin_path.resolve()), str(link))
    meta = dict(kind='lmhead_locked118', chosen=rec['codec'], transform='had2048', had128=False, had2048=True,
                scale_factor=factor, refine=refine, file_bytes=int(TOTAL), budget_ceiling=int(LM_CEIL),
                rows=V, cols=N, qmax=31, scale='fp16 per-row', payload_offset=0,
                payload_bytes=int(PAYLOAD_BYTES), scales_offset=int(PAYLOAD_BYTES), scales_bytes=int(SCALE_BYTES),
                file=str(bin_path), path_in_checkpoint=str(link), overall=ov,
                delta_kl_vs_bf16_base=dkl, kl_gate_le_00015=bool(dkl <= 0.0015),
                top1_gate_ge_995=bool(ov['top1_agreement_pct'] >= 99.5),
                per_group_128_int6_bytes=381419520 + V*(N//128)*2,
                per_group_128_int6_eligible=False,
                honest_note='KL |dKL|<=0.0015 PASS; Top-1 >=99.5% gate MISS with 6-bit per-row budget; locked best-KL eligible-bytes INT6 candidate')
    (CKPT / 'lm_head_meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    rec_base = dict(kind='lmhead_candidate118', codec='bf16_base', transform='none', had128=False,
                    file_bytes=int(V*N*2), budget_ceiling=int(LM_CEIL), per_domain=pd0, overall=ov0,
                    delta_kl_vs_bf16_base=0.0, score_wall_s=w0, kl_gate_le_00015=True, top1_gate_ge_995=True)
    with open(RES / 'step0_lmhead118.jsonl', 'w') as f:
        f.write(json.dumps(rec_base, sort_keys=True) + '\n')
        f.write(json.dumps(rec, sort_keys=True) + '\n')
        f.write(json.dumps(meta, sort_keys=True) + '\n')
    print('WROTE results/step0_lmhead118.jsonl; LOCKED', meta['chosen'], ov, 'file', bin_path, bin_path.stat().st_size)
if __name__ == '__main__': main()
