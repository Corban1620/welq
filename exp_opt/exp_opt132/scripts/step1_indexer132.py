"""exp132 Step 1: 32-bit radix-select indexer unit test up to G=65,536 (256K ctx)."""
from __future__ import annotations
import os, sys, json, torch
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import get_decode_ext


@torch.no_grad()
def main():
    ext = get_decode_ext(); torch.manual_seed(0); dev = 'cuda'
    rows = []
    for G, pos in [(8192, 32770), (16384, 65539), (32768, 131075), (65536, 262143)]:
        maxg = G + 8
        qidx = torch.randn(512, device=dev); gk = torch.randn((maxg, 128), device=dev)
        scores = torch.zeros(maxg, device=dev)
        pos_t = torch.tensor([pos], dtype=torch.int32, device=dev)
        sel = torch.empty(2051, dtype=torch.int32, device=dev)
        bc = torch.zeros(1, dtype=torch.int32, device=dev); bg = torch.zeros(1, dtype=torch.int32, device=dev)
        ext.qsa_select(qidx, gk, scores, pos_t, sel, maxg, bc, bg); torch.cuda.synchronize()
        sc = torch.zeros(G, device=dev)
        for h in range(4):
            sc += torch.relu(torch.matmul(gk[:G], qidx[h * 128:(h + 1) * 128]))
        sc = sc * (128.0 ** -0.5)
        _, top = torch.topk(sc, 512, largest=True, sorted=False)
        got = (sel[:2048].reshape(512, 4)[:, 0] // 4)
        ok = set(got.cpu().tolist()) == set(top.cpu().tolist())
        tail = (pos + 1) & 3
        tail_ok = all(int(sel[2048 + i]) == G * 4 + i for i in range(tail))
        rec = dict(kind='step1_indexer132', G=G, max_pos=pos, top512_match=bool(ok),
                   tail_match=bool(tail_ok), pass_all=bool(ok and tail_ok))
        rows.append(rec); print(json.dumps(rec, sort_keys=True), flush=True)
    with open(ROOT / 'exp_opt/exp_opt132/results/step1_indexer132.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
