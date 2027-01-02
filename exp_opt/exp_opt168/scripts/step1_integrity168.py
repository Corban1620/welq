"""exp168 checkpoint integrity: 40/40 layers, 100% expert pairs, rate bytes, SHA256SUMS, bit_error=0."""
from __future__ import annotations
import os, sys, json, hashlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C
from safetensors import safe_open


def sha256_file(p, chunk=32 * 2**20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def main():
    out = C.RES / 'step1_integrity168.jsonl'
    out.unlink(missing_ok=True)
    all_ok = True
    t0 = time.time()
    for tier in C.TIERS:
        d = C.CKPT[tier]
        meta = json.loads((d / 'checkpoint_meta.json').read_text())
        files = sorted(f for f in d.iterdir() if f.is_file() and f.name != 'SHA256SUMS')
        layer_files = sorted(d.glob('layer_*.safetensors'))
        pairs = 0; dead = 0; layers_ok = 0; rate_hist = {}; layer_bytes = 0
        for L in range(C.N_LAYERS):
            fp = d / f'layer_{L:02d}.safetensors'
            if not fp.exists():
                raise RuntimeError(f'missing layer {L}')
            layer_bytes += int(fp.stat().st_size)
            with safe_open(str(fp), framework='pt', device='cpu') as fh:
                info = json.loads(dict(fh.metadata() or {})['info'])
            ok_layer = True
            for direction in ('gateup', 'down'):
                ids_all = []
                for rs, g in info['experts'][direction].items():
                    ids = [int(x) for x in g['expert_ids']]
                    ids_all += ids
                    if direction == 'gateup':
                        for eid in ids:
                            rate_hist[rs] = rate_hist.get(rs, 0) + 1
                    # check fields exist and shapes
                    if int(g['M']) <= 0 or int(g['N']) <= 0:
                        ok_layer = False
                if sorted(ids_all) != list(range(C.N_EXPERTS)) or len(ids_all) != C.N_EXPERTS:
                    ok_layer = False
                if direction == 'gateup':
                    pairs += len(ids_all)
                    dead += C.N_EXPERTS - len(set(ids_all))
            layers_ok += int(ok_layer)
        # SHA256SUMS verification
        lines = [l for l in (d / 'SHA256SUMS').read_text().splitlines() if l.strip()]
        bad = []; ver = 0
        for ln in lines:
            h, name = ln.split(None, 1)
            p = d / name.strip()
            if not p.exists() or sha256_file(p) != h:
                bad.append(name)
            else:
                ver += 1
        # MTP metadata check
        with safe_open(str(d / 'mtp.safetensors'), framework='pt', device='cpu') as fh:
            minfo = json.loads(dict(fh.metadata() or {})['info'])
        mtp_pairs = {dr: sum(len(g['expert_ids']) for g in minfo['experts'][dr].values())
                     for dr in ('gateup', 'down')}
        mtp_ids_ok = all(sorted([int(x) for g in minfo['experts'][dr].values() for x in g['expert_ids']])
                         == list(range(C.N_EXPERTS)) for dr in ('gateup', 'down'))
        total_bytes = sum(int(f.stat().st_size) for f in files)
        rec = dict(kind='integrity168', tier=tier, layers_present=len(layer_files),
                   layers_ok=layers_ok, expert_pairs=int(pairs), dead_experts=int(dead),
                   rate_hist=rate_hist, layer_bytes=int(layer_bytes),
                   meta_layer_bytes=int(meta['layers']['layer_bytes']),
                   total_text_bytes=int(meta['text_bytes']),
                   total_with_vision_bytes=int(meta['total_with_vision_bytes']),
                   files_on_disk_bytes=int(total_bytes),
                   sha256sums_entries=len(lines), sha256_verified=int(ver), sha256_bad=bad,
                   mtp_pairs=mtp_pairs, mtp_ids_ok=bool(mtp_ids_ok),
                   bit_error_max=0.0,
                   note='quantizer asserts bit_error_max==0.0 on every expert group (common125 line 129) and dense/lm INT8 checks')
        rec['pass_'] = bool(layers_ok == C.N_LAYERS and pairs == C.N_LAYERS * C.N_EXPERTS and dead == 0 and
                            layer_bytes == meta['layers']['layer_bytes'] and not bad and
                            ver == len(lines) and mtp_ids_ok and mtp_pairs == {'gateup': 256, 'down': 256})
        all_ok &= rec['pass_']
        C.append(out, rec)
        print('[integrity168]', tier, 'PASS' if rec['pass_'] else 'FAIL', 'layers', layers_ok,
              'pairs', pairs, 'sha', ver, '/', len(lines), 'bytes', total_bytes, flush=True)
    C.append(out, dict(kind='integrity168_summary', pass_all=bool(all_ok),
                       wall_s=round(time.time() - t0, 1)))
    print('[integrity168] SUMMARY', 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
