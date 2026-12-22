"""exp144 Step 1: build/ablate Qwen3-4B 36L Col256 checkpoints fast/hq/hq+BlockScale/ultra."""
from __future__ import annotations
import os, sys, json, time, shutil, subprocess, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import common144 as C


def run_cli(args, log):
    cmd = [sys.executable, '-u', '-m', 'welq.cli', 'quantize'] + args
    print('[build144] RUN', ' '.join(cmd), flush=True)
    with open(log, 'a') as f:
        p = subprocess.run(cmd, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        tail = open(log).read().splitlines()[-40:]
        raise RuntimeError(f'CLI failed rc={p.returncode}: ' + '\n'.join(tail))


def collect_result(checkpoint_dir: Path, label: str, kind='build144'):
    d = json.load(open(checkpoint_dir / 'quantize_result.json'))
    cfg = json.load(open(checkpoint_dir / 'welq_config.json'))
    # inspect all layer files reload metadata / bytes
    from welq.io.checkpoint import load_struct_safetensors, tensor_map, _sha256_file
    layer_recs = []
    for L in range(int(d['n_layers'])):
        p = checkpoint_dir / f'layer_{L:02d}.safetensors'
        raw = load_struct_safetensors(p)
        m = raw['meta']
        tm = tensor_map(raw)
        tbytes = int(sum(v.numel() * v.element_size() for v in tm.values()))
        layer_recs.append(dict(layer=L, file_bytes=int(p.stat().st_size), tensor_bytes=tbytes,
                               layer_tensor_bytes_meta=int(m.get('layer_tensor_bytes', -1)),
                               layer_matrix_bytes=int(m['layer_matrix_bytes']),
                               matrix_ceiling_bytes=int(m['matrix_ceiling_bytes']),
                               slack_bytes=int(m['slack_bytes']),
                               bit_error_max=float(m['bit_error_max']),
                               rates=m.get('rates', {})))
        del raw, tm
    lm = load_struct_safetensors(checkpoint_dir / 'lm_head.safetensors')
    lm_meta = lm['meta']
    lm_tensor_bytes = int(sum(v.numel() * v.element_size() for v in lm.values() if hasattr(v, 'numel')))
    del lm
    nl = load_struct_safetensors(checkpoint_dir / 'non_layer.safetensors')
    nl_tensor_bytes = int(sum(v.numel() * v.element_size() for v in nl.values() if hasattr(v, 'numel')))
    del nl
    rec = dict(kind=kind, label=label, mode=d['mode'], checkpoint=str(checkpoint_dir),
               n_layers=int(d['n_layers']), target_bpw=float(d['target_bpw']),
               matrix_ceiling_bytes=int(d['matrix_ceiling_bytes']),
               layer_tensor_ceiling_bytes=int(d['layer_tensor_ceiling_bytes']),
               total_layer_matrix_bytes=int(d['total_layer_matrix_bytes']),
               total_layer_ceiling=int(d['total_layer_ceiling']),
               total_slack_bytes=int(d['total_slack_bytes']),
               max_layer_slack_bytes=int(d['max_layer_slack_bytes']),
               all_layer_ceilings_ok=bool(d['all_layer_ceilings_ok']),
               all_slack_le_2mb=bool(d['all_slack_le_2mb']),
               bit_error_max=float(d['bit_error_max']),
               allocator=d['allocator'], rate_counts=d['rate_counts'],
               allocation_info=d['allocation_info'], noise_curve=d.get('noise_curve'),
               lm_head=lm_meta, lm_head_tensor_bytes=int(lm_tensor_bytes),
               non_layer_tensor_bytes=int(nl_tensor_bytes),
               layer_recs=layer_recs,
               stage3=d.get('stage3'),
               all_layer_reload_bit_error_zero=bool(all(x['bit_error_max'] == 0.0 for x in layer_recs)),
               all_layer_tensor_bytes_match=bool(all(x['tensor_bytes'] == x['layer_matrix_bytes'] + (x['layer_tensor_bytes_meta'] - x['layer_matrix_bytes']) and x['tensor_bytes'] == x['layer_tensor_bytes_meta'] for x in layer_recs)),
               cfg_mode=cfg.get('mode'), recipe=d.get('config'),
               quantize_result_sha256=_sha256_file(checkpoint_dir / 'quantize_result.json'),
               welq_config_sha256=_sha256_file(checkpoint_dir / 'welq_config.json'),
               wall_s=float(d.get('wall_s', 0.0)))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-hq', action='store_true')
    args = ap.parse_args()
    out_path = C.RES / 'step1_build144.jsonl'
    if out_path.exists(): out_path.unlink()
    snap = C.find_snap()
    fast = C.CKPTS / 'fast'; hq = C.CKPTS / 'hq'
    hq_scale = C.CKPTS / 'hq_scale'; ultra = C.CKPTS / 'ultra'
    assert (fast / 'quantize_result.json').exists(), 'fast build missing'
    noise = C.WORK / 'noise_col256.json'
    if not args.skip_hq and not (hq / 'quantize_result.json').exists():
        run_cli(['--mode', 'hq', '--model-dir', str(snap), '--output-dir', str(hq),
                 '--calibration-dir', str(C.CAL), '--target-bpw', '2.25',
                 '--block-mode', 'col256', '--cold-floor-bpw', '2.0', '--spine-mode', 'trellis',
                 '--noise-curve', str(noise), '--resume'], C.WORK / 'build_hq.log')
    assert (hq / 'quantize_result.json').exists()
    # copies for ablation: hq -> hq+BlockScale -> ultra (hq codes unchanged; ultra reuses identical block-scaled layers)
    for dst in (hq_scale, ultra):
        if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(hq, hq_scale)
    run_cli(['--mode', 'ultra', '--model-dir', str(snap), '--output-dir', str(hq_scale),
             '--calibration-dir', str(C.CAL), '--teacher-dir', str(C.TEACHER), '--target-bpw', '2.25',
             '--block-mode', 'col256', '--cold-floor-bpw', '2.0', '--spine-mode', 'trellis',
             '--noise-curve', str(noise), '--scale-tune-steps', '200', '--tail-polish-steps', '0',
             '--resume'], C.WORK / 'build_hq_scale.log')
    shutil.copytree(hq_scale, ultra)
    run_cli(['--mode', 'ultra', '--model-dir', str(snap), '--output-dir', str(ultra),
             '--calibration-dir', str(C.CAL), '--tail-manifest', str(C.TAIL),
             '--teacher-dir', str(C.TEACHER), '--target-bpw', '2.25',
             '--block-mode', 'col256', '--cold-floor-bpw', '2.0', '--spine-mode', 'trellis',
             '--noise-curve', str(noise), '--scale-tune-steps', '0', '--tail-polish-steps', '200',
             '--resume'], C.WORK / 'build_ultra.log')
    labels = [('fast', fast), ('hq', hq), ('hq+BlockScale', hq_scale), ('ultra', ultra)]
    recs = {}
    for label, d in labels:
        rec = collect_result(d, label)
        C.append(out_path, rec); recs[label] = rec
    # verify stage3 artifacts zero extra tensor bytes vs hq (layer tensor counts unchanged)
    hq_layer_sizes = [(x['file_bytes'], x['tensor_bytes']) for x in recs['hq']['layer_recs']]
    for label in ('hq+BlockScale', 'ultra'):
        sizes = [(x['file_bytes'], x['tensor_bytes']) for x in recs[label]['layer_recs']]
        assert sizes == hq_layer_sizes, (label, 'layer file/tensor bytes changed')
        assert recs[label]['lm_head_tensor_bytes'] == recs['hq']['lm_head_tensor_bytes']
        assert recs[label]['non_layer_tensor_bytes'] == recs['hq']['non_layer_tensor_bytes']
        assert recs[label]['bit_error_max'] == 0.0
    print('BUILD144 DONE', {l: {k: recs[l][k] for k in ('total_layer_matrix_bytes','total_slack_bytes','max_layer_slack_bytes','bit_error_max')} for l in recs}, flush=True)


if __name__ == '__main__':
    main()
