"""exp166: finalize unified v1.0.0 manifest with gates, measurements, docs, honest limitations."""
from __future__ import annotations
import os, sys, json, time, subprocess, platform, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import common166 as C


def sha_file(p, chunk=32 * 2**20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    mp = C.RES / 'v1_0_manifest.json'
    gp = C.RES / 'gates166.json'
    man = json.loads(mp.read_text())
    gates = json.loads(gp.read_text())
    base_checks = dict(man.get('checks') or {})
    ok = bool(gates.get('pass_all') and base_checks.get('all_checksums_ok'))
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT), text=True).strip()
    except Exception:
        head = None
    docs = {}
    for rel in ('README.md', 'RELEASE_v1.0.md', 'exp_opt/exp_opt166/README.md'):
        fp = ROOT / rel
        if fp.exists():
            txt = fp.read_text()
            docs[rel] = dict(bytes=int(fp.stat().st_size), lines=len(txt.splitlines()),
                             sha256=sha_file(fp))
    gates_summary = {}
    for fam in ('nemo', 'cascade', 'muse', 'servers_cli', 'source_audit', 'protected',
                'pytest', 'kernel_audit', 'manifest_checks'):
        g = gates.get(fam) or {}
        gates_summary[fam] = {k: v for k, v in g.items() if k in
                              ('pass_all', 'parity_pass', 'auto_speed_pass', 'spec_peak_pass',
                               'spec_peak_max', 'explicit_300_dflash_pass', 'core_pass',
                               'v146_pass', 'source_gve_pass', 'lossless_pass', 'mr_staged_pass',
                               'kv64k_pass', 'bench_complete', 'cli_pass', 'n_servers',
                               'n_info', 'n_run', 'n_bench', 'auto_gate', 'explicit_300_dflash',
                               'real_gate', 'copy_gate', 'summary', 'checks', 'disk_free_gib')}
    man.update(dict(
        manifest_format='welq-v1.0.0-unified-family-manifest',
        release='WELQ v1.0.0', version='1.0.0',
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        git_head_at_generation=head,
        release_tag=('v1.0.0' if ok else None),
        release_tag_status=('created_v1.0.0' if ok else 'withheld_gates_failed'),
        gate_pass_all=bool(ok), status=('PASS' if ok else 'HONEST_PARTIAL'),
        gates_file='exp_opt/exp_opt166/results/gates166.json',
        gates_sha256=sha_file(gp) if gp.exists() else None,
        checks=base_checks,
        gate_checks=gates.get('checks'),
        gates_summary=gates_summary,
        key_measurements=dict(
            nemo_auto_gate=gates.get('nemo', {}).get('auto_gate'),
            nemo_explicit_300_dflash=gates.get('nemo', {}).get('explicit_300_dflash'),
            nemo_core=gates.get('nemo', {}).get('core'),
            nemo_v146=gates.get('nemo', {}).get('v146'),
            cascade=gates.get('cascade', {}).get('tiers'),
            muse_real=gates.get('muse', {}).get('real_gate'),
            muse_copy=gates.get('muse', {}).get('copy_gate'),
            muse_kv64k=gates.get('muse', {}).get('kv64k'),
            hip_functions=gates.get('kernel_audit', {}).get('summary', {}).get('n_functions'),
            pytest=gates.get('pytest', {}).get('summary'),
            source_audit=gates.get('source_audit', {}).get('summary'),
            disk_free_gib=gates.get('manifest_checks', {}).get('disk_free_gib'),
        ),
        software=dict(
            python=platform.python_version(),
            torch='2.15.0+rocm10.2.0',
            hip='7.17.26434',
            pinned_engine_commit='ba4019097d2b117145d1830500af6686980c48e5',
        ),
        hardware=dict(
            gpu='AMD Radeon RX 9070 XT (gfx1201, 16 GB)', gpu_arch='gfx1201',
            host_ram_gb=32, platform=platform.platform()),
        release_docs=docs,
        honest_limitations=[
            'NemoChonk locked exp162 quality remains HONEST PARTIAL: 2.50 loses WT2 PPL/median KL to sc260 and WT2 PPL to v146; 3.00 loses WT2 PPL to sc312; strict WT2 ladder fails only 2.50 WT2 PPL. All 11-domain Mean/Median/Top-1 and exact byte ceilings pass.',
            'Cascade-3 locked exp151 quality vs Honkware SC remains HONEST FAIL (2.5 KL 0.068308 vs 0.044402, 2.0 KL 0.092257 vs 0.091834); strict Mean-KL ladder 3.0<2.5<2.25<2.0 passes. exp164 2D-Hadamard/ReLU^2 quant repair was rejected on honest quality and its checkpoints were removed; full 5888-expert 2D re-encode remains open. Engine strict >16K 64-split gate lands on the locked exp151 checkpoint.',
            'Muse-Glimmer locked exp138 quality is HONEST FAIL on PPL (2.3317 vs Honkware 2.2438) while winning Mean KL/Median KL/Top-1; engine exp165/166 copy T=1 emitted throughput 114.8 tok/s is 0.17% below the 115 target (requested 111.3) and DFlash draft latency remains ~14.4 ms.',
            'No checkpoint was rebuilt, re-quantized or modified; zero downloads; zero pickled .pt artifacts in production/exp166; protected assets verified unchanged.',
        ],
    ))
    mp.write_text(json.dumps(man, indent=2, sort_keys=True) + '\n')
    print('FINALIZED', mp, 'status', man['status'], 'tag', man['release_tag'],
          'bytes', mp.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
