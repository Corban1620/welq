"""exp163 v1.0: assemble release manifest from verified fresh results."""
from __future__ import annotations
import os, sys, json, time, subprocess, hashlib, platform
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common163 as C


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
    gates_p = C.RES / 'gates163.json'
    gates = json.loads(gates_p.read_text()) if gates_p.exists() else None
    base = json.loads((C.RES / 'step0_manifest_base163.jsonl').read_text().splitlines()[0])
    prot_rows = C.rows(C.RES / 'step7_protected163.jsonl')
    p_sum = [r for r in prot_rows if r.get('kind') == 'protected_summary163']
    p_sum = p_sum[-1] if p_sum else {}
    ck_verify = {r['tier']: r for r in prot_rows if r.get('kind') == 'exp162_ckpt_verify163'}
    # current metadata hashes (fresh, read-only)
    names = ('welq_config.json', 'SHA256SUMS', 'config.json', 'generation_config.json',
             'tokenizer.json', 'tekken.json', 'tokenizer_config.json',
             'chat_template.jinja', 'configuration_nemochonk.py')
    tiers = {}
    for t in C.TIERS:
        ck = C.CKPT[t]
        b = base['locked_tiers'][t]
        meta = {}
        for fn in names:
            fp = ck / fn
            if fp.exists():
                meta[fn] = dict(bytes=int(fp.stat().st_size), sha256=sha_file(fp))
        files = sorted(f for f in ck.iterdir() if f.is_file())
        v = ck_verify.get(t, {})
        tiers[t] = dict(
            path=str(ck), repo_relative=str(ck.relative_to(ROOT)),
            model_family='nemochonk', format=b.get('kind'), tier=t,
            n_layers=b['n_layers'], file_count=len(files),
            disk_bytes=sum(int(f.stat().st_size) for f in files),
            text_bytes=b['text_bytes'], total_text_ceiling=b['total_text_ceiling'],
            total_text_slack=b['total_text_slack'], buckets=b['buckets'],
            sha256sums_entries=b['sha256sums_entries'],
            sha256sums_verified=v.get('sha256sums', {}).get('verified'),
            sha256sums_ok=bool(v.get('ok')),
            read_only_checksum_pass=bool(v.get('ok')),
            metadata_sha256=meta)
    v146b = base['v146']
    v146 = C.FROZEN146
    vmeta = {}
    for fn in names:
        fp = v146 / fn
        if fp.exists():
            vmeta[fn] = dict(bytes=int(fp.stat().st_size), sha256=sha_file(fp))
    dfl = C.DFLASH153
    dmodel = dfl / 'model_int8.safetensors'
    dcfg = json.loads((dfl / 'welq_dflash2_int8_config.json').read_text())
    df = dict(
        path=str(dfl), repo_relative=str(dfl.relative_to(ROOT)),
        model_file='model_int8.safetensors',
        model_bytes=int(dmodel.stat().st_size),
        model_sha256=sha_file(dmodel),
        model_md5=base['dflash2_int8']['model_md5'],
        config_sha256=sha_file(dfl / 'welq_dflash2_int8_config.json'),
        format=dcfg.get('format'), source=dcfg.get('source'),
        frozen_read_only_ok=bool(p_sum.get('dflash_extra_ok') and
                                 p_sum.get('dflash_metadata_ok')))
    # quality locked reference from exp162
    comp_rows = C.rows(C.ROOT / 'exp_opt/exp_opt162/results/step3_compare162.jsonl')
    comp = [r for r in comp_rows if r.get('kind') == 'compare162'][-1]
    quality = {}
    for t in C.TIERS:
        r = comp['models']['welq' + C.TAG[t]]
        quality[t] = dict(
            label=r['label'], bytes=r['bytes'],
            mean_kl=r['overall']['mean_kl'], median_kl=r['overall']['median_kl'],
            p90_kl=r['overall']['p90_kl'], top1_pct=r['overall']['top1_pct'],
            quant_ppl=r['overall']['quant_ppl'],
            wt2_quant_ppl=r['wt2']['quant_ppl'],
            wt2_median_kl=r['wt2']['median_kl'],
            wt2_mean_kl=r['wt2']['mean_kl'])
    refs = {}
    for k in ('v146', 'sc260', 'sc312', 'ab302'):
        r = comp['models'][k]
        refs[k] = dict(
            label=r.get('label', k), bytes=r.get('bytes'),
            mean_kl=r['overall']['mean_kl'], median_kl=r['overall']['median_kl'],
            p90_kl=r['overall']['p90_kl'], top1_pct=r['overall']['top1_pct'],
            quant_ppl=r['overall']['quant_ppl'],
            wt2_quant_ppl=r['wt2']['quant_ppl'],
            wt2_median_kl=r['wt2']['median_kl'],
            wt2_mean_kl=r['wt2']['mean_kl'])
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(ROOT),
                                       text=True).strip()
    except Exception:
        head = None
    docs = {}
    for rel in ('README.md', 'RELEASE_v1.0.md', 'exp_opt/exp_opt163/README.md'):
        fp = ROOT / rel
        if fp.exists():
            txt = fp.read_text()
            docs[rel] = dict(bytes=int(fp.stat().st_size), lines=len(txt.splitlines()),
                             sha256=sha_file(fp))
    all_ok = bool(gates and gates.get('pass_all') and p_sum.get('all_ok'))
    manifest = dict(
        manifest_format='welq-release-manifest-v1',
        release='WELQ v1.0.0',
        version='1.0.0',
        release_tag=None,
        release_tag_status='not_created_pending_cascade3_and_glimmer_engine_passes',
        nemo_chonk_release_ready=all_ok,
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        git_head_at_generation=head,
        status='PASS' if all_ok else 'HONEST_PARTIAL',
        gate_pass_all=all_ok,
        gates_file='exp_opt/exp_opt163/results/gates163.json',
        gates_sha256=sha_file(gates_p) if gates_p.exists() else None,
        checks=(gates or {}).get('checks'),
        hardware=dict(
            gpu='AMD Radeon RX 9070 XT (gfx1201, 16 GB)',
            gpu_arch='gfx1201', host_ram_gb=32,
            platform=platform.platform()),
        software=dict(
            python=platform.python_version(),
            torch='2.15.0+rocm10.2.0', hip='7.17.26434',
            pinned_engine_commit='ba4019097d2b117145d1830500af6686980c48e5'),
        locked_checkpoints=tiers,
        v146_reference=dict(
            path=str(v146), repo_relative=str(v146.relative_to(ROOT)),
            text_bytes=v146b['text_bytes'],
            total_text_ceiling=v146b['total_text_ceiling'],
            total_text_slack=v146b['total_text_slack'],
            metadata_sha256=vmeta,
            metadata_match=bool(p_sum.get('v146_metadata_ok'))),
        dflash2_int8=df,
        protected=dict(
            tags_unchanged=p_sum.get('tags'),
            all_unchanged=p_sum.get('all_unchanged'),
            all_ok=p_sum.get('all_ok'),
            exp153_dflash_ok=p_sum.get('dflash_extra_ok'),
            exp162_ckpts_ok=p_sum.get('exp162_ckpts_ok'),
            v146_metadata_ok=p_sum.get('v146_metadata_ok'),
            dflash_metadata_ok=p_sum.get('dflash_metadata_ok')),
        quality_locked_exp162_quality_gate='HONEST_PARTIAL_QUALITY_LIMITATIONS',
        quality=quality, quality_references=refs,
        key_measurements={
            'parity': {t: gates['parity']['summaries'].get(t) for t in C.TIERS} if gates else None,
            'fp32_parity': {t: gates['fp32_parity']['summaries'].get(t) for t in C.TIERS} if gates else None,
            'spec_peak_max_gib': gates['spec_bench'].get('peak_max_gib') if gates else None,
            'auto_gate': gates['spec_bench'].get('auto_gate') if gates else None,
            'explicit_300_dflash': gates['spec_bench'].get('explicit_300_dflash') if gates else None,
            'core': {t: {k: gates['core']['summaries'][t].get(k) for k in
                         ('k0', 'k0_min', 'prefill2k_tok_s', 'peak_reserved_gib',
                          'rss_gib', 't3_zero', 'graph_eager_maxdiff')}
                     for t in (*C.TIERS, 'v146')} if gates and len(gates['core']['summaries']) >= 4 else None,
            'niah': {t: (gates['niah']['per_tier'].get(t) or {}).get('status') for t in C.TIERS} if gates else None,
            'live_serving': gates['live'].get('n_tests') if gates else None,
            'hip_functions': (gates or {}).get('kernel_audit', {}).get('summary', {}).get('n_functions'),
            'pytest': (gates or {}).get('pytest', {}).get('summary'),
            'disk_free_gib': (gates or {}).get('cleanup', {}).get('summary', {}).get('disk_free_after_gib'),
        },
        source_audit=(gates or {}).get('source', {}).get('summary'),
        release_docs=docs,
        honest_limitations=[
            'Quality remains the locked exp162 HONEST PARTIAL verdict: 2.50 loses WT2 PPL/median KL to sc260 and v146; 3.00 loses WT2 PPL to sc312; strict WT2 ladder fails only 2.50 WT2 PPL. All 11-domain Mean/Median/Top-1 and byte ceilings pass.',
            'v1.0.0 git tag is intentionally NOT created/pushed in exp163: NemoChonk is release-ready, tagging is pending the Cascade 3 and Glimmer engine passes.',
            'Raw post-DFlash headroom is physical VRAM headroom (no bitrate/tier normalization). On the canonical 16 GB spec runtime (6.60 GiB T1 reserve, 14.80 GiB dynamic-T1 budget, 64 MiB safety) raw headroom is ~0.88-0.90 GiB, so auto resolves to lookup on all three tiers.',
        ],
    )
    out = C.RES / 'v1_0_manifest.json'
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print('WROTE', out, 'status', manifest['status'], 'gate_pass_all', all_ok,
          'bytes', out.stat().st_size)


if __name__ == '__main__':
    main()
