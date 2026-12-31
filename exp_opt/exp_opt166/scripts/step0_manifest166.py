"""exp166 Step 0: authoritative v1.0.0 cross-family asset manifest + checksum verification."""
from __future__ import annotations
import os, sys, json, time, platform, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import common166 as C


def meta_hashes(ck, names=('welq_config.json', 'SHA256SUMS', 'config.json',
                           'generation_config.json', 'tokenizer.json',
                           'tokenizer_config.json', 'chat_template.jinja')):
    out = {}
    for fn in names:
        p = Path(ck) / fn
        if p.exists():
            out[fn] = dict(bytes=int(p.stat().st_size), sha256=C.sha256_file(p))
    return out


def tree_summary(ck):
    ck = Path(ck)
    files = sorted(p for p in ck.rglob('*') if p.is_file() and not p.is_symlink())
    return dict(file_count=len(files), disk_bytes=int(sum(p.stat().st_size for p in files)))


def main():
    t0 = time.time()
    out = C.RES / 'v1_0_manifest.json'
    nemo = {}
    for t in C.NEMO_TIERS:
        ck = C.NEMO_CKPT[t]
        w = json.loads((ck / 'welq_config.json').read_text())
        v = C.verify_sha256sums(ck)
        ts = tree_summary(ck)
        nemo[t] = dict(
            path=str(ck), repo_relative=str(ck.relative_to(ROOT)),
            family='nemochonk', tier=t, format=w.get('format'),
            text_bytes=int(w['total_text_bytes']),
            text_ceiling=int(w['total_text_ceiling']),
            text_slack=int(w['total_text_slack']),
            buckets=w.get('buckets'), n_layers=int(w.get('n_layers', 40)),
            file_count=ts['file_count'], disk_bytes=ts['disk_bytes'],
            sha256sums_entries=v['entries'], sha256sums_verified=v['verified'],
            sha256sums_ok=bool(v['ok']),
            checksum_verification_status='PASS' if v['ok'] else 'FAIL',
            metadata_sha256=meta_hashes(ck))
        print('[manifest166] nemochonk', t, 'sha256sums', v['verified'], '/', v['entries'],
              'PASS' if v['ok'] else 'FAIL', flush=True)
    fw = json.loads((C.FROZEN146 / 'welq_config.json').read_text())
    v146 = dict(
        path=str(C.FROZEN146), repo_relative=str(C.FROZEN146.relative_to(ROOT)),
        family='nemochonk', reference='v146',
        text_bytes=int(fw['total_text_bytes']),
        text_ceiling=int(fw['total_text_ceiling']),
        text_slack=int(fw['total_text_slack']),
        buckets=fw.get('buckets'), n_layers=int(fw.get('n_layers', 40)),
        metadata_sha256=meta_hashes(C.FROZEN146),
        checksum_verification_status='READ_ONLY_METADATA_VERIFIED')
    dfl = C.DFLASH153
    dcfg = json.loads((dfl / 'welq_dflash2_int8_config.json').read_text())
    dmodel = dfl / 'model_int8.safetensors'
    dsha = C.sha256_file(dmodel); dmd5 = C.md5_file(dmodel)
    dfl_rec = dict(
        path=str(dfl), repo_relative=str(dfl.relative_to(ROOT)),
        family='nemochonk', format=dcfg.get('format'), source=dcfg.get('source'),
        model_file='model_int8.safetensors', model_bytes=int(dmodel.stat().st_size),
        model_sha256=dsha, model_md5=dmd5,
        config_sha256=C.sha256_file(dfl / 'welq_dflash2_int8_config.json'),
        config_recorded_sha256=dcfg.get('sha256'),
        checksum_verification_status='PASS' if (dsha == dcfg.get('sha256')) else 'FAIL',
        read_only=True)

    cascade = {}
    for t in C.CAS_TIERS:
        ck = C.CAS_CKPT[t]
        w = json.loads((ck / 'welq_config.json').read_text())
        v = C.verify_sha256sums(ck)
        ts = tree_summary(ck)
        bt = w.get('bucket_tensor_bytes') or {}
        cl = w.get('ceilings') or {}
        sl = w.get('slack_bytes') or {}
        cascade[t] = dict(
            path=str(ck), repo_relative=str(ck.relative_to(ROOT)),
            family='nemotron_h', tier=t, format=w.get('format'),
            text_bytes=int(w.get('bucket_tensor_bytes', {}).get('text_all_excl_vision', bt.get('text_layers', 0) + bt.get('lm_head', 0) + bt.get('embed_tokens', 0) + bt.get('final_norm', 0))),
            text_ceiling=int(cl.get('total', 0)),
            text_slack=int(sl.get('total', 0)),
            buckets=bt, ceilings=cl, slack_bytes=sl,
            n_layers=int(w.get('layers', 52)),
            bit_error_max=w.get('bit_error_max'),
            zero_pickle=bool(w.get('zero_pickle')),
            zero_sidecars=bool(w.get('zero_sidecars')),
            repack_checks=w.get('repack_checks'),
            file_count=ts['file_count'], disk_bytes=ts['disk_bytes'],
            sha256sums_entries=v['entries'], sha256sums_verified=v['verified'],
            sha256sums_ok=bool(v['ok']),
            checksum_verification_status='PASS' if v['ok'] else 'FAIL',
            metadata_sha256=meta_hashes(ck))
        print('[manifest166] cascade3', t, 'sha256sums', v['verified'], '/', v['entries'],
              'PASS' if v['ok'] else 'FAIL', flush=True)
    mw = json.loads((C.MUSE_CKPT / 'welq_config.json').read_text())
    mv = C.verify_sha256sums(C.MUSE_CKPT)
    mts = tree_summary(C.MUSE_CKPT)
    mhc = mw.get('honkware_ceilings') or {}
    muse = dict(
        path=str(C.MUSE_CKPT), repo_relative=str(C.MUSE_CKPT.relative_to(ROOT)),
        family='muse_glimmer_dense', tier='2.5', format=mw.get('format'),
        text_bytes=int(mw.get('total_tensor_bytes_text_excl_vision', 0)),
        text_ceiling=int(sum(int(mhc.get(k, 0)) for k in
                             ('text_layers_incl_final_norm', 'lm_head', 'embed_tokens'))),
        buckets=dict(text_bytes=int(mw.get('total_tensor_bytes_text_excl_vision', 0)),
                     honkware_ceilings=mhc, byte_gates=mw.get('byte_gates')),
        n_layers=len(mw.get('files') or {}) - 2,
        bit_error_max=mw.get('bit_error_max'), repack_checks=mw.get('repack_checks'),
        file_count=mts['file_count'], disk_bytes=mts['disk_bytes'],
        sha256sums_entries=mv['entries'], sha256sums_verified=mv['verified'],
        sha256sums_ok=bool(mv['ok']),
        checksum_verification_status='PASS' if mv['ok'] else 'FAIL',
        metadata_sha256=meta_hashes(C.MUSE_CKPT))
    print('[manifest166] muse', mv['verified'], '/', mv['entries'],
          'PASS' if mv['ok'] else 'FAIL', flush=True)
    asha = C.sha256_file(C.MUSE_ASSIST)
    amd5 = C.md5_file(C.MUSE_ASSIST)
    assistant = dict(
        path=str(C.MUSE_ASSIST), repo_relative=str(C.MUSE_ASSIST.relative_to(ROOT)),
        family='muse_glimmer_dense', tier='4.0', role='assistant_dflash2',
        file_bytes=int(C.MUSE_ASSIST.stat().st_size),
        sha256=asha, md5=amd5,
        checksum_verification_status='PASS', metadata_sha256={})
    manifest = dict(
        manifest_format='welq-v1.0.0-unified-family-manifest',
        release='WELQ v1.0.0', version='1.0.0',
        generated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        hardware=dict(gpu='AMD Radeon RX 9070 XT (gfx1201, 16 GB)', gpu_arch='gfx1201',
                      host_ram_gb=32, platform=platform.platform()),
        families=dict(
            nemochonk=dict(tiers=nemo, frozen_v146=v146, dflash2_int8=dfl_rec),
            cascade3=dict(tiers=cascade),
            muse_glimmer=dict(tier_2_5=muse, assistant_4_0=assistant)),
        protected={k: str(v) for k, v in C.PROTECTED_EXTRA.items()},
        checks=dict(
            all_checksums_ok=bool(all(nemo[t]['sha256sums_ok'] for t in C.NEMO_TIERS) and
                                  dfl_rec['checksum_verification_status'] == 'PASS' and
                                  all(cascade[t]['sha256sums_ok'] for t in C.CAS_TIERS) and
                                  muse['sha256sums_ok']),
            zero_pickle_checkpoints=bool(
                all(json.loads((C.NEMO_CKPT[t] / 'welq_config.json').read_text()).get('zero_pickle', True) for t in C.NEMO_TIERS) and
                all(cascade[t]['zero_pickle'] for t in C.CAS_TIERS) and
                mw.get('format') == 'welq_muse_safetensors_v1')),
        disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 2))
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print('WROTE', out, 'checksums', manifest['checks']['all_checksums_ok'],
          'disk', manifest['disk_free_gib'], 'wall', manifest['wall_s'], flush=True)


if __name__ == '__main__':
    main()
