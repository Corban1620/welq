"""exp133 Step 1: zero-pickle safetensors round-trip, wheel-free loader audit,
convert/pull CLI synthetic proof, and live v127 vision+MTP forward parity."""
from __future__ import annotations
import os, sys, json, time, shutil, subprocess, gc, io, re
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt133/results'
WORK = ROOT / 'exp_opt/exp_opt133/work'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
IMGS = ROOT / 'exp_opt/exp_opt132/work/test_imgs'
RES.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
OUT = RES / 'step1_safetensors133.jsonl'
OUT2 = RES / 'step1_convert_pull133.jsonl'


def append(out, rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def disk_free_gib():
    return round(shutil.disk_usage(ROOT).free / 2**30, 3)


def load_no_torch(path):
    import torch
    orig = torch.load
    calls = {'n': 0}
    def bad(*a, **k):
        calls['n'] += 1
        raise RuntimeError('torch.load called during safetensors reload')
    torch.load = bad
    try:
        from welq.io.checkpoint import load_struct_safetensors
        got = load_struct_safetensors(path)
        return got, calls['n']
    finally:
        torch.load = orig


def roundtrip_one(name, obj, dst_path, rows, temp_tracker, extra=None):
    from welq.io.checkpoint import save_struct_safetensors, compare_structs
    t0 = time.time()
    info = save_struct_safetensors(dst_path, obj)
    temp_tracker['current'][str(dst_path)] = info['bytes']
    temp_tracker['peak'] = max(temp_tracker['peak'],
                               sum(temp_tracker['current'].values()))
    got, nload = load_no_torch(dst_path)
    cmp = compare_structs(obj, got)
    rec = dict(kind='roundtrip133', name=name, n_tensors=info['n_tensors'],
               source_bytes=int(extra.get('source_bytes', 0)) if extra else 0,
               target_bytes=info['bytes'], sha256=info['sha256'],
               names_equal=cmp['names_equal'], shape_dtype_equal=cmp['shape_dtype_equal'],
               bit_error=cmp['bit_error'], max_abs=cmp['max_abs'],
               torch_load_calls=nload, elapsed_s=round(time.time() - t0, 3),
               temp_deleted=False, pass_all=bool(cmp['pass_all'] and nload == 0))
    if extra:
        rec.update({k: v for k, v in extra.items() if k not in rec})
    rows.append(rec)
    return rec, info


def main():
    import torch
    import numpy as np
    from welq.io.checkpoint import (load_struct_safetensors, save_struct_safetensors,
                                    compare_structs, convert_pt_file, convert_checkpoint,
                                    verify_directory, pull_hf_checkpoint, _load_lm_head_raw)
    for out in (OUT, OUT2):
        if out.exists():
            out.unlink()
    df0 = disk_free_gib()
    rows = []
    tracker = {'current': {}, 'peak': 0}
    tmp_files = []

    # non_layer = fixed_text.pt + embed_tokens.bin
    fixed = torch.load(str(V127 / 'fixed_text.pt'), map_location='cpu', weights_only=False)
    raw = np.memmap(str(V127 / 'embed_tokens.bin'), dtype=np.uint16, mode='r')
    embed = torch.from_numpy(np.asarray(raw).reshape(-1, 2048).copy())
    non_obj = {'fixed_text': fixed, 'embed_tokens': embed}
    dst = WORK / 'tmp_non_layer.safetensors'; tmp_files.append(dst)
    rec, info = roundtrip_one('non_layer', non_obj, dst, rows, tracker,
                              dict(source_bytes=int((V127 / 'fixed_text.pt').stat().st_size +
                                                    (V127 / 'embed_tokens.bin').stat().st_size)))
    del fixed, raw, embed, non_obj
    dst.unlink(); tracker['current'].pop(str(dst), None); rec['temp_deleted'] = True
    append(OUT, rec)

    # layers 00 and 25
    for tag in ('layer_00', 'layer_25'):
        obj = torch.load(str(V127 / f'{tag}.pt'), map_location='cpu', weights_only=False)
        dst = WORK / f'tmp_{tag}.safetensors'; tmp_files.append(dst)
        rec, info = roundtrip_one(tag, obj, dst, rows, tracker,
                                  dict(source_bytes=int((V127 / f'{tag}.pt').stat().st_size)))
        del obj
        dst.unlink(); tracker['current'].pop(str(dst), None); rec['temp_deleted'] = True
        append(OUT, rec)
        gc.collect()

    # lm_head_int6 (bin+meta -> safetensors)
    lm_obj = _load_lm_head_raw(V127)
    dst = WORK / 'tmp_lm_head_int6.safetensors'; tmp_files.append(dst)
    rec, info = roundtrip_one('lm_head_int6', lm_obj, dst, rows, tracker,
                              dict(source_bytes=int((V127 / 'lm_head_int6.bin').stat().st_size)))
    del lm_obj
    dst.unlink(); tracker['current'].pop(str(dst), None); rec['temp_deleted'] = True
    append(OUT, rec)

    # mtp + vision safetensors (kept briefly for live parity; total 1.28 GiB < 1.5 GiB)
    mtp_dst = WORK / 'tmp_mtp_welq.safetensors'; tmp_files.append(mtp_dst)
    mtp_obj = torch.load(str(MTP), map_location='cpu', weights_only=False)
    rec, info = roundtrip_one('mtp_welq', mtp_obj, mtp_dst, rows, tracker,
                              dict(source_bytes=int(MTP.stat().st_size)))
    del mtp_obj; gc.collect(); append(OUT, rec)
    vis_dst = WORK / 'tmp_vision_welq.safetensors'; tmp_files.append(vis_dst)
    vis_obj = torch.load(str(VISION), map_location='cpu', weights_only=False)
    rec, info = roundtrip_one('vision_welq', vis_obj, vis_dst, rows, tracker,
                              dict(source_bytes=int(VISION.stat().st_size)))
    del vis_obj; gc.collect(); append(OUT, rec)

    # ---- CLI convert synthetic 2-layer directory + fake pull ----
    src = WORK / 'synth133_src'; dst = WORK / 'synth133_dst'
    for d in (src, dst):
        if d.exists():
            shutil.rmtree(d)
    src.mkdir()
    torch.save({'format': 'layertest', 'layer': 0, 'tensors': {
        'a.weight': {'kind': 'raw', 'tensor': torch.randn(4, 3, dtype=torch.bfloat16)}},
        'experts': {}, 'meta': {'tb_mode': 2}}, str(src / 'layer_00.pt'))
    torch.save({'format': 'layertest', 'layer': 1, 'tensors': {
        'b.weight': {'kind': 'raw', 'tensor': torch.randint(0, 100, (5,), dtype=torch.uint16)}},
        'experts': {}, 'meta': {'tb_mode': 2}}, str(src / 'layer_01.pt'))
    torch.save({'tensors': {'hc_norm.weight': torch.randn(8, dtype=torch.bfloat16)}},
               str(src / 'fixed_text.pt'))
    (np.arange(16 * 2048, dtype=np.uint16) % 1000).tofile(src / 'embed_tokens.bin')
    V = 4; cols = 16; pb = V * cols * 6 // 8
    meta = dict(rows=V, cols=cols, payload_bytes=pb, scales_offset=pb,
                scales_bytes=V * 2, file=str(src / 'lm_head_int6.bin'))
    (src / 'lm_head_int6.bin').write_bytes(bytes(range(256))[:pb + 2 * V])
    json.dump(meta, open(src / 'lm_head_meta.json', 'w'))
    (src / 'engram_had128_nf4.bin').write_bytes(b'\x01' * 66 * 8)
    (src / 'checkpoint_meta.json').write_text('{"x": 1}')
    cmd = [sys.executable, '-m', 'welq.cli', 'convert', '--src', str(src), '--dst', str(dst),
           '--in-place-stream', '--verify']
    env = os.environ.copy(); env['PYTHONPATH'] = str(ROOT)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
    ver = verify_directory(dst) if r.returncode == 0 else dict(ok=False)
    # verify CLI help includes convert/pull and pull function with fake hub
    h = subprocess.run([sys.executable, '-m', 'welq.cli', '--help'], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=60)
    fake_dst = WORK / 'synth133_pull_dst'
    if fake_dst.exists():
        shutil.rmtree(fake_dst)
    import huggingface_hub
    orig_dl = huggingface_hub.snapshot_download
    def fake_dl(repo_id=None, local_dir=None, **kw):
        shutil.copytree(dst, local_dir, dirs_exist_ok=True)
        return local_dir
    huggingface_hub.snapshot_download = fake_dl
    try:
        pull_res = pull_hf_checkpoint('synthetic/welq-test', fake_dst)
    finally:
        huggingface_hub.snapshot_download = orig_dl
    rec_cli = dict(kind='convert_pull133', cli_convert_rc=r.returncode,
                   cli_convert_stdout=r.stdout[-300:], cli_convert_stderr=r.stderr[-300:],
                   files=sorted(p.name for p in dst.iterdir()),
                   manifest_ok=bool(ver.get('ok')), manifest_files=ver.get('n_files'),
                   help_has_convert=('convert' in h.stdout), help_has_pull=('pull' in h.stdout),
                   pull_verified=bool(pull_res.get('verified')),
                   pull_files=len(list(fake_dst.iterdir())) if fake_dst.exists() else 0,
                   elapsed_s=round(time.time() - t0, 3),
                   pass_all=bool(r.returncode == 0 and r.stdout and ver.get('ok') and
                                 'convert' in h.stdout and 'pull' in h.stdout and
                                 pull_res.get('verified')))
    append(OUT2, rec_cli)
    shutil.rmtree(src); shutil.rmtree(dst); shutil.rmtree(fake_dst, ignore_errors=True)

    # ---- live v127 engine forward parity: pt vision+mtp vs safetensors ----
    df_before_live = disk_free_gib()
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.engine.qwen4_mtp import Qwen4MTP
    from welq.engine.qwen4_spec import Qwen4SpecSession
    from welq.engine.qwen4_vision import load_processor, processor_apply_chat_template
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps()
    md = resolve_model_dir(V127)
    tok = load_qwen4_tokenizer(md)
    proc = load_processor(md)
    meta_img = json.load(open(IMGS / 'meta.json'))['ocr_code']
    from PIL import Image
    im = Image.open(IMGS / meta_img['file']).convert('RGB')
    out = processor_apply_chat_template(
        proc, [{'role': 'user', 'content': [{'type': 'image', 'image': im},
                                            {'type': 'text', 'text': meta_img['prompt']}]}],
        add_generation_prompt=True, reasoning_effort='off')
    ids = [int(x) for x in out['input_ids'][0].tolist()]
    mm_t = out['mm_token_type_ids'][0].to(torch.long)
    pv = out['pixel_values']; grid = out['image_grid_thw']
    mm = dict(pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_t)

    def run_live(vision_path, mtp_path, monkey):
        gc.collect(); torch.cuda.empty_cache()
        eng = Qwen4Engine(str(V127), max_ctx=2048, kv_dtype='int4', verbose=False,
                          model_dir=md, vision_path=str(vision_path))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        nload = 0
        orig_load = torch.load
        if monkey:
            def bad(*a, **k):
                nonlocal nload
                nload += 1
                raise RuntimeError('torch.load called loading safetensors')
            torch.load = bad
        try:
            eng.load_vision(cpu_offload=False)
            mtp = Qwen4MTP(eng, mtp_path, max_ctx=2048, kv_mode=3, verbose=False)
        finally:
            if monkey:
                torch.load = orig_load
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
        sess.prewarm()
        sess.prefill_cached(ids, chunk_size=256, cache=None, sync=True, sample=False, mm=mm)
        logits = eng.get_logits_cpu().clone()
        em, rec = sess.step()
        emitted = [int(x) for x in em[:8]]
        res = dict(logits=logits, emitted=emitted, torch_load_calls=nload,
                   image_tokens=int(mm_t.sum().item()))
        del sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()
        return res

    try:
        base = run_live(VISION, MTP, False)
        safe = run_live(vis_dst, mtp_dst, True)
        a, b = base['logits'], safe['logits']
        identical = bool(torch.equal(a, b))
        cos = 1.0 if identical else float(torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=0))
        mx = 0.0 if identical else float((a - b).abs().max())
        rec_live = dict(kind='live_parity133', ckpt='v127', max_ctx=2048, kv_dtype='int4',
                        vision_path='vision_welq.safetensors',
                        mtp_path='mtp_welq.safetensors',
                        image_tokens=base['image_tokens'],
                        logits_identical=identical,
                        logits_cos=round(cos, 6), logits_max_abs=mx,
                        emitted_match=base['emitted'] == safe['emitted'],
                        emitted=base['emitted'][:8],
                        torch_load_calls_safetensors_load=int(safe['torch_load_calls']),
                        pass_all=bool(identical and cos >= 1.0 - 1e-12 and mx == 0.0 and
                                      base['emitted'] == safe['emitted'] and
                                      safe['torch_load_calls'] == 0))
        append(OUT, rec_live)
    finally:
        for p in tmp_files:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        tracker['current'].clear()
        gc.collect(); torch.cuda.empty_cache()
    for rec in rows:
        rec['temp_deleted'] = True
    # rewrite roundtrip rows metadata with disk info + peak footprint
    all_rows = [json.loads(l) for l in open(OUT) if l.strip()]
    df_after = disk_free_gib()
    with open(OUT, 'w') as f:
        for r in all_rows:
            if r.get('kind') == 'roundtrip133':
                r['temp_deleted'] = True
                r['disk_free_before_gib'] = df0
                r['disk_free_after_gib'] = df_after
                r['temp_peek_gib'] = round(tracker['peak'] / 2**30, 4)
                r['pass_all'] = bool(r['names_equal'] and r['shape_dtype_equal'] and
                                     r['bit_error'] == 0.0 and r['max_abs'] == 0.0 and
                                     r['torch_load_calls'] == 0 and r['temp_deleted'])
            f.write(json.dumps(r, sort_keys=True) + '\n')
    summary = dict(kind='safetensors_summary133', disk_free_before_gib=df0,
                   disk_free_after_gib=df_after, disk_free_live_gib=df_before_live,
                   temp_peak_gib=round(tracker['peak'] / 2**30, 4),
                   all_roundtrip_bit_exact=all(
                       r['bit_error'] == 0.0 and r['max_abs'] == 0.0 and
                       r['names_equal'] and r['shape_dtype_equal'] and
                       r['torch_load_calls'] == 0
                       for r in all_rows if r.get('kind') == 'roundtrip133'),
                   n_roundtrip=int(sum(1 for r in all_rows if r.get('kind') == 'roundtrip133')),
                   live_parity_ok=any(r.get('kind') == 'live_parity133' and r.get('pass_all')
                                      for r in all_rows))
    append(OUT, summary)


if __name__ == '__main__':
    main()
