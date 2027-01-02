"""Unified WELQ v1.0 CLI: NemoChonk, Cascade-3, Muse-Glimmer and Qwen4 families.

Subcommands (positional or --checkpoint):
  welq run   <ckpt> --prompt "..."
  welq bench <ckpt> --prompt "..."
  welq chat  <ckpt>
  welq serve <ckpt> [--spec-mode auto|dflash|lookup|off]
  welq info  <ckpt> [--json]
  welq convert --src <dir> --dst <dir>  (zero-pickle safetensors pipeline; legacy .pt is rejected)
"""
from __future__ import annotations
import os
import argparse, sys, time, hashlib
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
EOS = 248044
DEFAULT_PROMPT = ('Question: Who wrote the play Romeo and Juliet, and in which city was '
                  'the author born?\nAnswer:')


def _ensure_tokenizer_deps():
    """The official Qwen4 tokenizer needs tiktoken (and optionally xgrammar).  If the
    active environment lacks them, honor an explicit WELQ_TOKENIZER_DEPS directory or a
    local `pydeps` directory next to the repo/package.  The engine has no such deps."""
    try:
        import tiktoken  # noqa: F401
        return
    except Exception:
        pass
    # Tokenizer-only dependencies must be importable from the active Python
    # environment (set PYTHONPATH or install tiktoken normally).  Commands that
    # do not use this tokenizer must remain import-clean without those deps.
    return


def _load_tok(model_dir):
    _ensure_tokenizer_deps()
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    return load_qwen4_tokenizer(model_dir)


def _resolve_mtp_path(arg, ckpt_dir=None):
    if arg:
        return Path(arg)
    env = os.environ.get('WELQ_MTP_PATH')
    if env:
        return Path(env)
    if ckpt_dir is not None:
        sp = Path(ckpt_dir) / 'mtp_welq.safetensors'
        if sp.exists():
            return sp
        pp = Path(ckpt_dir) / 'mtp_welq.pt'
        if pp.exists():
            return pp
    return ROOT / 'mtp_welq.pt'


def _add_engine_args(ap, include_prompt=True, include_bench=False):
    ap.add_argument('--checkpoint', required=True, help='Packed WELQ checkpoint directory')
    if include_prompt:
        ap.add_argument('--prompt', default=DEFAULT_PROMPT,
                        help='Text prompt (raw tokenized with the official Qwen4 tokenizer)')
    ap.add_argument('--max-tokens', type=int, default=32, help='Number of decode tokens')
    ap.add_argument('--max-ctx', type=int, default=8192, help='KV/context capacity (128..1049088 with tiered KV)')
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8', 'int4'], default='bf16',
                    help='KV cache storage dtype')
    if include_bench:
        ap.add_argument('--bench', action='store_true',
                        help='Run an extra warmed graph decode benchmark and print details')
    ap.add_argument('--model-dir', default=None, help='Optional Qwen4 HF model dir (config/tokenizer)')
    ap.add_argument('--chunk-size', '--prefill-chunk', dest='chunk_size', type=int, default=256,
                    help='Prefill chunk size (256 default; 8192/16384 large-chunk MoE with --prefill-head-alias)')
    ap.add_argument('--mtp', action='store_true', help='Enable native MTP speculative decoding')
    ap.add_argument('--mtp-path', default=None,
                    help='Packed MTP draft checkpoint (default: $WELQ_MTP_PATH or ./mtp_welq.pt)')
    ap.add_argument('--draft-k', type=int, default=2, choices=[1, 2, 3, 4, 5],
                    help='Number of MTP draft tokens per verify step (default 2)')
    ap.add_argument('--mtp-kmax', type=int, default=5, choices=[1, 2, 3, 4, 5])
    ap.add_argument('--mtp-conf-thresh', type=float, default=0.94,
                    help='Confidence-gated early-stop threshold (default 0.94)')
    ap.add_argument('--suffix-draft', action=argparse.BooleanOptionalAction, default=True,
                    help='Enable zero-VRAM suffix-lookup hybrid drafter')
    ap.add_argument('--spec-mode', choices=['mtp', 'dflash2', 'dmtp', 'dspine2', 'auto', 'dflash', 'lookup', 'off'], default=None,
                    help='Speculative mode: auto/dflash/lookup/off for NemoChonk/Cascade-3/Muse (legacy dflash2/dmtp aliases); Qwen mtp/dflash2/dmtp/dspine2')
    ap.add_argument('--dflash2', action='store_true', help='Shorthand for --spec-mode dflash2')
    ap.add_argument('--dflash2-path', default=None,
                    help='DFlash-2 directory (default: $WELQ_DFLASH2_PATH or exp137 work/dflash2)')
    ap.add_argument('--dflash2-quant', choices=['bf16', 'int8'], default='bf16')
    ap.add_argument('--dspark-thresh', type=float, default=None,
                    help='DSpark cumulative-confidence threshold (omit for fixed M=8)')
    ap.add_argument('--dspine2-path', default=None,
                    help='Packed 4.0-bpw DSpine2 draft directory (default exp145 work/welq_dspine2_draft_v145)')
    ap.add_argument('--kv-vram-fraction', type=float, default=1.0,
                    help='Tiered KV GPU-resident fraction of max_ctx (sinks+recent in VRAM, middle pinned DDR5)')
    ap.add_argument('--qsa-indexer-dtype', choices=['fp32', 'bf16', 'fp8'], default='fp32',
                    help='QSA indexer group-key dtype (fp8/bf16 reduce VRAM at long context)')
    ap.add_argument('--engram-offload', choices=['auto', 'ram', 'nvme'], default='auto',
                    help='WELQ-Engram-v2 host storage backend (default auto)')
    ap.add_argument('--engram-mlock', action='store_true',
                    help='Attempt to mlock the --engram-offload ram table')
    from welq.engine.offload.config import add_offload_args
    add_offload_args(ap)
    ap.add_argument('--image', action='append', default=None,
                    help='Local image path for multimodal prompt (repeatable)')
    ap.add_argument('--vision', action='store_true', help='Enable shared Qwen4 vision tower for --image')
    ap.add_argument('--vision-path', default=None,
                    help='Path to shared vision_welq.pt or vision_welq.safetensors')
    ap.add_argument('--vision-cpu-offload', action='store_true',
                    help='Keep vision tower in pinned host RAM and stage to GPU only during image encode')


def _build_and_run(args, tok, eng, spec, ids, decode_sampled=False, mm=None):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    if spec is not None:
        if mm is not None:
            spec.prefill_cached(ids, chunk_size=args.chunk_size, cache=None, sync=True,
                                sample=False, mm=mm)
        else:
            spec.prefill(ids, chunk_size=args.chunk_size, sync=True)
    else:
        if mm is not None:
            eng.reset_state()
            eng.prefill_multimodal(ids, chunk_size=args.chunk_size, **mm)
        else:
            eng.prefill_chunked(ids, chunk_size=args.chunk_size)
        torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    gen = []; decode_s = 0.0
    if spec is not None:
        t_dec = time.perf_counter()
        while len(gen) < args.max_tokens:
            if decode_sampled:
                emitted, _rec = spec.step_sampled(
                    temperature=getattr(args, 'temperature', 0.6),
                    top_p=getattr(args, 'top_p', 0.95), top_k=getattr(args, 'top_k', 0))
            else:
                emitted, _rec = spec.step()
            for t in emitted:
                if len(gen) >= args.max_tokens:
                    break
                gen.append(int(t))
                if int(t) == EOS:
                    break
            if gen and gen[-1] == EOS:
                break
        decode_s = time.perf_counter() - t_dec
    else:
        first = int(eng.get_argmax())
        cur = first
        for _ in range(args.max_tokens):
            gen.append(cur)
            t0 = time.perf_counter()
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            decode_s += time.perf_counter() - t0
            cur = int(eng.get_argmax())
    return gen, prefill_s, decode_s


@torch.no_grad()
def _run_cmd(args):
    if not (1 <= args.max_tokens <= 4096):
        raise SystemExit('--max-tokens must be in [1, 4096]')
    if not (128 <= args.max_ctx <= 1049088):
        raise SystemExit('--max-ctx must be in [128, 1049088]')
    from welq.models.registry import detect_model_family
    if detect_model_family(args.checkpoint) == 'muse_glimmer_dense':
        from welq.engine.muse_cli import run_muse_cli
        return run_muse_cli(args)
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    model_dir = resolve_model_dir(Path(args.checkpoint), args.model_dir)
    tok = _load_tok(model_dir)
    mm = None
    vp = args.vision_path
    if vp is None and getattr(args, 'vision', False):
        from welq.engine.qwen4_vision import default_vision_path
        vp = str(default_vision_path())
    if getattr(args, 'image', None):
        from welq.engine.qwen4_vision import (decode_image_ref, load_processor,
                                              processor_apply_chat_template)
        images = [decode_image_ref(p) for p in args.image]
        proc = load_processor(model_dir)
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': im} for im in images] +
                 [{'type': 'text', 'text': args.prompt}]}]
        out = processor_apply_chat_template(proc, msgs, tools=None,
                                            add_generation_prompt=True, reasoning_effort='off')
        ids = [int(x) for x in out['input_ids'][0].tolist()]
        mm = dict(pixel_values=out['pixel_values'], image_grid_thw=out['image_grid_thw'],
                  mm_token_type_ids=out['mm_token_type_ids'][0].to(torch.long))
    else:
        ids = [int(x) for x in tok.encode(args.prompt, add_special_tokens=False)]
    if not ids:
        raise SystemExit('prompt encoded to zero tokens')
    if len(ids) > args.max_ctx:
        raise SystemExit(f'prompt is {len(ids)} tokens > --max-ctx {args.max_ctx}')
    t_load = time.perf_counter()
    from welq.engine.offload.config import config_from_args
    oc = config_from_args(args)
    eng = Qwen4Engine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype,
                      verbose=False, model_dir=model_dir, vision_path=vp,
                      engram_offload=getattr(args, 'engram_offload', 'auto'),
                      engram_mlock=bool(getattr(args, 'engram_mlock', False)),
                      offload=oc.mode, vram_budget_gb=oc.vram_budget_gb,
                      ram_budget_gb=oc.ram_budget_gb, offload_cpu_threads=oc.cpu_threads,
                      prefill_head_alias=oc.prefill_head_alias,
                      engram_direct_io=oc.engram_direct_io,
                      offload_experts=oc.experts_path, offload_admit_margin=oc.admit_margin,
                      offload_policy=oc.policy,
                      kv_vram_fraction=getattr(args, 'kv_vram_fraction', 1.0),
                      qsa_indexer_dtype=getattr(args, 'qsa_indexer_dtype', 'fp32'))
    if getattr(args, 'vision_cpu_offload', False) and (getattr(args, 'image', None) or getattr(args, 'vision', False)):
        eng.load_vision(cpu_offload=True)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    spec = None
    spec_mode = getattr(args, 'spec_mode', None)
    if spec_mode is None:
        spec_mode = 'dflash2' if getattr(args, 'dflash2', False) else ('mtp' if args.mtp else None)
    if spec_mode in ('dflash2', 'dmtp'):
        from welq.engine.qwen4_dflash2 import Qwen4DFlash2, resolve_dflash2_dir
        from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession
        ddir = resolve_dflash2_dir(getattr(args, 'dflash2_path', None), args.checkpoint)
        df = Qwen4DFlash2(eng, model_dir=ddir, verbose=False,
                          quant=getattr(args, 'dflash2_quant', 'bf16'))
        mtp = None
        if spec_mode == 'dmtp':
            from welq.engine.qwen4_mtp import Qwen4MTP
            mp = _resolve_mtp_path(args.mtp_path, args.checkpoint)
            if not mp.exists():
                raise SystemExit(f'MTP checkpoint not found: {mp} (pass --mtp-path or set WELQ_MTP_PATH)')
            mtp_kv = 3 if args.kv_dtype == 'int4' else 1
            mtp = Qwen4MTP(eng, mp, max_ctx=args.max_ctx, kv_mode=mtp_kv, verbose=False)
        spec = Qwen4DFlashSession(eng, df, mtp=mtp, spec_mode=spec_mode,
                                  dspark_thresh=getattr(args, 'dspark_thresh', None),
                                  verbose=False)
    elif spec_mode == 'dspine2':
        from welq.engine.qwen4_dspine2 import Qwen4DSpine2DraftModel
        from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session, resolve_dspine2_dir
        ddir = resolve_dspine2_dir(getattr(args, 'dspine2_path', None), args.checkpoint)
        if (Path(ddir) / 'dspine2_int8_meta.json').exists():
            draft = Qwen4DSpine2DraftModel.from_int8(ddir, target_engine=None, device=eng.device)
        else:
            draft = Qwen4DSpine2DraftModel.from_packed(ddir, target_engine=None, device=eng.device)
        spec = Qwen4DSpine2Session(eng, draft, spec_mode='dspine2',
                                   dspark_thresh=getattr(args, 'dspark_thresh', None),
                                   verbose=False)
    elif args.mtp or spec_mode == 'mtp':
        from welq.engine.qwen4_mtp import Qwen4MTP
        from welq.engine.qwen4_spec import Qwen4SpecSession
        mp = _resolve_mtp_path(args.mtp_path, args.checkpoint)
        if not mp.exists():
            raise SystemExit(f'MTP checkpoint not found: {mp} (pass --mtp-path or set WELQ_MTP_PATH)')
        mtp_kv = 3 if args.kv_dtype == 'int4' else 1
        mtp = Qwen4MTP(eng, mp, max_ctx=args.max_ctx, kv_mode=mtp_kv, verbose=False)
        spec = Qwen4SpecSession(eng, mtp, K=min(args.draft_k, 5), verbose=False,
                                conf_thresh=args.mtp_conf_thresh,
                                suffix_draft=args.suffix_draft, kmax=args.mtp_kmax)
    load_s = time.perf_counter() - t_load
    gen, prefill_s, decode_s = _build_and_run(args, tok, eng, spec, ids, mm=mm)
    response = tok.decode(gen, skip_special_tokens=True)
    prefill_tok_s = len(ids) / prefill_s if prefill_s > 0 else 0.0
    decode_tok_s = args.max_tokens / decode_s if decode_s > 0 else 0.0
    alloc_gib = torch.cuda.memory_allocated() / 2**30
    res_gib = torch.cuda.memory_reserved() / 2**30
    peak_alloc_gib = torch.cuda.max_memory_allocated() / 2**30
    peak_res_gib = torch.cuda.max_memory_reserved() / 2**30
    print(f'checkpoint: {args.checkpoint}')
    print(f'kv_dtype: {args.kv_dtype}  max_ctx: {args.max_ctx}  prompt_tokens: {len(ids)}')
    print(f'response: {response}')
    print(f'prefill: {prefill_tok_s:.1f} tok/s ({len(ids)} tokens in {prefill_s:.3f} s)')
    print(f'decode: {decode_tok_s:.1f} tok/s ({args.max_tokens} tokens in {decode_s:.3f} s)')
    print(f'vram: {alloc_gib:.3f} GiB allocated, {res_gib:.3f} GiB reserved, '
          f'{peak_alloc_gib:.3f} GiB peak alloc, {peak_res_gib:.3f} GiB peak reserved')
    if getattr(args, 'bench', False):
        if spec is not None:
            n_tok = 32; spec.prefill(ids, chunk_size=args.chunk_size, sync=True)
            tw = time.perf_counter(); emitted_total = 0; acc = 0; rounds = 0
            while emitted_total < n_tok:
                em, rec = spec.step()
                emitted_total += len(em); acc += rec['accepted_drafts']; rounds += 1
            bench_wall = time.perf_counter() - tw
            print(f'bench: spec MTP K={args.draft_k} wall {emitted_total / bench_wall:.2f} tok/s '
                  f'({emitted_total} tok in {bench_wall:.3f}s, {rounds} rounds, '
                  f'accept {acc}/{rounds * args.draft_k} = '
                  f'{100.0 * acc / max(1, rounds * args.draft_k):.1f}%)  load {load_s:.2f} s')
            print(f'bench: peak_vram {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB alloc / '
                  f'{torch.cuda.max_memory_reserved() / 2**30:.3f} GiB reserved')
        else:
            n = 32
            st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
            tw = time.perf_counter(); gpu = 0.0; pre = 0.0
            for _ in range(n):
                c = int(eng.get_argmax())
                a = time.perf_counter(); eng.pre_step(c); b = time.perf_counter(); pre += (b - a) * 1e6
                st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
                gpu += st.elapsed_time(en)
            bench_wall = time.perf_counter() - tw
            print(f'bench: decode wall {n / bench_wall:.2f} tok/s  gpu {1000.0 * n / gpu:.2f} tok/s '
                  f'({gpu / n:.3f} ms/tok)  pre_step {pre / n:.2f} us  load {load_s:.2f} s')
            print(f'bench: peak_vram {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB alloc / '
                  f'{torch.cuda.max_memory_reserved() / 2**30:.3f} GiB reserved  pos {int(eng.pos.item())}')
    return 0


@torch.no_grad()
def _chat_cmd(args):
    if not (128 <= args.max_ctx <= 1049088):
        raise SystemExit('--max-ctx must be in [128, 1049088]')
    from welq.models.registry import detect_model_family
    if detect_model_family(args.checkpoint) == 'muse_glimmer_dense':
        from welq.engine.muse_cli import run_muse_cli
        return run_muse_cli(args)
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    model_dir = resolve_model_dir(Path(args.checkpoint), args.model_dir)
    tok = _load_tok(model_dir)
    vp = args.vision_path
    if vp is None and getattr(args, 'vision', False):
        from welq.engine.qwen4_vision import default_vision_path
        vp = str(default_vision_path())
    from welq.engine.offload.config import config_from_args
    oc = config_from_args(args)
    eng = Qwen4Engine(args.checkpoint, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype,
                      verbose=False, model_dir=model_dir, vision_path=vp,
                      engram_offload=getattr(args, 'engram_offload', 'auto'),
                      engram_direct_io=oc.engram_direct_io,
                      offload=oc.mode, vram_budget_gb=oc.vram_budget_gb,
                      ram_budget_gb=oc.ram_budget_gb, offload_cpu_threads=oc.cpu_threads,
                      prefill_head_alias=oc.prefill_head_alias,
                      offload_experts=oc.experts_path, offload_admit_margin=oc.admit_margin,
                      offload_policy=oc.policy,
                      kv_vram_fraction=getattr(args, 'kv_vram_fraction', 1.0),
                      qsa_indexer_dtype=getattr(args, 'qsa_indexer_dtype', 'fp32'))
    if getattr(args, 'vision_cpu_offload', False) and (getattr(args, 'image', None) or getattr(args, 'vision', False)):
        eng.load_vision(cpu_offload=True)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    sampler = None
    if not args.greedy:
        try:
            from welq.engine.native_sampling import NativeSampler
            sampler = NativeSampler(eng.ext, eng.device)
        except Exception:
            sampler = None
    history = []
    lines = [args.prompt] if args.prompt else []
    if not lines:
        if sys.stdin.isatty():
            print('welq chat (blank line or Ctrl-D to exit)', flush=True)
            while True:
                try:
                    line = input('> ')
                except (EOFError, KeyboardInterrupt):
                    break
                if not line.strip():
                    break
                lines.append(line.strip())
        else:
            lines = [l.strip() for l in sys.stdin.read().splitlines() if l.strip()]
    from welq.engine.spec_sampling import sample_next_token
    for line in lines:
        history.append(line)
        prompt = '\n'.join(history)
        mm = None
        if getattr(args, 'image', None):
            from welq.engine.qwen4_vision import (decode_image_ref, load_processor,
                                                  processor_apply_chat_template)
            images = [decode_image_ref(p) for p in args.image]
            proc = load_processor(model_dir)
            msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': im} for im in images] +
                     [{'type': 'text', 'text': prompt}]}]
            out = processor_apply_chat_template(proc, msgs, tools=None,
                                                add_generation_prompt=True, reasoning_effort='off')
            ids = [int(x) for x in out['input_ids'][0].tolist()]
            mm = dict(pixel_values=out['pixel_values'], image_grid_thw=out['image_grid_thw'],
                      mm_token_type_ids=out['mm_token_type_ids'][0].to(torch.long))
        else:
            ids = [int(x) for x in tok.encode(prompt, add_special_tokens=False)]
        if len(ids) > args.max_ctx:
            raise SystemExit(f'prompt is {len(ids)} tokens > --max-ctx {args.max_ctx}')
        eng.reset_state()
        if mm is not None:
            eng.prefill_multimodal(ids, chunk_size=args.chunk_size, **mm)
        else:
            eng.prefill_chunked(ids, chunk_size=args.chunk_size)
        torch.cuda.synchronize()
        out = []
        if args.greedy:
            cur = int(eng.get_argmax())
            for _ in range(args.max_tokens):
                if cur == EOS:
                    break
                out.append(cur)
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
        else:
            cur = None
            for _ in range(args.max_tokens):
                if cur is not None:
                    eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                tok_i = None
                if sampler is not None:
                    tok_i = sampler.sample_row(eng.logits, temperature=args.temperature,
                                               top_p=args.top_p, top_k=args.top_k)
                if tok_i is None:
                    tok_i = int(sample_next_token(eng.logits, args.temperature, args.top_p,
                                                  args.top_k))
                cur = tok_i
                if cur == EOS:
                    break
                out.append(cur)
        text = tok.decode(out, skip_special_tokens=True)
        print(text, flush=True)
        history.append(text)
    return 0


def _convert_cmd(args):
    from welq.io.checkpoint import convert_checkpoint
    summary = convert_checkpoint(args.src, args.dst, verify=args.verify,
                                in_place_stream=args.in_place_stream,
                                mtp_src=args.mtp_src, vision_src=args.vision_src,
                                progress=True)
    print(f"converted {summary['n_layers']} layers, {summary['n_files']} files, "
          f"{summary['total_bytes'] / 2**30:.2f} GiB -> {summary['dst']} "
          f"({summary['elapsed_s']:.1f}s, verify={summary['verify']})", flush=True)
    return 0


def _pull_cmd(args):
    from welq.io.checkpoint import pull_hf_checkpoint
    res = pull_hf_checkpoint(args.repo_id, args.dst, revision=args.revision, token=args.token)
    print(f"pulled {res['repo_id']} -> {res['dst']} verified={res['verified']}", flush=True)
    return 0 if res['verified'] or res['verify'] is None else 2


def _quantize_cmd(args):
    import json
    from welq.quant.config import preset
    from welq.quant.quantizer import run_quantize
    overrides = dict(model_dir=args.model_dir, output_dir=args.output_dir,
                     calibration_dir=args.calibration_dir,
                     prompts_file=args.prompts_file, eval_manifest=args.eval_manifest,
                     tail_manifest=args.tail_manifest, teacher_dir=args.teacher_dir,
                     resume=bool(args.resume), seed=int(args.seed))
    if args.target_bpw is not None:
        overrides['target_bpw'] = float(args.target_bpw)
    if args.target_bytes is not None:
        overrides['target_bytes'] = int(args.target_bytes)
    if args.block_mode is not None:
        overrides['block_mode'] = args.block_mode
    if args.cold_floor_bpw is not None:
        overrides['cold_floor_bpw'] = float(args.cold_floor_bpw)
    if args.spine_mode is not None:
        overrides['spine_mode'] = args.spine_mode
    if args.scale_tune_steps is not None:
        overrides['scale_tune_steps'] = int(args.scale_tune_steps)
    if args.tail_polish_steps is not None:
        overrides['tail_polish_steps'] = int(args.tail_polish_steps)
    if args.noise_curve:
        nc = json.load(open(args.noise_curve))
        if 'noise_curve' in nc:
            nc = nc['noise_curve']
        overrides['noise_curve'] = {float(k): float(v) for k, v in nc.items()}
    cfg = preset(args.mode, **overrides)
    res = run_quantize(cfg, build_dir=args.build_dir, verbose=True)
    print(json.dumps({k: res[k] for k in ('mode', 'target_bpw', 'matrix_ceiling_bytes',
          'total_layer_matrix_bytes', 'total_slack_bytes', 'max_layer_slack_bytes',
          'all_layer_ceilings_ok', 'all_slack_le_2mb', 'bit_error_max', 'n_layers')},
          sort_keys=True), flush=True)
    return 0


def _info_cmd(args):
    """Lightweight checkpoint inspection (no weights loaded, no GPU needed)."""
    import json
    from pathlib import Path
    ck = Path(args.ckpt_dir).expanduser()
    if not ck.exists():
        raise SystemExit(f'checkpoint directory not found: {ck}')
    wpath = ck / 'welq_config.json'
    wcfg = {}
    if wpath.exists():
        try:
            wcfg = json.loads(wpath.read_text())
        except Exception:
            wcfg = {}
    dpath = ck / 'welq_dflash2_int8_config.json'
    dcfg = {}
    if not wcfg and dpath.exists():
        try:
            dcfg = json.loads(dpath.read_text())
        except Exception:
            dcfg = {}
    family = None
    try:
        from welq.models.registry import detect_model_family
        family = detect_model_family(ck)
    except Exception:
        family = wcfg.get('model_family') or ('dflash2_int8' if dcfg else 'unknown')
    files = sorted([p for p in ck.iterdir() if p.is_file() and p.name != 'SHA256SUMS'])
    total_disk = sum(int(p.stat().st_size) for p in files)
    sums_p = ck / 'SHA256SUMS'
    sums_entries = 0
    if sums_p.exists():
        sums_entries = sum(1 for ln in sums_p.read_text().splitlines()
                           if ln.strip() and len(ln.split()) >= 2)
    rate_counts = {}
    lr = wcfg.get('layer_rate_counts') or {}
    for dd in lr.values():
        for d in ('w1', 'w2'):
            for rate_s, cnt in (dd.get(d) or {}).items():
                rate_counts[str(rate_s)] = rate_counts.get(str(rate_s), 0) + int(cnt)
    buckets = wcfg.get('buckets') or {}
    recipe = wcfg.get('recipe') or {}
    sha_meta = {}
    for fn in ('welq_config.json', 'SHA256SUMS', 'config.json',
               'welq_dflash2_int8_config.json'):
        fp = ck / fn
        if fp.exists():
            h = hashlib.sha256()
            with open(fp, 'rb') as fh:
                for blk in iter(lambda: fh.read(8 * 1024 * 1024), b''):
                    h.update(blk)
            sha_meta[fn] = h.hexdigest()
    info = dict(
        welq_version=_welq_version(),
        checkpoint=str(ck),
        model_family=family,
        format=wcfg.get('format') or wcfg.get('kind') or ('dflash2_int8' if dcfg else None),
        tier=wcfg.get('tier'),
        n_layers=wcfg.get('n_layers'),
        text_bytes=wcfg.get('total_text_bytes'),
        total_text_ceiling=wcfg.get('total_text_ceiling'),
        total_text_slack=wcfg.get('total_text_slack'),
        buckets=buckets,
        expert_rate_counts=rate_counts,
        allowed_expert_rates=recipe.get('allowed_expert_rates'),
        calibration=recipe.get('cal'),
        recipe_mode=recipe.get('mode'),
        file_count=len(files),
        total_disk_bytes=int(total_disk),
        sha256sums_entries=int(sums_entries),
        metadata_sha256=sha_meta,
        drafter=({k: dcfg.get(k) for k in ('kind', 'format', 'bits', 'counts')
                  if k in dcfg} if dcfg else None),
    )
    if info['text_bytes'] is None and (ck / 'checkpoint_meta.json').exists():
        try:
            _cm = json.loads((ck / 'checkpoint_meta.json').read_text())
            info['text_bytes'] = _cm.get('text_bytes')
            info['total_text_ceiling'] = _cm.get('competitor_file_bytes')
            info['total_text_slack'] = _cm.get('text_margin_bytes')
            info['competitor'] = _cm.get('competitor')
            info['vision_bytes'] = _cm.get('vision_bytes')
            info['mtp_included'] = _cm.get('mtp_included')
        except Exception:
            pass
    if args.json:
        print(json.dumps(info, indent=2, sort_keys=True))
        return 0
    print(f"checkpoint: {info['checkpoint']}")
    print(f"welq_version: {info['welq_version']}  model_family: {info['model_family']}"
          + (f"  format: {info['format']}" if info['format'] else ''))
    if info['tier'] is not None:
        print(f"tier: {info['tier']} bpw  layers: {info['n_layers']}  "
              f"files: {info['file_count']}  disk_bytes: {info['total_disk_bytes']} "
              f"sha256sums_entries: {info['sha256sums_entries']}")
        print(f"text_bytes: {info['text_bytes']}  ceiling: {info['total_text_ceiling']}  "
              f"slack: {info['total_text_slack']}")
        print(f"buckets: {json.dumps(info['buckets'], sort_keys=True)}")
        if info['expert_rate_counts']:
            print(f"expert_rate_counts: {json.dumps(info['expert_rate_counts'], sort_keys=True)}")
        if info['calibration']:
            print(f"calibration: {info['calibration']}")
    else:
        print(f"files: {info['file_count']}  disk_bytes: {info['total_disk_bytes']}  "
              f"sha256sums_entries: {info['sha256sums_entries']}")
        if info.get('drafter'):
            print(f"drafter: {json.dumps(info['drafter'], sort_keys=True)}")
    for k, v in info['metadata_sha256'].items():
        print(f"sha256[{k}]: {v}")
    return 0


def _welq_version():
    try:
        from welq import __version__
        return __version__
    except Exception:
        return '1.0.0'



def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ('--version', '-V'):
        print(f'welq {_welq_version()}')
        return 0
    if not argv or argv[0] in ('-h', '--help'):
        ap = argparse.ArgumentParser(
            prog='welq', description='WELQ v1.0 unified native inference engine CLI (NemoChonk/Cascade-3/Muse-Glimmer/Qwen4)',
            epilog='Subcommands: welq run | bench | chat | serve | info | convert | pull | quantize')
        ap.add_argument('subcommand', choices=['run', 'bench', 'chat', 'serve', 'info', 'convert', 'pull', 'quantize'],
                        help='run=decode, bench=decode+benchmark, chat=interactive, serve=OpenAI server, info=checkpoint metadata, convert=pt->safetensors, pull=HF download, quantize=WELQ QUANTIZER V2')
        ap.add_argument('--version', '-V', action='store_true', help='print WELQ version')
        print(ap.format_help(), end='')
        return 0
    if argv[0] in ('run', 'bench', 'chat', 'serve', 'info', 'convert', 'pull', 'quantize'):
        cmd = argv[0]; rest = argv[1:]
    elif not argv[0].startswith('-'):
        raise SystemExit(f"unknown command {argv[0]!r}; choose from run, bench, chat, serve, info, convert, pull, quantize")
    else:
        cmd = 'run'; rest = argv
    # zero-config positional checkpoint: `welq run|bench|chat|serve <ckpt> [flags]`
    if cmd in ('run', 'bench', 'chat', 'serve') and rest:
        has_ck = any(a == '--checkpoint' or a.startswith('--checkpoint=') for a in rest)
        if not has_ck and not rest[0].startswith('-') and Path(rest[0]).exists():
            rest = ['--checkpoint', rest[0]] + rest[1:]
    if cmd == 'info':
        ap = argparse.ArgumentParser(
            prog='welq info', description='Inspect a WELQ checkpoint directory without loading weights')
        ap.add_argument('ckpt_dir', help='Checkpoint directory (e.g. exp162 welq_nemochonk_95b_2.50bpw)')
        ap.add_argument('--json', action='store_true', help='Emit deterministic JSON metadata')
        return _info_cmd(ap.parse_args(rest))
    # multi-architecture dispatch (exp139 Nemotron-Cascade-3)
    if cmd in ('run', 'bench', 'chat', 'serve'):
        ck = None
        for _i, _a in enumerate(rest):
            if _a == '--checkpoint' and _i + 1 < len(rest):
                ck = rest[_i + 1]
            elif _a.startswith('--checkpoint='):
                ck = _a.split('=', 1)[1]
        if ck and Path(ck).exists():
            fam = None
            try:
                from welq.models.registry import detect_model_family
                fam = detect_model_family(ck)
            except Exception:
                fam = None
            if fam == 'nemotron_h':
                from welq.engine.nemotron_cli import run_main, serve_main
                if cmd == 'serve':
                    return serve_main(rest)
                if cmd == 'bench' and '--bench' not in rest:
                    rest = list(rest) + ['--bench']
                return run_main(rest)
            if fam == 'nemochonk':
                from welq.engine.nemochonk_cli import run_main, serve_main
                if cmd == 'serve':
                    return serve_main(rest)
                if cmd == 'bench' and '--bench' not in rest:
                    rest = list(rest) + ['--bench']
                return run_main(rest)
            if fam in ('sage_a15', 'qwen3_5_moe'):
                from welq.engine.sage_cli import run_main, serve_main, chat_main
                if cmd == 'serve':
                    return serve_main(rest)
                if cmd == 'chat':
                    return chat_main(rest)
                if cmd == 'bench' and '--bench' not in rest:
                    rest = list(rest) + ['--bench']
                return run_main(rest)
    if cmd == 'convert':
        ap = argparse.ArgumentParser(prog='welq convert', description='Stream legacy .pt checkpoint to zero-pickle safetensors directory')
        ap.add_argument('--src', required=True)
        ap.add_argument('--dst', required=True)
        ap.add_argument('--in-place-stream', action='store_true',
                        help='Explicit low-memory chunked streaming mode (source is never mutated)')
        ap.add_argument('--verify', action='store_true', help='Reload every written safetensors and assert bit-exactness')
        ap.add_argument('--mtp-src', default=None, help='Optional mtp_welq.pt to embed as mtp_welq.safetensors')
        ap.add_argument('--vision-src', default=None, help='Optional vision_welq.pt to embed as vision_welq.safetensors')
        args = ap.parse_args(rest)
        return _convert_cmd(args)
    if cmd == 'pull':
        ap = argparse.ArgumentParser(prog='welq pull', description='Download a WELQ safetensors checkpoint from HuggingFace Hub')
        ap.add_argument('repo_id')
        ap.add_argument('--dst', required=True)
        ap.add_argument('--revision', default=None)
        ap.add_argument('--token', default=None)
        args = ap.parse_args(rest)
        return _pull_cmd(args)
    if cmd == 'quantize':
        ap = argparse.ArgumentParser(prog='welq quantize',
            description='WELQ QUANTIZER V2: fast | hq | ultra pipeline')
        ap.add_argument('--mode', choices=['fast', 'hq', 'ultra'], default='hq')
        ap.add_argument('--model-dir', required=True, help='HF BF16 snapshot directory')
        ap.add_argument('--output-dir', required=True, help='Output zero-pickle checkpoint directory')
        ap.add_argument('--calibration-dir', required=True, help='Calibration .npz file or directory')
        ap.add_argument('--target-bytes', type=int, default=None,
                        help='Exact per-layer linear-matrix byte ceiling override')
        ap.add_argument('--target-bpw', type=float, default=None,
                        help='Target bits per weight (default preset 2.25)')
        ap.add_argument('--block-mode', choices=['col256', 'col128'], default=None)
        ap.add_argument('--cold-floor-bpw', type=float, default=None,
                        help='Minimum rate for cold (lowest-sensitivity) matrices')
        ap.add_argument('--spine-mode', choices=['int8_ldlq', 'trellis'], default=None)
        ap.add_argument('--scale-tune-steps', type=int, default=None,
                        help='Stage3 block-output scale/norm tuning steps override')
        ap.add_argument('--tail-polish-steps', type=int, default=None,
                        help='Stage3 end-to-end logit-KL tail polish steps override')
        ap.add_argument('--resume', action='store_true', help='Resume from atomic per-layer files')
        ap.add_argument('--prompts-file', default=None)
        ap.add_argument('--eval-manifest', default=None)
        ap.add_argument('--tail-manifest', default=None)
        ap.add_argument('--teacher-dir', default=None)
        ap.add_argument('--noise-curve', default=None, help='JSON noise-curve path')
        ap.add_argument('--build-dir', default=None)
        ap.add_argument('--seed', type=int, default=144)
        args = ap.parse_args(rest)
        return _quantize_cmd(args)
    if cmd == 'serve':
        from welq.server import main as server_main
        return server_main(rest)
    if cmd == 'chat':
        ap = argparse.ArgumentParser(prog='welq chat', description='Interactive WELQ Qwen4 chat')
        _add_engine_args(ap, include_prompt=False)
        ap.add_argument('--prompt', default=None, help='Single prompt (non-interactive)')
        ap.add_argument('--temperature', type=float, default=0.6)
        ap.add_argument('--top-p', type=float, default=0.95)
        ap.add_argument('--top-k', type=int, default=0)
        ap.add_argument('--greedy', action='store_true')
        args = ap.parse_args(rest)
        return _chat_cmd(args)
    ap = argparse.ArgumentParser(
        prog=f'welq {cmd}',
        description='Native WELQ Qwen4-35B-A3B query/decode CLI')
    _add_engine_args(ap, include_bench=True)
    args = ap.parse_args(rest)
    if cmd == 'bench':
        args.bench = True
    return _run_cmd(args)


def entry(argv=None):
    return main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
