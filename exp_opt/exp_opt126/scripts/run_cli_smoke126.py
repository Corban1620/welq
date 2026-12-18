"""exp126 Step3: one-command CLI smoke on v125, capture stdout and write JSONL record."""
import os, sys, json, re, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_opt/exp_opt126/results/step3_cli_smoke126.jsonl'
PROMPT = "Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer:"

def main():
    cmd = [sys.executable, '-m', 'welq.cli',
           '--checkpoint', 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125',
           '--prompt', PROMPT, '--max-tokens', '16', '--max-ctx', '8192',
           '--kv-dtype', 'fp8', '--bench']
    env = os.environ.copy()
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    env.setdefault('WELQ_Q4_DECODE_BUILD', str(ROOT / 'exp_opt/exp_opt126/work/extbuild_qwen4_decode126'))
    env.setdefault('WELQ_GEMV_BUILD_DIR', str(ROOT / 'exp_opt/exp_opt126/work/extbuild_gemv_logn10'))
    t0 = time.time()
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
    out = r.stdout
    print(out, flush=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr); raise SystemExit(f'CLI failed rc={r.returncode}')
    def grab(pat, txt=out):
        m = re.search(pat, txt)
        return m.group(1) if m else None
    rec = dict(kind='step3_cli_smoke126', ckpt='v125', kv_dtype='fp8', max_ctx=8192,
               command='python -m welq.cli --checkpoint exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125 '
                       '--prompt "Question: Who wrote the play Romeo and Juliet, and in which city was '
                       'the author born?\\nAnswer:" --max-tokens 16 --max-ctx 8192 --kv-dtype fp8 --bench',
               returncode=r.returncode,
               response=grab(r'response: (.*)'),
               prefill_tok_s=float(grab(r'prefill: ([0-9.]+) tok/s')),
               prefill_tokens=int(grab(r'prefill: [0-9.]+ tok/s \(([0-9]+) tokens')),
               prefill_s=float(grab(r'prefill: [0-9.]+ tok/s \([0-9]+ tokens in ([0-9.]+) s\)')),
               decode_tok_s=float(grab(r'decode: ([0-9.]+) tok/s')),
               decode_tokens=int(grab(r'decode: [0-9.]+ tok/s \(([0-9]+) tokens')),
               decode_s=float(grab(r'decode: [0-9.]+ tok/s \([0-9]+ tokens in ([0-9.]+) s\)')),
               vram_alloc_gib=float(grab(r'vram: ([0-9.]+) GiB allocated')),
               vram_reserved_gib=float(grab(r'vram: [0-9.]+ GiB allocated, ([0-9.]+) GiB reserved')),
               peak_alloc_gib=float(grab(r'([0-9.]+) GiB peak alloc')),
               peak_reserved_gib=float(grab(r'([0-9.]+) GiB peak reserved')),
               bench_wall_tok_s=float(grab(r'bench: decode wall ([0-9.]+) tok/s')),
               bench_gpu_tok_s=float(grab(r'bench: decode wall [0-9.]+ tok/s  gpu ([0-9.]+) tok/s')),
               bench_ppt_ms=float(grab(r'gpu [0-9.]+ tok/s \(([0-9.]+) ms/tok\)')),
               bench_pre_step_us=float(grab(r'pre_step ([0-9.]+) us')),
               load_s=float(grab(r'load ([0-9.]+) s')),
               script_wall_s=round(time.time() - t0, 2), stdout=out)
    assert rec['response'] is not None and rec['prefill_tok_s'] is not None and rec['decode_tok_s'] is not None
    with open(OUT, 'w') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print('CLI_SMOKE_DONE', rec['response'], rec['prefill_tok_s'], rec['decode_tok_s'])

if __name__ == '__main__':
    main()
