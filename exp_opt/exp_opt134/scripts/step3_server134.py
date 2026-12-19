"""exp134 Step 3: live concurrent SSE loopback test on v127 (--max-batch 4 --mtp):
A) 4 concurrent distinct safe-length staggered prompts, aggregate streamed tok/s >=220;
B) 1-of-4 mid-stream client disconnect isolation (other 3 complete uncorrupted);
C) staggered dynamic join/leave + single-active B=1 MTP decode-rate check."""
from __future__ import annotations
import os, sys, json, time, subprocess, http.client, threading, urllib.request, socket
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt134/scripts')]
from common134 import RES, WORK, V127, MTP, PY, append, run_env

OUT = RES / 'step3_server134.jsonl'
LOGF = WORK / 'server134_live.log'
PORT = 18944
MAXTOK_A = 2560


class Srv:
    def __init__(self):
        cmd = [PY, '-m', 'welq.server', '--checkpoint', str(V127), '--port', str(PORT),
               '--max-ctx', '8192', '--kv-dtype', 'int4', '--mtp', '--mtp-path', str(MTP),
               '--draft-k', '2', '--max-batch', '4']
        self.lf = open(LOGF, 'w')
        self.proc = subprocess.Popen(cmd, cwd=str(ROOT), env=run_env(),
                                     stdout=self.lf, stderr=subprocess.STDOUT)
        self.health0 = None
        t0 = time.time()
        for _ in range(900):
            if self.proc.poll() is not None:
                raise RuntimeError('server exited: ' + LOGF.read_text()[-3000:])
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=2) as r:
                    self.health0 = json.loads(r.read())
                self.ready_s = time.time() - t0
                break
            except Exception:
                time.sleep(0.25)
        assert self.health0 is not None, 'server health timeout'
        print('[server134] ready', round(self.ready_s, 2), 'vram', self.health0.get('vram_gib'), flush=True)

    def health(self):
        with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=5) as r:
            return json.loads(r.read())

    def stop(self):
        try:
            self.proc.terminate(); self.proc.wait(timeout=20)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        try:
            self.lf.close()
        except Exception:
            pass


def sse_request(body, close_after_chunks=None, timeout=300):
    conn = http.client.HTTPConnection('127.0.0.1', PORT, timeout=timeout)
    t0 = time.perf_counter()
    conn.request('POST', '/v1/chat/completions', json.dumps(body),
                 headers={'Content-Type': 'application/json'})
    resp = conn.getresponse()
    status = resp.status
    first_t = None; last_t = None; nt = 0; pt = 0; content = []; reasoning = []
    finish = None; done = False; chunks = 0; err = None
    try:
        while True:
            line = resp.readline()
            if not line:
                break
            s = line.decode('utf-8', 'ignore').strip()
            if not s.startswith('data: '):
                continue
            payload = s[6:]
            chunks += 1
            if payload == '[DONE]':
                done = True; break
            o = json.loads(payload)
            if o.get('choices'):
                ch = o['choices'][0]
                delta = ch.get('delta') or {}
                c = delta.get('content'); r = delta.get('reasoning_content')
                if c or r:
                    if first_t is None:
                        first_t = time.perf_counter() - t0
                    last_t = time.perf_counter() - t0
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
            if o.get('usage'):
                nt = int(o['usage'].get('completion_tokens', nt))
                pt = int(o['usage'].get('prompt_tokens', pt))
            if close_after_chunks is not None and chunks >= close_after_chunks:
                try:
                    conn.sock.shutdown(socket.SHUT_RDWR)
                except Exception:
                    pass
                conn.close()
                return dict(status=status, closed=True, done=False, chunks=chunks,
                            nt=None, first_s=first_t, last_s=last_t,
                            content=''.join(content), reasoning=''.join(reasoning),
                            finish=None)
    except Exception as e:
        err = f'{type(e).__name__}: {e}'
    finally:
        try:
            resp.close(); conn.close()
        except Exception:
            pass
    total = time.perf_counter() - t0
    return dict(status=status, closed=False, done=bool(done), chunks=chunks,
                nt=int(nt), pt=int(pt), first_s=first_t, last_s=last_t, total_s=total,
                content=''.join(content), reasoning=''.join(reasoning),
                finish=finish, error=err)


def coherent(r):
    text = (r.get('content') or '') + (r.get('reasoning') or '')
    return bool(r.get('status') == 200 and r.get('done') and not r.get('closed') and
                r.get('nt', 0) > 0 and len(text.strip()) > 0 and
                r.get('finish') in ('stop', 'length'))


def run_concurrent(bodies, delays=None, close_map=None):
    n = len(bodies); res = [None] * n
    barrier = threading.Barrier(n + 1)
    def worker(i):
        barrier.wait()
        if delays:
            time.sleep(delays[i])
        res[i] = sse_request(bodies[i], close_after_chunks=(close_map or {}).get(i))
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    barrier.wait()
    t0 = time.perf_counter()
    for t in ts:
        t.join()
    wall = time.perf_counter() - t0
    return res, wall


def main():
    if OUT.exists():
        OUT.unlink()
    srv = Srv()
    try:
        # Warm up MTP front-graph/tokenizer/HTTP path once so measured concurrency is heated.
        warm = dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'Say hi.'}],
                    reasoning_effort='off', temperature=0.0, max_tokens=2, stream=False)
        reqw = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',
                                      data=json.dumps(warm).encode(),
                                      headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(reqw, timeout=120) as r:
            _ = json.loads(r.read())

        # ---------- A) 4-client concurrent SSE (distinct staggered prompt lengths) ----------
        prompts_a = [
            "Write a very long exhaustive technical manual on distributed consensus, covering Paxos, Raft, Byzantine fault tolerance, replication, leader election, and failure recovery. Continue until the token limit and do not stop early.",
            "Write a very long exhaustive technical manual on distributed consensus algorithms. Cover Paxos, Raft, Byzantine fault tolerance, replication, log compaction, leader election, membership changes, and failure recovery in great detail. Continue until the token limit and do not stop early.",
            "Write a very long, exhaustive technical manual on modern operating systems. Cover virtual memory, page tables, TLB shootdowns, scheduling, filesystems, journaling, networking stacks, interrupts, security isolation, containers, and performance profiling with many detailed sections and examples. Continue until the token limit and do not stop early.",
            "Write a very long, exhaustive technical manual on modern compilers and programming languages. Cover lexing, parsing, type systems, intermediate representations, optimization passes, register allocation, code generation, linkers, runtime systems, garbage collection, JIT compilation, concurrency models, memory safety, formal verification, and tooling with many detailed sections and examples. Continue until the token limit and do not stop early.",
        ]
        # distinct prompt lengths (text) split across slots
        bodies_a = [dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': p}],
                         reasoning_effort='off', temperature=0.0, max_tokens=MAXTOK_A,
                         stream=True) for p in prompts_a]
        res_a, wall_a = run_concurrent(bodies_a)
        ok_a = all(coherent(r) for r in res_a)
        total_tok = sum(int(r['nt']) for r in res_a)
        first_t = min(r['first_s'] for r in res_a if r['first_s'] is not None)
        last_t = max(r['last_s'] for r in res_a if r['last_s'] is not None)
        agg_wall = total_tok / wall_a
        agg_window = total_tok / max(last_t - first_t, 1e-9)
        pts_a = [int(r['pt']) for r in res_a]
        rec_a = dict(kind='server_concurrent134', n_clients=4, max_tokens=MAXTOK_A,
                     statuses=[r['status'] for r in res_a],
                     prompt_tokens=pts_a,
                     distinct_prompt_lengths=bool(len(set(pts_a)) == 4),
                     completion_tokens=[int(r['nt']) for r in res_a],
                     total_completion_tokens=total_tok,
                     first_token_s=[round(r['first_s'], 4) if r['first_s'] is not None else None for r in res_a],
                     last_token_s=[round(r['last_s'], 4) if r['last_s'] is not None else None for r in res_a],
                     per_stream_tok_s=[round(int(r['nt']) / max(r['last_s'] - r['first_s'], 1e-9), 2) for r in res_a],
                     wall_s=round(wall_a, 4),
                     aggregate_streamed_tok_s=round(agg_wall, 3),
                     aggregate_decode_window_tok_s=round(agg_window, 3),
                     all_coherent=bool(ok_a),
                     finish_reasons=[r.get('finish') for r in res_a],
                     pass_all=bool(ok_a and len(set(pts_a)) == 4 and agg_wall >= 220.0))
        append(OUT, rec_a)
        print('[A]', {k: rec_a[k] for k in ('statuses','completion_tokens','total_completion_tokens',
              'wall_s','aggregate_streamed_tok_s','aggregate_decode_window_tok_s','all_coherent','pass_all')}, flush=True)

        # ---------- B) 1-of-4 mid-stream disconnect isolation ----------
        prompts_b = [p[:420] for p in prompts_a]
        prompts_b = [
            "Write a detailed essay about database indexing, B-trees, write-ahead logging, transactions, and query optimization. Continue for many paragraphs and do not stop early.",
            "Explain the physics of climate systems, radiative forcing, ocean circulation, feedback loops, and regional impacts in great detail. Continue for many paragraphs and do not stop early.",
            "Describe compilers in depth: lexing, parsing, type checking, intermediate representations, optimization passes, register allocation, and code generation with examples. Continue and do not stop early.",
            "Explain modern cryptography: symmetric ciphers, hashes, public-key systems, signatures, key exchange, TLS, post-quantum algorithms, and common pitfalls in detail. Continue and do not stop early.",
        ]
        MAXTOK_B = 256
        bodies_b = [dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': p}],
                         reasoning_effort='off', temperature=0.0, max_tokens=MAXTOK_B,
                         stream=True) for p in prompts_b]
        cancel_idx = 1
        res_b, wall_b = run_concurrent(bodies_b, close_map={cancel_idx: 36})
        survivors = [r for i, r in enumerate(res_b) if i != cancel_idx]
        ok_surv = all(coherent(r) and int(r['nt']) >= MAXTOK_B - 1 for r in survivors)
        # control run: same three survivor prompts only (no cancellation) for corruption check
        ctrl_bodies = [bodies_b[i] for i in range(4) if i != cancel_idx]
        res_ctrl, wall_ctrl = run_concurrent(ctrl_bodies)
        ctrl_match = all((a.get('content') or '') == (c.get('content') or '') and
                         (a.get('reasoning') or '') == (c.get('reasoning') or '')
                         for a, c in zip(survivors, res_ctrl))
        h_b = srv.health()
        rec_b = dict(kind='server_cancel134', n_clients=4, cancelled_index=cancel_idx,
                     max_tokens=MAXTOK_B, close_after_chunks=36,
                     cancelled_closed=bool(res_b[cancel_idx].get('closed')),
                     survivor_statuses=[int(r['status']) for r in survivors],
                     survivor_done=[bool(r['done']) for r in survivors],
                     survivor_completion_tokens=[int(r['nt']) for r in survivors],
                     survivor_all_complete=bool(ok_surv),
                     control_exact_content_match=bool(ctrl_match),
                     wall_s=round(wall_b, 3),
                     cancelled_requests=int(h_b.get('cancelled_requests', 0)),
                     active_after=int((h_b.get('batch_scheduler') or {}).get('active', 0)),
                     survivors_ok=bool(ok_surv and ctrl_match),
                     pass_all=bool(res_b[cancel_idx].get('closed') and ok_surv and ctrl_match and
                                   int(h_b.get('cancelled_requests', 0)) >= 1 and
                                   int((h_b.get('batch_scheduler') or {}).get('active', 0)) == 0))
        append(OUT, rec_b)
        print('[B]', {k: rec_b[k] for k in ('cancelled_closed','survivor_statuses','survivor_done',
              'survivor_completion_tokens','survivor_all_complete','control_exact_content_match',
              'cancelled_requests','active_after','pass_all')}, flush=True)

        # ---------- C) single-active B=1 MTP fast path + staggered dynamic join/leave ----------
        body_s = dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content':
                      "List the first fifty prime numbers separated by commas, then explain in one sentence what a prime number is. Do not use tools."}],
                      reasoning_effort='off', temperature=0.0, max_tokens=128, stream=True)
        r_s = sse_request(body_s)
        tps_s = (r_s['nt'] - 1) / max(r_s['last_s'] - r_s['first_s'], 1e-9)
        rec_s = dict(kind='server_single_mtp134', status=r_s['status'], done=r_s['done'],
                     completion_tokens=int(r_s['nt']), decode_tok_s=round(tps_s, 2),
                     coherent=bool(coherent(r_s)))
        append(OUT, rec_s)
        print('[single MTP]', rec_s, flush=True)
        # staggered join/leave: one request starts, second joins, third shorter finishes first
        bodies_c = [
            dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'Write a detailed guide to Git branching and rebasing with examples.'}],
                 reasoning_effort='off', temperature=0.0, max_tokens=96, stream=True),
            dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'Explain HTTP caching headers and proxies in detail.'}],
                 reasoning_effort='off', temperature=0.0, max_tokens=16, stream=True),
            dict(model='qwen4-35b-welq', messages=[{'role': 'user', 'content': 'Describe modern GPU architecture, SIMD execution, memory hierarchy, and occupancy in detail.'}],
                 reasoning_effort='off', temperature=0.0, max_tokens=64, stream=True),
        ]
        delays = [0.0, 0.20, 0.45]
        res_c, wall_c = run_concurrent(bodies_c, delays=delays)
        ok_c = all(coherent(r) for r in res_c)
        h_c = srv.health()
        rec_c = dict(kind='server_dynamic134', n_clients=3, delays_s=delays,
                     statuses=[r['status'] for r in res_c],
                     completion_tokens=[int(r['nt']) for r in res_c],
                     finish_reasons=[r.get('finish') for r in res_c],
                     all_coherent=bool(ok_c), wall_s=round(wall_c, 3),
                     active_after=int((h_c.get('batch_scheduler') or {}).get('active', 0)),
                     pass_all=bool(ok_c and int((h_c.get('batch_scheduler') or {}).get('active', 0)) == 0))
        append(OUT, rec_c)
        print('[C]', {k: rec_c[k] for k in ('statuses','completion_tokens','finish_reasons','all_coherent','pass_all')}, flush=True)
        gate = dict(kind='server_gate134',
                    a_pass=rec_a['pass_all'], b_pass=rec_b['pass_all'], c_pass=rec_c['pass_all'],
                    single_mtp_decode_tok_s=rec_s['decode_tok_s'],
                    pass_all=bool(rec_a['pass_all'] and rec_b['pass_all'] and rec_c['pass_all']))
        append(OUT, gate)
        print('SERVER134 DONE', gate, flush=True)
    finally:
        srv.stop()


if __name__ == '__main__':
    main()
