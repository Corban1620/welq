"""exp129 Step 3: live loopback OpenAI-compatible server smoke test.

Launches `python -m welq.server` on a private port with --mtp --draft-k 2, checks
GET /v1/models, non-streaming and SSE streaming /v1/chat/completions (Qwen4 chat
template, tools, reasoning_effort, temperature/top_p/top_k/presence_penalty),
validates OpenAI JSON schemas, records TTFT and streamed tok/s."""
from __future__ import annotations
import os, sys, json, time, argparse, subprocess, http.client, uuid, gc, signal
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES=ROOT/'exp_opt/exp_opt129/results'
OUT=RES/'step3_server_smoke129.jsonl'
PY=str(ROOT/'exp_opt/exp_opt1/.venv/bin/python')
V128=ROOT/'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP=ROOT/'exp_opt/exp_opt129/work/mtp_welq.pt'


def req(port, method, path, body=None, timeout=120):
    conn=http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    hdr={'Content-Type':'application/json'} if body is not None else {}
    conn.request(method, path, body=None if body is None else json.dumps(body), headers=hdr)
    return conn, conn.getresponse()


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--port',type=int,default=18089)
    ap.add_argument('--ckpt',default=str(V128)); ap.add_argument('--mtp',action='store_true',default=True)
    ap.add_argument('--no-mtp',dest='mtp',action='store_false')
    ap.add_argument('--draft-k',type=int,default=2)
    ap.add_argument('--out',default=str(OUT))
    args=ap.parse_args(); out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    cmd=[PY,'-m','welq.server','--checkpoint',args.ckpt,'--port',str(args.port),
         '--max-ctx','8192','--kv-dtype','fp8','--draft-k',str(args.draft_k)]
    if args.mtp: cmd += ['--mtp','--mtp-path',str(MTP)]
    log=ROOT/'exp_opt/exp_opt129/work/server_smoke129.log'
    t0=time.time(); f=open(log,'w')
    proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT)
    try:
        ready=False; t_ready=None
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f'server exited rc={proc.returncode}: '+Path(log).read_text()[-4000:])
            try:
                conn,resp=req(args.port,'GET','/health',timeout=2)
                if resp.status==200:
                    ready=True; t_ready=time.time()-t0; break
            except Exception:
                pass
            time.sleep(0.5)
        assert ready,'server health timeout'
        conn,resp=req(args.port,'GET','/health'); raw_h=resp.read(); health=json.loads(raw_h)
        health_mtp=bool(health.get('mtp'))
        assert health_mtp==bool(args.mtp),(health,args.mtp)
        # GET /v1/models
        conn,resp=req(args.port,'GET','/v1/models')
        raw=resp.read(); assert resp.status==200,raw
        models=json.loads(raw)
        model_ok=(models.get('object')=='list' and isinstance(models.get('data'),list) and len(models['data'])>=1
                  and isinstance(models['data'][0].get('id'),str))
        assert model_ok,models
        model_id=models['data'][0]['id']
        # warmup request: triggers first-request MTP graph preparation/verify capture
        wbody=dict(model=model_id,messages=[dict(role='user',content='Say hi.')],
                   reasoning_effort='off',temperature=0.0,max_tokens=2,stream=False)
        conn,resp=req(args.port,'POST','/v1/chat/completions',wbody,timeout=180)
        raw_w=resp.read(); assert resp.status==200,(resp.status,raw_w[:1000])
        messages=[dict(role='system',content='You are a helpful assistant.'),
                  dict(role='user',content='List the first ten prime numbers separated by commas, then add one sentence explaining what a prime number is. Do not use tools.')]
        tools=[dict(type='function',function=dict(name='get_weather',
                description='Get weather for a city',
                parameters=dict(type='object',properties=dict(city=dict(type='string')),
                                required=['city'])))]
        # non-streaming greedy with tools/reasoning_effort/temperature/top_p/top_k/presence_penalty
        body=dict(model=model_id,messages=messages,tools=tools,reasoning_effort='off',
                  temperature=0.0,top_p=1.0,top_k=0,presence_penalty=0.0,max_tokens=64,stream=False)
        t1=time.perf_counter(); conn,resp=req(args.port,'POST','/v1/chat/completions',body,timeout=180)
        raw=resp.read(); dt_ns=time.perf_counter()-t1
        assert resp.status==200,(resp.status,raw[:1000])
        ns=json.loads(raw)
        ns_ok=(ns.get('object')=='chat.completion' and isinstance(ns.get('id'),str)
               and isinstance(ns.get('created'),int) and isinstance(ns.get('choices'),list)
               and len(ns['choices'])>=1 and ns['choices'][0].get('index')==0
               and ns['choices'][0].get('message',{}).get('role')=='assistant'
               and isinstance(ns['choices'][0]['message'].get('content'),str)
               and ns['choices'][0].get('finish_reason') in ('stop','length')
               and all(isinstance(ns.get('usage',{}).get(k),int) for k in ('prompt_tokens','completion_tokens','total_tokens')))
        assert ns_ok,ns
        content_ns=ns['choices'][0]['message']['content']
        # streaming greedy same request
        body_s=dict(body); body_s['stream']=True
        t_stream=time.perf_counter()
        conn=http.client.HTTPConnection('127.0.0.1',args.port,timeout=180)
        conn.request('POST','/v1/chat/completions',body=json.dumps(body_s),headers={'Content-Type':'application/json'})
        resp=conn.getresponse(); assert resp.status==200,resp.status
        first_chunk_t=None; chunks=[]; done=False; content_parts=[]; finish_reasons=[]; usage_obj=None
        while True:
            line=resp.readline()
            if not line: break
            line=line.decode('utf-8').strip()
            if not line.startswith('data: '): continue
            payload=line[6:]
            if payload=='[DONE]':
                done=True; break
            obj=json.loads(payload); chunks.append(obj)
            assert obj.get('object')=='chat.completion.chunk' and isinstance(obj.get('id'),str)
            assert isinstance(obj.get('choices'),list)
            if obj.get('choices'):
                ch=obj['choices'][0]
                assert ch.get('index')==0
                delta=ch.get('delta',{})
                if ch.get('finish_reason') is not None: finish_reasons.append(ch['finish_reason'])
                if isinstance(delta.get('content'),str) and delta['content']:
                    if first_chunk_t is None: first_chunk_t=time.perf_counter()-t_stream
                    content_parts.append(delta['content'])
            if isinstance(obj.get('usage'),dict): usage_obj=obj['usage']
        stream_done_t=time.perf_counter()-t_stream
        decode_dt=stream_done_t-first_chunk_t if first_chunk_t is not None else 0.0
        assert done and chunks and finish_reasons, (done,len(chunks),finish_reasons)
        assert first_chunk_t is not None, chunks[:3]
        content_stream=''.join(content_parts)
        # sampled non-stream request exercising temperature/top_p/top_k/presence_penalty
        body_samp=dict(model=model_id,messages=messages,reasoning_effort='low',
                       temperature=0.7,top_p=0.9,top_k=40,presence_penalty=0.2,max_tokens=8,stream=False)
        conn,resp=req(args.port,'POST','/v1/chat/completions',body_samp,timeout=180)
        raw=resp.read(); assert resp.status==200,(resp.status,raw[:1000])
        samp=json.loads(raw); assert samp.get('object')=='chat.completion' and samp['choices'][0]['message']['role']=='assistant'
        stream_tokens=len(ns.get('usage',{}).get('completion_tokens') and []) # usage count below
        ctoks=ns['usage']['completion_tokens']
        stream_ctoks=int((usage_obj or ns.get('usage',{})).get('completion_tokens',0))
        assert stream_ctoks>0, usage_obj
        tok_s=(stream_ctoks/stream_done_t) if stream_done_t>0 else 0.0
        decode_tok_s=((stream_ctoks-1)/decode_dt) if (decode_dt>0 and stream_ctoks>1) else 0.0
        rec=dict(kind='step3_server_smoke129', health_mtp=bool(health_mtp), ckpt=str(Path(args.ckpt).relative_to(ROOT)),
                 command=' '.join(cmd[2:]), server_ready_s=round(t_ready,3),
                 models_schema_ok=bool(model_ok), model_id=model_id,
                 nonstream_schema_ok=bool(ns_ok), nonstream_latency_s=round(dt_ns,4),
                 nonstream_content=content_ns,
                 stream_schema_ok=True, stream_done=bool(done), stream_chunks=len(chunks),
                 stream_content_matches_nonstream=bool(content_stream==content_ns),
                 stream_ttft_s=round(first_chunk_t,6), stream_total_s=round(stream_done_t,6),
                 stream_completion_tokens=int(stream_ctoks), streamed_tok_s=round(tok_s,3),
                 stream_decode_tok_s=round(decode_tok_s,3), stream_decode_s=round(decode_dt,6),
                 stream_content=content_stream, stream_finish=finish_reasons[-1],
                 usage=usage_obj, sampled_request_ok=True,
                 sampled_content=samp['choices'][0]['message']['content'],
                 pass_schema=bool(model_ok and ns_ok and done),
                 pass_stream_consistency=bool(content_stream==content_ns),
                 log=str(log.relative_to(ROOT)))
        print(json.dumps(rec,sort_keys=True), flush=True)
        with open(out,'a') as fh: fh.write(json.dumps(rec,sort_keys=True)+'\n')
    finally:
        try:
            proc.terminate(); proc.wait(timeout=20)
        except Exception:
            try: proc.kill()
            except Exception: pass
        f.close()

if __name__=='__main__': main()
