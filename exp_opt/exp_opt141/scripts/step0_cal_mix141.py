"""exp141 Step 0d: source-balanced calibration mix from public zero-leakage windows (4x8x2048)."""
from __future__ import annotations
import os,sys,json,time,re,hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT/'exp_opt/exp_opt115/work/pydeps'),str(ROOT),str(ROOT/'exp_opt/exp_opt141/scripts')]
import numpy as np,torch
import common141 as C
def parse_qwen4_window(qtok, ids):
    s = qtok.decode([int(x) for x in ids], skip_special_tokens=False)
    parts = re.split(r'<\|im_start\|>', s)
    msgs = []
    for p in parts:
        if not p.strip(): continue
        role, sep, content = p.partition('\n')
        if not sep or role not in ('system', 'user', 'assistant'): continue
        content = content.split('<|im_end|>')[0]
        content = content.replace(' thinking</think>', '').replace(' thinking', '').replace('</think>', '')
        if content.strip(): msgs.append({'role': role, 'content': content})
    if not msgs:
        raw = s.replace('<|im_end|>', '').replace('<|im_start|>', '')
        msgs = [{'role': 'user', 'content': raw.strip()}]
    return msgs, s
CAL_QWEN=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt127_work/cal_bal_qwen4.pt')
Q4_MIA=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
BUCKET_NAMES=['B1_code_diffs_agentic','B2_math_formal','B3_tools_json','B4_web_multiturn_chat']
QUOTA={
 0:{'swe_agentic_diffs':2,'codealpaca_python':1,'codealpaca_js':1,'codealpaca_cpp':1,'codealpaca_rust':1,'codealpaca_other':1,'selfoss_python':1},
 1:{'gsm8k_math':8},
 2:{'glaive_multistep':4,'glaive_nocall':3,'glaive_parallel_merged':1},
 3:{'ultrachat_multiturn':2,'web_c4':2,'alpaca_chat':2,'dolly_chat':1,'web_fineweb':1},
}
WIN=2048; NWIN=8; CHUNK=256
def main():
    t0=time.time(); out=C.RES/'step0_cal_mix141.jsonl'
    if out.exists(): out.unlink()
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    qtok=load_qwen4_tokenizer(Q4_MIA); ntok=C.load_tok()
    ev=[json.loads(l) for l in open(C.EVAL/'eval_nemotron_11domain.jsonl') if l.strip()]
    eval_char64=set(); eval_prompts=set()
    for r in ev:
        eval_prompts.add(r['prompt_sha256'])
        for m in r['messages']: eval_char64|=C.char64_set(m['content'])
    d=torch.load(str(CAL_QWEN),map_location='cpu',weights_only=False)
    wins=d['windows']; metas=d['meta']
    bysrc={b:{} for b in range(4)}
    for wi,(w_t,meta) in enumerate(zip(wins,metas)):
        b=int(meta['bucket']); bysrc[b].setdefault(meta['source'],[]).append(wi)
    buckets=np.zeros((4,NWIN,WIN),dtype=np.int32)
    src_meta={}; total_skipped=0
    for b in range(4):
        quota=QUOTA[b]
        # build token stream per source with enough tokens for quota units
        streams={}
        for src,k in quota.items():
            avail=bysrc[b].get(src,[]); assert len(avail)>=k,(b,src,len(avail),k)
            # pick evenly spaced windows, cycle until enough tokens (quota*WIN)
            need=k*WIN; got=[]; ptr=0; used_w=[]
            order=[int((i+0.5)*len(avail)/k) for i in range(k)] if len(avail)>=k else list(range(len(avail)))
            # replace duplicates and extend
            cand_order=[]; seen=set()
            for o in order:
                if o not in seen: seen.add(o); cand_order.append(o)
            # add remaining evenly
            for j in range(len(avail)):
                if j not in seen: cand_order.append(j)
            while sum(len(x) for x in got) < need and ptr<len(cand_order):
                wi=avail[cand_order[ptr]]; ptr+=1
                w_t,meta=wins[wi],metas[wi]
                ids_q=[int(x) for x in w_t[:int(meta['length'])].tolist()]
                msgs,raw=parse_qwen4_window(qtok,ids_q)
                c64=C.char64_set('\n'.join(m['content'] for m in msgs))
                ph=C.sha(json.dumps(msgs,sort_keys=True,ensure_ascii=False))
                if (c64 & eval_char64) or ph in eval_prompts:
                    total_skipped+=1; continue
                txt=C.render_nemotron(ntok,msgs,add_generation_prompt=False)
                ids=[int(x) for x in ntok(txt,add_special_tokens=False)['input_ids']]
                if not ids: total_skipped+=1; continue
                got.append(ids); used_w.append(dict(window=wi,source=src,n_tokens=len(ids),text_sha256=meta.get('text_sha256')))
            arr=[x for s in got for x in s]
            streams[src]=arr; src_meta[f'{b}:{src}']=dict(quota=k,used=used_w,tokens=len(arr))
        # cycle quota labels, take CHUNK from each source per occurrence
        labels=[]
        for src,k in quota.items(): labels += [src]*k
        pos={s:0 for s in streams}; out_ids=[]
        guard=0
        while len(out_ids)<NWIN*WIN:
            progressed=False
            for s in labels:
                a=pos[s]; seg=streams[s][a:a+CHUNK]; pos[s]=a+len(seg)
                if seg: progressed=True; out_ids.extend(seg)
                if len(out_ids)>=NWIN*WIN: break
            if not progressed: break
            guard+=1
        if len(out_ids)<NWIN*WIN: raise RuntimeError(f'not enough tokens bucket {b} {len(out_ids)}')
        arr=np.asarray(out_ids[:NWIN*WIN],dtype=np.int32)
        buckets[b]=arr.reshape(NWIN,WIN)
        txt=ntok.decode(arr.tolist(),skip_special_tokens=False)
        assert not (C.char64_set(txt) & eval_char64), f'leak bucket {b}'
        print(f'[cal_mix141] bucket {b} {BUCKET_NAMES[b]} sources {list(quota)} tokens used/avail { {k:len(v) for k,v in streams.items()} }',flush=True)
    C.CAL.mkdir(parents=True,exist_ok=True)
    p=C.CAL/'cal_mix_nemotron.npz'; np.savez_compressed(p,tokens=buckets)
    man=dict(kind='cal_mix_nemotron141',name='cal_mix_nemotron',tokens=p.name,
             buckets=BUCKET_NAMES,n_buckets=4,windows_per_bucket=NWIN,window_len=WIN,total_tokens=int(buckets.size),
             quotas={str(k):v for k,v in QUOTA.items()},
             tokens_sha256=hashlib.sha256(buckets.tobytes()).hexdigest(),
             per_bucket_sha256=[hashlib.sha256(buckets[b].tobytes()).hexdigest() for b in range(4)],
             source_qwen_cal_sha256=C.sha256_file(CAL_QWEN),eval_suite_sha256=json.load(open(C.EVAL/'manifest139.json'))['suite_sha256'],
             tokenizer_sha256=C.sha256_file(C.TOKDIR/'tokenizer.json'),template_sha256=C.sha256_file(C.TOKDIR/'chat_template.jinja'),
             zero_leakage=True,skipped_leakage_windows=total_skipped,source_meta=src_meta,wall_s=round(time.time()-t0,1))
    (C.CAL/'manifest_mix141.json').write_text(json.dumps(man,indent=2,sort_keys=True))
    rec={k:v for k,v in man.items() if k!='source_meta'}; C.append(out,rec)
    print('CAL_MIX141 DONE',rec['total_tokens'],rec['tokens_sha256'][:16],rec['wall_s'],flush=True)
if __name__=='__main__': main()
