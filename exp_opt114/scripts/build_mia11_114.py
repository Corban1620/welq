"""Build frozen public deterministic 11-domain Mia-protocol assistant-token benchmark.

Sources (all public HF datasets, fixed streaming order/revision):
  Tools*: glaiveai/glaive-function-calling-v2 (train)
  Code Generation/Editing: bigcode/self-oss-instruct-sc2-exec-filter-50k (train)
  Mathematics: openai/gsm8k (main/train)
  General/Multi-Turn/Short Chat: HuggingFaceH4/ultrachat_200k (train_sft)
  Tools (No-Call): glaive no-function-call rows with tool schema in system prompt
  Agentic Coding: princeton-nlp/SWE-bench_Lite (test)
Zero leakage: no WT2/C4/FineWeb/Lambada calibration or training text; all eval
sources are chat/instruction/tool/code/math/SWE-bench datasets.
"""
import sys,os,json,re,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from welq.eval.chat_format import load_tokenizer, encode_conversation
from datasets import load_dataset
from huggingface_hub import HfApi

OUT=ROOT/'welq'/'eval'/'data'; OUT.mkdir(parents=True,exist_ok=True)
DOMAINS=['Tools (Parallel)','Tools (Single)','Code Generation','Mathematics','Code Editing',
         'Tools (Multi-Step)','General Chat','Tools (No-Call)','Multi-Turn Chat','Agentic Coding','Short Chat']
DATASET_SOURCES={
 'glaive':('glaiveai/glaive-function-calling-v2',None,'train'),
 'selfoss':('bigcode/self-oss-instruct-sc2-exec-filter-50k',None,'train'),
 'gsm8k':('openai/gsm8k','main','train'),
 'ultra':('HuggingFaceH4/ultrachat_200k',None,'train_sft'),
 'swe':('princeton-nlp/SWE-bench_Lite',None,'test'),
}

def sha256_str(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

def parse_glaive(row):
    sysmsg=row.get('system','') or ''
    sysmsg=re.sub(r'^SYSTEM:\s*','',sysmsg,flags=re.S).strip()
    chat=row.get('chat','') or ''
    parts=re.split(r'\n{2,}(?=(?:USER|ASSISTANT|FUNCTION RESPONSE):)',chat)
    msgs=[{'role':'system','content':sysmsg}] if sysmsg else []
    has_fc='<functioncall>' in chat
    for p in parts:
        p=p.strip()
        if not p: continue
        if p.startswith('USER:'):
            c=p[len('USER:'):].strip()
            if c: msgs.append({'role':'user','content':c})
        elif p.startswith('ASSISTANT:'):
            c=p[len('ASSISTANT:'):].strip().replace('<|endoftext|>','').strip()
            if c: msgs.append({'role':'assistant','content':c})
        elif p.startswith('FUNCTION RESPONSE:'):
            c=p[len('FUNCTION RESPONSE:'):].strip().replace('<|endoftext|>','').strip()
            if c: msgs.append({'role':'user','content':'FUNCTION RESPONSE: '+c})
    if not any(m['role']=='assistant' for m in msgs):
        return None
    return msgs,has_fc

def normalize_messages(ms):
    out=[]
    for m in ms:
        r=m.get('role'); c=m.get('content')
        if isinstance(c,list):
            c='\n'.join(x.get('text','') if isinstance(x,dict) else str(x) for x in c)
        if c is None: c=''
        if r not in ('system','user','assistant','tool'): r='user'
        out.append({'role':r,'content':str(c)})
    return out

def main():
    tok=load_tokenizer(ROOT/'exp_opt'/'exp_opt113'/'work'/'model_v113',use_fast=True)
    api=HfApi()
    rev={}
    src_rows={}
    def record_source(key,index,row_fields):
        src_rows.setdefault(key,[]).append({'index':index,'sha256':sha256_str(json.dumps(row_fields,sort_keys=True,ensure_ascii=False))})
    # collect source revisions
    for key,(repo,config,split) in DATASET_SOURCES.items():
        try:
            info=api.dataset_info(repo,revision='main')
            rev[key]=info.sha
        except Exception as e:
            rev[key]='unknown:'+str(e)[:80]
        print('revision',key,rev[key],flush=True)
    # ---- gather source units ----
    units={d:[] for d in DOMAINS}
    def add_unit(domain,msgs,src_key,row_idx,row_fields,meta=None):
        try:
            ids,mask,ph=encode_conversation(tok,msgs)
        except Exception:
            return False
        at=sum(mask); tot=len(ids)
        if at<60 or tot>2400: return False
        units[domain].append(dict(messages=msgs,assistant_tokens=at,total_tokens=tot,prompt_sha256=ph,
            source=src_key,source_row=row_idx,source_row_sha256=sha256_str(json.dumps(row_fields,sort_keys=True,ensure_ascii=False)),meta=meta or {}))
        record_source(src_key,row_idx,row_fields); return True
    # 1) Ultrachat units: General, Multi-Turn, Short Chat (disjoint row ranges/rows)
    ds=load_dataset(DATASET_SOURCES['ultra'][0],split=DATASET_SOURCES['ultra'][2],streaming=True)
    ds=ds.skip(0)
    n_used=0
    for idx,row in enumerate(ds):
        if idx>8000: break
        ms=normalize_messages(row['messages'])
        ms=[m for m in ms if m['role'] in ('user','assistant')]
        if not ms or ms[0]['role']!='user': continue
        # ensure alternating user/assistant starting user
        ok=all(ms[i]['role']==('user' if i%2==0 else 'assistant') for i in range(len(ms)))
        if not ok: continue
        n_asst=sum(1 for m in ms if m['role']=='assistant')
        at_est=sum(len(m['content']) for m in ms if m['role']=='assistant')//4
        rf={'prompt_id':row.get('prompt_id'),'messages':row.get('messages')}
        if n_asst>=2 and at_est>300:
            if add_unit('Multi-Turn Chat',ms,'ultra',idx,rf): n_used+=1
        elif n_asst==1 and at_est<=360:
            if add_unit('Short Chat',ms,'ultra',idx,rf): n_used+=1
        elif at_est>250:
            if add_unit('General Chat',ms,'ultra',idx,rf): n_used+=1
        # Short Chat: a deterministic short public user/assistant exchange extracted
        # from the row (assistant content ~120-1200 chars), used as a single-turn chat.
        if len(units['Short Chat'])<180:
            for pi in range(len(ms)-1):
                if ms[pi]['role']=='user' and ms[pi+1]['role']=='assistant':
                    la=len(ms[pi+1]['content']); lu=len(ms[pi]['content'])
                    if 160<=la<=1200 and 20<=lu<=1200:
                        if add_unit('Short Chat',[ms[pi],ms[pi+1]],'ultra',idx,rf,meta={'pair_index':pi}):
                            n_used+=1
                        break
        if len(units['Multi-Turn Chat'])>=80 and len(units['General Chat'])>=80 and len(units['Short Chat'])>=180:
            break
    print('ultra units',{d:len(units[d]) for d in ['General Chat','Multi-Turn Chat','Short Chat']},flush=True)
    # 2) self-oss Code Generation & Code Editing (disjoint rows)
    ds=load_dataset(DATASET_SOURCES['selfoss'][0],split=DATASET_SOURCES['selfoss'][2],streaming=True)
    for idx,row in enumerate(ds):
        if idx>3000: break
        instr=str(row.get('instruction','')).strip(); resp=str(row.get('response','')).strip()
        if not instr or not resp: continue
        ms=[{'role':'user','content':instr},{'role':'assistant','content':resp}]
        rf={'id':row.get('id'),'sha1':row.get('sha1'),'instruction':instr,'response':resp}
        low=instr.lower()
        is_edit=any(w in low for w in ['edit','modify','refactor','fix','update','change','rewrite','debug'])
        dom='Code Editing' if is_edit else 'Code Generation'
        add_unit(dom,ms,'selfoss',idx,rf)
        if len(units['Code Generation'])>=80 and len(units['Code Editing'])>=80: break
    print('selfoss units',{d:len(units[d]) for d in ['Code Generation','Code Editing']},flush=True)
    # 3) GSM8K Mathematics units (chain in conversations later)
    ds=load_dataset(DATASET_SOURCES['gsm8k'][0],DATASET_SOURCES['gsm8k'][1],split=DATASET_SOURCES['gsm8k'][2],streaming=True)
    for idx,row in enumerate(ds):
        if idx>1200: break
        q=str(row['question']).strip(); a=str(row['answer']).strip()
        ms=[{'role':'user','content':q},{'role':'assistant','content':a}]
        add_unit('Mathematics',ms,'gsm8k',idx,{'question':q,'answer':a})
        if len(units['Mathematics'])>=120: break
    print('math units',len(units['Mathematics']),flush=True)
    # 4) Glaive tools domains
    ds=load_dataset(DATASET_SOURCES['glaive'][0],split=DATASET_SOURCES['glaive'][2],streaming=True)
    glaive_fc=[]; glaive_nofc=[]
    for idx,row in enumerate(ds):
        if idx>2500: break
        parsed=parse_glaive(row)
        if parsed is None: continue
        ms,has_fc=parsed
        rf={'system':row.get('system'),'chat':row.get('chat')}
        # count assistant functioncall turns
        fc_turns=sum(1 for m in ms if m['role']=='assistant' and '<functioncall>' in m['content'])
        if has_fc:
            glaive_fc.append((idx,ms,rf,fc_turns))
            if fc_turns>=2:
                add_unit('Tools (Multi-Step)',ms,'glaive',idx,rf)
            else:
                add_unit('Tools (Single)',ms,'glaive',idx,rf)
        else:
            glaive_nofc.append((idx,ms,rf))
            add_unit('Tools (No-Call)',ms,'glaive',idx,rf)
        if len(units['Tools (Multi-Step)'])>=70 and len(units['Tools (Single)'])>=80 and len(units['Tools (No-Call)'])>=80 and len(glaive_fc)>=80:
            break
    # Tools (Parallel): merge two public single-call Glaive rows into one parallel-call turn
    singles=[x for x in glaive_fc if x[3]>=1]
    for j in range(0,len(singles)-1,2):
        idx1,ms1,rf1,_=singles[j]; idx2,ms2,rf2,_=singles[j+1]
        # extract system schemas and a functioncall assistant message + following response/summary
        def sys_of(ms): return ms[0]['content'] if ms[0]['role']=='system' else ''
        def call_of(ms):
            fcm=[m['content'] for m in ms if m['role']=='assistant' and '<functioncall>' in m['content']]
            return fcm[0] if fcm else ''
        def final_of(ms):
            outs=[m['content'] for m in ms if m['role']=='assistant' and '<functioncall>' not in m['content']]
            return outs[-1] if outs else ''
        def user_of(ms):
            us=[m['content'] for m in ms if m['role']=='user']
            return us[0] if us else ''
        def resp_of(ms):
            rs=[m['content'] for m in ms if m['role']=='user' and m['content'].startswith('FUNCTION RESPONSE:')]
            return rs[0] if rs else ''
        c1,c2=call_of(ms1),call_of(ms2)
        if not c1 or not c2: continue
        sysmsg=(sys_of(ms1)+'\n\n'+sys_of(ms2)).strip()
        msgs=[{'role':'system','content':sysmsg}] if sysmsg else []
        msgs += [{'role':'user','content':user_of(ms1)+'\n'+user_of(ms2)},
                 {'role':'assistant','content':c1+'\n'+c2},
                 {'role':'user','content':resp_of(ms1)+'\n'+resp_of(ms2)},
                 {'role':'assistant','content':final_of(ms1)+'\n'+final_of(ms2)}]
        rf={'merged_rows':[idx1,idx2],'row_shas':[rf1,rf2]}
        add_unit('Tools (Parallel)',msgs,'glaive',idx1,rf,meta={'merged_with':idx2})
        if len(units['Tools (Parallel)'])>=70: break
    print('glaive units',{d:len(units[d]) for d in ['Tools (Parallel)','Tools (Single)','Tools (Multi-Step)','Tools (No-Call)']},flush=True)
    # 5) Agentic Coding SWE-bench_Lite: user problem_statement, assistant patch
    ds=load_dataset(DATASET_SOURCES['swe'][0],split=DATASET_SOURCES['swe'][2],streaming=True)
    for idx,row in enumerate(ds):
        if idx>400: break
        prob=str(row.get('problem_statement','')).strip(); patch=str(row.get('patch','')).strip()
        if len(prob)<80 or len(patch)<80: continue
        ms=[{'role':'user','content':prob},{'role':'assistant','content':patch}]
        rf={'instance_id':row.get('instance_id'),'repo':row.get('repo'),'base_commit':row.get('base_commit'),'problem':prob,'patch':patch}
        add_unit('Agentic Coding',ms,'swe',idx,rf)
        if len(units['Agentic Coding'])>=50: break
    print('swe units',len(units['Agentic Coding']),flush=True)
    # ---- group units into ~700-1000 assistant-token conversations ----
    # Domains with short source units are chained into multi-turn conversations;
    # for tools domains we keep a single source system prompt per conversation by
    # only chaining units that share the same system schema when possible.
    def group_domain(domain,target_lo=650,target_hi=1000,max_total=2200,max_units=20):
        us=units[domain]; convs=[]; cur=[]; cur_at=0; used=set()
        for ui,u in enumerate(us):
            if ui in used: continue
            ms=u['messages']; at=u['assistant_tokens']; tot=u['total_tokens']
            # start new conversation by stripping system from subsequent units if combined
            candidate=cur+ms
            # estimate total tokens of combined: sum unit totals (system duplicates counted)
            ctot=sum(x['total_tokens'] for x in cur)+tot
            if cur and (ctot>max_total or len(cur)>=max_units):
                # finalize current
                cm=[]; srcs=[]
                for k,x in enumerate(cur):
                    xm=[dict(m) for m in x['messages']]
                    if k>0:
                        xm=[m for m in xm if m['role']!='system']
                    cm+=xm; srcs.append((x['source'],x['source_row'],x['prompt_sha256']))
                # verify actual tokens
                ids,mask,ph=encode_conversation(tok,cm)
                convs.append(dict(domain=domain,messages=cm,assistant_tokens=sum(mask),total_tokens=len(ids),prompt_sha256=ph,units=srcs))
                cur=[]; cur_at=0; ctot=tot
            # add unit (strip system if cur nonempty to avoid duplicate system prompts)
            xm=[dict(m) for m in ms]
            if cur: xm=[m for m in xm if m['role']!='system']
            cur.append(dict(messages=xm,assistant_tokens=len(mask) if False else at,total_tokens=tot,source=u['source'],source_row=u['source_row'],prompt_sha256=u['prompt_sha256']))
            cur_at+=at; used.add(ui)
            # if reached target, finalize
            if cur_at>=target_lo or len(cur)>=max_units:
                cm=[]; srcs=[]
                for k,x in enumerate(cur):
                    cm+=x['messages']; srcs.append((x['source'],x['source_row'],x['prompt_sha256']))
                try:
                    ids,mask,ph=encode_conversation(tok,cm)
                except Exception:
                    cur=[]; cur_at=0; continue
                if sum(mask)>=250:
                    convs.append(dict(domain=domain,messages=cm,assistant_tokens=sum(mask),total_tokens=len(ids),prompt_sha256=ph,units=srcs))
                cur=[]; cur_at=0
        if cur:
            cm=[]
            for k,x in enumerate(cur):
                cm+=([dict(m) for m in x['messages']] if k==0 else [dict(m) for m in x['messages'] if m['role']!='system'])
            try:
                ids,mask,ph=encode_conversation(tok,cm)
                if sum(mask)>=250:
                    convs.append(dict(domain=domain,messages=cm,assistant_tokens=sum(mask),total_tokens=len(ids),prompt_sha256=ph,units=[]))
            except Exception: pass
        return convs
    all_convs=[]
    for d in DOMAINS:
        if d=='Short Chat':
            cs=[]
            for ui,u in enumerate(units[d]):
                if u['assistant_tokens']<60 or u['total_tokens']>1200: continue
                msgs=[dict(m) for m in u['messages']]
                ids,mask,ph=encode_conversation(tok,msgs)
                cs.append(dict(domain=d,messages=msgs,assistant_tokens=sum(mask),total_tokens=len(ids),
                               prompt_sha256=ph,units=[(u['source'],u['source_row'],u['prompt_sha256'])]))
            print('grouped',d,len(cs),'avgAT',round(sum(c['assistant_tokens'] for c in cs)/max(1,len(cs)),1),flush=True)
            all_convs+=cs
            continue
        cs=group_domain(d)
        print('grouped',d,len(cs),'avgAT',round(sum(c['assistant_tokens'] for c in cs)/max(1,len(cs)),1),flush=True)
        all_convs+=cs
    # ---- select ~150-200 convs totaling ~100-130k assistant tokens ----
    # Start with all grouped conversations; if too few tokens or too many convs, select deterministic subset / add more?
    def total_stats(cs): return len(cs),sum(c['assistant_tokens'] for c in cs)
    print('all grouped total',total_stats(all_convs))
    # group order: keep up to 19 per domain initially, then add more if total<108k and conv<205
    bydom={d:[c for c in all_convs if c['domain']==d] for d in DOMAINS}
    selected=[]
    # choose deterministic ratios aiming ~150-190 conv and ~112-125k tokens
    # Start with 14 per domain (154 conv)
    base_n=14
    for d in DOMAINS:
        selected += bydom[d][:base_n]
    n,tot=total_stats(selected)
    # If too few tokens, add more conversations round-robin until >=112k or conv>=205
    idx=base_n
    while tot<112000 and n<205:
        added=False
        for d in DOMAINS:
            if idx<len(bydom[d]) and n<205:
                c=bydom[d][idx]; selected.append(c); n+=1; tot+=c['assistant_tokens']; added=True
                if tot>=112000: break
        if not added: break
        idx+=1
    # if too many tokens (>130k), trim from end of domains with most tokens while n>=150
    while (tot>130000 or n>215) and n>150:
        # remove last selected conversation from domain with largest total, preserving order later
        dmax=max(DOMAINS,key=lambda d:sum(c['assistant_tokens'] for c in selected if c['domain']==d))
        for i in range(len(selected)-1,-1,-1):
            if selected[i]['domain']==dmax:
                tot-=selected[i]['assistant_tokens']; selected.pop(i); n-=1; break
    # sort selected deterministically by domain order then original order/index
    order={d:i for i,d in enumerate(DOMAINS)}
    selected=sorted(selected,key=lambda c:(order[c['domain']],c['total_tokens'],c['prompt_sha256']))
    n,tot=total_stats(selected)
    print('selected',n,'convs total assistant tokens',tot,flush=True)
    # verify every domain present
    for d in DOMAINS:
        assert any(c['domain']==d for c in selected), ('missing domain in selected',d)
    # assign ids and smoke subset ~15k tokens: 2 balanced conversations per domain (closest to 660 tokens)
    for i,c in enumerate(selected):
        c['id']=f'mia11_full_{i:04d}'; c['smoke']=False
    smoke=[]
    for d in DOMAINS:
        ds=sorted([c for c in selected if c['domain']==d],key=lambda c:(abs(c['assistant_tokens']-660),c['prompt_sha256']))
        smoke += ds[:2]
    st=sum(c['assistant_tokens'] for c in smoke)
    # adjust deterministically if far from 15k
    if st<14000:
        cand=sorted([c for c in selected if c not in smoke],key=lambda c:(abs(c['assistant_tokens']-660),c['prompt_sha256']))
        for c in cand:
            if st>=15000: break
            smoke.append(c); st+=c['assistant_tokens']
    elif st>16000:
        cand=sorted([c for c in smoke],key=lambda c:(-c['assistant_tokens'],c['prompt_sha256']))
        # keep 11 minimum (one per domain)
        while st>15500 and len(smoke)>11:
            c=next(x for x in cand if x in smoke)
            smoke.remove(c); st-=c['assistant_tokens']
    for c in smoke: c['smoke']=True
    st=sum(c['assistant_tokens'] for c in selected if c['smoke'])
    print('smoke',len([c for c in selected if c['smoke']]),'convs tokens',st,flush=True)
    # write frozen dataset JSONL
    datafile=OUT/'mia11_full.jsonl'
    with open(datafile,'w') as f:
        for c in selected:
            rec={k:c[k] for k in ['id','domain','messages','assistant_tokens','total_tokens','prompt_sha256','smoke','units']}
            f.write(json.dumps(rec,ensure_ascii=False,sort_keys=True)+'\n')
    data_sha=hashlib.sha256(datafile.read_bytes()).hexdigest()
    manifest=dict(version='1.0',name='mia11_chat_kl_bench',n_domains=11,domains=DOMAINS,
        n_conversations=len(selected),scored_assistant_tokens=sum(c['assistant_tokens'] for c in selected),
        n_smoke_conversations=len([c for c in selected if c['smoke']]),smoke_scored_assistant_tokens=st,
        data_file=str(datafile.relative_to(ROOT)),data_sha256=data_sha,
        prompt_hashes={c['id']:c['prompt_sha256'] for c in selected},
        smoke_ids=[c['id'] for c in selected if c['smoke']],
        per_domain={d:dict(conversations=len([c for c in selected if c['domain']==d]),
                           scored_assistant_tokens=sum(c['assistant_tokens'] for c in selected if c['domain']==d),
                           smoke_conversations=len([c for c in selected if c['domain']==d and c['smoke']]),
                           smoke_scored_assistant_tokens=sum(c['assistant_tokens'] for c in selected if c['domain']==d and c['smoke'])) for d in DOMAINS},
        sources={k:dict(dataset_id=v[0],config=v[1],split=v[2],revision=rev[k],rows=src_rows.get(k,[])) for k,v in DATASET_SOURCES.items()},
        source_rows_sha256={k:sha256_str(json.dumps(src_rows.get(k,[]),sort_keys=True)) for k in DATASET_SOURCES},
        zero_leakage_note='Public chat/tool/code/math/SWE-bench data only; no WT2/C4/FineWeb/Lambada calibration or training text.')
    mpath=ROOT/'welq'/'eval'/'MANIFEST.json'
    mpath.write_text(json.dumps(manifest,indent=2,sort_keys=True))
    msha=hashlib.sha256(mpath.read_bytes()).hexdigest()
    print('WROTE',datafile,'sha',data_sha,'manifest',mpath,'sha',msha,flush=True)
if __name__=='__main__': main()
