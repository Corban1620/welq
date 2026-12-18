"""exp117 Fix2: deterministic zero-leakage cal512_qwen4 (512 x 1024 = 524k tokens),
Qwen4 official chat-template formatted, mixing public web (C4/FineWeb/WT2) + public
chat/code/math/function-calling prompts. Strictly SHA256 + normalized-text + shingle
disjoint from all 160 MANIFEST conversations."""
from __future__ import annotations
import sys, os, json, hashlib, time, argparse, re, random, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import numpy as np, torch
from welq.eval.qwen4_chat import load_qwen4_tokenizer
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'
MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
CHATCAL = EXP116 / 'work/chatcal'

def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def norm_text(s):
    s = s.lower()
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()
def word_shingles(nt, k=8):
    w = nt.split()
    return set(' '.join(w[i:i+k]) for i in range(max(0, len(w)-k+1)))

def format_chat(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

def encode_stream(tok, pieces, need_tokens, make_piece_fn):
    """Tokenize concatenated chat-formatted pieces until >= need_tokens."""
    ids = []
    for i, item in enumerate(pieces):
        txt = make_piece_fn(item)
        enc = tok.encode(txt, add_special_tokens=False)
        ids.extend(enc)
        if len(ids) >= need_tokens:
            break
    if len(ids) < need_tokens:
        raise RuntimeError(f'insufficient tokens {len(ids)} < {need_tokens}')
    return ids[:need_tokens]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(WORK / 'cal512_qwen4.pt'))
    ap.add_argument('--records', default=str(RES / 'cal512_117.jsonl'))
    ap.add_argument('--nwin', type=int, default=512)
    args = ap.parse_args()
    t0 = time.time()
    tok = load_qwen4_tokenizer(MIA, extra_deps=EXP115 / 'work/pydeps')
    # manifest texts / hashes
    man = json.load(open(ROOT / 'welq/eval/MANIFEST.json'))
    man_prompt_hashes = set(man['prompt_hashes'].values())
    man_row_hashes = set()
    for src in man['sources'].values():
        for r in src.get('rows', []): man_row_hashes.add(r.get('sha256'))
    man_datasets = {v['dataset_id'] for v in man['sources'].values()}
    raw_mia = [json.loads(l) for l in open(ROOT / 'welq/eval/data/mia11_full.jsonl') if l.strip()]
    assert len(raw_mia) == 160
    man_texts_norm = []
    for r in raw_mia:
        if isinstance(r.get('messages'), list):
            txt = '\n'.join(str(m.get('content','')) for m in r['messages'])
        else:
            txt = json.dumps(r, sort_keys=True)
        man_texts_norm.append(norm_text(txt))
    man_ngrams = set()
    for nt in man_texts_norm:
        man_ngrams |= word_shingles(nt, 8)
    def leaks_raw(txt):
        nt = norm_text(txt)
        if not nt: return True
        if sha(nt) in man_prompt_hashes: return True
        for mnt in man_texts_norm:
            if nt in mnt or mnt in nt: return True
        if word_shingles(nt, 8) & man_ngrams: return True
        return False
    def leaks_window(txt):
        nt = norm_text(txt)
        if sha(nt) in man_prompt_hashes: return True
        for mnt in man_texts_norm:
            if nt in mnt or mnt in nt: return True
        return bool(word_shingles(nt, 8) & man_ngrams)
    # category budget
    counts = [('web_c4', 96), ('web_fineweb', 48), ('web_wt2', 48),
              ('chat', 128), ('code', 96), ('math', 48), ('tool', 48)]
    if args.nwin != 512: raise SystemExit('only 512-window recipe supported')
    # ---------- web sources ----------
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    q3 = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt113/work/model_v113'), use_fast=False)
    cat_ids = {}
    # C4 suffix beyond exp115 cal256 prefix (which decoded first 133120 Qwen3 tokens)
    c4t = torch.load(str(ROOT / 'exp_opt/exp_opt90/work/c4train_tokens.pt'), weights_only=False)
    c4_text = q3.decode(c4t[140000:].tolist(), skip_special_tokens=False)
    c4_fmt = format_chat(tok, [{'role':'user','content':'Read and continue the following public web document.\n\n'+c4_text}])
    c4_ids = tok.encode(c4_fmt, add_special_tokens=False)[:96*1024]
    assert len(c4_ids) == 96*1024, len(c4_ids)
    # FineWeb suffix beyond exp115 prefix (used first 51200 Qwen3 tokens)
    fwt = torch.load(str(ROOT / 'exp_opt/exp_opt91/work/fineweb_tokens.pt'), weights_only=False)
    fw_text = q3.decode(fwt[60000:].tolist(), skip_special_tokens=False)
    fw_fmt = format_chat(tok, [{'role':'user','content':'Read and continue the following public web document.\n\n'+fw_text}])
    fw_ids = tok.encode(fw_fmt, add_special_tokens=False)[:48*1024]
    assert len(fw_ids) == 48*1024, len(fw_ids)
    # WT2 from local parquet rows beyond the first 3000 rows used by exp115 cal256
    table = pq.read_table(str(WORK / 'chatcal/wikitext_train.parquet'))
    alltxt = table.column('text').to_pylist()
    wt_text = '\n\n'.join(alltxt[3000:7000])
    wt_fmt = format_chat(tok, [{'role':'user','content':'Read and continue the following public web document.\n\n'+wt_text}])
    wt_ids = tok.encode(wt_fmt, add_special_tokens=False)[:48*1024]
    assert len(wt_ids) == 48*1024, len(wt_ids)
    cat_ids['web_c4'] = c4_ids; cat_ids['web_fineweb'] = fw_ids; cat_ids['web_wt2'] = wt_ids
    print('web tokens built', round(time.time()-t0,1), flush=True)
    # ---------- public chat/code/math rows from Alpaca + Dolly ----------
    ar = json.load(open(str(CHATCAL / 'alpaca.json')))
    drows = [json.loads(l) for l in open(str(CHATCAL / 'dolly.jsonl')) if l.strip()]
    code_kw = re.compile(r'\b(code|python|java|javascript|c\+\+|sql|html|css|function|program|script|algorithm|class|def |implement|compile|debug|api|json|regex|bash|shell)\b', re.I)
    math_kw = re.compile(r'\b(math|mathematics|calculate|equation|solve|algebra|geometry|probability|fraction|prime|integral|derivative|percentage|arithmetic|polynomial|triangle|matrix)\b', re.I)
    rows_chat=[]; rows_code=[]; rows_math=[]; row_hashes=[]; skipped_leak=0
    def add_row(item, cls, raw_json):
        nonlocal skipped_leak
        inst, inp, out = item
        user = inst + (('\n\n' + inp) if inp else '')
        txt = format_chat(tok, [{'role':'user','content':user}, {'role':'assistant','content':out}])
        if leaks_raw(txt):
            skipped_leak += 1; return
        if cls == 'code': rows_code.append(txt)
        elif cls == 'math': rows_math.append(txt)
        else: rows_chat.append(txt)
    for r in ar:
        inst = str(r.get('instruction','')).strip(); inp = str(r.get('input','')).strip(); out = str(r.get('output','')).strip()
        if not inst or not out: continue
        rh = sha(json.dumps(r, sort_keys=True, ensure_ascii=False)); row_hashes.append(rh)
        blob = inst + '\n' + inp + '\n' + out
        cls = 'code' if (code_kw.search(inst) or code_kw.search(blob[:500])) else ('math' if (math_kw.search(inst) or math_kw.search(blob[:300])) else 'chat')
        add_row((inst, inp, out), cls, r)
    for r in drows:
        inst = str(r.get('instruction','')).strip(); ctx = str(r.get('context','')).strip(); out = str(r.get('response','')).strip()
        if not inst or not out: continue
        rh = sha(json.dumps(r, sort_keys=True, ensure_ascii=False)); row_hashes.append(rh)
        blob = inst + '\n' + ctx + '\n' + out
        cls = 'code' if (code_kw.search(inst) or code_kw.search(blob[:500])) else ('math' if (math_kw.search(inst) or math_kw.search(blob[:300])) else 'chat')
        add_row((inst, ctx, out), cls, r)
    assert not (set(row_hashes) & man_row_hashes)
    print('skipped leaking rows', skipped_leak, flush=True)
    for name, rows, nwin in [('chat', rows_chat, 128), ('code', rows_code, 96), ('math', rows_math, 48)]:
        need = nwin * 1024
        ids = []
        for txt in rows:
            enc = tok.encode(txt, add_special_tokens=False)
            ids.extend(enc)
            if len(ids) >= need: break
        if len(ids) < need:
            raise RuntimeError(f'{name} insufficient tokens {len(ids)}<{need} rows={len(rows)}')
        cat_ids[name] = ids[:need]
        print(name, 'rows pool', len(rows), 'tokens', len(ids), 'time', round(time.time()-t0,1), flush=True)
    # ---------- synthetic public-schema tool/function-calling prompts (deterministic) ----------
    rng = random.Random(117)
    tool_schemas = [
        {'name':'get_weather','description':'Get weather for a city','parameters':{'type':'object','properties':{'city':{'type':'string'},'unit':{'type':'string'}},'required':['city']}},
        {'name':'calculator','description':'Evaluate arithmetic expression','parameters':{'type':'object','properties':{'expression':{'type':'string'}},'required':['expression']}},
        {'name':'search_docs','description':'Search a documentation index','parameters':{'type':'object','properties':{'query':{'type':'string'},'limit':{'type':'integer'}},'required':['query']}},
        {'name':'calendar_add','description':'Add an event to a calendar','parameters':{'type':'object','properties':{'title':{'type':'string'},'date':{'type':'string'},'time':{'type':'string'}},'required':['title','date']}},
        {'name':'unit_convert','description':'Convert units','parameters':{'type':'object','properties':{'value':{'type':'number'},'from_unit':{'type':'string'},'to_unit':{'type':'string'}},'required':['value','from_unit','to_unit']}},
    ]
    cities=['Paris','Tokyo','Berlin','Lisbon','Denver','Sydney','Cairo','Oslo','Toronto','Madrid']
    dates=['2026-01-15','2026-02-03','2026-03-21','2026-04-09','2026-05-18']
    tool_items=[]
    for i in range(1400):
        fs = rng.sample(tool_schemas, rng.choice([2,3]))
        choice = rng.choice(fs)
        targs = {}
        if choice['name']=='get_weather': targs={'city':rng.choice(cities),'unit':rng.choice(['C','F'])}
        elif choice['name']=='calculator': targs={'expression':f'{rng.randint(1,99)}*{rng.randint(2,20)}+{rng.randint(1,50)}'}
        elif choice['name']=='search_docs': targs={'query':rng.choice(['tensor quantization','beta reduction','matrix multiply','json schema','gradient clipping']),'limit':rng.randint(1,10)}
        elif choice['name']=='calendar_add': targs={'title':rng.choice(['Design review','Team sync','Dentist','Lunch','Release check']),'date':rng.choice(dates),'time':f'{rng.randint(8,17):02d}:00'}
        else: targs={'value':rng.randint(1,500),'from_unit':rng.choice(['km','m','kg','lb']),'to_unit':rng.choice(['miles','ft','g','oz'])}
        sys_msg = 'You are a function-calling assistant. Available functions (JSON schema):\n' + json.dumps(fs, sort_keys=True)
        user_msg = f'Please handle this request using the most appropriate function: {json.dumps(targs, sort_keys=True)}.'
        asst_msg = '<tool_call>' + json.dumps({'name':choice['name'],'arguments':targs}, sort_keys=True) + '</tool_call>'
        tool_items.append((sys_msg,user_msg,asst_msg))
    need = 48*1024; ids=[]
    for sys_msg,user_msg,asst_msg in tool_items:
        txt = format_chat(tok, [{'role':'system','content':sys_msg},{'role':'user','content':user_msg},{'role':'assistant','content':asst_msg}])
        if leaks_raw(txt): continue
        enc = tok.encode(txt, add_special_tokens=False)
        ids.extend(enc)
        if len(ids) >= need: break
    assert len(ids) >= need
    cat_ids['tool']=ids[:need]
    print('tool tokens built', round(time.time()-t0,1), flush=True)
    # ---------- windows + strict zero-leakage checks ----------
    windows=[]; meta=[]; prompt_hashes=[]; seen_win_hashes=set(); seen_ngrams=set()
    window_texts=[]
    for name, nwin in counts:
        ids = cat_ids[name]
        assert len(ids) >= nwin*1024, (name, len(ids))
        for w in range(nwin):
            arr = ids[w*1024:(w+1)*1024]
            windows.append(arr)
            txt = tok.decode(arr)
            nt = norm_text(txt)
            ph = sha(nt); th = sha(txt)
            assert ph not in man_prompt_hashes and th not in man_prompt_hashes
            assert ph not in seen_win_hashes
            wtxt_norm = nt
            # substring/dedup check against all manifest conversations
            for mnt in man_texts_norm:
                if not wtxt_norm or not mnt: continue
                if wtxt_norm in mnt or mnt in wtxt_norm:
                    raise AssertionError(f'normalized substring overlap {name} w{w}')
            ng = word_shingles(wtxt_norm, 8)
            inter = ng & man_ngrams
            if inter:
                raise AssertionError(f'8-word shingle overlap {name} w{w}: {next(iter(inter))[:80]}')
            seen_win_hashes.add(ph); seen_ngrams |= ng
            window_texts.append((name,w,nt))
            prompt_hashes.append(ph)
            meta.append(dict(source=name,index=w,text_sha256=th,prompt_sha256=ph,tokens=int(len(arr))))
    assert len(windows)==512
    W=torch.tensor(windows,dtype=torch.long)
    torch.save(dict(tokens=W,meta=meta,prompt_hashes=prompt_hashes,
                    manifest_sha256=sha(open(ROOT/'welq/eval/MANIFEST.json').read()),
                    norm_manifest_substring_checked=True, manifest_word8_shingle_disjoint=True),
               args.out)
    rec=dict(kind='cal512', name='cal512_qwen4', shape=list(W.shape), total_tokens=int(W.numel()),
             composition={n:c for n,c in counts},
             datasets=['allenai/c4','HuggingFaceFW/fineweb-edu','Salesforce/wikitext',
                       'tatsu-lab/alpaca','databricks/databricks-dolly-15k','synthetic_public_schema_tools'],
             manifest_prompt_hash_disjoint=True, manifest_row_hash_disjoint=True,
             normalized_substring_checked=True, manifest_word8_shingle_disjoint=True,
             cal_datasets_disjoint=not (set(['allenai/c4','HuggingFaceFW/fineweb-edu','Salesforce/wikitext','tatsu-lab/alpaca','databricks/databricks-dolly-15k']) & man_datasets),
             n_manifest_conversations=160, n_windows=512, tokenizer='Qwen4 official chat_template',
             wall_s=round(time.time()-t0,1), tokens_file=str(Path(args.out).relative_to(ROOT)))
    with open(args.records,'a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,indent=1,sort_keys=True))

if __name__=='__main__': main()
