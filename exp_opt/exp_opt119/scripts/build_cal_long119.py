"""exp119: deterministic zero-leakage cal_long_qwen4 (256 long 2048-4096 token windows
+ 256 1024-token TriMix windows = ~1.05M Qwen4 tokens), strictly disjoint from all 160
Mia-11 MANIFEST conversations (prompt/row hashes, normalized substring, 8-word shingles)."""
from __future__ import annotations
import sys, os, json, hashlib, time, argparse, re, random, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np, torch
from welq.eval.qwen4_chat import load_qwen4_tokenizer

EXP = ROOT / 'exp_opt/exp_opt119'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'; EXP117 = ROOT / 'exp_opt/exp_opt117'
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

def make_tool_items(n, seed=119):
    rng = random.Random(seed)
    schemas = []
    domains = [
        ('query_inventory', 'Query warehouse inventory levels', ['sku', 'warehouse', 'min_qty']),
        ('reserve_stock', 'Reserve stock for an order', ['sku', 'qty', 'order_id']),
        ('ship_order', 'Create a shipment for an order', ['order_id', 'carrier', 'priority']),
        ('cancel_order', 'Cancel an unshipped order', ['order_id', 'reason']),
        ('refund_payment', 'Issue a refund for a payment', ['payment_id', 'amount', 'currency']),
        ('create_ticket', 'Open a support ticket', ['subject', 'priority', 'customer_id']),
        ('schedule_job', 'Schedule a recurring batch job', ['job_name', 'cron', 'timezone']),
        ('fetch_metrics', 'Fetch service metrics over a window', ['service', 'metric', 'minutes']),
        ('rotate_secret', 'Rotate a service credential', ['service', 'secret_name']),
        ('list_files', 'List files under a directory', ['path', 'pattern', 'depth']),
        ('read_file', 'Read a text file', ['path', 'max_bytes']),
        ('write_file', 'Write a text file', ['path', 'content']),
        ('run_query', 'Run a read-only SQL query', ['database', 'sql']),
        ('send_email', 'Send an email message', ['to', 'subject', 'body']),
        ('create_event', 'Create a calendar event', ['title', 'start', 'duration_min']),
    ]
    for name, desc, fields in domains:
        props = {}
        for f in fields:
            props[f] = {'type': 'string' if f not in ('qty', 'min_qty', 'amount', 'minutes', 'depth', 'max_bytes', 'duration_min') else 'integer'}
        schemas.append(dict(name=name, description=desc,
                            parameters=dict(type='object', properties=props, required=fields)))
    vals = {
        'sku': [f'SKU-{i:04d}' for i in range(200)], 'warehouse': ['A1','B2','C3','D4'],
        'order_id': [f'ORD-{i:05d}' for i in range(500)], 'carrier': ['dhl','ups','fedex'],
        'priority': ['low','normal','high','urgent'], 'reason': ['customer','fraud','delay'],
        'payment_id': [f'PAY-{i:04d}' for i in range(300)], 'currency': ['USD','EUR','GBP'],
        'customer_id': [f'CUST-{i:04d}' for i in range(300)], 'timezone': ['UTC','America/New_York','Europe/Berlin','Asia/Tokyo'],
        'service': ['auth','billing','search','storage','gateway','scheduler'],
        'metric': ['latency_p99','error_rate','qps','cpu','memory'], 'path': ['/var/log','/srv/data','/etc/app','/tmp/work'],
        'pattern': ['*.log','*.json','*.txt','*'], 'database': ['analytics','orders','billing'],
        'subject': ['Weekly report','Deployment notice','Billing question','Access request','Incident update'],
        'title': ['Sprint review','Architecture sync','On-call handoff','Customer call'],
    }
    items = []
    for i in range(n):
        rng_local = random.Random(seed * 1000003 + i)
        fs = rng_local.sample(schemas, rng_local.choice([2, 3, 4]))
        choice = rng_local.choice(fs)
        args = {}
        for f in choice['parameters']['required']:
            if f in vals:
                args[f] = rng_local.choice(vals[f])
            else:
                args[f] = 'value-' + str(rng_local.randint(1, 999))
        sysmsg = 'You are a tool-calling assistant. Use one of the provided functions.\nAvailable functions (JSON schema):\n' + json.dumps(fs, sort_keys=True)
        usermsg = f'Please handle this request with the most suitable tool: {json.dumps(args, sort_keys=True)}.'
        asstmsg = '<tool_call>' + json.dumps({'name': choice['name'], 'arguments': args}, sort_keys=True) + '</tool_call>'
        items.append((sysmsg, usermsg, asstmsg))
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(WORK / 'cal_long_qwen4.pt'))
    ap.add_argument('--records', default=str(RES / 'cal_long_119.jsonl'))
    args = ap.parse_args()
    t0 = time.time()
    tok = load_qwen4_tokenizer(MIA, extra_deps=None)
    man = json.load(open(ROOT / 'welq/eval/MANIFEST.json'))
    man_prompt_hashes = set(man['prompt_hashes'].values())
    man_row_hashes = set()
    for src in man['sources'].values():
        for r in src.get('rows', []): man_row_hashes.add(r.get('sha256'))
    man_datasets = {v['dataset_id'] for v in man['sources'].values()}
    raw_mia = [json.loads(l) for l in open(ROOT / 'welq/eval/data/mia11_full.jsonl') if l.strip()]
    man_texts_norm = []
    for r in raw_mia:
        if isinstance(r.get('messages'), list):
            txt = '\n'.join(str(m.get('content','')) for m in r['messages'])
        else:
            txt = json.dumps(r, sort_keys=True)
        man_texts_norm.append(norm_text(txt))
    man_ngrams = set()
    for nt in man_texts_norm: man_ngrams |= word_shingles(nt, 8)
    def leaks_any(txt):
        nt = norm_text(txt)
        if not nt: return True, 'empty'
        ph = sha(nt)
        if ph in man_prompt_hashes: return True, 'prompt_hash'
        for mnt in man_texts_norm:
            if nt in mnt or mnt in nt: return True, 'substring'
        if word_shingles(nt, 8) & man_ngrams: return True, 'shingle8'
        return False, ''
    # ---- web text pool: C4/FineWeb suffix + WT2 rows beyond cal512 prefix ----
    from transformers import AutoTokenizer
    q3 = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt113/work/model_v113'), use_fast=False)
    c4t = torch.load(str(ROOT / 'exp_opt/exp_opt90/work/c4train_tokens.pt'), weights_only=False)
    c4_text = q3.decode(c4t[140000:].tolist(), skip_special_tokens=False)
    fwt = torch.load(str(ROOT / 'exp_opt/exp_opt91/work/fineweb_tokens.pt'), weights_only=False)
    fw_text = q3.decode(fwt[60000:].tolist(), skip_special_tokens=False)
    import pyarrow.parquet as pq
    table = pq.read_table(str(EXP117 / 'work/chatcal/wikitext_train.parquet'))
    alltxt = table.column('text').to_pylist()
    wt_text = '\n\n'.join(alltxt[7000:])
    web_text = c4_text + '\n\n' + fw_text + '\n\n' + wt_text
    print('web chars', len(web_text), 'elapsed', round(time.time()-t0,1), flush=True)
    # ---- dialogue/code/math rows beyond cal512 prefix ----
    ar = json.load(open(str(CHATCAL / 'alpaca.json')))
    drows = [json.loads(l) for l in open(str(CHATCAL / 'dolly.jsonl')) if l.strip()]
    code_kw = re.compile(r'\b(code|python|java|javascript|c\+\+|sql|html|css|function|program|script|algorithm|class|def |implement|compile|debug|api|json|regex|bash|shell)\b', re.I)
    math_kw = re.compile(r'\b(math|mathematics|calculate|equation|solve|algebra|geometry|probability|fraction|prime|integral|derivative|percentage|arithmetic|polynomial|triangle|matrix)\b', re.I)
    dialog_parts = []
    row_hashes = []
    skipped = 0
    for items, off in ((ar, 26000), (drows, 5000)):
        for r in items[off:]:
            inst = str(r.get('instruction','')).strip(); inp = str(r.get('input', r.get('context',''))).strip(); out = str(r.get('output', r.get('response',''))).strip()
            if not inst or not out: continue
            rh = sha(json.dumps(r, sort_keys=True, ensure_ascii=False)); row_hashes.append(rh)
            txt = format_chat(tok, [{'role':'user','content':inst + ('\n\n' + inp if inp else '')}, {'role':'assistant','content':out}])
            ok, _ = leaks_any(txt)
            if ok:
                skipped += 1; continue
            dialog_parts.append(txt)
            if len(dialog_parts) >= 4000: break
        if len(dialog_parts) >= 4000: break
    assert not (set(row_hashes) & man_row_hashes)
    dialog_text = "\n".join(dialog_parts)
    print('dialog rows', len(dialog_parts), 'chars', len(dialog_text), 'skipped', skipped, 'elapsed', round(time.time()-t0,1), flush=True)
    # ---- tool text pool (seed 119, distinct from cal512 seed 117 pool) ----
    tool_items = make_tool_items(2400, seed=119)
    tool_texts = []
    for sysmsg, usermsg, asstmsg in tool_items:
        txt = format_chat(tok, [{'role':'system','content':sysmsg}, {'role':'user','content':usermsg}, {'role':'assistant','content':asstmsg}])
        if leaks_any(txt)[0]: continue
        tool_texts.append(txt)
    tool_text = "\n".join(tool_texts)
    print('tool items', len(tool_texts), 'chars', len(tool_text), 'elapsed', round(time.time()-t0,1), flush=True)
    # ---- tokenize chat-formatted pool streams ----
    streams = {}
    for name, text in [('web', web_text), ('dialog', dialog_text), ('tool', tool_text)]:
        ids = tok.encode(text, add_special_tokens=False)
        streams[name] = np.asarray(ids, dtype=np.int64)
        print('stream', name, len(ids), 'tokens elapsed', round(time.time()-t0,1), flush=True)
    # ---- build windows ----
    windows = []; meta = []; prompt_hashes = []
    # 256 long windows lengths 2048..4096 cycling families 96 web / 80 dialog / 80 tool
    long_srcs = ['web'] * 96 + ['dialog'] * 80 + ['tool'] * 80
    rng = random.Random(119)
    rng.shuffle(long_srcs)
    pos = {k: 0 for k in streams}
    # deterministic pseudo-random offsets in each stream to avoid all windows contiguous identical prefix patterns
    for i in range(256):
        src = long_srcs[i]
        L = 2048 + ((i * 733 + 137) % 2049)
        arr = streams[src]
        start = (pos[src] + (i * 9973) % 5000) % max(1, len(arr) - L)
        for attempt in range(100):
            sl = arr[start:start + L]
            if len(sl) < L: start = 0; sl = arr[:L]
            txt = tok.decode(sl.tolist())
            ok, why = leaks_any(txt)
            if not ok:
                break
            start = (start + 2048) % max(1, len(arr) - L)
        else:
            raise RuntimeError(f'leak retry failed {src} {i}')
        windows.append(sl.astype(np.int64)); pos[src] = (start + L + 113) % len(arr)
        nt = norm_text(txt); ph = sha(nt); th = sha(txt)
        assert ph not in man_prompt_hashes and th not in man_prompt_hashes
        meta.append(dict(source=f'long_{src}', index=i, length=L, text_sha256=th, prompt_sha256=ph))
        prompt_hashes.append(ph)
    # 256 TriMix 1024-token windows: 86 web, 85 dialog, 85 tool
    tri_srcs = ['web'] * 86 + ['dialog'] * 85 + ['tool'] * 85
    rng2 = random.Random(2119); rng2.shuffle(tri_srcs)
    for i in range(256):
        src = tri_srcs[i]; L = 1024; arr = streams[src]
        start = (pos[src] + (i * 7919) % 5000) % max(1, len(arr) - L)
        for attempt in range(100):
            sl = arr[start:start + L]
            txt = tok.decode(sl.tolist())
            ok, why = leaks_any(txt)
            if not ok: break
            start = (start + 1024) % max(1, len(arr) - L)
        else:
            raise RuntimeError(f'leak retry failed trimix {src} {i}')
        windows.append(sl.astype(np.int64)); pos[src] = (start + L + 97) % len(arr)
        nt = norm_text(txt); ph = sha(nt); th = sha(txt)
        assert ph not in man_prompt_hashes and th not in man_prompt_hashes
        meta.append(dict(source=f'trimix_{src}', index=i, length=L, text_sha256=th, prompt_sha256=ph))
        prompt_hashes.append(ph)
    assert len(windows) == 512
    assert len(set(prompt_hashes)) == 512
    # padded tensor with lengths and zero leakage flags
    Tmax = max(len(w) for w in windows)
    Wpad = torch.zeros((512, Tmax), dtype=torch.long)
    lengths = torch.zeros((512,), dtype=torch.long)
    for i, w in enumerate(windows):
        Wpad[i, :len(w)] = torch.from_numpy(w); lengths[i] = len(w)
    total = int(lengths.sum())
    out = dict(tokens=Wpad, lengths=lengths, windows=[torch.from_numpy(w) for w in windows],
               meta=meta, prompt_hashes=prompt_hashes,
               manifest_sha256=sha(open(ROOT / 'welq/eval/MANIFEST.json').read()),
               norm_manifest_substring_checked=True, manifest_word8_shingle_disjoint=True)
    torch.save(out, args.out)
    rec = dict(kind='cal_long', name='cal_long_qwen4', n_windows=512,
               n_long=256, n_trimix=256, total_tokens=total,
               long_len_min=min(len(w) for w in windows[:256]), long_len_max=max(len(w) for w in windows[:256]),
               long_len_mean=round(float(np.mean([len(w) for w in windows[:256]])), 1),
               composition=dict(long_web=96, long_dialog=80, long_tool=80,
                                trimix_web=86, trimix_dialog=85, trimix_tool=85),
               datasets=['allenai/c4','HuggingFaceFW/fineweb-edu','Salesforce/wikitext',
                         'tatsu-lab/alpaca','databricks/databricks-dolly-15k','synthetic_public_schema_tools_seed119'],
               manifest_prompt_hash_disjoint=True, manifest_row_hash_disjoint=True,
               normalized_substring_checked=True, manifest_word8_shingle_disjoint=True,
               cal_datasets_disjoint=not (set(['allenai/c4','HuggingFaceFW/fineweb-edu','Salesforce/wikitext','tatsu-lab/alpaca','databricks/databricks-dolly-15k']) & man_datasets),
               n_manifest_conversations=160, tokenizer='Qwen4 official chat_template',
               wall_s=round(time.time()-t0,1), tokens_file=str(Path(args.out).relative_to(ROOT)))
    with open(args.records, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=1, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
