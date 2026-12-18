"""Pre-tokenize frozen Mia-11 subset with official Qwen4 chat template + trainable assistant mask."""
import sys,os,json,argparse,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from welq.eval.qwen4_chat import load_qwen4_tokenizer, encode_conversation_qwen4
from welq.eval.chat_kl_bench import load_manifest, select_convs, DOMAINS
RES=ROOT/'exp_opt/exp_opt118'/'results'; WORK=ROOT/'exp_opt/exp_opt118'/'work'
MIA=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--ids',default=None); ap.add_argument('--out',required=True)
    args=ap.parse_args()
    m,convs,df=load_manifest(ROOT/'welq/eval/MANIFEST.json')
    sel=select_convs(m,convs,smoke=args.smoke,ids=args.ids)
    tok=load_qwen4_tokenizer(MIA,extra_deps=ROOT/'exp_opt/exp_opt115'/'work'/'pydeps')
    out=[]; t0=time.time()
    logf=open(RES/'step1_tokenization115.jsonl','a')
    dom_acc={d:dict(conversations=0,canonical_tokens=0,qwen4_tokens=0) for d in DOMAINS}
    for c in sel:
        ids,mask,ph=encode_conversation_qwen4(tok,c['messages'])
        assert ph==c['prompt_sha256'],(c['id'],'prompt hash mismatch')
        tpos=[i for i,x in enumerate(mask) if x]
        rec=dict(id=c['id'],domain=c['domain'],ids=ids,mask=mask,tpos=tpos,prompt_sha256=ph,
                 canonical_assistant_tokens=c['assistant_tokens'],qwen4_assistant_tokens=len(tpos),
                 total_tokens=len(ids),smoke=bool(c.get('smoke',False)))
        out.append(rec)
        d=dom_acc[c['domain']]; d['conversations']+=1; d['canonical_tokens']+=c['assistant_tokens']; d['qwen4_tokens']+=len(tpos)
    path=WORK/args.out
    path.write_text(json.dumps(dict(mode='smoke' if args.smoke else 'full',tokenizer=str(MIA),
        tokenizer_sha256=hashlib.sha256((MIA/'tokenizer.json').read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256((ROOT/'welq/eval/MANIFEST.json').read_bytes()).hexdigest(),
        n_conversations=len(out),canonical_tokens=sum(x['canonical_assistant_tokens'] for x in out),
        qwen4_tokens=sum(x['qwen4_assistant_tokens'] for x in out),per_domain=dom_acc,items=out),indent=1))
    rec=dict(kind='tokenization',mode='smoke' if args.smoke else 'full',input_file=str(path.relative_to(ROOT)),
        n_conversations=len(out),canonical_assistant_tokens=sum(x['canonical_assistant_tokens'] for x in out),
        qwen4_assistant_tokens=sum(x['qwen4_assistant_tokens'] for x in out),
        per_domain=dom_acc,tokenizer_sha256=hashlib.sha256((MIA/'tokenizer.json').read_bytes()).hexdigest(),
        wall_s=round(time.time()-t0,2))
    logf.write(json.dumps(rec,sort_keys=True)+'\n'); logf.close()
    print(json.dumps(rec,indent=1))
if __name__=='__main__': main()
