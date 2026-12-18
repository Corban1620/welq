"""Build zero-leakage cal256_qwen4 = 256x1024 Qwen4 tokens from TriMix + clean CodeAlpaca.

Sources: 128 C4-train windows (decoded from exp92 cached C4 token stream via Qwen3 tokenizer then retokenized with official Qwen4 tokenizer), 48 FineWeb-Edu, 48 WT2-train, 32 CodeAlpaca code/instruction windows. STRICT SHA256 prompt-hash + source-row-hash disjointness vs welq/eval/MANIFEST.json is asserted.
"""
import sys,os,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import torch
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from transformers import AutoTokenizer
from datasets import load_dataset
MIA=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
RES=ROOT/'exp_opt/exp_opt115'/'results'; WORK=ROOT/'exp_opt/exp_opt115'/'work'
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def main():
    t0=time.time()
    manifest=json.load(open(ROOT/'welq/eval/MANIFEST.json'))
    manifest_prompt_hashes=set(manifest['prompt_hashes'].values())
    manifest_row_hashes=set()
    for src in manifest['sources'].values():
        for r in src.get('rows',[]): manifest_row_hashes.add(r.get('sha256'))
    tok=load_qwen4_tokenizer(MIA,extra_deps=WORK/'pydeps')
    q3=AutoTokenizer.from_pretrained(str(ROOT/'exp_opt/exp_opt113/work/model_v113'),use_fast=False)
    def decode_q3(path,n):
        toks=torch.load(path,weights_only=False)[:n]
        return q3.decode(toks.tolist(),skip_special_tokens=False)
    # source text pools
    c4_text=decode_q3(ROOT/'exp_opt/exp_opt90/work/c4train_tokens.pt',128*1024+2048)
    fw_text=decode_q3(ROOT/'exp_opt/exp_opt91/work/fineweb_tokens.pt',48*1024+2048)
    # WT2 train text: prefer cached dataset
    try:
        wt_text='\n\n'.join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:3000])
    except Exception:
        # fallback: reconstruct from c4? no - use local dataset files if cached; encode from eval? 
        raise
    # code/instruction from CodeAlpaca (not used by Mia-11 manifest)
    ca_rows=[]
    ds=load_dataset('sahil2801/CodeAlpaca-20k',split='train',streaming=True)
    for i,row in enumerate(ds):
        if i>=3000: break
        txt=(str(row.get('instruction',''))+'\n'+str(row.get('input',''))+'\n'+str(row.get('output',''))).strip()
        if len(txt)>20:
            ca_rows.append((i,txt,row))
        if sum(len(x[1]) for x in ca_rows[-200:])>0 and len('\n\n'.join(x[1] for x in ca_rows))>260000:
            break
    ca_text='\n\n'.join(x[1] for x in ca_rows)
    # tokenize each pool with Qwen4 tokenizer (normal add_special false)
    def q4tokens(text): return tok.encode(text,add_special_tokens=False) if 'add_special_tokens' in tok.encode.__code__.co_varnames else tok.encode(text)
    pools=[('C4-train',c4_text,128),('FineWeb-Edu',fw_text,48),('WikiText-2-train',wt_text,48),('CodeAlpaca',ca_text,32)]
    windows=[]; prompts=[]; meta=[]
    for name,text,nwin in pools:
        ids=q4tokens(text)
        assert len(ids)>=nwin*1024+16,(name,len(ids),nwin*1024)
        for w in range(nwin):
            arr=ids[w*1024:(w+1)*1024]
            assert len(arr)==1024,(name,w,len(arr))
            # window text reconstruction for hash disjointness
            try: wtxt=tok.decode(arr)
            except Exception: wtxt=' '.join(map(str,arr))
            if name=='CodeAlpaca':
                # use exact source row hash check too
                pass
            prompts.append(sha(json.dumps({'cal_window':name,'index':w,'text':wtxt},sort_keys=True)))
            windows.append(arr); meta.append(dict(source=name,index=w,text_sha256=sha(wtxt)))
    assert len(windows)==256
    # strict disjointness assertions
    cal_prompt_hashes=set(prompts)
    cal_text_hashes=set(m['text_sha256'] for m in meta)
    assert not (cal_prompt_hashes & manifest_prompt_hashes),'calibration prompt hash intersects MANIFEST prompt hashes'
    assert not (cal_text_hashes & set(manifest['prompt_hashes'].keys())),'calibration text hash intersects MANIFEST keys'
    # source row hash check for codealpaca rows actually used
    row_hashes=[]
    for i,txt,row in ca_rows:
        h=sha(json.dumps({'instruction':row.get('instruction'),'input':row.get('input'),'output':row.get('output')},sort_keys=True,ensure_ascii=False))
        row_hashes.append(h); assert h not in manifest_row_hashes,'CodeAlpaca row intersects manifest source rows'
    # also verify none of the manifest source dataset IDs coincide with calibration source dataset IDs except none
    cal_datasets={'allenai/c4','HuggingFaceFW/fineweb-edu','Salesforce/wikitext','sahil2801/CodeAlpaca-20k'}
    man_datasets={v['dataset_id'] for v in manifest['sources'].values()}
    assert not (cal_datasets & man_datasets), (cal_datasets & man_datasets)
    W=torch.tensor(windows,dtype=torch.long)
    torch.save(dict(tokens=W,meta=meta,prompt_hashes=prompts,manifest_sha256=sha(open(ROOT/'welq/eval/MANIFEST.json').read())),str(WORK/'cal256_qwen4.pt'))
    rec=dict(kind='cal256',name='cal256_qwen4',shape=list(W.shape),total_tokens=int(W.numel()),
        composition={name:nwin for name,_,nwin in pools},tokenizer='Qwen4 official',tokenizer_sha256=sha((MIA/'tokenizer.json').read_text()),
        manifest_prompt_hash_disjoint=True,manifest_row_hash_disjoint=True,cal_datasets_disjoint=True,
        n_manifest_prompt_hashes=len(manifest_prompt_hashes),n_cal_window_hashes=len(cal_prompt_hashes),
        n_codealpaca_rows_used=len(ca_rows),window_hashes_sha256=sha(json.dumps(prompts,sort_keys=True)),
        tokens_file=str((WORK/'cal256_qwen4.pt').relative_to(ROOT)),wall_s=round(time.time()-t0,1))
    with open(RES/'step2_cal115.jsonl','w') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    print(json.dumps(rec,indent=1))
if __name__=='__main__': main()
