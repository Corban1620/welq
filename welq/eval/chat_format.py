"""Shared deterministic chat formatting / assistant-token mask helpers."""
from __future__ import annotations
import hashlib, json

def load_tokenizer(path_or_id,use_fast=True):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path_or_id),use_fast=use_fast)

def messages_to_text(tok,messages):
    return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)

def encode_conversation(tok,messages):
    """Return (input_ids list[int], assistant_mask list[int], prompt_sha256).

    Uses the official tokenizer chat template text and maps assistant content
    character spans to token positions via fast-tokenizer offset mapping.
    Assistant target tokens include the reply content plus the terminating
    im_end token (but not the following newline).
    """
    text=messages_to_text(tok,messages)
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=list(enc['input_ids']); offs=enc['offset_mapping']
    spans=[]
    search=0
    for m in messages:
        c=m['content']
        if not isinstance(c,str): c=str(c)
        if c=='':
            continue
        idx=text.find(c,search)
        if idx<0:
            # fall back to unrestricted search for template-normalised whitespace
            idx=text.find(c)
        if idx<0:
            raise ValueError('assistant/nonassistant content not found in rendered template')
        end=idx+len(c)
        if m['role']=='assistant':
            spans.append((idx,end))
        search=end
    mask=[0]*len(ids)
    for i,(s,e) in enumerate(offs):
        for a,b in spans:
            if s>=a and s<=b and e>s:
                mask[i]=1; break
    # target token at position i is predicted from logits at i-1; require i>=1
    if mask and mask[0]: mask[0]=0
    if sum(mask)==0:
        raise ValueError('no assistant tokens scored')
    prompt_hash=hashlib.sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
    return ids,mask,prompt_hash

def encode_ids_only(tok,messages):
    return tok(messages_to_text(tok,messages),add_special_tokens=False)['input_ids']
