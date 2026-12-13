"""Direct WikiText-2 PPL at 4096 context on an HF (BF16) checkpoint.

Runs the exact same tokenisation as exp_opt1's paired eval (EXL3 tokenizer,
wikitext-2-raw-v1 test, add_bos=False), windows of 4096 tokens.  No teacher
logits needed for PPL; reports NLL/PPL per window and aggregate.
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK_DIR = ROOT.parent / "exp_opt1/models/exl3/Qwen3-8B_2.0bpw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--gen-tokens", type=int, default=0)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(str(TOK_DIR), use_fast=False)
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                                    split="test")["text"])
    ids = tok.encode(text, add_special_tokens=False)
    starts = [i * a.length for i in range(a.rows)]
    print("tokens", len(ids), "windows", len(starts), flush=True)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
    model.eval()
    from safetensors import safe_open
    head_w = None
    for sf in sorted(Path(a.model).glob("model-*.safetensors")):
        with safe_open(str(sf), framework="pt") as fh:
            if "lm_head.weight" in fh.keys():
                head_w = fh.get_tensor("lm_head.weight")
                break
    if head_w is None: raise RuntimeError("lm_head.weight not found")
    print("load", round(time.time()-t0, 1), "s", flush=True)
    res = []
    for w, s in enumerate(starts):
        window = torch.tensor([ids[s:s + a.length]], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            hidden = model.model(input_ids=window, use_cache=False).last_hidden_state[0]
        h_cpu = hidden.cpu()
        nlls = []
        for st in range(0, a.length - 1, 256):
            en = min(st + 256, a.length - 1)
            lg = (h_cpu[st:en].float() @ head_w.float().T)
            targets = window[0, st + 1:en + 1].cpu()
            nlls.append(-torch.log_softmax(lg, -1).gather(
                -1, targets.unsqueeze(-1)).squeeze(-1))
        nll = torch.cat(nlls)
        res.append(dict(window=w, tokens=nll.numel(), nll_sum=float(nll.sum()),
                        ppl=math.exp(float(nll.mean()))))
        print(f"window {w+1}/{len(starts)} ppl {res[-1]['ppl']:.4f} "
              f"{round(time.time()-t0,1)}s", flush=True)
        del hidden, h_cpu, nll, window, nlls
    nt = sum(r["tokens"] for r in res)
    out = dict(model=a.model, length=a.length, rows=len(res), n_tokens=nt,
               wt2_ppl=math.exp(sum(r["nll_sum"] for r in res)/nt),
               per_window=res, elapsed_s=round(time.time()-t0, 1))
    if a.gen_tokens:
        torch.manual_seed(0)
        prompt = torch.tensor([ids[:a.length]], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            out_ids = model.generate(prompt, max_new_tokens=a.gen_tokens, do_sample=False,
                                     use_cache=True)
        dt = time.time()-t0 - out["elapsed_s"]
        out["gen_tokens"] = a.gen_tokens
        out["gen_seconds"] = round(dt, 2)
        out["tokens_per_second"] = round(a.gen_tokens / max(dt, 1e-6), 2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_window"}, indent=2), flush=True)


if __name__ == "__main__": main()
