"""Fast single-pass layer-lockstep parity: welq.models.nemochonk vs official HF modules."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt146/work/src_root'), str(ROOT/'exp_opt/exp_opt146/scripts')]
import torch, torch.nn.functional as F

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n-extra', type=int, default=16); args = ap.parse_args()
    import common146 as C
    from welq.models.nemochonk import (NemoChonkTextConfig, NemoChonkHFStore, NemoChonkModel,
                                       decoder_layer_forward, rms_norm, wide_read, dequantize_experts_chunked)
    import configuration_nemochonk as hf_cfg_mod
    import modeling_nemochonk as hf_mod
    from transformers import AutoTokenizer
    dev = torch.device('cuda:0')
    cfg = NemoChonkTextConfig.from_json(C.WORK/'src_root'/'config.json')
    raw = json.loads((C.WORK/'src_root'/'config.json').read_text())
    ocfg = hf_cfg_mod.NemoChonkTextConfig(**raw['text_config'])
    tok = AutoTokenizer.from_pretrained(str(C.WORK/'src_root'), trust_remote_code=True)
    prompt = ("The capital of France is Paris. In one sentence, explain why the sky appears "
              "blue during a clear day.")
    pids = tok(prompt, add_special_tokens=True)['input_ids']
    # deterministic extra tokens from tokenizer text
    extra = tok(' The Rayleigh scattering of sunlight by air molecules favors shorter blue wavelengths.',
                add_special_tokens=False)['input_ids'][:args.n_extra]
    while len(extra) < args.n_extra: extra = extra + extra
    ids = torch.tensor([list(pids)+extra[:args.n_extra]], dtype=torch.long, device=dev)
    T = int(ids.shape[1])
    store = NemoChonkHFStore(C.SRC)
    emb = store.text_tensor('embed_tokens.weight', device=dev, dtype=torch.bfloat16)
    h0 = F.embedding(ids, emb).to(torch.bfloat16)
    streams_our = h0.unsqueeze(2).expand(1, T, cfg.wide_residual_num_streams, cfg.hidden_size).contiguous()
    streams_hf = streams_our.clone()
    del emb
    torch.cuda.empty_cache()
    layer_stats=[]; max_all=0.0; max_hidden=0.0; t0=time.time()
    for L in range(cfg.num_hidden_layers):
        tL=time.time()
        wp = store.load_layer(L, device=dev, dtype=torch.bfloat16, experts='packed')
        store.close_files(); gc.collect(); torch.cuda.empty_cache()
        # our reference uses predequantized BF16 experts (equivalent to official per-expert dequant)
        w = {k: v for k, v in wp.items() if k not in ('ffn.experts_w1_weight','ffn.experts_w1_scale','ffn.experts_w2_weight','ffn.experts_w2_scale')}
        if 'ffn.experts_w1_weight' in wp:
            w['ffn.experts_w1'] = dequantize_experts_chunked(wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=dev)
            w['ffn.experts_w2'] = dequantize_experts_chunked(wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=dev)
        with torch.device('meta'):
            block = hf_mod.NemoChonkDecoderLayer(ocfg, L, ocfg.layer_specs[L])
        block.load_state_dict(wp, strict=True, assign=True); block.eval()
        with torch.no_grad():
            out_hf = block(streams_hf, attention_mask=None, past_key_values=None)
            if isinstance(out_hf, tuple): out_hf = out_hf[0]
            out_our = decoder_layer_forward(streams_our, w, cfg, cfg.layer_specs[L], cache=None, layer_idx=L)
        d = (out_hf.float() - out_our.float()).abs()
        mx = float(d.max()); mn = float(d.mean())
        layer_stats.append(dict(layer=L, max_abs=mx, mean_abs=mn, wall_s=round(time.time()-tL,2)))
        max_all = max(max_all, mx)
        streams_hf = out_hf; streams_our = out_our
        del w, wp, block, out_hf, out_our, d
        torch.cuda.empty_cache()
        print(f'[parity] L{L:02d} max_abs={mx:.3e} mean={mn:.3e} t={time.time()-tL:.1f}s total={time.time()-t0:.1f}s', flush=True)
    ro = store.text_tensor('wide_residual_readout.read_logit', device=dev, dtype=torch.bfloat16)
    nw = store.text_tensor('norm.weight', device=dev, dtype=torch.bfloat16)
    hw = store.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16)
    store.close_files()
    ht = rms_norm(wide_read(streams_hf, ro), nw, cfg.rms_norm_eps)
    ho = rms_norm(wide_read(streams_our, ro), nw, cfg.rms_norm_eps)
    hidden_abs = float((ht.float()-ho.float()).abs().max())
    lt = F.linear(ht.float(), hw.float()); lo = F.linear(ho.float(), hw.float())
    ld = (lt.float()-lo.float()).abs(); logits_max = float(ld.max()); am = (lt.argmax(-1)==lo.argmax(-1))
    # also compare official model forward output vs ours using last layer? layer lockstep already.
    status = 'PASS' if (max_all <= 1e-3 and hidden_abs <= 1e-3 and logits_max <= 1e-3 and bool(am.all())) else 'FAIL'
    rec = dict(kind='step0_ref_parity146', prompt_tokens=len(pids), total_tokens=T, n_extra=args.n_extra,
               n_layers=cfg.num_hidden_layers, layer_stream_max=max_all, hidden_max_abs=hidden_abs,
               logits_max_abs=logits_max, logits_mean_abs=float(ld.mean()), argmax_matches=int(am.sum()),
               argmax_total=int(am.numel()), layer_stats=layer_stats,
               wall_s=round(time.time()-t0,1), status=status)
    C.append(C.RES/'step0_ref_parity146.jsonl', rec)
    print('PARITY', status, json.dumps({k:v for k,v in rec.items() if k!='layer_stats'}, sort_keys=True), flush=True)

if __name__ == '__main__': main()
