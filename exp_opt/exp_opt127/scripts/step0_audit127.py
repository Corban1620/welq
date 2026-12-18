"""exp127 Step 0.1: v125 routed expert weight-mass audit on layers L0,L10,L20,L25,L30,L35.

Runs v125 read-only over all 160 frozen Mia-11 MANIFEST conversations and captures,
for each selected layer, the routed top-8 router weight mass landing on the 51
demoted 2.0-bpw experts vs the 2.5-bpw vs 3.0-bpw experts (v125 per-layer rate
list), separately for Code+Math (Code Generation, Code Editing, Agentic Coding,
Mathematics) and Chat+Tools (General Chat, Multi-Turn Chat, Short Chat, Tools *).
"""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt117/scripts', ROOT/'exp_opt/exp_opt118/scripts',
           ROOT/'exp_opt/exp_opt119/scripts', ROOT/'exp_opt/exp_opt125/scripts', ROOT/'exp_opt/exp_opt127/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from types import MethodType
from qwen4_stream117 import Qwen4StreamModel
from qwen4_packed118 import load_embed_tokens, make_layer_from_packed
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST
import qwen4_packed118
from packed118 import BASE
from common127 import V125, COMPACT_FULL_V2, RES, DEV, sha256_file, log
from decode_v2_127 import decode_layer_state_v2
from eval_packed118 import prepare_batches, build_batches

AUDIT_LAYERS = [0, 10, 20, 25, 30, 35]
CODEMATH = ['Code Generation', 'Code Editing', 'Agentic Coding', 'Mathematics']
CHATTOOLS = ['General Chat', 'Multi-Turn Chat', 'Short Chat',
             'Tools (Parallel)', 'Tools (Single)', 'Tools (Multi-Step)', 'Tools (No-Call)']
IN_FULL = ROOT / 'exp_opt/exp_opt118/work/qwen4_full_inputs.json'
OUT = RES / 'step0_audit127.jsonl'


@torch.no_grad()
def main():
    t00 = time.time(); dev = DEV
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = select_convs(m, convs)
    assert len(sel) == 160
    raw, encoded = load_input_cache(str(IN_FULL), sel)
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = model.config, model.rotary_emb
    Wemb = load_embed_tokens(V125, device=dev, dtype=torch.bfloat16)
    binfo, hidden = prepare_batches(model, encoded, Wemb, dev, 16000, 8)
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    weight_map = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    # batch masks/groups (row-major flattened [B*Tmax])
    batch_meta = []
    n_codemath_tok = 0; n_chattools_tok = 0
    for bi, info in enumerate(binfo):
        batch = info['batch']; Tmax = info['Tmax']; B = len(batch)
        valid = np.zeros((B, Tmax), dtype=bool); grp = np.full((B, Tmax), -1, dtype=np.int8)
        for bj, it in enumerate(batch):
            L = len(it['ids']); dom = it['conv']['domain']
            if dom in CODEMATH: g = 0; n_codemath_tok += L
            elif dom in CHATTOOLS: g = 1; n_chattools_tok += L
            else: raise ValueError(dom)
            valid[bj, :L] = True; grp[bj, :L] = g
        batch_meta.append(dict(valid=valid.reshape(-1), grp=grp.reshape(-1)))
    log(dict(kind='audit127_meta', model='v125', checkpoint=str(V125), n_conversations=160,
             audit_layers=AUDIT_LAYERS, codemath_domains=CODEMATH, chattools_domains=CHATTOOLS,
             n_codemath_convs=sum(1 for c in sel if c['domain'] in CODEMATH),
             n_chattools_convs=sum(1 for c in sel if c['domain'] in CHATTOOLS),
             codemath_tokens=int(n_codemath_tok), chattools_tokens=int(n_chattools_tok),
             manifest_sha256=hashlib.sha256(Path(DEFAULT_MANIFEST).read_bytes()).hexdigest(),
             input_cache=str(IN_FULL), gpu=torch.cuda.get_device_name(0)), OUT)
    print('audit batches', len(binfo), 'codemath tokens', n_codemath_tok, 'chattools', n_chattools_tok, flush=True)

    qwen4_packed118.decode_layer_state = lambda layer_data, device=dev: decode_layer_state_v2(layer_data, device=device)
    cur_mask = {'bm': None}
    for L in range(40):
        ld = torch.load(str(V125 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        assert int(ld['layer']) == L
        layer_type = str(ld['type'])
        layer, _ = make_layer_from_packed(model.config, str(BASE), weight_map, L, ld, str(COMPACT_FULL_V2),
                                          device=dev, dtype=torch.bfloat16)
        capture = L in AUDIT_LAYERS
        if capture:
            rates = [float(x) for x in ld['meta']['rates']]
            n20 = sum(1 for r in rates if abs(r - 2.0) < 1e-9)
            n25 = sum(1 for r in rates if abs(r - 2.5) < 1e-9)
            n30 = sum(1 for r in rates if abs(r - 3.0) < 1e-9)
            assert n20 == 51 and n25 + n30 == 205 and n20 + n25 + n30 == 256, (L, n20, n25, n30)
            experts = layer.mlp.experts
            orig_fwd = experts.forward
            acc_w = torch.zeros((2, 256), dtype=torch.float64, device='cpu')
            acc_c = torch.zeros((2, 256), dtype=torch.float64, device='cpu')

            def hooked(self, hidden_states, top_k_index, top_k_weights, _orig=orig_fwd, _accw=acc_w, _accc=acc_c):
                bm = cur_mask['bm']
                N = hidden_states.shape[0]
                valid = torch.from_numpy(bm['valid']).to(hidden_states.device)
                grp = torch.from_numpy(bm['grp']).to(hidden_states.device)
                assert valid.numel() == N, (valid.numel(), N)
                idx = top_k_index.detach().long()
                w = top_k_weights.detach().float()
                for g in (0, 1):
                    m = valid & (grp == g)
                    if not bool(m.any()):
                        continue
                    ids = idx[m].reshape(-1)
                    ww = w[m].reshape(-1)
                    _accw[g].index_add_(0, ids.cpu(), ww.cpu().double())
                    _accc[g].index_add_(0, ids.cpu(), torch.ones_like(ww).cpu().double())
                return _orig(hidden_states, top_k_index, top_k_weights)

            experts.forward = MethodType(hooked, experts)
        for bi, info in enumerate(binfo):
            if capture:
                cur_mask['bm'] = batch_meta[bi]
            h = hidden[bi].to(dev)
            out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                        conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu()
            del h, out
        del layer, ld; gc.collect(); torch.cuda.empty_cache()
        if capture:
            wm = acc_w.cpu().numpy(); cm = acc_c.cpu().numpy()
            rates_np = np.asarray(rates)
            def pct_mass(g):
                w = wm[g]; tot = float(w.sum())
                out = {}
                for rate in (2.0, 2.5, 3.0):
                    sel_e = np.where(np.abs(rates_np - rate) < 1e-9)[0]
                    out[f'{rate:.1f}'] = dict(mass=float(w[sel_e].sum()),
                                              pct=100.0 * float(w[sel_e].sum()) / max(tot, 1e-30),
                                              n_experts=int(len(sel_e)),
                                              assignments=int(cm[g][sel_e].sum()),
                                              assign_pct=100.0 * float(cm[g][sel_e].sum()) / max(float(cm[g].sum()), 1.0))
                return out, tot
            cmass, ctot = pct_mass(0); tmass, ttot = pct_mass(1)
            rec = dict(kind='audit127_layer', layer=L, layer_type=layer_type,
                       n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                       rate_counts={'2.0': int(n20), '2.5': int(n25), '3.0': int(n30)},
                       codemath_tokens=int(n_codemath_tok), chattools_tokens=int(n_chattools_tok),
                       codemath_total_weight=float(ctot), chattools_total_weight=float(ttot),
                       codemath_mass_pct=cmass, chattools_mass_pct=tmass,
                       codemath_pct_2_0=cmass['2.0']['pct'], codemath_pct_2_5=cmass['2.5']['pct'],
                       codemath_pct_3_0=cmass['3.0']['pct'],
                       chattools_pct_2_0=tmass['2.0']['pct'], chattools_pct_2_5=tmass['2.5']['pct'],
                       chattools_pct_3_0=tmass['3.0']['pct'],
                       wall_s=round(time.time() - t00, 1))
            log(rec, OUT)
            print('AUDIT L', L, 'CodeMath 2.0/2.5/3.0 =',
                  round(cmass['2.0']['pct'], 3), round(cmass['2.5']['pct'], 3), round(cmass['3.0']['pct'], 3),
                  'ChatTools =', round(tmass['2.0']['pct'], 3), round(tmass['2.5']['pct'], 3), round(tmass['3.0']['pct'], 3),
                  flush=True)
        if L % 8 == 7 or L == 39:
            print('audit layer', L, 'elapsed %.0fs' % (time.time() - t00), flush=True)
    log(dict(kind='audit127_done', wall_s=round(time.time() - t00, 1)), OUT)
    print('AUDIT127 DONE', flush=True)


if __name__ == '__main__':
    main()
