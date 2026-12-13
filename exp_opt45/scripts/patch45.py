p='../exp_opt45/scripts/sanitize_look1.py'
s=open('../exp_opt38/scripts/sanitize8.py').read()
s=s.replace('OUT = ROOT / "work/model_uniform8d"','OUT = ROOT / "work/model_look1"')
anchor='''@torch.no_grad()
def encode8(rows, C, search):'''
add='''@torch.no_grad()
def topk_search(x, C, search, K, chunk=4096):
    Cth, cnh = search
    idx = torch.empty(x.shape[0], K, dtype=torch.int64, device=x.device)
    for s0 in range(0, x.shape[0], chunk):
        xb = x[s0:s0 + chunk].half()
        sc = torch.mm(xb, Cth) - cnh[None, :]
        idx[s0:s0 + chunk] = sc.topk(K, dim=1).indices
    return idx


@torch.no_grad()
def encode8_lookahead(rows, C, search, L, i0, kk, K=8):
    """1-block lookahead: per column-group, choose Top-K candidate per row
    minimising immediate error + propagated error into block i+1."""
    k, n = rows.shape
    G = n // 8
    T = rows.reshape(k, G, 8).permute(1, 0, 2).contiguous()      # (G,16,8)
    flat = T.reshape(-1, 8)
    idx = topk_search(flat, C, search, K)
    Cand = C[idx].float().reshape(G, k, K, 8)
    E = T.unsqueeze(2) - Cand                                    # (G,16,K,8)
    if i0 + 16 < kk:
        M = L[i0 + 16:i0 + 32, i0:i0 + 16].T                     # (16,16)
    else:
        M = torch.zeros(k, k, device=rows.device)
    p = torch.zeros(G, k, 8, device=rows.device)
    Qg = torch.empty_like(T)
    for r in range(k):
        e = E[:, r]                                              # (G,K,8)
        prop = p.unsqueeze(2) + M[:, r].view(1, k, 1, 1) * e.unsqueeze(1)
        score = e.square().sum(-1) + prop.square().sum(dim=(1, 3))
        kb = score.argmin(1)
        chosen_e = e.gather(1, kb.view(-1, 1, 1).expand(-1, 1, 8)).squeeze(1)
        Qg[:, r] = Cand[:, r].gather(1, kb.view(-1, 1, 1).expand(-1, 1, 8)).squeeze(1)
        p = p + M[:, r].view(1, k, 1) * chosen_e.unsqueeze(1)
    return Qg.permute(1, 0, 2).reshape(k, n)


'''
assert anchor in s
s=s.replace(anchor, add+anchor)
s=s.replace('def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0"):','def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0", lookahead=False):')
s=s.replace('        q[i0 * 16:(i0 + 1) * 16] = encode8(rows, C, Csearch)',
'''        if lookahead:
            q[i0 * 16:(i0 + 1) * 16] = encode8_lookahead(rows, C, Csearch, L, i0, kk, K=8)
        else:
            q[i0 * 16:(i0 + 1) * 16] = encode8(rows, C, Csearch)''')
s=s.replace('Wq = quantize_engine(Wt, H, Cs, dev=dev)',
            'Wq = quantize_engine(Wt, H, Cs, dev=dev, lookahead=(int(key.split(".")[2]) <= 3))')
if 'max_abs_delta' not in s:
    s=s.replace('''    return dict(raw_rms_rel=round(raw_rms_rel, 6),''',
'''    rowmax = E.abs().amax(dim=1)
    return dict(max_abs_delta=float(E.abs().max()), worst_row_max_abs=float(rowmax.max()),
                raw_rms_rel=round(raw_rms_rel, 6),''')
open(p,'w').write(s)
print('patched45')
