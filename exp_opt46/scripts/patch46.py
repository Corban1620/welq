p='../exp_opt46/scripts/sanitize_beam.py'
s=open('../exp_opt38/scripts/sanitize8.py').read()
s=s.replace('OUT = ROOT / "work/model_uniform8d"','OUT = ROOT / "work/model_beam"')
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
def encode8_beam(rows, C, search, L, i0, kk, H=4, B=4, K=4):
    """Multi-block beam over rows within each column-group.

    Horizon H propagates candidate error into the next H row-blocks;
    beam B keeps the B lowest partial-cost paths over the 16 rows of the
    current block; only the root (current) block is committed.
    """
    k, n = rows.shape
    G = n // 8
    T = rows.reshape(k, G, 8).permute(1, 0, 2).contiguous()
    idx = topk_search(T.reshape(-1, 8), C, search, K)
    Cand = C[idx].float().reshape(G, k, K, 8)
    E = T.unsqueeze(2) - Cand
    Ms = []
    for h in range(1, H + 1):
        if i0 + 16 * h < kk:
            Ms.append(L[i0 + 16 * h:i0 + 16 * (h + 1), i0:i0 + 16].T)
        else:
            Ms.append(torch.zeros(k, k, device=rows.device))
    ps = [torch.zeros(G, B, k, 8, device=rows.device) for _ in Ms]
    choices = torch.full((G, B, k), -1, dtype=torch.int64, device=rows.device)
    gidx = torch.arange(G, device=rows.device).view(-1, 1)
    vals = torch.zeros(G, B, device=rows.device)
    for r in range(k):
        e = E[:, r]                                              # (G,K,8)
        score = e.square().sum(-1).unsqueeze(1).expand(G, B, K).contiguous()
        props = []
        for h, M in enumerate(Ms):
            prop = ps[h].unsqueeze(2) + M[:, r].view(1, 1, 1, k, 1) * e.view(G, 1, K, 1, 8)
            props.append(prop)
            score = score + prop.square().sum(dim=(3, 4))
        vals, sel = torch.topk(score.reshape(G, B * K), B, dim=1, largest=False)
        newb, newk = sel // K, sel % K
        choices_new = choices[gidx, newb].clone()
        choices_new[:, :, r] = newk
        choices = choices_new
        ps = [props[h][gidx, newb, newk] for h in range(len(Ms))]
    b0 = vals.argmin(1)
    ch = choices[gidx, b0.view(-1, 1)]                           # (G,16)
    Qg = Cand[torch.arange(G, device=rows.device).view(-1, 1),
              torch.arange(k, device=rows.device).view(1, -1), ch]
    return Qg.permute(1, 0, 2).reshape(k, n)


'''
assert anchor in s
s=s.replace(anchor, add+anchor)
s=s.replace('def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0"):','def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0", beam=False):')
s=s.replace('        q[i0 * 16:(i0 + 1) * 16] = encode8(rows, C, Csearch)',
'''        if beam:
            q[i0 * 16:(i0 + 1) * 16] = encode8_beam(rows, C, Csearch, L, i0, kk)
        else:
            q[i0 * 16:(i0 + 1) * 16] = encode8(rows, C, Csearch)''')
s=s.replace('Wq = quantize_engine(Wt, H, Cs, dev=dev)',
            'Wq = quantize_engine(Wt, H, Cs, dev=dev, beam=(int(key.split(".")[2]) <= 3))')
if 'max_abs_delta' not in s:
    s=s.replace('''    return dict(raw_rms_rel=round(raw_rms_rel, 6),''',
'''    rowmax = E.abs().amax(dim=1)
    return dict(max_abs_delta=float(E.abs().max()), worst_row_max_abs=float(rowmax.max()),
                raw_rms_rel=round(raw_rms_rel, 6),''')
open(p,'w').write(s)
print('patched46')
