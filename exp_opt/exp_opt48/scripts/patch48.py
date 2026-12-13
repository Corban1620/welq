p='../exp_opt48/scripts/sanitize_stoch.py'
s=open('../exp_opt38/scripts/sanitize8.py').read()
s=s.replace('OUT = ROOT / "work/model_uniform8d"','OUT = ROOT / "work/model_stoch"')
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
def encode8_stochastic(rows, C, search, temp, gen):
    """Top-3 candidates with Gumbel-perturbed selection (temperature annealed
    by the caller across blocks).  Falls back to argmin at temp=0."""
    k, n = rows.shape
    g = rows.reshape(-1, 8)
    idx = topk_search(g, C, search, 3)
    cand = C[idx].float()
    d2 = (g[:, None, :] - cand).square().sum(-1)
    u = torch.rand(d2.shape, device=g.device, generator=gen).clamp_min(1e-12)
    gumbel = -torch.log(-torch.log(u))
    pick = (-d2 + temp * gumbel).argmax(1)
    q = cand.gather(1, pick.view(-1, 1, 1).expand(-1, 1, 8)).squeeze(1)
    return q.reshape(k, n)


'''
assert anchor in s
s=s.replace(anchor, add+anchor)
s=s.replace('def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0"):',
            'def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0", stochastic=False, seed=1234):')
s=s.replace('''    q = torch.zeros_like(x)
    kk, n = x.shape''','''    q = torch.zeros_like(x)
    kk, n = x.shape
    _gen = torch.Generator(device=dev).manual_seed(seed) if stochastic else None
    _nblocks = kk // 16''')
old='''        q[i0 * 16:(i0 + 1) * 16] = encode8(rows, C, Csearch)'''
new='''        if stochastic:
            _step = (kk // 16 - 1) - (i0 // 16)
            _temp = 0.5 * math.exp(-3.0 * _step / max(_nblocks, 1))
            q[i0 * 16:(i0 + 1) * 16] = encode8_stochastic(rows, C, Csearch, _temp, _gen)
        else:
            q[i0 * 16:(i0 + 1) * 16] = encode8(rows, C, Csearch)'''
assert old in s
s=s.replace(old,new)
s=s.replace('Wq = quantize_engine(Wt, H, Cs, dev=dev)',
            'Wq = quantize_engine(Wt, H, Cs, dev=dev, stochastic=(int(key.split(".")[2]) <= 3), seed=1234 + int(key.split(".")[2]))')
if 'max_abs_delta' not in s:
    s=s.replace('''    return dict(raw_rms_rel=round(raw_rms_rel, 6),''',
'''    rowmax = E.abs().amax(dim=1)
    return dict(max_abs_delta=float(E.abs().max()), worst_row_max_abs=float(rowmax.max()),
                raw_rms_rel=round(raw_rms_rel, 6),''')
open(p,'w').write(s)
print('patched48')
