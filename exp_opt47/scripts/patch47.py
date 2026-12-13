p='../exp_opt47/scripts/sanitize_tikh.py'
s=open('../exp_opt38/scripts/sanitize8.py').read()
s=s.replace('OUT = ROOT / "work/model_uniform8d"','OUT = ROOT / "work/model_tikh"')
s=s.replace('def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0"):',
            'def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0", damp_base=0.025):')
old='''    base = max(float(Hs.diag().mean()), 1e-2)
    eye = torch.eye(Hs.shape[0], device=dev)
    L = None
    for mult in (0.025, 0.1, 0.5, 2.0, 10.0, 100.0):'''
new='''    base = max(float(Hs.diag().mean()), 1e-2)
    eye = torch.eye(Hs.shape[0], device=dev)
    _dg = Hs.diagonal().clamp_min(1e-12)
    _cond = float(_dg.max() / _dg.min())
    _factor = min(1.0, max(0.25, math.log10(max(_cond, 1.0)) / 6.0))
    damp_mult = damp_base * _factor
    L = None
    for mult in (damp_mult, 0.1, 0.5, 2.0, 10.0, 100.0):'''
assert old in s
s=s.replace(old,new)
s=s.replace('Wq = quantize_engine(Wt, H, Cs, dev=dev)',
'''_lay = int(key.split(".")[2]); _kind = key.split(".")[-1]
                if _lay <= 3 and _kind in ("gate_proj", "v_proj"):
                    _damp = 0.08
                elif _lay <= 3:
                    _damp = 0.05
                elif _lay <= 26:
                    _damp = 0.05 + (0.001 - 0.05) * (_lay - 3) / 23.0
                else:
                    _damp = 0.001
                Wq = quantize_engine(Wt, H, Cs, dev=dev, damp_base=_damp)''')
if 'max_abs_delta' not in s:
    s=s.replace('''    return dict(raw_rms_rel=round(raw_rms_rel, 6),''',
'''    rowmax = E.abs().amax(dim=1)
    return dict(max_abs_delta=float(E.abs().max()), worst_row_max_abs=float(rowmax.max()),
                raw_rms_rel=round(raw_rms_rel, 6),''')
open(p,'w').write(s)
print('patched47')
