from __future__ import annotations
import ctypes, os, subprocess, sys
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
os.environ.setdefault('GOMP_SPINCOUNT', '0')
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
_SRC256 = ROOT / 'welq/kernels/cpu_col256_avx2.cpp'
_SRC128 = ROOT / 'welq/kernels/cpu_col128_avx2.cpp'
_BUILD = Path(os.environ.get('WELQ_OFFLOAD_CPU_BUILD', str(ROOT / '.welq_build' / 'offload_cpu')))
_LIBS = {}
_P_CORES = None

P = ctypes.c_void_p
I = ctypes.c_int
F = ctypes.c_float


def discover_p_cores() -> list[int]:
    """P-core logical CPUs via cpufreq cpuinfo_max_freq (falls back to 0..15)."""
    global _P_CORES
    if _P_CORES is not None:
        return _P_CORES
    freqs = {}
    for d in sorted(Path('/sys/devices/system/cpu').glob('cpu[0-9]*')):
        name = d.name
        try:
            cid = int(name[3:])
        except ValueError:
            continue
        try:
            f = int((d / 'cpufreq/cpuinfo_max_freq').read_text().strip())
        except Exception:
            continue
        freqs[cid] = f
    if freqs:
        mx = max(freqs.values())
        cpus = sorted(c for c, f in freqs.items() if f >= int(mx * 0.95))
    else:
        cpus = list(range(16))
    if not cpus:
        cpus = list(range(min(16, os.cpu_count() or 1)))
    _P_CORES = cpus
    return cpus


def _build(src: Path, name: str) -> Path:
    _BUILD.mkdir(parents=True, exist_ok=True)
    out = _BUILD / f'lib{name}.so'
    if (not out.exists()) or out.stat().st_mtime < src.stat().st_mtime:
        cmd = ['g++', '-O3', '-march=native', '-mavx2', '-mfma', '-funroll-loops',
               '-fno-math-errno', '-fopenmp', '-shared', '-fPIC',
               '-o', str(out), str(src)]
        subprocess.run(cmd, check=True)
    return out


def get_cpu_lib(name: str):
    if name not in _LIBS:
        if name == 'cpu_col256':
            lib = ctypes.CDLL(str(_build(_SRC256, name)))
            lib.cpu_col256_gateup_raw.argtypes = [P, P, P, P, I, I, P, I, P, I]
            lib.cpu_col256_gateup_raw.restype = None
            lib.cpu_col256_down_raw.argtypes = [P, P, P, I, I, P, I, P, I]
            lib.cpu_col256_down_raw.restype = None
            lib.cpu_col256_expert.argtypes = [
                P, P, P, P, P, P, P, P, P, P, P, I, I, F, P, I, P, I]
            lib.cpu_col256_expert.restype = None
            lib.cpu_col256_set_affinity.argtypes = [I, P, I]
            lib.cpu_col256_set_affinity.restype = None
        elif name == 'cpu_col128':
            lib = ctypes.CDLL(str(_build(_SRC128, name)))
            lib.cpu_col128_dot_raw.argtypes = [P, P, P, I, I, I, I, I, P, I, P, I]
            lib.cpu_col128_dot_raw.restype = None
            lib.cpu_col128_set_affinity.argtypes = [I, P, I]
            lib.cpu_col128_set_affinity.restype = None
        else:
            raise ValueError(name)
        _LIBS[name] = lib
    return _LIBS[name]


def discover_p_physical() -> list[int]:
    """One logical CPU per physical P-core (siblings collapse to the lowest id)."""
    logical = discover_p_cores()
    pset = set(logical)
    chosen = []
    seen = set()
    for c in logical:
        sib = None
        try:
            sib = tuple(int(x) for x in
                        Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list')
                        .read_text().strip().split(','))
        except Exception:
            try:
                txt = Path(f'/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text().strip()
                if '-' in txt:
                    a, b = txt.split('-'); sib = tuple(range(int(a), int(b) + 1))
                else:
                    sib = (int(txt),)
            except Exception:
                sib = (c,)
        key = tuple(sorted(x for x in sib if x in pset)) or (c,)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(min(key))
    return sorted(chosen)


class CpuThreadPlan:
    def __init__(self, nthreads: int = 0):
        logical = discover_p_cores()
        physical = discover_p_physical()
        if not nthreads or nthreads <= 0:
            cpus = physical
        elif nthreads <= len(physical):
            cpus = physical[:int(nthreads)]
        else:
            cpus = logical[:min(int(nthreads), len(logical))]
        self.cpus = list(cpus)
        self.nthreads = len(self.cpus)
        self._arr = (I * max(1, len(self.cpus)))(*(self.cpus or [0]))
        self.ptr = ctypes.cast(self._arr, P)


_PLANS = {}


def cpu_plan(nthreads: int = 0) -> CpuThreadPlan:
    key = int(nthreads or 0)
    if key not in _PLANS:
        _PLANS[key] = CpuThreadPlan(key)
    return _PLANS[key]


def emit_tab_float(lut_or_nlut, size: int = 16384) -> np.ndarray:
    """Expand emit_pair<logN> into direct half2 table (uint32, size entries)."""
    from welq.codebooks.col256 import make_emit, emit_to_half2_u32
    nl = int(lut_or_nlut) if isinstance(lut_or_nlut, (int, np.integer)) else (
        128 if len(np.asarray(lut_or_nlut).reshape(-1)) == 128 else 1024)
    e, _ = make_emit(4, 10, nl)
    tab = emit_to_half2_u32(e)
    return np.ascontiguousarray(tab[:size].astype(np.uint32))


def col256_expert(plan: CpuThreadPlan, gu_packed, gu_su, gu_sv, dn_packed, dn_su, dn_sv,
                  xrot, sg1024, sg512, sg2048, tabf, K, L, weight, out):
    lib = get_cpu_lib('cpu_col256')
    lib.cpu_col256_expert(
        gu_packed.ctypes.data, dn_packed.ctypes.data,
        gu_su.ctypes.data, gu_sv.ctypes.data, dn_su.ctypes.data, dn_sv.ctypes.data,
        xrot.ctypes.data, sg1024.ctypes.data, sg512.ctypes.data, sg2048.ctypes.data,
        tabf.ctypes.data, int(K), int(L), float(weight), out.ctypes.data,
        int(plan.nthreads), plan.ptr, int(plan.nthreads))


def col256_gateup_raw(plan, gu_packed, gu_sv, xrot, tabf, K, L, out):
    lib = get_cpu_lib('cpu_col256')
    lib.cpu_col256_gateup_raw(gu_packed.ctypes.data, gu_sv.ctypes.data, xrot.ctypes.data,
                              tabf.ctypes.data, int(K), int(L), out.ctypes.data,
                              int(plan.nthreads), plan.ptr, int(plan.nthreads))


def col256_down_raw(plan, dn_packed, xr_down, tabf, K, L, out):
    lib = get_cpu_lib('cpu_col256')
    lib.cpu_col256_down_raw(dn_packed.ctypes.data, xr_down.ctypes.data, tabf.ctypes.data,
                            int(K), int(L), out.ctypes.data,
                            int(plan.nthreads), plan.ptr, int(plan.nthreads))


def col128_dot_raw(plan, packed, xrot, tabf, M, N, K, K2, L, out):
    lib = get_cpu_lib('cpu_col128')
    lib.cpu_col128_dot_raw(packed.ctypes.data, xrot.ctypes.data, tabf.ctypes.data,
                           int(M), int(N), int(K), int(K2), int(L), out.ctypes.data,
                           int(plan.nthreads), plan.ptr, int(plan.nthreads))
