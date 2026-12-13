"""Oracle-check the GPU E8P decode arithmetic against the Python reference.

Also emits the shared C tables used by cslq/kernel/e8p_decode.cuh.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cslq import e8p  # noqa: E402


def c_like_decode4(idx: int, s: torch.Tensor, par: torch.Tensor):
    """Bit-exact mirror of cslq_e8p_decode4 in e8p_decode.cuh."""
    si = idx >> 8
    sb = (idx >> 1) & 0x7F
    shift = 1 if (idx & 1) else -1
    neg7 = int(par[si]) ^ (sb.bit_count() & 1)
    out = []
    for i in range(7):
        neg = (sb >> i) & 1
        out.append((-2 if neg else 2) * int(s[si][i]) + shift)
    out.append((-2 if neg7 else 2) * int(s[si][7]) + shift)
    return out


def main():
    idx = torch.arange(65536, dtype=torch.int32)
    ref = e8p.decode4(idx)
    bad = 0
    for i in range(65536):
        got = c_like_decode4(i, e8p.S_TABLE, e8p.S_PARITY)
        if got != ref[i].tolist():
            bad += 1
            if bad < 4:
                print("mismatch", i, got, ref[i].tolist())
    print(f"decoded 65536 indices; mismatches = {bad}")
    assert bad == 0

    header = Path(__file__).resolve().parents[1] / "cslq/kernel/e8p_tables.h"
    header.write_text(e8p.export_tables_h())
    print(f"wrote {header} ({header.stat().st_size} bytes)")
    print(f"shared codebook: {e8p.CODEBOOK_BYTES} bytes "
          f"({e8p.CODEBOOK_BYTES / 1024:.2f} KiB) -- fits L1 even when duplicated 32x "
          f"for bank conflicts ({e8p.CODEBOOK_BYTES * 32 / 1024:.0f} KiB)")
    print("per weight: 1 table byte + 1 parity bit amortised, 1 popc, "
          "1 xor, 2 selects, 1 add, 1 fma -> <5 register instructions")


if __name__ == "__main__":
    main()
