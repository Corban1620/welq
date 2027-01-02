"""Run full pytest suite and persist exact counts JSON."""
from __future__ import annotations
import os, sys, json, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import pytest

OUT = ROOT / 'exp_opt/exp_opt167/results/stepE_pytest167.json'
LOG = ROOT / 'exp_opt/exp_opt167/results/stepE_pytest167.log'
stats = {}

class _P:
    def pytest_sessionfinish(self, session, exitstatus):
        stats['exitstatus'] = int(exitstatus)

def main():
    t0 = time.perf_counter()
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = pytest.main(['-q', '-ra', '--tb=short'], plugins=[_P()])
    text = buf.getvalue()
    LOG.write_text(text)
    tail = '\n'.join(text.splitlines()[-30:])
    # Parse summary counts from last summary line
    import re
    summ = {}
    for m in re.finditer(r'(\d+) (passed|failed|skipped|deselected|error|warnings?)', tail):
        summ[m.group(2)] = int(m.group(1))
    rec = dict(exitstatus=int(rc), wall_s=round(time.perf_counter() - t0, 1),
               counts=summ, tail=tail)
    OUT.write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=2)[:2000], flush=True)
    raise SystemExit(int(rc))


if __name__ == '__main__':
    main()
