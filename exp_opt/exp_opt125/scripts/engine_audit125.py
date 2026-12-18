"""exp122 static audit: native decode path has zero eager HF fallback / no host sync in _forward_ops."""
import re, json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
p = ROOT/'welq/engine/qwen4_engine.py'
s = p.read_text()
fwd = s[s.index('    def _forward_ops(self):'):s.index('    def capture_graph(self):')]
pre = s[s.index('    def pre_step(self, token_id):'):s.index('    # ---------------- forward kernels ----------------')]
run = s[s.index('    def run_token(self'):s.index('    def get_argmax(self):')]
cap = s[s.index('    def capture_graph(self):'):s.index('    def run_token(self')]
forbidden_fwd = ['Qwen4Moe', 'StaticCache', 'transformers', 'torch.nn', '.item(', '.cpu(', '.tolist(', 'synchronize', '.numpy(']
bad = [x for x in forbidden_fwd if x in fwd]
assert not bad, bad
assert 'Qwen4MoeDecoderLayer' not in s and 'StaticCache' not in s
forbidden_pre = ['.item(', '.cpu(', 'synchronize']
bad_pre = [x for x in forbidden_pre if x in pre]
assert not bad_pre, bad_pre
assert 'torch.cuda.CUDAGraph()' in cap and 'self.graph.replay()' in run
assert 'self.graph.replay()' in run and run.count('self.graph.replay()') == 1
methods = re.findall(r'ext\.([a-zA-Z0-9_]+)\(', fwd)
allowed = set(re.findall(r'm\.def\("([a-zA-Z0-9_]+)"', (ROOT/'welq/kernels/qwen4_decode.hip').read_text()))
missing = sorted(set(methods) - allowed)
assert not missing, missing
# no HF layer forward imports anywhere in decode path; init uses Qwen4MoeTextRotaryEmbedding only for RoPE table
init_only = 'Qwen4MoeTextRotaryEmbedding' in s
rec = dict(kind='engine_audit125', passed=True, engine_path='welq/engine/qwen4_engine.py',
           kernel_source='welq/kernels/qwen4_decode.hip', engine_lines=len(s.splitlines()),
           forward_accessor_calls=len(methods), forward_unique_methods=sorted(set(methods)),
           ext_bound_methods=len(allowed), forbidden_forward=[], forbidden_prestep=[],
           hf_decoder_layer_absent=True, staticcache_absent=True,
           single_cudagraph_capture='torch.cuda.CUDAGraph()' in cap,
           single_graph_replay_per_token=run.count('self.graph.replay()') == 1,
           pre_step_preadv='os.preadv(' in pre, pre_step_no_host_sync=True,
           init_rope_config_reference=init_only)
out = ROOT/'exp_opt/exp_opt125/results/step2_engine_audit125.jsonl'
out.write_text(json.dumps(rec, sort_keys=True) + '\n')
print(json.dumps(rec, indent=1, sort_keys=True))
