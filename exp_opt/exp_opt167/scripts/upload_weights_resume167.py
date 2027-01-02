"""Resumable per-file Hugging Face weight uploader for WELQ v1.0.0 multi-branch repos."""
from __future__ import annotations
import json, os, sys, time, traceback
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
STATE = ROOT / 'exp_opt/exp_opt167/upload_weights_state.json'
USER = 'Corban1620'
REPOS = {
    'WELQ-NemoChonk-Nano-95B-A7B': {
        '2.5bpw': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw',
        '2.8bpw': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw',
        '3.0bpw': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw',
    },
    'WELQ-Nemotron-Cascade-3-30B-A3B': {
        '2.0bpw': ROOT / 'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.0bpw',
        '2.25bpw': ROOT / 'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.25bpw',
        '2.5bpw': ROOT / 'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.5bpw',
        '3.0bpw': ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw',
    },
    'WELQ-Muse-Glimmer-1.5-30B': {
        '2.0bpw': ROOT / 'exp_opt/exp_opt150/work/ckpt/welq_muse_glimmer_30b_2.0bpw',
        '2.25bpw': ROOT / 'exp_opt/exp_opt150/work/ckpt/welq_muse_glimmer_30b_2.25bpw',
        '2.5bpw': ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw',
        '3.0bpw': ROOT / 'exp_opt/exp_opt150/work/ckpt/welq_muse_glimmer_30b_3.0bpw',
    },
    'WELQ-Qwen4-35B-A3B': {
        '2.25bpw': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra',
        '3.0bpw': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_3.0bpw_ultra',
    },
}
ASSISTANT = ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'

def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {}
def save(st):
    tmp = STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(st, indent=2, sort_keys=True)+'\n'); tmp.replace(STATE)
def log(msg):
    print(f'[upload167 {time.strftime("%H:%M:%S")}] {msg}', flush=True)

def main():
    api = HfApi(); log('auth ' + str(api.whoami().get('name')))
    st = load()
    for repo_name, branches in REPOS.items():
        repo_id = f'{USER}/{repo_name}'
        for branch, folder in branches.items():
            key = f'{repo_id}@{branch}'
            files = sorted(p for p in folder.rglob('*') if p.is_file() and not p.is_symlink())
            done = set(st.get(key, {}).get('done', []))
            if ASSISTANT.exists() and repo_name == 'WELQ-Muse-Glimmer-1.5-30B':
                files = files + [ASSISTANT]
            total_bytes = sum(p.stat().st_size for p in files)
            log(f'{key}: {len(files)} files, {total_bytes/2**30:.2f} GiB, done {len(done)} files')
            for p in files:
                if p == ASSISTANT:
                    rel = 'assistant/muse_assistant_welq.safetensors'
                    commit = 'Upload locked 4.0 bpw Muse-Glimmer assistant draft'
                else:
                    rel = str(p.relative_to(folder))
                    commit = f'Upload WELQ v1.0.0 {repo_name} {branch}: {rel}'
                if rel in done:
                    continue
                t0 = time.time()
                while True:
                    try:
                        api.upload_file(path_or_fileobj=str(p), path_in_repo=rel,
                                        repo_id=repo_id, revision=branch,
                                        commit_message=commit)
                        break
                    except Exception as e:
                        log(f'ERROR {key}:{rel}: {type(e).__name__}: {e}; retry in 15s')
                        time.sleep(15)
                dt = time.time() - t0
                mb = p.stat().st_size / 2**20
                log(f'OK {key}:{rel} {mb:.1f} MiB in {dt:.1f}s ({mb/max(dt,1e-9):.2f} MiB/s)')
                st.setdefault(key, {'done': []})['done'].append(rel)
                st[key]['done'] = sorted(set(st[key]['done']))
                st[key]['total_files'] = len(files)
                st[key]['complete'] = len(st[key]['done']) == len(files)
                save(st)
            log(f'COMPLETE {key}')
    log('ALL_WEIGHTS_DONE')

if __name__ == '__main__':
    main()
