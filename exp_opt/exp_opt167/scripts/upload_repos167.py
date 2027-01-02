"""Create WELQ v1.0.0 multi-branch Hugging Face repos, upload cards and weights."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
CARDS = ROOT / 'exp_opt/exp_opt167/modelcards'
STATE = ROOT / 'exp_opt/exp_opt167/upload_state.json'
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


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(st):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2, sort_keys=True) + '\n')


def log(msg):
    print(f'[upload167 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def upload_one_file(api, repo_id, local, path_in_repo, revision, commit_message):
    api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo,
                    repo_id=repo_id, revision=revision, commit_message=commit_message)
    log(f'uploaded file {repo_id}@{revision}:{path_in_repo}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    ap.add_argument('--cards-only', action='store_true')
    ap.add_argument('--weights-only', action='store_true')
    ap.add_argument('--skip-muse-assistant', action='store_true')
    a = ap.parse_args()
    api = HfApi()
    who = api.whoami()
    log(f'authenticated as {who.get("name")} ({who.get("type")})')
    st = load_state()
    for repo_name, branches in REPOS.items():
        if a.only and a.only != repo_name:
            continue
        repo_id = f'{USER}/{repo_name}'
        rs = st.setdefault(repo_id, {'repo_created': False, 'branches': {}})
        if not a.weights_only:
            if not rs.get('repo_created'):
                api.create_repo(repo_id=repo_id, repo_type='model', private=False, exist_ok=True)
                rs['repo_created'] = True; save_state(st)
                log(f'created/verified repo {repo_id}')
            # main model card
            main_card = CARDS / repo_name / 'main_README.md'
            upload_one_file(api, repo_id, main_card, 'README.md', 'main',
                            f'WELQ v1.0.0 model card: {repo_name}')
            rs['main_card'] = True; save_state(st)
        for branch, folder in branches.items():
            bs = rs['branches'].setdefault(branch, {'branch_created': False, 'card_uploaded': False,
                                                    'weights_uploaded': False,
                                                    'assistant_uploaded': False})
            if not a.weights_only:
                if not bs.get('branch_created'):
                    api.create_branch(repo_id=repo_id, branch=branch, revision='main', exist_ok=True)
                    bs['branch_created'] = True; save_state(st)
                    log(f'created/verified branch {repo_id}@{branch}')
                if not bs.get('card_uploaded'):
                    card = CARDS / repo_name / f'branch_{branch}_README.md'
                    upload_one_file(api, repo_id, card, 'README.md', branch,
                                    f'WELQ v1.0.0 model card: {repo_name} {branch}')
                    bs['card_uploaded'] = True; save_state(st)
            if a.cards_only:
                continue
            if not bs.get('weights_uploaded'):
                log(f'uploading folder {folder} -> {repo_id}@{branch} ...')
                t0 = time.time()
                api.upload_folder(folder_path=str(folder), repo_id=repo_id,
                                  revision=branch, repo_type='model',
                                  commit_message=f'Upload WELQ v1.0.0 {repo_name} {branch} weights')
                bs['weights_uploaded'] = True; bs['weights_wall_s'] = round(time.time() - t0, 1)
                save_state(st)
                log(f'uploaded folder {folder} -> {repo_id}@{branch} in {bs["weights_wall_s"]}s')
            if repo_name == 'WELQ-Muse-Glimmer-1.5-30B' and not a.skip_muse_assistant and not bs.get('assistant_uploaded'):
                log(f'uploading Muse assistant -> {repo_id}@{branch}:assistant/muse_assistant_welq.safetensors ...')
                t0 = time.time()
                upload_one_file(api, repo_id, ASSISTANT, 'assistant/muse_assistant_welq.safetensors',
                                branch, 'Upload locked 4.0 bpw Muse-Glimmer assistant draft')
                bs['assistant_uploaded'] = True; bs['assistant_wall_s'] = round(time.time() - t0, 1)
                save_state(st)
                log(f'uploaded Muse assistant in {bs["assistant_wall_s"]}s')
    log('DONE')
    for repo_id, rs in st.items():
        log(f'{repo_id}: {json.dumps(rs, sort_keys=True)}')


if __name__ == '__main__':
    main()
