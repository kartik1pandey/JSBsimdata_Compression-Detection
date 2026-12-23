"""Server driver v8 (2026-12-15): one run each of different stabilisation fixes (seed 0, d = 8, j0bm recipe),
each followed by finetune_q2 F2. Starts after srv7 (waits for srv7_logs/DONE.txt). Results -> results/fixes.
  lambda 0.8:  lr f,g 3e-4 / q 1e-3 | eps 0.1 | eps 0.01 | 10 q steps per encoder step | lambda ramp 15 epochs |
               batch 16 per class | lr f,g 1e-4 / q 1e-3 with 60 S2 epochs | eps 0.1 + lr f,g 3e-4 / q 1e-3
  lambda 0.25: eps 0.1 | 10 q steps | lr f,g 3e-4 / q 1e-3
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv8.py
"""
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H = Path.home() / 'qcd'
CODE = H / 'code_sup'
PY = str(H / 'venv' / 'bin' / 'python')
LOG = CODE / 'results' / 'srv8_logs'
LOG.mkdir(parents=True, exist_ok=True)
RES, CK = CODE / 'results' / 'fixes', H / 'ckpt_fixes'
BASE = ['--pipeline', 'cae', '--enc', 'tf', '--q', 'tf', '--e0', '10', '--e1', '10', '--e3', '10',
        '--bnmix', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'bn', '--stable', '--dropout', '0.1',
        '--wd', '0.01', '--sel', 'sep', '--jcap', '5', '--j0term', '--k', '8', '--seed', '0']
E = dict(os.environ, PYTHONUTF8='1', QCD_RES=str(RES), QCD_CKPT=str(CK),
         QCD_RES_FT=str(CODE / 'results' / 'ft2_fixes'), QCD_CKPT_FT=str(H / 'ckpt_ft2fixes'))
WORKERS = 3
STEM = 'cae_etf_qtf_k8_lam{lam:g}_s0_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2'

# (name, extra args, tag suffix as spec_run builds it)
V = {
    'lr3e-4': (['--lr-fg2', '3e-4', '--lr-q2', '1e-3'], '_lrf0.0003q0.001'),
    'eps0.1': (['--eps', '0.1'], '_eps0.1'),
    'eps0.01': (['--eps', '0.01'], '_eps0.01'),
    'inner10': (['--inner', '10'], '_in10'),
    'warm15': (['--warm', '15'], '_wm15'),
    'batch16': (['--batch', '16'], '_bs16'),
    'lr1e-4_long': (['--lr-fg2', '1e-4', '--lr-q2', '1e-3', '--e2', '60'], '_lrf0.0001q0.001_e260'),
    'eps0.1_lr3e-4': (['--lr-fg2', '3e-4', '--lr-q2', '1e-3', '--eps', '0.1'], '_lrf0.0003q0.001_eps0.1'),
}


def job(lam, v):
    extra, suf = V[v]
    e2 = [] if '--e2' in extra else ['--e2', '30']
    tr = [PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, *e2, '--lam', f'{lam:g}', *extra]
    ft = [PY, '-u', '-W', 'ignore', 'finetune_q2.py', '--src', str(RES / f'{STEM.format(lam=lam)}{suf}.json'),
          '--ckpt', str(CK), '--epochs', '20', '--keep', 'valdr', '--peak', '1', '--win', '200']
    return (f'lam{lam:g}_{v}', [tr, ft])


JOBS = [job(0.8, v) for v in V] + [job(0.25, v) for v in ('eps0.1', 'inner10', 'lr3e-4')]
lock = threading.Lock()


def note(s):
    with lock:
        open(LOG / 'progress.txt', 'a').write(f'{time.strftime("%m-%d %H:%M")} {s}\n')


def run(j):
    name, cmds = j
    lf = LOG / f'{name}.log'
    if lf.exists() and '### done' in lf.read_text(errors='ignore'):
        return
    with open(lf, 'a') as fh:
        for c in cmds:
            for attempt in (1, 2):
                fh.write(f'\n### {" ".join(c)}  (attempt {attempt})\n')
                fh.flush()
                if subprocess.call(c, cwd=CODE, env=E, stdout=fh, stderr=subprocess.STDOUT) == 0:
                    break
                note(f'retry {name}' if attempt == 1 else f'FAILED {name}')
                if attempt == 1:
                    time.sleep(600)
            else:
                return
        fh.write('\n### done\n')
    note(f'done {name}')


if __name__ == '__main__':
    note(f'waiting for srv7 ({len(JOBS)} jobs queued)')
    while not (CODE / 'results' / 'srv7_logs' / 'DONE.txt').exists():
        time.sleep(120)
    note(f'start: {len(JOBS)} jobs, {WORKERS} workers')
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(run, JOBS))
    (LOG / 'DONE.txt').write_text('done\n')
    note('all done')
