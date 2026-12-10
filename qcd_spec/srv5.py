"""Server driver v5 (2026-12-08), runs next to srv4 (2 jobs at a time). Supervisor loss + BatchNorm fix (j0bm), each
trained model followed by finetune_q2 F1 (--keep valdr) and F2 (+ --peak 1 --win 200). Restartable, in this order:
  X  d = 8, seed 0, extra lambdas 0.05, 0.15, 0.35, 0.65, 0.9          (finer trade-off curve)
  Y  d = 8, seeds 1, 2, lambda 0.1, 0.5                                (with srv4: every grid lambda on 3 seeds)
  Z  d = 64, seeds 1, 2, lambda 0.25, 1
  W  d = 8, seeds 1, 2, the extra lambdas of X
A failed command (e.g. CUDA out of memory) is retried once after 10 minutes.
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv5.py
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
LOG = CODE / 'results' / 'srv5_logs'
LOG.mkdir(parents=True, exist_ok=True)
BASE = ['--pipeline', 'cae', '--enc', 'tf', '--q', 'tf', '--e0', '10', '--e1', '10', '--e2', '30', '--e3', '10',
        '--bnmix', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'bn', '--stable', '--dropout', '0.1',
        '--wd', '0.01', '--sel', 'sep', '--jcap', '5', '--j0term']
E = dict(os.environ, PYTHONUTF8='1', QCD_RES=str(CODE / 'results' / 'j0bm_grid'), QCD_CKPT=str(H / 'ckpt_j0bm'),
         QCD_RES_FT=str(CODE / 'results' / 'ft2_j0bm'), QCD_CKPT_FT=str(H / 'ckpt_ft2j0bm'))
VARS = {'F1': [], 'F2': ['--peak', '1', '--win', '200']}
EXTRA = (0.05, 0.15, 0.35, 0.65, 0.9)


def tag(k, lam, seed):
    return f'cae_etf_qtf_k{k}_lam{lam:g}_s{seed}_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2'


def job(name, k, lam, seed):
    tr = [PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, '--seed', str(seed), '--k', str(k), '--lam', f'{lam:g}']
    fts = [[PY, '-u', '-W', 'ignore', 'finetune_q2.py', '--src',
            str(CODE / 'results' / 'j0bm_grid' / f'{tag(k, lam, seed)}.json'), '--ckpt', str(H / 'ckpt_j0bm'),
            '--epochs', '20', '--keep', 'valdr', *VARS[v]] for v in ('F1', 'F2')]
    return (f'{name}_k{k}_lam{lam:g}_s{seed}', [tr] + fts)


JOBS = [job('X', 8, lam, 0) for lam in EXTRA]
JOBS += [job('Y', 8, lam, s) for lam in (0.1, 0.5) for s in (1, 2)]
JOBS += [job('Z', 64, lam, s) for lam in (0.25, 1) for s in (1, 2)]
JOBS += [job('W', 8, lam, s) for lam in EXTRA for s in (1, 2)]
lock = threading.Lock()


def note(s):
    with lock:
        open(LOG / 'progress.txt', 'a').write(f'{time.strftime("%m-%d %H:%M")} {s}\n')


def run(j):
    name, cmds = j
    with open(LOG / f'{name}.log', 'a') as fh:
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
    note(f'done {name}')


note(f'start: {len(JOBS)} jobs')
with ThreadPoolExecutor(2) as ex:
    list(ex.map(run, JOBS))
(LOG / 'DONE.txt').write_text('done\n')
note('all done')
