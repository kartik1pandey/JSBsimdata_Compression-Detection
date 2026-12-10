"""Helper for srv5 (2026-12-08): waits until srv4 is done, then runs srv5's W jobs (extra lambdas, seeds 1 and 2)
from the END of the list with 2 more workers, in the same result folders. srv5 itself runs them from the front.
A job is taken only if srv5 has not started it (no srv5_logs/<name>.log) and at least GAP other W jobs are still
untaken, so srv5 cannot reach a job while it is running here. Outputs that already exist are skipped by
spec_run.py / finetune_q2.py, so srv5 passes over finished ones at once.
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv6.py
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

GAP = 4
L5 = CODE / 'results' / 'srv5_logs'
LOG = CODE / 'results' / 'srv6_logs'
LOG.mkdir(parents=True, exist_ok=True)
W = [j for j in JOBS if j[0].startswith('W_')][::-1]
taken = set()
lock = threading.Lock()


def note(s):
    with lock:
        open(LOG / 'progress.txt', 'a').write(f'{time.strftime("%m-%d %H:%M")} {s}\n')


def claim():
    with lock:
        free = [j for j in W if j[0] not in taken and not (L5 / f'{j[0]}.log').exists()]
        if len(free) <= GAP:
            return None
        taken.add(free[0][0])
        return free[0]


def worker():
    while True:
        j = claim()
        if j is None:
            return
        name, cmds = j
        with open(LOG / f'{name}.log', 'a') as fh:
            ok = True
            for c in cmds:
                fh.write(f'\n### {" ".join(c)}\n')
                fh.flush()
                if subprocess.call(c, cwd=CODE, env=E, stdout=fh, stderr=subprocess.STDOUT):
                    ok = False
                    break
        note(('done ' if ok else 'FAILED ') + name)


while not (CODE / 'results' / 'srv4_logs' / 'DONE.txt').exists():
    time.sleep(300)
note('srv4 done, starting')
ts = [threading.Thread(target=worker) for _ in range(2)]
for t in ts:
    t.start()
for t in ts:
    t.join()
(LOG / 'DONE.txt').write_text('done\n')
note('all done')
