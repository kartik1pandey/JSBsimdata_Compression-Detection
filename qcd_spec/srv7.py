"""Server driver v7 (2026-12-15): small, separate absolute learning rates in stage 2 (spec_run.py --lr-fg2,
--lr-q2); other stages keep lr 1e-3. Same recipe as j0bm (supervisor loss + BatchNorm fix), d = 8. Each trained
model is followed by finetune_q2 F2, to see whether the fine-tune still adds detection.
  A  stability first: seed 0, lambda 0.8 and 0.25, (lr f,g ; lr q) = (1e-5;1e-5) (1e-5;1e-4) (1e-5;1e-3)
     (1e-4;1e-4) (1e-4;1e-3)
  B  seed 0, lambda 0.1, 0.5, 1 and seeds 1, 2 at lambda 0.8, pairs (1e-5;1e-4) and (1e-4;1e-3)
(1e-3;1e-3) is the existing j0bm runs. Restartable (skips jobs whose log has 'done'); OOM retried once after 10 min.
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv7.py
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
LOG = CODE / 'results' / 'srv7_logs'
LOG.mkdir(parents=True, exist_ok=True)
RES, CK = CODE / 'results' / 'alpha', H / 'ckpt_alpha'
BASE = ['--pipeline', 'cae', '--enc', 'tf', '--q', 'tf', '--e0', '10', '--e1', '10', '--e2', '30', '--e3', '10',
        '--bnmix', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'bn', '--stable', '--dropout', '0.1',
        '--wd', '0.01', '--sel', 'sep', '--jcap', '5', '--j0term']
E = dict(os.environ, PYTHONUTF8='1', QCD_RES=str(RES), QCD_CKPT=str(CK),
         QCD_RES_FT=str(CODE / 'results' / 'ft2_alpha'), QCD_CKPT_FT=str(H / 'ckpt_ft2alpha'))
WORKERS = 3


def tag(k, lam, seed, lf, lq):
    return f'cae_etf_qtf_k{k}_lam{lam:g}_s{seed}_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2_lrf{lf:g}q{lq:g}'


def job(name, k, lam, seed, lf, lq):
    tr = [PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, '--seed', str(seed), '--k', str(k), '--lam', f'{lam:g}',
          '--lr-fg2', f'{lf:g}', '--lr-q2', f'{lq:g}']
    ft = [PY, '-u', '-W', 'ignore', 'finetune_q2.py', '--src', str(RES / f'{tag(k, lam, seed, lf, lq)}.json'),
          '--ckpt', str(CK), '--epochs', '20', '--keep', 'valdr', '--peak', '1', '--win', '200']
    return (f'{name}_k{k}_lam{lam:g}_s{seed}_lrf{lf:g}q{lq:g}', [tr, ft])


LR_A = [(1e-5, 1e-5), (1e-5, 1e-4), (1e-5, 1e-3), (1e-4, 1e-4), (1e-4, 1e-3)]
LR_B = [(1e-5, 1e-4), (1e-4, 1e-3)]
JOBS = [job('A', 8, lam, 0, lf, lq) for lam in (0.8, 0.25) for lf, lq in LR_A]
JOBS += [job('B', 8, lam, 0, lf, lq) for lam in (0.1, 0.5, 1) for lf, lq in LR_B]
JOBS += [job('B', 8, 0.8, s, lf, lq) for s in (1, 2) for lf, lq in LR_B]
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
    note(f'start: {len(JOBS)} jobs, {WORKERS} workers')
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(run, JOBS))
    (LOG / 'DONE.txt').write_text('done\n')
    note('all done')
