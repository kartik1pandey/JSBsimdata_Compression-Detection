"""Server driver v4 (2026-12-08): improvements on the supervisor loss + BatchNorm fix group (j0bm). Restartable
(finished outputs are skipped). Two lanes run side by side, 2 jobs each:
  lane F (fine-tune only, source = the 10 existing j0bm models):
     F1  finetune_q2 --keep valdr, 20 epochs                         (epoch picked on validation detection rate)
     F2  F1 + --peak 1 --win 200                                     (hinge on normal-flight window maxima)
     F3  F2 + --hard                                                  (peak-weighted normal sampling), d = 8 only
  lane S (seeds): j0bm d = 8, lambda {0.25, 0.8, 1}, seeds 1 and 2, then F1 and F2 on each
A failed command (e.g. CUDA out of memory) is retried once after 10 minutes.
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv4.py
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
LOG = CODE / 'results' / 'srv4_logs'
LOG.mkdir(parents=True, exist_ok=True)
BASE = ['--pipeline', 'cae', '--enc', 'tf', '--q', 'tf', '--e0', '10', '--e1', '10', '--e2', '30', '--e3', '10',
        '--bnmix', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'bn', '--stable', '--dropout', '0.1',
        '--wd', '0.01', '--sel', 'sep', '--jcap', '5', '--j0term']
E = dict(os.environ, PYTHONUTF8='1', QCD_RES=str(CODE / 'results' / 'j0bm_grid'), QCD_CKPT=str(H / 'ckpt_j0bm'),
         QCD_RES_FT=str(CODE / 'results' / 'ft2_j0bm'), QCD_CKPT_FT=str(H / 'ckpt_ft2j0bm'))
VARS = {'F1': [], 'F2': ['--peak', '1', '--win', '200'], 'F3': ['--peak', '1', '--win', '200', '--hard']}
LAMS = (0.1, 0.25, 0.5, 0.8, 1)


def tag(k, lam, seed):
    return f'cae_etf_qtf_k{k}_lam{lam:g}_s{seed}_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2'


def ft(k, lam, seed, v):
    return [PY, '-u', '-W', 'ignore', 'finetune_q2.py', '--src', str(CODE / 'results' / 'j0bm_grid' / f'{tag(k, lam, seed)}.json'),
            '--ckpt', str(H / 'ckpt_j0bm'), '--epochs', '20', '--keep', 'valdr', *VARS[v]]


LANE_F = []
for v in ('F1', 'F2', 'F3'):
    for k in ((8, 64) if v != 'F3' else (8,)):
        for lam in LAMS:
            LANE_F.append((f'{v}_k{k}_lam{lam:g}', [ft(k, lam, 0, v)]))
LANE_F.sort(key=lambda j: ('k64' in j[0], j[0]))                 # all d = 8 first
LANE_S = []
for lam in (0.8, 0.25, 1):
    for seed in (1, 2):
        tr = [PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, '--seed', str(seed), '--k', '8', '--lam', f'{lam:g}']
        LANE_S.append((f'S_k8_lam{lam:g}_s{seed}', [tr, ft(8, lam, seed, 'F1'), ft(8, lam, seed, 'F2')]))
lock = threading.Lock()


def note(s):
    with lock:
        open(LOG / 'progress.txt', 'a').write(f'{time.strftime("%m-%d %H:%M")} {s}\n')


def run(job):
    name, cmds = job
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


def lane(jobs):
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(run, jobs))


note(f'start: lane F {len(LANE_F)} jobs, lane S {len(LANE_S)} jobs')
ts = [threading.Thread(target=lane, args=(j,)) for j in (LANE_F, LANE_S)]
for t in ts:
    t.start()
for t in ts:
    t.join()
(LOG / 'DONE.txt').write_text('done\n')
note('all done')
