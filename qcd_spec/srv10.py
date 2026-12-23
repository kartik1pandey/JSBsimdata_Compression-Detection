"""Server driver v10 (2026-12-16): full lambda sweep, trained until the loss settles (spec_run --plateau).
Both methods (10 q steps = --inner 10; baseline = 3 q steps), 10 lambdas, seeds 0-2, each followed by F2.
S2 lr constant (no cuts); stops when val_loss has not improved for 15 epochs. If-else per job: not settled by 200
epochs -> rerun with max 400; plateau runs crash twice -> fixed 60-epoch schedule; F2 on the run that was kept.
Order: 10q seed 0 -> baseline seed 0 -> 10q seeds 1, 2 -> baseline seeds 1, 2 (usable results arrive early).
Waits for srv9 (results/srv9_logs/DONE.txt) so the GPU is not over-shared.
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv10.py
"""
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H = Path.home() / 'qcd'
CODE = H / 'code_sup'
PY = str(H / 'venv' / 'bin' / 'python')
LOG = CODE / 'results' / 'srv10_logs'
LOG.mkdir(parents=True, exist_ok=True)
RES, CK = CODE / 'results' / 'settled', H / 'ckpt_settled'
BASE = ['--pipeline', 'cae', '--enc', 'tf', '--q', 'tf', '--e0', '10', '--e1', '10', '--e3', '10',
        '--bnmix', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'bn', '--stable', '--dropout', '0.1',
        '--wd', '0.01', '--sel', 'sep', '--jcap', '5', '--j0term', '--k', '8']
# S2: constant lr, no cuts; stop when val_loss has not improved by 0.01 for 15 epochs (min 30, max CAP epochs)
PL = lambda cap: ['--e2', str(cap), '--e2-min', '30', '--plateau', '15', '--pl-tol', '0.01', '--pl-cuts', '0']
CAP1, CAP2 = 200, 400
E = dict(os.environ, PYTHONUTF8='1', QCD_RES=str(RES), QCD_CKPT=str(CK),
         QCD_RES_FT=str(CODE / 'results' / 'ft2_settled'), QCD_CKPT_FT=str(H / 'ckpt_ft2settled'))
WORKERS = 4
LAMS = (0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0)
STEM = 'cae_etf_qtf_k8_lam{lam:g}_s{seed}_hmog4r8_obn_jc5_st_j0_bm_do0.1_wd0.01_sep2'
M = {'10q': (['--inner', '10'], '_in10'), 'base': ([], '')}


def cmds(m, lam, seed, sched, sfx):
    """train + F2 for one schedule; sfx = tag suffix spec_run builds for it."""
    extra, suf = M[m]
    src = RES / f'{STEM.format(lam=lam, seed=seed)}{suf}{sfx}.json'
    tr = [PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, *sched, '--seed', str(seed), '--lam', f'{lam:g}', *extra]
    ft = [PY, '-u', '-W', 'ignore', 'finetune_q2.py', '--src', str(src),
          '--ckpt', str(CK), '--epochs', '20', '--keep', 'valdr', '--peak', '1', '--win', '200']
    return tr, ft, src


def job(m, lam, seed):
    return (f'{m}_lam{lam:g}_s{seed}',
            cmds(m, lam, seed, PL(CAP1), f'_pl15c0m{CAP1}'),       # 1st: until settled, max 200 S2 epochs
            cmds(m, lam, seed, PL(CAP2), f'_pl15c0m{CAP2}'),       # if not settled by 200: again, max 400
            cmds(m, lam, seed, ['--e2', '60'], '_e260'))           # if the plateau runs crash: old fixed 60 epochs


JOBS = ([job('10q', l, 0) for l in LAMS] + [job('base', l, 0) for l in LAMS]
        + [job('10q', l, s) for s in (1, 2) for l in LAMS] + [job('base', l, s) for s in (1, 2) for l in LAMS])
lock = threading.Lock()


def note(s):
    with lock:
        open(LOG / 'progress.txt', 'a').write(f'{time.strftime("%m-%d %H:%M")} {s}\n')


def call(name, c, fh):
    for attempt in (1, 2):
        fh.write(f'\n### {" ".join(c)}  (attempt {attempt})\n')
        fh.flush()
        if subprocess.call(c, cwd=CODE, env=E, stdout=fh, stderr=subprocess.STDOUT) == 0:
            return True
        note(f'retry {name}' if attempt == 1 else f'FAILED {name}')
        if attempt == 1:
            time.sleep(600)
    return False


def settled(src):
    try:
        return any(r.get('stage') == 's2_settled' for r in json.loads(src.read_text())['log'])
    except Exception:
        return False


def run(j):
    name, first, longer, fixed = j
    lf = LOG / f'{name}.log'
    if lf.exists() and '### done' in lf.read_text(errors='ignore'):
        return
    note(f'begin {name}')
    with open(lf, 'a') as fh:
        use = None
        if call(name, first[0], fh):
            use = first
            if not settled(first[2]):                       # still falling at 200 epochs -> train longer
                note(f'NOT SETTLED at {CAP1}: {name} -> rerun with max {CAP2}')
                if call(name + ' long', longer[0], fh):
                    use = longer
                    if not settled(longer[2]):
                        note(f'NOT SETTLED at {CAP2} either: {name} (kept, marked in report)')
        else:
            note(f'FALLBACK {name}: fixed 60 S2 epochs')
            if call(name + ' fixed', fixed[0], fh):
                use = fixed
        if use is None or not call(name + ' F2', use[1], fh):
            note(f'GAVE UP {name}')
            return
        fh.write(f'\nused {use[2].name}\n### done\n')
    note(f'done {name} ({"settled" if settled(use[2]) else "not settled"}, {use[2].stem.split("_sep2")[-1]})')


if __name__ == '__main__':
    w9 = CODE / 'results' / 'srv9_logs' / 'DONE.txt'
    note('waiting for srv9' if not w9.exists() else 'srv9 already done')
    while not w9.exists():
        time.sleep(120)
    note(f'start: {len(JOBS)} jobs, {WORKERS} workers')
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(run, JOBS))
    (LOG / 'DONE.txt').write_text('done\n')
    note('all done')
