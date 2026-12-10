"""Server driver v3 (2026-11-26), runs after srv2: supervisor loss --j0term with a LayerNorm code output
(--enc-out ln: no batch statistics at all, so no class shortcut), d in {8, 64} x lambda {.1, .25, .5, .8, 1},
long schedule 10/10/30/10, regularised recipe, then q fine-tune (last, best). Restartable.
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv3.py 5"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H = Path.home() / 'qcd'
CODE = H / 'code_sup'
PY = str(H / 'venv' / 'bin' / 'python')
P = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LOG = CODE / 'results' / 'srv3_logs'
LOG.mkdir(parents=True, exist_ok=True)
BASE = ['--pipeline', 'cae', '--enc', 'tf', '--q', 'tf', '--seed', '0', '--e0', '10', '--e1', '10', '--e2', '30',
        '--e3', '10', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'ln', '--stable', '--dropout', '0.1',
        '--wd', '0.01', '--sel', 'sep', '--jcap', '5', '--j0term']
E = dict(os.environ, PYTHONUTF8='1', QCD_RES=str(CODE / 'results' / 'j0ln_grid'), QCD_CKPT=str(H / 'ckpt_j0ln'),
         QCD_RES_FT=str(CODE / 'results' / 'ft_j0ln'), QCD_CKPT_FT=str(H / 'ckpt_ftj0ln'))
JOBS = []
for k in (8, 64):
    for lam in (0.1, 0.25, 0.5, 0.8, 1):
        t = f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_jc5_st_j0_do0.1_wd0.01_sep2'
        cmds = [[PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, '--k', str(k), '--lam', f'{lam:g}']]
        cmds += [[PY, '-u', '-W', 'ignore', 'finetune_q.py', '--src', str(CODE / 'results' / 'j0ln_grid' / f'{t}.json'),
                  '--ckpt', str(H / 'ckpt_j0ln'), '--epochs', '10', '--keep', keep] for keep in ('last', 'best')]
        JOBS.append((f'E_k{k}_lam{lam:g}', cmds))


def run(job):
    name, cmds = job
    with open(LOG / f'{name}.log', 'a') as fh:
        for c in cmds:
            fh.write(f'\n### {" ".join(c)}\n')
            fh.flush()
            if subprocess.call(c, cwd=CODE, env=E, stdout=fh, stderr=subprocess.STDOUT):
                open(LOG / 'progress.txt', 'a').write(f'FAILED {name}\n')
                return
    open(LOG / 'progress.txt', 'a').write(f'done {name}\n')


with ThreadPoolExecutor(P) as ex:
    list(ex.map(run, JOBS))
(LOG / 'DONE.txt').write_text('done\n')
