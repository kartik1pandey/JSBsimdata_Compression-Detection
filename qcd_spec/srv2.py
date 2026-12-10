"""Server driver v2 (2026-11-26, after the BatchNorm finding): --bnmix everywhere, long schedule 10/10/30/10
(epoch kept by validation separation in S2 and S3, so the extra epochs cannot overfit the kept model).
Original docstring of v1 follows.
: every remaining experiment, P jobs in parallel on the GPU. Restartable (finished
outputs are skipped by spec_run.py / finetune_q.py). Run from ~/qcd/code_sup in tmux:
    QCD_DATA=~/qcd/data/qcd_pure ~/qcd/venv/bin/python srv_all.py 5
Jobs (seed 0, schedule 6/6/12/5 as the laptop grid, regularised recipe: dropout 0.1, AdamW wd 0.01, --sel sep):
  A  supervisor loss --j0term, d in {8, 64} x lambda in {.1, .25, .5, .8, 1}, then q fine-tune (last, best)
  B  our loss, d = 64 x lambda {0, .1, .25, .8, 1} (d = 8 and d = 64 lambda .5 done on the laptop), then fine-tune
  C  q fine-tune (last, best) of the 12 stable models in ~/qcd/ckpt_stable (sources only read)
  D  fine-tune variants on the 6 d = 8 laptop grid models (beta, margin, epochs)
Then calib.py on every store."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

H = Path.home() / 'qcd'
CODE = H / 'code_sup'
PY = str(H / 'venv' / 'bin' / 'python')
P = int(sys.argv[1]) if len(sys.argv) > 1 else 5
LOG = CODE / 'results' / 'srv2_logs'
LOG.mkdir(parents=True, exist_ok=True)
LAMS = (0, 0.1, 0.25, 0.5, 0.8, 1)
BASE = ['--pipeline', 'cae', '--enc', 'tf', '--q', 'tf', '--seed', '0', '--e0', '10', '--e1', '10', '--e2', '30',
        '--e3', '10', '--bnmix', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'bn', '--stable', '--dropout', '0.1',
        '--wd', '0.01', '--sel', 'sep']


def tag(k, lam, j0=False):
    return (f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn' + ('_jc5' if lam > 0 else '') + '_st' +
            ('_j0' if j0 else '') + '_bm_do0.1_wd0.01_sep2')


def env(res, ck, res_ft, ck_ft):
    return dict(os.environ, PYTHONUTF8='1', QCD_RES=str(CODE / 'results' / res), QCD_CKPT=str(H / ck),
                QCD_RES_FT=str(CODE / 'results' / res_ft), QCD_CKPT_FT=str(H / ck_ft))


def ft_cmds(src_json, ck, extra=()):
    return [[PY, '-u', '-W', 'ignore', 'finetune_q.py', '--src', str(src_json), '--ckpt', str(H / ck), '--epochs', '10',
             '--keep', keep, *extra] for keep in ('last', 'best')]


JOBS = []   # (name, env, [commands])
for k in (8, 64):                                                     # A: supervisor loss (lambda 0 = our loss)
    for lam in LAMS[1:]:
        e = env('j0bm_grid', 'ckpt_j0bm', 'ft_j0bm', 'ckpt_ftj0bm')
        tr = [PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, '--k', str(k), '--lam', f'{lam:g}', '--jcap', '5',
              '--j0term']
        JOBS.append((f'A_k{k}_lam{lam:g}', e, [tr] + ft_cmds(CODE / 'results' / 'j0bm_grid' / f'{tag(k, lam, True)}.json',
                                                             'ckpt_j0bm')))
for k in (8, 64):                                                     # B: our loss + bnmix, all d and lambda
    for lam in LAMS:
        e = env('regbm_grid', 'ckpt_regbm', 'ft_regbm', 'ckpt_ftregbm')
        tr = [PY, '-u', '-W', 'ignore', 'spec_run.py', *BASE, '--k', str(k), '--lam', f'{lam:g}'] + \
            (['--jcap', '5'] if lam > 0 else [])
        JOBS.append((f'B_k{k}_lam{lam:g}', e, [tr] + ft_cmds(CODE / 'results' / 'regbm_grid' / f'{tag(k, lam)}.json',
                                                              'ckpt_regbm')))
for k in (8, 64):                                                     # C: fine-tune the stable models
    for lam in LAMS:
        t = f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn' + ('_jc5' if lam > 0 else '') + '_st'
        e = env('unused', 'unused', 'ft_stable', 'ckpt_ftstable')
        JOBS.append((f'C_k{k}_lam{lam:g}', e, ft_cmds(CODE / 'results' / 'stable' / f'{t}.json', 'ckpt_stable')))
for b, m, ep in (('0.3', '0.5', '10'), ('3', '0.5', '10'), ('1', '1', '10'), ('1', '0.25', '10'), ('1', '0.5', '20')):
    for lam in LAMS:                                                  # D: fine-tune variants, d = 8
        e = env('unused', 'unused', 'ft_var', 'ckpt_ftvar')
        JOBS.append((f'D_b{b}_m{m}_e{ep}_lam{lam:g}', e, [[PY, '-u', '-W', 'ignore', 'finetune_q.py', '--src',
                     str(CODE / 'results' / 'reg_grid' / (f'cae_etf_qtf_k8_lam{lam:g}_s0_hmog4r8_obn' + ('_jc5' if lam > 0 else '') + '_st_do0.1_wd0.01_sep2.json')), '--ckpt', str(H / 'ckpt_reggrid'),
                     '--beta', b, '--margin', m, '--epochs', ep, '--keep', 'last']]))


def run(job):
    name, e, cmds = job
    with open(LOG / f'{name}.log', 'a') as fh:
        for c in cmds:
            fh.write(f'\n### {" ".join(c)}\n')
            fh.flush()
            rc = subprocess.call(c, cwd=CODE, env=e, stdout=fh, stderr=subprocess.STDOUT)
            if rc:
                with open(LOG / 'progress.txt', 'a') as pf:
                    pf.write(f'FAILED {name} rc {rc}\n')
                return
    with open(LOG / 'progress.txt', 'a') as pf:
        pf.write(f'done {name}\n')


with ThreadPoolExecutor(P) as ex:
    list(ex.map(run, JOBS))
for store in ('ckpt_regbm', 'ckpt_j0bm', 'ckpt_ftregbm', 'ckpt_ftj0bm', 'ckpt_ftstable', 'ckpt_ftvar', 'ckpt_j0grid'):
    subprocess.call([PY, 'calib.py', '--stores', str(H / store), '--out', f'results/calib/calib_{store[5:]}.json'],
                    cwd=CODE, stdout=open(LOG / 'calib.log', 'a'), stderr=subprocess.STDOUT)
(LOG / 'DONE.txt').write_text('done\n')
