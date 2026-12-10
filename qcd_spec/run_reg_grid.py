"""Final grid (2026-11-23), laptop: d in {8, 64} x lambda in {0, .1, .25, .5, .8, 1}, seed 0, one model each.
Per model: spec_run.py with the regularised recipe (dropout 0.1, AdamW wd 0.01, epoch kept by validation separation
in S2 and S3, schedule 6/6/12/5), then finetune_q.py (encoder + decoder frozen) keeping the last and the best
epoch. Then calib.py (Algorithms 1-4) on all stores. Existing outputs are skipped, so it can be restarted.
    start: powershell Start-Process cmd.exe '/c run_reg_grid.cmd' -WindowStyle Hidden"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
RES, CK = HERE / 'results' / 'reg_grid', r'C:\Users\karti\IISc_data\qcd_spec_ckpt_reggrid'
RES_FT, CK_FT = HERE / 'results' / 'ft_grid', r'C:\Users\karti\IISc_data\qcd_spec_ckpt_ftgrid'
LOG = RES / 'logs'
LOG.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONUTF8='1', QCD_RES=str(RES), QCD_CKPT=CK, QCD_RES_FT=str(RES_FT), QCD_CKPT_FT=CK_FT,
           QCD_DATA=r'C:\Users\karti\IISc_data\qcd_pure')


def tag(k, lam):
    return (f'cae_etf_qtf_k{k}_lam{lam:g}_s0_hmog4r8_obn' + ('_jc5' if lam > 0 else '') +
            '_st_do0.1_wd0.01_sep2')


def run(cmd, log):
    with open(LOG / log, 'a') as fh:
        fh.write(f'\n### {" ".join(cmd)}\n')
        fh.flush()
        return subprocess.call(cmd, cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)


for k in (8, 64):
    for lam in (0.5, 0, 1, 0.25, 0.1, 0.8):
        t = tag(k, lam)
        st = f'k{k}_lam{lam:g}'
        (LOG / 'progress.txt').open('a').write(f'start {st}\n')
        rc = run([PY, '-u', '-W', 'ignore', 'spec_run.py', '--pipeline', 'cae', '--enc', 'tf', '--q', 'tf',
                  '--k', str(k), '--lam', f'{lam:g}', '--seed', '0', '--e0', '6', '--e1', '6', '--e2', '12',
                  '--e3', '5', '--head', 'mog', '--mix', '4', '--rank', '8', '--enc-out', 'bn', '--stable',
                  '--dropout', '0.1', '--wd', '0.01', '--sel', 'sep'] + (['--jcap', '5'] if lam > 0 else []),
                 f'{st}.log')
        if rc or not (RES / f'{t}.json').exists():
            (LOG / 'progress.txt').open('a').write(f'FAILED train {st} rc {rc}\n')
            continue
        for keep in ('last', 'best'):
            run([PY, '-u', '-W', 'ignore', 'finetune_q.py', '--src', str(RES / f'{t}.json'), '--ckpt', CK,
                 '--epochs', '10', '--keep', keep], f'{st}_ft.log')
        (LOG / 'progress.txt').open('a').write(f'done {st}\n')
for store, out in ((CK, 'calib_reggrid.json'), (CK_FT, 'calib_ftgrid.json')):
    subprocess.call(['py', 'calib.py', '--stores', store, '--out', f'results/calib/{out}'], cwd=HERE, env=env,
                    stdout=open(LOG / 'calib.log', 'a'), stderr=subprocess.STDOUT)
(LOG / 'DONE.txt').write_text('done\n')
