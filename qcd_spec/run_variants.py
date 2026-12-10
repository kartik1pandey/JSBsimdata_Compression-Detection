"""Fine-tune variants (2026-11-26) on the 6 finished d = 8 grid models: hinge weight beta, margin m, epochs.
All keep the last epoch (no validation selection). Sources are only read. Skips finished runs.
    ..\\..\\.venv\\Scripts\\python.exe run_variants.py    (detached via run_variants.cmd)"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_RES, SRC_CK = HERE / 'results' / 'reg_grid', r'C:\Users\karti\IISc_data\qcd_spec_ckpt_reggrid'
env = dict(os.environ, PYTHONUTF8='1', QCD_RES_FT=str(HERE / 'results' / 'ft_var'),
           QCD_CKPT_FT=r'C:\Users\karti\IISc_data\qcd_spec_ckpt_ftvar', QCD_DATA=r'C:\Users\karti\IISc_data\qcd_pure')
LOG = HERE / 'results' / 'ft_var' / 'logs'
LOG.mkdir(parents=True, exist_ok=True)
VARIANTS = [('0.3', '0.5', '10'), ('3', '0.5', '10'), ('1', '1', '10'), ('1', '0.25', '10'), ('1', '0.5', '20')]
for b, m, e in VARIANTS:
    for lam in ('0', '0.1', '0.25', '0.5', '0.8', '1'):
        t = f'cae_etf_qtf_k8_lam{lam}_s0_hmog4r8_obn' + ('_jc5' if lam != '0' else '') + '_st_do0.1_wd0.01_sep2'
        with open(LOG / f'b{b}_m{m}_e{e}.log', 'a') as fh:
            subprocess.call([sys.executable, '-u', '-W', 'ignore', 'finetune_q.py', '--src', str(SRC_RES / f'{t}.json'),
                             '--ckpt', SRC_CK, '--beta', b, '--margin', m, '--epochs', e, '--keep', 'last'],
                            cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
        (LOG / 'progress.txt').open('a').write(f'done b{b} m{m} e{e} lam{lam}\n')
(LOG / 'DONE.txt').write_text('done\n')
