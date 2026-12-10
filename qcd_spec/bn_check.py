"""Diagnosis (2026-11-26): does BatchNorm in the encoder output leak the class during training?
Training encodes normal and abnormal batches SEPARATELY, so in train mode each batch is normalised with its own
class's statistics; evaluation uses the running (mixed) statistics. Mean s_t (t > t0) on validation flights in:
  eval        f in eval mode (running statistics) = what calibration / Algorithm 1 see
  train-sep   only the BatchNorm layers in train mode, batches of 8 from ONE class (as in training)
  train-mix   only the BatchNorm layers in train mode, 8 normal + 8 abnormal in one batch
q0, q1 in eval mode throughout; no weights or running statistics are changed (copies, no_grad).
    python bn_check.py <results json> <ckpt dir>"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

import models as M
import spec_run as S

src = json.loads(Path(sys.argv[1]).read_text())
a = argparse.Namespace(**src['args'])
M.DROPOUT = getattr(a, 'dropout', 0.0)
P = S.Pipe(a, S.mm('train_normal').shape[-1])
sd = torch.load(Path(sys.argv[2]) / f"{src['tag']}.pt", map_location=S.DEV)
for n in ('f', 'g', 'q0', 'q1'):
    getattr(P, n).load_state_dict(sd[n])
    getattr(P, n).eval()
X = {r: torch.from_numpy(np.ascontiguousarray(S.mm(r)[:136])).to(S.DEV) for r in ('val_normal', 'val_abnormal')}


def s_of(z):
    return float((P.q1(z) - P.q0(z))[:, S.T0:].mean())


def bn_train(f):
    g = copy.deepcopy(f)
    g.eval()
    for m in g.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train()
    return g


with torch.no_grad():
    out = {}
    for role in X:
        out[f'eval {role}'] = np.mean([s_of(P.f(X[role][i:i + 8])) for i in range(0, 136, 8)])
        out[f'train-sep {role}'] = np.mean([s_of(bn_train(P.f)(X[role][i:i + 8])) for i in range(0, 136, 8)])
    sn, sa = [], []
    for i in range(0, 136, 8):
        z = bn_train(P.f)(torch.cat([X['val_normal'][i:i + 8], X['val_abnormal'][i:i + 8]]))
        sn.append(s_of(z[:8]))
        sa.append(s_of(z[8:]))
    out['train-mix val_normal'], out['train-mix val_abnormal'] = np.mean(sn), np.mean(sa)
print(src['tag'])
for k, v in out.items():
    print(f'{k:28s} mean s = {v:+.3f}')
