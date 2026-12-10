"""q fine-tune, version 2 (2026-12-08). Same as finetune_q.py (encoder f and decoder g FROZEN, q0 / q1 trained on
NLL + beta * per-flight mean-score hinges), plus three opt-in changes. finetune_q.py is unchanged, so every earlier
result stays reproducible.

  --keep valdr   epoch kept = best validation detection rate: h calibrated on val_normal (same rule as the tables,
                 alpha = 0.05), detection on val_change. Validation only; the test flights are never looked at.
                 (finetune_q.py's 'best' rule min(-E0s, E1s) is capped by the margin m, so it kept the untouched
                 source model in most runs.)
  --peak bp      extra hinge on NORMAL flights: bp * relu(m + max_t mean(s over a window of --win steps)). The CUSUM
                 threshold h is set by normal flights with long runs of positive s; the mean hinge does not see them.
  --hard         draw normal training flights with probability rising with their current CUSUM peak (recomputed each
                 epoch from the frozen codes). Data are only re-weighted, never changed.

    python finetune_q2.py --src <results json> --ckpt <dir with the source .pt> --keep valdr [--peak 1 --win 200 --hard]
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

import models as M
import spec_run as S

OUT_CK = Path(os.environ.get('QCD_CKPT_FT', r'C:\Users\karti\IISc_data\qcd_spec_ckpt_ft2'))
OUT_RES = Path(os.environ.get('QCD_RES_FT', str(Path(__file__).resolve().parent / 'results' / 'ft2')))


@torch.no_grad()
def codes(P, role, bs=20):
    x = S.mm(role)
    return torch.cat([P.f(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(S.DEV))
                      for i in range(0, len(x), bs)])


@torch.no_grad()
def llr(P, z, bs=20):
    l0 = torch.cat([P.q0(z[i:i + bs]) for i in range(0, len(z), bs)])
    l1 = torch.cat([P.q1(z[i:i + bs]) for i in range(0, len(z), bs)])
    return l0, l1


@torch.no_grad()
def val_stats(P, Z, nu_v):
    for q in (P.q0, P.q1):
        q.eval()
    o = {}
    for key, z in (('n', Z['val_normal']), ('a', Z['val_abnormal']), ('tn', Z['tr_n_sub']), ('ta', Z['tr_a_sub'])):
        l0, l1 = llr(P, z)
        s = (l1 - l0)[:, S.T0:]
        o[f'E_s_{key}'] = float(s.mean())
        o[f'frac_flights_wrong_{key}'] = float(((s.mean(1) > 0) if key in ('n', 'tn') else (s.mean(1) < 0))
                                               .float().mean())
        n = P.k * (z.shape[1] - 1)
        o[f'NLL_{key}'] = float(-(l0 if key in ('n', 'tn') else l1).sum(1).mean() / n)
    sn = (lambda a: (a[1] - a[0]).cpu().numpy())(llr(P, Z['val_normal']))
    sc = (lambda a: (a[1] - a[0]).cpu().numpy())(llr(P, Z['val_change']))
    h, _ = S.calibrate(sn)
    d, _ = S.detect(sc, h, nu_v)
    o.update(val_h=h, val_DR=d['DR'], val_delay=d['ADD_median_s'], val_FApre=d['FA_pre'])
    for q in (P.q0, P.q1):
        q.train()
    o['crit'] = min(-o['E_s_n'], o['E_s_a'])
    return o


@torch.no_grad()
def train_normal_peaks(P, z):
    for q in (P.q0, P.q1):
        q.eval()
    l0, l1 = llr(P, z)
    for q in (P.q0, P.q1):
        q.train()
    return S.cusum((l1 - l0).cpu().numpy()).max(1)


def window_max(s, w):
    """max over t of the mean of s over w consecutive steps, per flight (differentiable through max)."""
    c = torch.nn.functional.pad(torch.cumsum(s, 1), (1, 0))
    return ((c[:, w:] - c[:, :-w]) / w).max(1).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--beta', type=float, default=1.0)
    ap.add_argument('--margin', type=float, default=0.5)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--keep', default='valdr', choices=('best', 'last', 'valdr'))
    ap.add_argument('--peak', type=float, default=0.0, help='weight of the normal-flight window-max hinge')
    ap.add_argument('--win', type=int, default=200, help='window (steps, 4 Hz) of the window-max hinge')
    ap.add_argument('--hard', action='store_true', help='peak-weighted sampling of normal training flights')
    ap.add_argument('--seed', type=int, default=None, help='fine-tune seed (default: the source run seed)')
    b = ap.parse_args()
    src = json.loads(Path(b.src).read_text())
    a = argparse.Namespace(**src['args'])
    M.DROPOUT = getattr(a, 'dropout', 0.0)
    seed = a.seed if b.seed is None else b.seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tag = (f"{src['tag']}_ft2_b{b.beta:g}_m{b.margin:g}_e{b.epochs}_k{b.keep}"
           + (f'_p{b.peak:g}w{b.win}' if b.peak > 0 else '') + ('_hard' if b.hard else '')
           + (f'_fs{b.seed}' if b.seed is not None else ''))
    OUT_CK.mkdir(parents=True, exist_ok=True)
    (OUT_RES / 'live').mkdir(parents=True, exist_ok=True)
    if (OUT_RES / f'{tag}.json').exists():
        print('skip', tag)
        return
    D = S.mm('train_normal').shape[-1]
    P = S.Pipe(a, D)
    sd = torch.load(Path(b.ckpt) / f"{src['tag']}.pt", map_location=S.DEV)
    for n in ('f', 'g', 'q0', 'q1'):
        getattr(P, n).load_state_dict(sd[n])
    for m_ in (P.f, P.g):
        m_.eval()
        m_.requires_grad_(False)
    s2 = S.sigma2_x()
    t_start = time.time()
    Z = {r: codes(P, r) for r in ('train_normal', 'train_abnormal', 'val_normal', 'val_abnormal', 'val_change')}
    Z['tr_n_sub'], Z['tr_a_sub'] = Z['train_normal'][:140], Z['train_abnormal'][:140]
    nu_v = S.meta('val_change')['change_point'].astype(int)
    params = list(P.q0.parameters()) + list(P.q1.parameters())
    opt = (torch.optim.AdamW if getattr(a, 'wd', 0) > 0 else torch.optim.Adam)(
        params, b.lr, **({'weight_decay': a.wd} if getattr(a, 'wd', 0) > 0 else {}))
    nN = len(Z['train_normal'])
    it = nN // S.B
    n_tot, k_it = b.epochs * it, 0
    log = [dict(epoch=-1, **val_stats(P, Z, nu_v))]
    live = OUT_RES / 'live' / f'{tag}.jsonl'
    live.write_text(json.dumps(dict(stage='args', src_tag=src['tag'], **vars(b))) + '\n' + json.dumps(log[0]) + '\n')
    print(-1, {k: round(v, 3) for k, v in log[0].items() if v is not None}, flush=True)
    score = (lambda r: r['val_DR']) if b.keep == 'valdr' else (lambda r: r['crit'])
    snap = lambda: {n: {k: v.clone() for k, v in getattr(P, n).state_dict().items()} for n in ('q0', 'q1')}
    best = [score(log[0]), -1, snap()]
    for ep in range(b.epochs):
        pw = None
        if b.hard:
            pk = train_normal_peaks(P, Z['train_normal'])
            r = np.argsort(np.argsort(pk)) + 1.0                     # rank 1 .. N
            pw = r / r.sum()
        rec = dict(nll=[], hinge0=[], hinge1=[], peak=[], loss=[])
        for _ in range(it):
            for gr in opt.param_groups:
                gr['lr'] = b.lr * 0.5 * (1 + math.cos(math.pi * k_it / n_tot))
            k_it += 1
            z0 = Z['train_normal'][np.sort(rng.choice(nN, S.B, replace=False, p=pw))]
            z1 = Z['train_abnormal'][np.sort(rng.choice(len(Z['train_abnormal']), S.B, replace=False))]
            l0n, l1n, l0a, l1a = P.q0(z0), P.q1(z0), P.q0(z1), P.q1(z1)
            n = P.k * (z0.shape[1] - 1)
            nll = (-l0n.sum(1).mean() - l1a.sum(1).mean()) / n
            sn = (l1n - l0n)[:, S.T0:]
            h0 = torch.relu(b.margin + sn.mean(1)).mean()
            h1 = torch.relu(b.margin - (l1a - l0a)[:, S.T0:].mean(1)).mean()
            pk_ = torch.relu(b.margin + window_max(sn, b.win)).mean() if b.peak > 0 else torch.zeros((), device=sn.device)
            loss = nll + b.beta * (h0 + h1) + b.peak * pk_
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for k_, v in (('nll', nll), ('hinge0', h0), ('hinge1', h1), ('peak', pk_), ('loss', loss)):
                rec[k_].append(float(v))
        row = dict(epoch=ep, t=round(time.time() - t_start, 1), **{k_: float(np.mean(v)) for k_, v in rec.items()},
                   **val_stats(P, Z, nu_v))
        log.append(row)
        with open(live, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(ep, {k_: round(v, 3) for k_, v in row.items() if v is not None}, flush=True)
        if b.keep == 'last' or score(row) > best[0]:
            best = [score(row), ep, snap()]
    for n in ('q0', 'q1'):
        getattr(P, n).load_state_dict(best[2][n])
    kept = dict(epoch=best[1], score=best[0], rule=b.keep, restored=score(val_stats(P, Z, nu_v)))
    print('kept', kept, flush=True)
    for m_ in (P.q0, P.q1, P.f, P.g):
        m_.eval()
    m, llr_, stop = S.evaluate(P, s2)
    m.update(tag=tag, src=src['tag'], ft=vars(b), kept=kept, log=log, train_s=time.time() - t_start)
    torch.save({n: getattr(P, n).state_dict() for n in ('q0', 'q1', 'f', 'g')}, OUT_CK / f'{tag}.pt')
    np.savez_compressed(OUT_CK / f'{tag}_llr.npz', **llr_, stop=stop)
    (OUT_RES / f'{tag}.json').write_text(json.dumps(m, indent=1, default=float))
    print('RESULT', tag, 'valDR', kept['score'] if b.keep == 'valdr' else None, 'DR', m['detect']['DR'],
          'FA_test', m['FA_test_normal'], flush=True)


if __name__ == '__main__':
    main()
