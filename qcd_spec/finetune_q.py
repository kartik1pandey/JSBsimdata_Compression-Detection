"""Fine-tune the predictors q0, q1 of a trained model with the encoder f and decoder g FROZEN (2026-11-22,
supervisor's suggestion). The source model is only read; results go to separate folders.

Loss per minibatch (B normal + B abnormal TRAIN flights, codes from the frozen encoder in eval mode):
    L = (L0 + L1) / (k T)                                        density fit, as in S1 / S3 (keeps q0, q1 densities)
      + beta * [ mean_j relu(m + sbar_j) over D0  +  mean_j relu(m - sbar_j) over D1 ]
    sbar_j = mean_{t > t0} s_t,  s_t = log q1(z_t) - log q0(z_t)
The second term asks E0(s) < -m on every normal flight and E1(s) > +m on every abnormal flight; here q0 and q1
both see both classes (a declared change: in the spec q0 sees only D0 and q1 only D1).
Epoch kept: best min(-E0s_val, E1s_val) on the validation flights (epoch -1 = the source model unchanged).

    python finetune_q.py --src <results json> --ckpt <dir with the source .pt> [--beta 1 --margin 0.5 --epochs 10]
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

OUT_CK = Path(os.environ.get('QCD_CKPT_FT', r'C:\Users\karti\IISc_data\qcd_spec_ckpt_ft'))
OUT_RES = Path(os.environ.get('QCD_RES_FT', str(Path(__file__).resolve().parent / 'results' / 'ft')))


@torch.no_grad()
def codes(P, role, bs=20):
    x = S.mm(role)
    return torch.cat([P.f(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(S.DEV))
                      for i in range(0, len(x), bs)])


@torch.no_grad()
def val_stats(P, Z):
    for q in (P.q0, P.q1):
        q.eval()
    o = {}
    for key, z in (('n', Z['val_normal']), ('a', Z['val_abnormal']), ('tn', Z['tr_n_sub']), ('ta', Z['tr_a_sub'])):
        l0 = torch.cat([P.q0(z[i:i + 20]) for i in range(0, len(z), 20)])
        l1 = torch.cat([P.q1(z[i:i + 20]) for i in range(0, len(z), 20)])
        s = (l1 - l0)[:, S.T0:]
        o[f'E_s_{key}'] = float(s.mean())
        o[f'frac_flights_wrong_{key}'] = float(((s.mean(1) > 0) if key in ('n', 'tn') else (s.mean(1) < 0))
                                               .float().mean())
        n = P.k * (z.shape[1] - 1)
        o[f'NLL_{key}'] = float(-(l0 if key in ('n', 'tn') else l1).sum(1).mean() / n)
    for q in (P.q0, P.q1):
        q.train()
    o['crit'] = min(-o['E_s_n'], o['E_s_a'])               # larger is better; > 0 means both signs right on val
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='results JSON of the source run (args are read from it)')
    ap.add_argument('--ckpt', required=True, help='folder with <tag>.pt of the source run')
    ap.add_argument('--beta', type=float, default=1.0)
    ap.add_argument('--margin', type=float, default=0.5)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--keep', default='best', choices=('best', 'last'), help='epoch kept: best val crit, or the last')
    b = ap.parse_args()
    src = json.loads(Path(b.src).read_text())
    a = argparse.Namespace(**src['args'])
    M.DROPOUT = getattr(a, 'dropout', 0.0)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tag = f"{src['tag']}_ft_b{b.beta:g}_m{b.margin:g}_e{b.epochs}" + ('_last' if b.keep == 'last' else '')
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
    for m_ in (P.f, P.g):                                   # frozen: eval mode (BatchNorm stats fixed, no dropout)
        m_.eval()
        m_.requires_grad_(False)
    s2 = S.sigma2_x()
    t_start = time.time()
    Z = {r: codes(P, r) for r in ('train_normal', 'train_abnormal', 'val_normal', 'val_abnormal')}
    Z['tr_n_sub'], Z['tr_a_sub'] = Z['train_normal'][:140], Z['train_abnormal'][:140]
    opt = (torch.optim.AdamW if getattr(a, 'wd', 0) > 0 else torch.optim.Adam)(
        list(P.q0.parameters()) + list(P.q1.parameters()), b.lr, **({'weight_decay': a.wd} if getattr(a, 'wd', 0) > 0 else {}))
    it = len(Z['train_normal']) // S.B
    n_tot, k_it = b.epochs * it, 0
    log = [dict(epoch=-1, **val_stats(P, Z))]
    live = OUT_RES / 'live' / f'{tag}.jsonl'
    live.write_text(json.dumps(dict(stage='args', src_tag=src['tag'], **vars(b))) + '\n' + json.dumps(log[0]) + '\n')
    print(-1, {k: round(v, 3) for k, v in log[0].items()}, flush=True)
    best = [log[0]['crit'], -1, {n: {k: v.clone() for k, v in getattr(P, n).state_dict().items()} for n in ('q0', 'q1')}]
    for ep in range(b.epochs):
        rec = dict(nll=[], hinge0=[], hinge1=[], loss=[])
        for _ in range(it):
            for gr in opt.param_groups:
                gr['lr'] = b.lr * 0.5 * (1 + math.cos(math.pi * k_it / n_tot))
            k_it += 1
            z0 = Z['train_normal'][np.sort(rng.choice(len(Z['train_normal']), S.B, replace=False))]
            z1 = Z['train_abnormal'][np.sort(rng.choice(len(Z['train_abnormal']), S.B, replace=False))]
            l0n, l1n, l0a, l1a = P.q0(z0), P.q1(z0), P.q0(z1), P.q1(z1)
            n = P.k * (z0.shape[1] - 1)
            nll = (-l0n.sum(1).mean() - l1a.sum(1).mean()) / n
            h0 = torch.relu(b.margin + (l1n - l0n)[:, S.T0:].mean(1)).mean()
            h1 = torch.relu(b.margin - (l1a - l0a)[:, S.T0:].mean(1)).mean()
            loss = nll + b.beta * (h0 + h1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(P.q0.parameters()) + list(P.q1.parameters()), 1.0)
            opt.step()
            for k_, v in (('nll', nll), ('hinge0', h0), ('hinge1', h1), ('loss', loss)):
                rec[k_].append(float(v))
        row = dict(epoch=ep, t=round(time.time() - t_start, 1), **{k_: float(np.mean(v)) for k_, v in rec.items()},
                   **val_stats(P, Z))
        log.append(row)
        with open(live, 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(ep, {k_: round(v, 3) for k_, v in row.items()}, flush=True)
        if row['crit'] > best[0] or b.keep == 'last':
            best = [row['crit'], ep, {n: {k: v.clone() for k, v in getattr(P, n).state_dict().items()}
                                      for n in ('q0', 'q1')}]
    for n in ('q0', 'q1'):
        getattr(P, n).load_state_dict(best[2][n])
    kept = dict(epoch=best[1], crit=best[0], crit_restored=val_stats(P, Z)['crit'])
    print('kept', kept, flush=True)
    for m_ in (P.q0, P.q1, P.f, P.g):
        m_.eval()
    m, llr, stop = S.evaluate(P, s2)
    m.update(tag=tag, src=src['tag'], ft=vars(b), kept=kept, log=log, train_s=time.time() - t_start)
    torch.save({n: getattr(P, n).state_dict() for n in ('q0', 'q1', 'f', 'g')}, OUT_CK / f'{tag}.pt')
    np.savez_compressed(OUT_CK / f'{tag}_llr.npz', **llr, stop=stop)
    (OUT_RES / f'{tag}.json').write_text(json.dumps(m, indent=1, default=float))
    print('RESULT', tag, 'E0s val', m['val']['E0s'], 'E1s val', m['val']['E1s'], 'DR', m['detect']['DR'],
          'FA_test', m['FA_test_normal'], flush=True)


if __name__ == '__main__':
    main()
