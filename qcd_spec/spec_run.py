"""One experiment of the task-aware-compression spec (task_aware_compression.pdf), end to end:
train -> calibrate h on val_normal -> verify FA on test_normal -> detect on test_change -> metrics.

    python spec_run.py --pipeline raw --q tf --seed 0
    python spec_run.py --pipeline cae --enc tf --q tf --k 8 --lam 0.5 --seed 0

Pipelines (slide 2): raw (q0, q1 on x), cae with lambda = 0 (unaware) or lambda > 0 (task-aware).
Objective (slide 15), encoder f only:  L = (1 - lam) D + lam T + eta H,  eta = 0.1
    D = L_rec / sigma_X^2,  L_rec = 1/2 sum_c (1/n_c) sum_i ||X - g(f(X))||^2 / (D T)   (both classes)
    T = -log max(J_ema, eps) with the gradient through J_t only:  dT = -dJ_t / J_ema   (slide 19)
    J = 1/(n1 (T - t0)) sum_{j, t > t0} [log q1(z_t; sg th1) - log q0(z_t; sg th0)]     on D1 only
    H = (L0 + L1) / (k T),  L0, L1 = per-trajectory NLL totals of q0 on D0, q1 on D1
  decoder g: min D;  q0: min L0 on D0 only;  q1: min L1 on D1 only (z detached: pure MLE).
Schedule (slide 19): stage 0 lam = eta = 0 (min D) | stage 1 f frozen, fit q0, q1, check J > 0 |
  stage 2 lam ramps 0 -> target over N_WARM epochs; per iteration N_INNER steps on (q0, q1), 1 step on (f, g) |
  stage 3 (added here, same for every lambda): f frozen, refit q0, q1 so the densities match the final code.
Calibration (slides 20-21): M_i = max_t W_t on val_normal, h = M_(r), r = ceil((N + 1)(1 - alpha)).
Scoring (slide 24): T < nu false alarm, nu <= T detection (delay T - nu), no alarm = miss; mean and median.
LLR index offset: s[j] scores the sample j + 1, so the stopping time is j + 1.
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from models import Encoder, make_decoder, make_q

DATA = Path(os.environ.get('QCD_DATA', r'C:\Users\karti\IISc_data\qcd_pure'))
CKPT = Path(os.environ.get('QCD_CKPT', r'C:\Users\karti\IISc_data\qcd_spec_ckpt'))
RES = Path(os.environ.get('QCD_RES', str(Path(__file__).resolve().parent / 'results')))
DEV = 'cuda'
T0, ALPHA, ETA, EPS, HZ = 40, 0.05, 0.1, 1e-3, 4
B = 8                                   # trajectories per class per minibatch (both classes every batch)
N_INNER, N_WARM, EMA_BETA = 3, 5, 0.1
TRACE = {}                              # per-iteration loss traces, saved to <RES>/live/<tag>_trace.npz


def mm(role):
    return np.load(DATA / f'{role}_x.npy', mmap_mode='r')


def meta(role):
    return dict(np.load(DATA / f'{role}_meta.npz'))


def batch(x, rng, n=None):
    idx = np.sort(rng.choice(len(x), n or B, replace=False))
    return torch.from_numpy(np.ascontiguousarray(x[idx])).to(DEV)


def sigma2_x():
    p = DATA / 'sigma2_x.json'
    if p.exists():
        return json.loads(p.read_text())['sigma2_x']
    s1 = s2 = 0.
    n = 0
    for r in ('train_normal', 'train_abnormal'):
        x = mm(r)
        for i in range(0, len(x), 40):
            v = np.asarray(x[i:i + 40], dtype=np.float64).reshape(-1, x.shape[-1])
            s1, s2, n = s1 + v.sum(0), s2 + (v ** 2).sum(0), n + len(v)
    var = float((s2 / n - (s1 / n) ** 2).mean())
    p.write_text(json.dumps(dict(sigma2_x=var, rule='mean over channels of the variance of X about its mean, '
                                                 'train_normal + train_abnormal')))
    return var


class Pipe:
    def __init__(self, a, D):
        self.a, self.raw = a, a.pipeline == 'raw'
        self.k = D if self.raw else a.k
        g = lambda n, v: getattr(a, n, v)                     # older result files lack the newer options
        if not self.raw:
            self.f = Encoder(a.enc, D, a.k, g('d', 64), g('enc_out', 'ln')).to(DEV)
            self.g = make_decoder(g('dec', 'conv'), D, a.k).to(DEV)
            self.opt_fg = OPT(list(self.f.parameters()) + list(self.g.parameters()), a)
        self.q0, self.q1 = (make_q(g('head', 'gauss'), a.q, self.k, g('d', 64), g('mix', 4), g('rank', 8)).to(DEV)
                            for _ in range(2))
        self.opt_q = OPT(list(self.q0.parameters()) + list(self.q1.parameters()), a)

    def enc(self, x):
        return x if self.raw else self.f(x)

    def enc2(self, x0, x1):
        """--bnmix (2026-11-26): encode both classes in ONE batch, so BatchNorm batch statistics do not depend on
        the class (with separate batches the encoder can tell the class from the batch statistics, a shortcut
        that disappears at evaluation, where the running statistics are used)."""
        if self.raw or not getattr(self.a, 'bnmix', False):
            return self.enc(x0), self.enc(x1)
        z = self.f(torch.cat([x0, x1]))
        return z[:len(x0)], z[len(x0):]

    @torch.no_grad()
    def set_floor(self, x0, x1):
        """sigma_min = 1e-2 x per-dimension latent std (raw: std of x), on a fresh two-class batch."""
        z = torch.cat(self.enc2(x0, x1)).reshape(-1, self.k)
        s = 1e-2 * z.std(0).clamp_min(1e-3)
        self.q0.sig_min.copy_(s)
        self.q1.sig_min.copy_(s)

    def q_step(self, x0, x1):
        with torch.no_grad():
            z0, z1 = self.enc2(x0, x1)
        n = self.k * (z0.shape[1] - 1)
        l0 = -self.q0(z0).sum(1).mean() / n                  # = L0 / (k T): same minimiser, O(1) scale
        l1 = -self.q1(z1).sum(1).mean() / n
        self.opt_q.zero_grad()
        (l0 + l1).backward()
        gn = torch.nn.utils.clip_grad_norm_(list(self.q0.parameters()) + list(self.q1.parameters()), 1.0)
        self.opt_q.step()
        return float(l0), float(l1), float(gn)


def OPT(params, a):
    """Adam (spec); --wd > 0: AdamW with decoupled weight decay (2026-11-22)."""
    wd = getattr(a, 'wd', 0.0)
    return torch.optim.AdamW(params, a.lr, weight_decay=wd) if wd > 0 else torch.optim.Adam(params, a.lr)


def dbar(xh, x, s2):
    return ((xh - x) ** 2).mean() / s2


def train(a, P, s2, log):
    rng = np.random.default_rng(a.seed)
    x0, x1 = mm('train_normal'), mm('train_abnormal')
    it = len(x0) // B
    t_start = time.time()

    live = RES / 'live' / f'{a.tag}.jsonl'                   # one JSON line per epoch, readable while training
    live.parent.mkdir(parents=True, exist_ok=True)
    live.write_text(json.dumps(dict(stage='args', **vars(a))) + '\n')

    def ep_log(stage, ep, **kw):
        kw.update(val_losses(P, s2, kw.get('lam', a.lam if stage == 's3' else 0.0)))
        row = dict(stage=stage, epoch=ep, t=round(time.time() - t_start, 1), **kw)
        log.append(row)
        with open(live, 'a') as fh:
            fh.write(json.dumps(row, default=float) + '\n')
        print(stage, ep, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in kw.items()}, flush=True)

    if not P.raw:                                             # stage 0: warm-start the code, min D
        for ep in range(a.e0):
            ds, gs = [], []
            for _ in range(it):
                b0, b1 = batch(x0, rng), batch(x1, rng)
                z0_, z1_ = P.enc2(b0, b1)
                d = 0.5 * (dbar(P.g(z0_), b0, s2) + dbar(P.g(z1_), b1, s2))
                P.opt_fg.zero_grad()
                d.backward()
                gn = torch.nn.utils.clip_grad_norm_(list(P.f.parameters()) + list(P.g.parameters()), 1.0)
                P.opt_fg.step()
                ds.append(float(d))
                gs.append(float(gn))
                TRACE.setdefault('s0_D', []).append(float(d))
            ep_log('s0', ep, D=float(np.mean(ds)), loss=float(np.mean(ds)), gn_fg=float(np.mean(gs)), lr_fg=a.lr)

    def fit_q(stage, epochs, decay=False, lr0=None, keep=None):
        """decay: cosine learning-rate decay to 0 over the stage (the FINAL density fit of every pipeline),
        so q0 and q1 settle instead of bouncing at a constant step size (the LLR is their difference)."""
        n_tot, k_it = epochs * it, 0
        for ep in range(epochs):
            P.set_floor(batch(x0, rng), batch(x1, rng))
            ls = []
            for _ in range(it):
                if decay:
                    for gr in P.opt_q.param_groups:
                        gr['lr'] = (lr0 or a.lr) * 0.5 * (1 + math.cos(math.pi * k_it / n_tot))
                    k_it += 1
                ls.append(P.q_step(batch(x0, rng), batch(x1, rng)))
                TRACE.setdefault(f'{stage}_L0', []).append(ls[-1][0])
                TRACE.setdefault(f'{stage}_L1', []).append(ls[-1][1])
            l0m, l1m = float(np.mean([v[0] for v in ls])), float(np.mean([v[1] for v in ls]))
            ep_log(stage, ep, L0=l0m, L1=l1m, Hq=l0m + l1m,
                   gn_q=float(np.mean([v[2] for v in ls])), lr_q=P.opt_q.param_groups[0]['lr'], **monitor(P))
            if keep is not None:                              # --sel sep in S3: same validation criterion
                crit = -min(log[-1]['val_J'], log[-1]['val_J0'])
                if crit < keep[0]:
                    keep[:] = [crit, ep, {n: {k: v.detach().clone() for k, v in getattr(P, n).state_dict().items()}
                                          for n in ('f', 'g', 'q0', 'q1')}]  # f too: BatchNorm statistics move in S3

    fit_q('s1', a.e1, decay=P.raw)                           # stage 1 (raw: the whole training)
    if P.raw:
        return
    j_ema = j0_ema = None
    st = getattr(a, 'stable', False)
    pl = getattr(a, 'plateau', 0)                             # --plateau P (2026-12-16): train S2 until the loss settles
    pl_best, pl_wait, pl_cuts, pl_scale = None, 0, 0, 1.0     # constant lr; val_loss (full lambda) not better by tol
    a.e2_run = a.e2                                           # for P epochs -> lr x0.3; after 3 cuts + plateau -> stop
    tr_min = getattr(a, 'trend_min', 0)                       # --trend-min N (2026-12-18): constant lr, at least N S2
    t_s2 = time.time()                                        # epochs, then stop when the W-epoch linear trend of the
                                                              # train loss AND the val loss is no longer falling
    n2, k2, best = a.e2 * it, 0, None
    al = getattr(a, 'alpha', 1.0)                             # two-timescale S2: lr(q) / lr(f,g) = alpha
    c_fg, c_q = (1.0 / al, 1.0) if getattr(a, 'alpha_on', 'q') == 'f' else (1.0, al)
    if getattr(a, 'lr_fg2', None) is not None:                # absolute S2 learning rates (2026-12-15)
        c_fg = a.lr_fg2 / a.lr
    if getattr(a, 'lr_q2', None) is not None:
        c_q = a.lr_q2 / a.lr
    for opt, c in ((P.opt_fg, c_fg), (P.opt_q, c_q)):
        for gr in opt.param_groups:
            gr['lr'] = a.lr * c
    for ep in range(a.e2):                                    # stage 2: alternate
        lam = a.lam * min(1.0, (ep + 1) / N_WARM)
        P.set_floor(batch(x0, rng), batch(x1, rng))
        rec = dict(D=[], T=[], H=[], J=[], Jraw=[], J1=[], J0=[], loss=[], L0=[], L1=[], gn_fg=[], gn_q=[])
        for _ in range(it):
            if st and not pl and not tr_min:                  # --stable: cosine decay a.lr -> 0.05 a.lr over S2
                f_lr = a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * k2 / n2)))
                for opt, c in ((P.opt_fg, c_fg), (P.opt_q, c_q)):
                    for gr in opt.param_groups:
                        gr['lr'] = f_lr * c
                k2 += 1
            for _ in range(N_INNER):
                l0v, l1v, gq = P.q_step(batch(x0, rng), batch(x1, rng))
                rec['gn_q'].append(gq)
                rec['L0'].append(l0v)
                rec['L1'].append(l1v)
            b0, b1 = batch(x0, rng), batch(x1, rng)
            for q in (P.q0, P.q1):
                q.requires_grad_(False)                       # stop-gradient on theta0, theta1 (slide 14)
            z0, z1 = P.enc2(b0, b1)
            d = 0.5 * (dbar(P.g(z0), b0, s2) + dbar(P.g(z1), b1, s2))
            d_dec = 0.5 * (dbar(P.g(z0.detach()), b0, s2) + dbar(P.g(z1.detach()), b1, s2))
            lq0n, lq1a = P.q0(z0), P.q1(z1)
            n = P.k * (z0.shape[1] - 1)
            H = (-lq0n.sum(1).mean() - lq1a.sum(1).mean()) / n
            loss = (1 - lam) * d + ETA * H + lam * d_dec       # decoder always gets the full grad of D
            if a.lam > 0:
                sj = (lq1a - P.q0(z1))[:, T0:]                 # per-step drift on D1, t > t0

                def jmean(x):                                  # per-flight soft cap c tanh(J_j / c), J_j = mean
                    if getattr(a, 'jcap', 0) > 0:              # drift of flight j (2026-11-20)
                        return (a.jcap * torch.tanh(x.mean(1) / a.jcap)).mean()
                    return x.mean()
                J = jmean(sj)
                if getattr(a, 'jcap', 0) > 0:
                    rec['Jraw'].append(float(sj.mean()))
                if getattr(a, 'jsym', False):                  # --jsym: also the drift on D0, log q0 - log q1 > 0
                    J0 = jmean((lq0n - P.q1(z0))[:, T0:])      # (Algorithm 1 needs E_D0[s] < 0), J = (J1 + J0)/2
                    rec['J1'].append(float(J))
                    rec['J0'].append(float(J0))
                    J = 0.5 * (J + J0)
                jv = float(J)
                j_ema = jv if j_ema is None else (1 - EMA_BETA) * j_ema + EMA_BETA * jv
                Tterm = -J / max(j_ema, EPS)                   # grad of -log J with an EMA denominator
                Tval = -math.log(max(jv, EPS))
                if getattr(a, 'j0term', False):                # --j0term (supervisor, 23/11): T = L1_task + L0_task
                    J0 = jmean((lq0n - P.q1(z0))[:, T0:])      # = -log max(eps, J1) - log max(eps, J0),
                    j0v = float(J0)                            # J0 = drift log q0 - log q1 on D0 (own EMA)
                    j0_ema = j0v if j0_ema is None else (1 - EMA_BETA) * j0_ema + EMA_BETA * j0v
                    Tterm = Tterm - J0 / max(j0_ema, EPS)
                    Tval += -math.log(max(j0v, EPS))
                    rec['J1'].append(jv)
                    rec['J0'].append(j0v)
                loss = loss + lam * Tterm
                rec['J'].append(jv)
                rec['T'].append(Tval)
            # reported combined objective L = (1 - lam) D + lam T + eta H with T = -log max(J, eps) (the value,
            # not the EMA surrogate whose gradient is used above)
            rec['loss'].append((1 - lam) * float(d) + ETA * float(H)
                               + (lam * rec['T'][-1] if a.lam > 0 else 0.0))
            P.opt_fg.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(list(P.f.parameters()) + list(P.g.parameters()), 1.0)
            P.opt_fg.step()
            for q in (P.q0, P.q1):
                q.requires_grad_(True)
            rec['D'].append(float(d))
            rec['H'].append(float(H))
            rec['gn_fg'].append(float(gn))
            TRACE.setdefault('s2_D', []).append(float(d))
            TRACE.setdefault('s2_H', []).append(float(H))
            TRACE.setdefault('s2_loss', []).append(float(loss))
            if a.lam > 0:
                TRACE.setdefault('s2_J', []).append(jv)
                TRACE.setdefault('s2_J_ema', []).append(j_ema)
        ep_log('s2', ep, lam=lam, j_ema=j_ema, **{k: float(np.mean(v)) if v else None for k, v in rec.items()},
               **monitor(P), lr_fg=P.opt_fg.param_groups[0]['lr'], lr_q=P.opt_q.param_groups[0]['lr'])
        # --stable: keep the S2 epoch with the lowest validation objective at the full lambda (validation only)
        # --sel sep: keep the epoch whose WORST separation on validation is best, min(val_J, val_J0):
        # q1 > q0 on abnormal AND q0 > q1 on normal flights (Algorithm 1 needs the second)
        crit = (-min(log[-1]['val_J'], log[-1]['val_J0']) if getattr(a, 'sel', 'loss') == 'sep'
                else log[-1]['val_loss'])
        if st and ep >= N_WARM - 1 and (best is None or crit < best[0]):
            best = (crit, ep, {n: {k: v.detach().clone() for k, v in getattr(P, n).state_dict().items()}
                                              for n in ('f', 'g', 'q0', 'q1')})
        if tr_min:
            hrs = (time.time() - t_s2) / 3600
            if ep + 1 >= tr_min:
                W = a.trend_w
                tl = [r['loss'] for r in log if r.get('stage') == 's2'][-W:]
                vl = [r['val_loss'] for r in log if r.get('stage') == 's2'][-W:]
                st_t = float(np.polyfit(np.arange(W), tl, 1)[0]) * 10     # change per 10 epochs
                st_v = float(np.polyfit(np.arange(W), vl, 1)[0]) * 10
                log[-1].update(trend_train=st_t, trend_val=st_v)
                if st_t > -a.trend_tol and st_v > -a.trend_tol:
                    a.e2_run = ep + 1
                    log.append(dict(stage='s2_settled', epoch=ep, trend_train=st_t, trend_val=st_v, hours=hrs))
                    print('s2 settled at epoch', ep, 'trend train', round(st_t, 4), 'val', round(st_v, 4), flush=True)
                    break
            if a.s2_hours and hrs >= a.s2_hours:
                a.e2_run = ep + 1
                log.append(dict(stage='s2_time_limit', epoch=ep, hours=hrs))
                print('s2 time limit at epoch', ep, flush=True)
                break
        if pl and ep >= N_WARM - 1:                           # lambda at its target from here on
            v = log[-1]['val_loss']
            if pl_best is None or v < pl_best - a.pl_tol:
                pl_best, pl_wait = v, 0
            else:
                pl_wait += 1
            if pl_wait >= pl and ep + 1 >= a.e2_min:
                if pl_cuts >= a.pl_cuts:
                    a.e2_run = ep + 1
                    log.append(dict(stage='s2_settled', epoch=ep, best_val_loss=pl_best, lr_scale=pl_scale))
                    print('s2 settled at epoch', ep, flush=True)
                    break
                pl_cuts, pl_scale, pl_wait = pl_cuts + 1, pl_scale * 0.3, 0
                for opt, c in ((P.opt_fg, c_fg), (P.opt_q, c_q)):
                    for gr in opt.param_groups:
                        gr['lr'] = a.lr * c * pl_scale
                log.append(dict(stage='s2_lr_cut', epoch=ep, lr_scale=pl_scale, best_val_loss=pl_best))
                print('s2 plateau at epoch', ep, '-> lr x', round(pl_scale, 4), flush=True)
    if best is not None:
        for n, sd in best[2].items():
            getattr(P, n).load_state_dict(sd)
        vv = val_losses(P, s2, a.lam)                        # check: the restored weights give the best value
        chk = -min(vv['val_J'], vv['val_J0']) if getattr(a, 'sel', 'loss') == 'sep' else vv['val_loss']
        log.append(dict(stage='s2_best', epoch=best[1], val_loss=best[0], val_loss_restored=chk))
        print('s2 best epoch', best[1], 'val_loss', round(best[0], 4), 'restored', round(chk, 4), flush=True)
    for gr in P.opt_q.param_groups:
        gr['lr'] = a.lr * (0.3 if st else 1.0)                # --stable: gentler refit, no jump at the start of S3
    sep3 = st and best is not None and getattr(a, 'sel', 'loss') == 'sep'
    keep = [chk, -1, {n: {k: v.detach().clone() for k, v in getattr(P, n).state_dict().items()}
                      for n in ('f', 'g', 'q0', 'q1')}] if sep3 else None   # epoch -1 = state leaving S2; f, g too (BatchNorm statistics move in S3)
    fit_q('s3', a.e3, decay=True, lr0=a.lr * (0.3 if st else 1.0), keep=keep)
    if sep3:
        for n, sd in keep[2].items():
            getattr(P, n).load_state_dict(sd)
        log.append(dict(stage='s3_best', epoch=keep[1], crit=keep[0], crit_restored=-min(
            *(lambda v: (v['val_J'], v['val_J0']))(val_losses(P, s2, a.lam)))))
        print('s3 best epoch', keep[1], 'crit', round(keep[0], 4), flush=True)


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def scores(P, role, bs=10, want_d=False, s2=1.0):
    """log q0, log q1 of every next sample (N, T-1), and per-trajectory D for the set."""
    x = mm(role)
    l0, l1, dd = [], [], []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(DEV)
        z = P.enc(xb)
        l0.append(P.q0(z).cpu().numpy())
        l1.append(P.q1(z).cpu().numpy())
        if want_d and not P.raw:
            dd.append(((P.g(z) - xb) ** 2).mean((1, 2)).cpu().numpy() / s2)
    return np.concatenate(l0), np.concatenate(l1), (np.concatenate(dd) if dd else None)


@torch.no_grad()
def monitor(P, n=24):
    """Cheap per-epoch diagnostics on fixed validation subsets (slide 25)."""
    out = {}
    for role, key in (('val_normal', 'E0s'), ('val_abnormal', 'E1s')):
        x = mm(role)
        xb = torch.from_numpy(np.ascontiguousarray(x[:n])).to(DEV)
        z = P.enc(xb)
        s = (P.q1(z) - P.q0(z))[:, T0:].cpu().numpy()
        out[key] = float(s.mean())
        if role == 'val_normal':
            out['margin0'] = float(s.mean() / (s.std() + 1e-12))
            out['L0val'] = float(-P.q0(z).mean() / P.k)
    out['floor_frac'] = max(P.q0.floor_frac, P.q1.floor_frac)
    return out


@torch.no_grad()
def val_losses(P, s2, lam, bs=10):
    """Every loss term on the FULL validation sets (val_normal = D0, val_abnormal = D1), with the same definitions
    and normalisations as the training terms, so train and validation curves are directly comparable:
      val_D    reconstruction error D (both classes, MSE / sigma_X^2)            (compressed pipelines only)
      val_L0   NLL of q0 on val_normal per number per step;  val_L1  NLL of q1 on val_abnormal
      val_H    = val_L0 + val_L1 (the modellability term, slide 15)
      val_J    drift on val_abnormal, t > t0;  val_T = -log max(val_J, eps)
      val_loss = (1 - lam) val_D + lam val_T + eta val_H   (the combined objective at the current lam)
      z_std    mean per-dimension std of the code (watch for code-scale collapse with a linear encoder output)
      pi_max   largest average mixture weight of q0 (mixture head only; 1 = a single component is used)"""
    mods = [P.q0, P.q1] + ([] if P.raw else [P.f, P.g])
    for mod in mods:
        mod.eval()
    acc = dict(D=[], L0=[], L1=[], J=[], J0=[], zs=[])
    for role in ('val_normal', 'val_abnormal'):
        x = mm(role)
        for i in range(0, len(x), bs):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(DEV)
            z = P.enc(xb)
            n = P.k * (z.shape[1] - 1)
            if not P.raw:
                acc['D'].append(float(dbar(P.g(z), xb, s2)))
                acc['zs'].append(float(z.reshape(-1, P.k).std(0).mean()))
            if role == 'val_normal':
                l0 = P.q0(z)
                acc['L0'].append(float(-l0.sum(1).mean() / n))
                acc['J0'].append(float((l0 - P.q1(z))[:, T0:].mean()))     # drift on val_normal (> 0 wanted)
            else:
                l1 = P.q1(z)
                acc['L1'].append(float(-l1.sum(1).mean() / n))
                acc['J'].append(float((l1 - P.q0(z))[:, T0:].mean()))
    for mod in mods:
        mod.train()
    o = {f'val_{k}': float(np.mean(v)) for k, v in acc.items() if v and k != 'zs'}
    o['val_H'] = o['val_L0'] + o['val_L1']
    jt = 0.5 * (o['val_J'] + o['val_J0']) if getattr(P, 'jsym', False) else o['val_J']
    o['val_T'] = -math.log(max(jt, EPS))                   # --jsym: T of the symmetric J, as in training
    if getattr(P, 'j0term', False):                        # --j0term: T = -log max(eps, J1) - log max(eps, J0)
        o['val_T'] += -math.log(max(o['val_J0'], EPS))
    o['val_loss'] = (1 - lam) * o.get('val_D', 0.0) + lam * o['val_T'] + ETA * o['val_H']
    if acc['zs']:
        o['z_std'] = float(np.mean(acc['zs']))
    if getattr(P.q0, 'last_pi', None) is not None:
        o['pi_max'] = float(P.q0.last_pi.max())
    return o


def cusum(s, start=T0 + 1):
    """W_t = max(0, W_{t-1} + s_t) for t >= start (W = 0 before), per trajectory. (N, T-1)."""
    W = np.zeros_like(s)
    w = np.zeros(len(s))
    for t in range(start, s.shape[1]):
        w = np.maximum(0.0, w + s[:, t])
        W[:, t] = w
    return W


def calibrate(s_val):
    M = cusum(s_val).max(1)
    N = len(M)
    r = math.ceil((N + 1) * (1 - ALPHA))
    ok = r <= N                                    # needs N >= 1/alpha - 1 = 19 (slide 21)
    return float(np.sort(M)[min(r, N) - 1]), dict(N=N, r=r, valid=ok,
                                                  plain_quantile=float(np.quantile(M, 1 - ALPHA)))


def detect(s, h, nu):
    W = cusum(s)
    hit = W >= h
    hit[:, :T0 + 1] = False
    first = np.where(hit.any(1), hit.argmax(1), -1)
    stop = np.where(first >= 0, first + 1, -1)                 # s[j] scores sample j + 1
    fa = (stop >= 0) & (stop < nu)
    det = (stop >= 0) & (stop >= nu)
    delay = (stop[det] - nu[det]) / HZ
    return dict(DR=float(det.mean()), FA_pre=float(fa.mean()), miss=float((stop < 0).mean()),
                ADD_mean_s=float(delay.mean()) if det.any() else None,
                ADD_median_s=float(np.median(delay)) if det.any() else None, n=int(len(s))), stop


def evaluate(P, s2):
    S = {r: scores(P, r, want_d=r in ('test_normal', 'test_abnormal'), s2=s2)
         for r in ('val_normal', 'val_abnormal', 'test_normal', 'test_abnormal', 'test_change', 'val_change')}
    llr = {r: v[1] - v[0] for r, v in S.items()}
    m = {}
    # cross-entropies per step (nats/step), t > t0, on pure test data (slide 23)
    for split in ('val', 'test'):
        l0n, l1n, _ = S[f'{split}_normal']
        l0a, l1a, _ = S[f'{split}_abnormal']
        ce = dict(CE00=-l0n[:, T0:].mean(), CE01=-l1n[:, T0:].mean(), CE10=-l0a[:, T0:].mean(),
                  CE11=-l1a[:, T0:].mean())
        ce = {k: float(v) for k, v in ce.items()}
        ce['K'] = ce['CE10'] - ce['CE11']
        ce['signs_ok'] = bool(ce['CE10'] > ce['CE11'] and ce['CE01'] > ce['CE00'])
        sn = llr[f'{split}_normal'][:, T0:]
        ce['E0s'], ce['E1s'] = float(sn.mean()), float(llr[f'{split}_abnormal'][:, T0:].mean())
        ce['margin0'] = float(sn.mean() / sn.std())
        ce['J_eff'] = float(llr[f'{split}_abnormal'][:, T0:].mean() ** 2 / llr[f'{split}_abnormal'][:, T0:].var())
        m[split] = ce
    if not P.raw:
        m['D_test_normal'] = float(S['test_normal'][2].mean())
        m['D_test_abnormal'] = float(S['test_abnormal'][2].mean())
    # calibration on val_normal only, FA check on test_normal, detection on test_change
    h, cal = calibrate(llr['val_normal'])
    m['h'], m['calibration'] = h, cal
    m['FA_test_normal'] = float((cusum(llr['test_normal']).max(1) > h).mean())
    nu = meta('test_change')['change_point'].astype(int)
    m['detect'], stop = detect(llr['test_change'], h, nu)
    types = meta('test_change')['anomaly_type'].astype(str)
    per = {}
    for t in sorted(set(types)):
        w = types == t
        d, _ = detect(llr['test_change'][w], h, nu[w])
        per[t] = d
    m['detect_per_type'] = per
    # variance-normalised diagnostic (slide 22)
    sv = llr['val_normal'][:, T0:]
    mu0, sd0 = float(sv.mean()), float(sv.std())
    hv, _ = calibrate((llr['val_normal'] - mu0) / sd0)
    m['varnorm'] = dict(mu0=mu0, sd0=sd0, h=hv, FA_test_normal=float((cusum((llr['test_normal'] - mu0) / sd0)
                                                                        .max(1) > hv).mean()),
                        detect=detect((llr['test_change'] - mu0) / sd0, hv, nu)[0])
    # post-change drift curve on val_change (measurement only, slide 17)
    nv = meta('val_change')['change_point'].astype(int)
    s = llr['val_change']
    rel = np.arange(s.shape[1])[None, :] + 1 - nv[:, None]
    curve = {}
    for lo in range(-40, 440, 20):
        w = (rel >= lo) & (rel < lo + 20)
        if w.any():
            curve[lo] = float(s[w].mean())
    m['drift_curve_val_change'] = curve
    m['J_pure_val_abnormal'] = m['val']['E1s']
    return m, llr, stop


def main():
    global EPS, N_INNER, N_WARM, B
    ap = argparse.ArgumentParser()
    ap.add_argument('--pipeline', choices=('raw', 'cae'), required=True)
    ap.add_argument('--enc', default='tf')
    ap.add_argument('--q', default='tf')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--lam', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--e0', type=int, default=10)
    ap.add_argument('--e1', type=int, default=10)
    ap.add_argument('--e2', type=int, default=15)
    ap.add_argument('--e3', type=int, default=5)
    ap.add_argument('--dec', default='conv', choices=('conv', 'mlp', 'bigru'))
    ap.add_argument('--head', default='gauss', choices=('gauss', 'mog'), help='q0/q1 output head')
    ap.add_argument('--mix', type=int, default=4, help='mixture components (head mog)')
    ap.add_argument('--rank', type=int, default=8, help='low-rank covariance factor per component (head mog)')
    ap.add_argument('--enc-out', default='ln', choices=('ln', 'linear', 'bn'), help='encoder output layer')
    ap.add_argument('--jcap', type=float, default=0.0,
                    help='>0: soft cap per abnormal flight in J, mean_j c tanh(J_j / c) (0 = spec, plain mean)')
    ap.add_argument('--stable', action='store_true', help='S2 cosine lr decay, best-val S2 epoch kept, '
                    'S3 refit at 0.3 lr (2026-11-20; tag suffix _st)')
    ap.add_argument('--bnmix', action='store_true', help='encode normal + abnormal in one batch (BatchNorm '
                    'statistics class-independent; 2026-11-26; tag _bm)')
    ap.add_argument('--j0term', action='store_true', help='T = -log max(eps, J1) - log max(eps, J0) (supervisor 23/11; tag _j0)')
    ap.add_argument('--jsym', action='store_true', help='J = (J on D1 + J on D0) / 2, J on D0 = '
                    'mean(log q0 - log q1) on normal flights (2026-11-21; tag suffix _js)')
    ap.add_argument('--dropout', type=float, default=0.0, help='transformer dropout (encoder, q0, q1)')
    ap.add_argument('--wd', type=float, default=0.0, help='AdamW weight decay (0 = Adam, the spec)')
    ap.add_argument('--sel', default='loss', choices=('loss', 'sep'), help='S2 epoch kept with --stable: lowest '
                    'val objective, or best min(val_J, val_J0)')
    ap.add_argument('--d', type=int, default=64, help='hidden width of encoder and q0/q1 backbones')
    ap.add_argument('--alpha', type=float, default=1.0, help='two-timescale S2 (2026-12-15): lr(q0,q1) / lr(f,g) '
                    '= alpha (1 = same rate, the spec; tag suffix _a{alpha}{q|f})')
    ap.add_argument('--alpha-on', default='q', choices=('q', 'f'), help='q: lr(q) = alpha lr, lr(f,g) = lr; '
                    'f: lr(f,g) = lr / alpha, lr(q) = lr (same ratio, smaller absolute steps)')
    ap.add_argument('--lr-fg2', type=float, default=None, help='absolute S2 lr of encoder f + decoder g '
                    '(overrides --alpha; tag suffix _lrf{..}q{..})')
    ap.add_argument('--lr-q2', type=float, default=None, help='absolute S2 lr of q0, q1')
    ap.add_argument('--eps', type=float, default=EPS, help='floor of the log barrier T = -log max(eps, J) and of its '
                    'gradient denominator (2026-12-15; tag _eps{..})')
    ap.add_argument('--inner', type=int, default=N_INNER, help='q0/q1 steps per encoder step in S2 (tag _in{..})')
    ap.add_argument('--warm', type=int, default=N_WARM, help='S2 epochs of the lambda ramp (tag _wm{..})')
    ap.add_argument('--plateau', type=int, default=0, help='>0: S2 runs until val_loss (full lambda) has not improved '
                    'by --pl-tol for P epochs, then lr x0.3; stop after 3 cuts + another plateau; --e2 = max epochs '
                    '(2026-12-16; tag _pl{P})')
    ap.add_argument('--pl-tol', type=float, default=0.01)
    ap.add_argument('--trend-min', type=int, default=0, help='>0: constant S2 lr, at least N epochs, then stop when the '
                    '--trend-w epoch linear trend of train AND val loss is > -tol per 10 epochs; --e2 = max (tag _tm{N})')
    ap.add_argument('--trend-w', type=int, default=30)
    ap.add_argument('--trend-tol', type=float, default=0.01)
    ap.add_argument('--s2-hours', type=float, default=0.0, help='wall-clock limit of S2 (0 = none); S3, eval still run')
    ap.add_argument('--pl-cuts', type=int, default=3, help='lr cuts (x0.3) before stopping; 0 = never cut: constant lr, '
                    'stop when the loss stops falling on its own (tag c{..} when != 3)')
    ap.add_argument('--e2-min', type=int, default=30, help='with --plateau: never stop S2 before this many epochs')
    ap.add_argument('--batch', type=int, default=B, help='flights per class per minibatch (tag _bs{..})')
    a = ap.parse_args()
    EPS, N_INNER, N_WARM, B = a.eps, a.inner, a.warm, a.batch
    tag = (f'raw_q{a.q}_s{a.seed}' if a.pipeline == 'raw'
           else f'cae_e{a.enc}_q{a.q}_k{a.k}_lam{a.lam:g}_s{a.seed}' + ('' if a.dec == 'conv' else f'_d{a.dec}'))
    tag += ('' if a.head == 'gauss' else f'_hmog{a.mix}r{a.rank}') + \
        {'ln': '', 'linear': '_olin', 'bn': '_obn'}[a.enc_out] + ('' if a.d == 64 else f'_w{a.d}') + \
        (f'_jc{a.jcap:g}' if a.jcap > 0 else '') + ('_st' if a.stable else '') + ('_js' if a.jsym else '') + \
        ('_j0' if a.j0term else '') + ('_bm' if a.bnmix else '') + (f'_do{a.dropout:g}' if a.dropout else '') + (f'_wd{a.wd:g}' if a.wd else '') + \
        ('_sep2' if a.sel == 'sep' else '')  # sep2: S2 and S3 selection (sep = S2 only, 2026-11-22 run 1)
    if a.lr_fg2 is not None or a.lr_q2 is not None:
        tag += f'_lrf{a.lr_fg2 or a.lr:g}q{a.lr_q2 or a.lr:g}'
    else:
        tag += f'_a{a.alpha:g}{a.alpha_on}' if a.alpha != 1 else ''
    tag += (f'_eps{a.eps:g}' if a.eps != 1e-3 else '') + (f'_in{a.inner}' if a.inner != 3 else '') + \
        (f'_wm{a.warm}' if a.warm != 5 else '') + (f'_bs{a.batch}' if a.batch != 8 else '') + \
        (f'_e2{a.e2}' if a.e2 > 30 and not a.plateau and not a.trend_min else '') + \
        (f'_tm{a.trend_min}m{a.e2}' if a.trend_min else '') + (f'_pl{a.plateau}' + (f'c{a.pl_cuts}' if a.pl_cuts != 3 else '') + (f'm{a.e2}' if a.e2 != 150 else '')
         if a.plateau else '')
    a.tag = tag
    import models as _M
    _M.DROPOUT = a.dropout                              # before any model is built
    RES.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    if (RES / f'{tag}.json').exists():
        print('skip', tag)
        return
    lock = RES / 'running' / f'{tag}.lock'                 # two runners may share one job list: claim the tag
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        print('skip (running in another runner)', tag)
        return
    import atexit
    atexit.register(lambda: lock.unlink(missing_ok=True))   # released on normal exit and on errors (e.g. OOM)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    s2 = sigma2_x()
    D = mm('train_normal').shape[-1]
    P = Pipe(a, D)
    P.jsym = a.jsym
    P.j0term = a.j0term
    log = []
    t0 = time.time()
    train(a, P, s2, log)
    train_s = time.time() - t0
    for mod in ([P.q0, P.q1] + ([] if P.raw else [P.f, P.g])):
        mod.eval()
    m, llr, stop = evaluate(P, s2)
    mods = {n: getattr(P, n) for n in ('f', 'g', 'q0', 'q1') if getattr(P, n, None) is not None}
    config = dict(params={n: int(sum(p.numel() for p in v.parameters())) for n, v in mods.items()},
                  arch={n: str(v) for n, v in mods.items()},
                  hyper=dict(lr=a.lr, optimizer='Adam', batch_per_class=B, inner_q_steps=N_INNER,
                             warm_epochs=N_WARM, eta=ETA, ema_beta=EMA_BETA, t0=T0, alpha=ALPHA, grad_clip=1.0,
                             epochs=dict(s0=a.e0, s1=a.e1, s2=getattr(a, 'e2_run', a.e2), s3=a.e3),
                             s2_max=a.e2, plateau=a.plateau, pl_tol=a.pl_tol, pl_cuts=a.pl_cuts, trend_min=a.trend_min, trend_w=a.trend_w, trend_tol=a.trend_tol, s2_hours=a.s2_hours, e2_min=a.e2_min,
                             iters_per_epoch=len(mm('train_normal')) // B,
                             final_q_lr='cosine decay to 0 in the last fit stage',
                             device=torch.cuda.get_device_name(0)),
                  gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20))
    m.update(tag=tag, args=vars(a), train_s=train_s, sigma2_x=s2, D=D, log=log, config=config)
    np.savez_compressed(RES / 'live' / f'{tag}_trace.npz', **{k: np.asarray(v, dtype=np.float32)
                                                             for k, v in TRACE.items()})
    torch.save({n: getattr(P, n).state_dict() for n in ('q0', 'q1', 'f', 'g') if getattr(P, n, None) is not None},
               CKPT / f'{tag}.pt')
    np.savez_compressed(CKPT / f'{tag}_llr.npz', **llr, stop=stop)
    (RES / f'{tag}.json').write_text(json.dumps(m, indent=1, default=float))
    row = dict(tag=tag, pipeline=a.pipeline, enc=a.enc if a.pipeline == 'cae' else '', dec=a.dec, q=a.q,
               k=a.k if a.pipeline == 'cae' else D, lam=a.lam if a.pipeline == 'cae' else '', seed=a.seed,
               D_test_normal=m.get('D_test_normal', 0.0), D_test_abnormal=m.get('D_test_abnormal', 0.0),
               K_val=m['val']['K'], K_test=m['test']['K'], signs_ok=m['test']['signs_ok'],
               E0s=m['test']['E0s'], E1s=m['test']['E1s'], margin0=m['test']['margin0'], h=m['h'],
               FA_test_normal=m['FA_test_normal'], DR=m['detect']['DR'], FA_pre=m['detect']['FA_pre'],
               miss=m['detect']['miss'], ADD_mean_s=m['detect']['ADD_mean_s'],
               ADD_median_s=m['detect']['ADD_median_s'], train_s=round(train_s))
    p = RES / 'runs.csv'
    new = not p.exists()
    cols = list(row) if new else next(csv.reader(open(p)))     # keep an existing file's columns aligned
    with open(p, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow(row)
    print('RESULT', json.dumps(row, default=float), flush=True)


if __name__ == '__main__':
    main()
