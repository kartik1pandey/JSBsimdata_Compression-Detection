"""Numerical checks that the stage-2 loss in spec_run.py follows task_aware_compression.pdf (slides 12-16, 19).
Uses the real model classes on random data (no dataset needed). Each check prints PASS / FAIL.

  1  J is a per-step rate on D1 for t > t0 and equals CE(1->0) - CE(1->1)                          (slide 13)
  2  stop-gradient: the encoder step puts no gradient into theta0, theta1                           (slide 14)
  3  gradient of the EMA surrogate -J / J_ema w.r.t. phi equals -grad J / J_ema                      (slide 19)
  4  at J_ema = J the surrogate gradient equals the gradient of -log J                              (slide 15)
  5  the decoder psi receives exactly the full gradient of D-bar, for any lambda                     (slide 15)
  6  the encoder phi receives (1 - lam) grad D + lam grad T + eta grad H                             (slide 15)
  7  q-steps (L0, L1) put no gradient into phi; q0 never sees D1, q1 never sees D0                   (slide 16)
  8  jcap: c tanh(J_j / c) -> plain J for large c; gradient of a saturated flight -> 0               (fix, 2026-11-20)
  9  enc-out bn: code has unit std per dimension (train batch), scale-invariant to the backbone       (fix, 2026-11-20)
"""
import argparse

import torch

import spec_run as S
from models import Encoder, make_decoder, make_q

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)            # exact arithmetic: no float32 / TF32 rounding
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.deterministic = True
DEV = S.DEV
B, T, D, K = 4, 160, 12, 4
ok_all = True


def check(name, cond, info=''):
    global ok_all
    ok_all &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, info)


def grads(mod):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in mod.parameters()])


def build(out='ln', head='gauss', q='tcn'):
    a = argparse.Namespace(pipeline='cae', enc='tcn', q=q, k=K, lr=1e-3, d=16, enc_out=out, dec='conv', head=head,
                           mix=2, rank=2)
    return S.Pipe(a, D)


def main():
    x0, x1 = torch.randn(B, T, D, device=DEV), torch.randn(B, T, D, device=DEV) * 1.5 + 0.3
    for head in ('gauss', 'mog'):
        P = build(head=head, q='tcn' if head == 'gauss' else 'tf')
        print(f'--- head {head}')
        # 1
        with torch.no_grad():
            z1 = P.f(x1)
            l1, l0 = P.q1(z1), P.q0(z1)
        J = (l1 - l0)[:, S.T0:].mean()
        ce10, ce11 = -l0[:, S.T0:].mean(), -l1[:, S.T0:].mean()
        check('1 J = CE10 - CE11, shape (B, T-1)', torch.allclose(J, ce10 - ce11) and l1.shape == (B, T - 1))
        # one stage-2 encoder step, copied from spec_run.train
        lam, j_ema = 0.4, 2.7
        for p in list(P.q0.parameters()) + list(P.q1.parameters()) + list(P.f.parameters()) + list(P.g.parameters()):
            p.grad = None
        for q in (P.q0, P.q1):
            q.requires_grad_(False)
        z0, z1 = P.f(x0), P.f(x1)
        d = 0.5 * (S.dbar(P.g(z0), x0, 1.0) + S.dbar(P.g(z1), x1, 1.0))
        d_dec = 0.5 * (S.dbar(P.g(z0.detach()), x0, 1.0) + S.dbar(P.g(z1.detach()), x1, 1.0))
        lq0n, lq1a = P.q0(z0), P.q1(z1)
        n = P.k * (z0.shape[1] - 1)
        H = (-lq0n.sum(1).mean() - lq1a.sum(1).mean()) / n
        Jt = (lq1a - P.q0(z1))[:, S.T0:].mean()
        loss = (1 - lam) * d + S.ETA * H + lam * d_dec + lam * (-Jt / j_ema)
        loss.backward()
        for q in (P.q0, P.q1):
            q.requires_grad_(True)
        check('2 no gradient into theta0, theta1', grads(P.q0).abs().max() == 0 and grads(P.q1).abs().max() == 0)
        g_f, g_g = grads(P.f).clone(), grads(P.g).clone()

        def grad_of(fn, mod):
            for p in list(P.f.parameters()) + list(P.g.parameters()):
                p.grad = None
            for q in (P.q0, P.q1):
                q.requires_grad_(False)
            fn().backward()
            for q in (P.q0, P.q1):
                q.requires_grad_(True)
            return grads(mod).clone()

        def Dfn():
            return 0.5 * (S.dbar(P.g(P.f(x0)), x0, 1.0) + S.dbar(P.g(P.f(x1)), x1, 1.0))

        def Jfn():
            z = P.f(x1)
            return (P.q1(z) - P.q0(z))[:, S.T0:].mean()

        def Hfn():
            z0_, z1_ = P.f(x0), P.f(x1)
            return (-P.q0(z0_).sum(1).mean() - P.q1(z1_).sum(1).mean()) / n

        gD_f, gD_g, gJ, gH = grad_of(Dfn, P.f), grad_of(Dfn, P.g), grad_of(Jfn, P.f), grad_of(Hfn, P.f)
        rel = lambda a, b: float((a - b).norm() / (b.norm() + 1e-12))  # noqa: E731
        check('3 grad of -J/J_ema = -grad J / J_ema (phi)',
              rel(grad_of(lambda: -Jfn() / j_ema, P.f), -gJ / j_ema) < 1e-8,
              f'rel err {rel(grad_of(lambda: -Jfn() / j_ema, P.f), -gJ / j_ema):.1e}')
        jv = float(Jfn())
        if jv > 0:
            check('4 at J_ema = J: grad equals grad(-log J)',
                  rel(grad_of(lambda: -Jfn() / jv, P.f), grad_of(lambda: -torch.log(Jfn()), P.f)) < 1e-4)
        else:
            print('skip 4 (J <= 0 at init, -log J undefined; the spec switches T on only once J > 0)')
        check('5 decoder gets the full grad of D-bar', rel(g_g, gD_g) < 1e-8, f'rel err {rel(g_g, gD_g):.1e}')
        want = (1 - lam) * gD_f + lam * (-gJ / j_ema) + S.ETA * gH
        check('6 encoder grad = (1-lam) dD + lam dT + eta dH', rel(g_f, want) < 1e-8, f'rel err {rel(g_f, want):.1e}')
        # 7
        for p in list(P.f.parameters()):
            p.grad = None
        P.q_step(x0, x1)
        check('7 q-step puts no gradient into phi', grads(P.f).abs().max() == 0)
    # 8
    P = build()
    z1 = P.f(x1)
    for q in (P.q0, P.q1):
        q.requires_grad_(False)
    sj = (P.q1(z1) - P.q0(z1))[:, S.T0:]
    big = (1e6 * torch.tanh(sj.mean(1) / 1e6)).mean()
    check('8a jcap with huge c equals plain J', torch.allclose(big, sj.mean(), rtol=1e-4))
    jj = torch.tensor([0.5, 50.0], requires_grad=True)
    (5 * torch.tanh(jj / 5)).mean().backward()
    check('8b saturated flight (J_j = 50, c = 5) gets ~0 gradient, normal flight ~full',
          jj.grad[1] < 1e-6 and abs(jj.grad[0] - 0.5) < 0.01, f'{jj.grad.tolist()}')
    # 9
    E = Encoder('tcn', D, K, 16, 'bn').to(DEV)
    z = E(x1)
    check('9a bn output: unit std per dimension (train mode)', torch.allclose(z.reshape(-1, K).std(0),
                                                                            torch.ones(K, device=DEV), atol=0.02))
    with torch.no_grad():
        for p in E.net.out.parameters() if hasattr(E.net, 'out') else []:
            p.mul_(100.0)
    z2 = E(x1)
    check('9b bn output: backbone scaled x100 -> same code', torch.allclose(z, z2, atol=1e-3))
    # 10 jsym: J0 = mean(log q0 - log q1) on D0 reaches the encoder, never theta0 / theta1
    P = build(head='mog', q='tf')
    for q in (P.q0, P.q1):
        q.requires_grad_(False)
    z0 = P.f(x0)
    J0 = (P.q0(z0) - P.q1(z0))[:, S.T0:].mean()
    J0.backward()
    for q in (P.q0, P.q1):
        q.requires_grad_(True)
    check('10 jsym: J0 gives encoder gradient, none into theta0 / theta1',
          grads(P.f).abs().max() > 0 and grads(P.q0).abs().max() == 0 and grads(P.q1).abs().max() == 0)
    print('ALL PASS' if ok_all else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
