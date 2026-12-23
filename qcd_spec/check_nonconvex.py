"""Numerical check of the two non-convexity constructions (docs/NONCONVEX_PROOF.md) on the real model classes,
with synthetic data (the proof holds for any data). Forward passes only; no training. py check_nonconvex.py"""
import math
import torch
from models import Decoder, ARMoG

torch.manual_seed(0)
B, T, C, k = 8, 50, 297, 8

# ---- Proof 2: decoder hidden-channel swap -------------------------------------------------------------------
x0, x1 = torch.randn(B, T, C) + 0.3, torch.randn(B, T, C) - 0.2      # stand-ins for normal / faulty flights
z0, z1 = torch.randn(B, T, k), torch.randn(B, T, k)                  # any codes (f fixed)
s2 = float(torch.cat([x0, x1]).var())
xbar = 0.5 * (x0.mean((0, 1)) + x1.mean((0, 1)))
u, beta = torch.randn(C), 2.0
gelu = lambda v: v * 0.5 * (1 + math.erf(v / math.sqrt(2)))


def dec(ch):        # ch = 0 -> channel 1 active (theta_A), 1 -> channel 2 (theta_B), 'mid' -> midpoint
    g = Decoder(C, k)
    c2, c3 = g.net[2], g.net[4]
    with torch.no_grad():
        c2.weight.zero_(); c2.bias.zero_(); c3.weight.zero_()
        A = dict(b=[beta, 0.0], w=[u, torch.zeros(C)])
        Bp = dict(b=[0.0, beta], w=[torch.zeros(C), u])
        P = A if ch == 0 else Bp if ch == 1 else {key: [(a + b) / 2 if torch.is_tensor(a) else (a + b) / 2
                                                         for a, b in zip(A[key], Bp[key])] for key in A}
        for j in (0, 1):
            c2.bias[j] = P['b'][j]
            c3.weight[:, j, 0] = P['w'][j]
        c3.bias.copy_(xbar - u * gelu(beta))                          # endpoint output = xbar exactly
    return g


def D(g):
    with torch.no_grad():
        return 0.5 * (((g(z0) - x0) ** 2).mean() / s2 + ((g(z1) - x1) ** 2).mean() / s2).item()


DA, DB, DM = D(dec(0)), D(dec(1)), D(dec('mid'))
pred = float((u ** 2).sum()) * (gelu(beta / 2) - gelu(beta)) ** 2 / (C * s2)
print(f'Proof 2 (decoder)  D(A)={DA:.6f}  D(B)={DB:.6f}  D(mid)={DM:.6f}  gap={DM - (DA + DB) / 2:.6f}  predicted gap={pred:.6f}')

# ---- Proof 1: q0 = q1 tied, component swap in the output bias ----------------------------------------------
q = ARMoG('tf', k, 64, 4, 8)
q.sig_min.fill_(1e-3)
zs = torch.cumsum(0.5 * torch.randn(2 * B, T, k), 1)                  # codes of both classes; increments sd 0.5
dlt = zs[:, 1:] - zs[:, :-1]
mu, e = dlt.reshape(-1, k).mean(0), torch.eye(k)[0]
s_e = float(((dlt.reshape(-1, k) - mu) @ e).std())
s = 0.6 * s_e                                                         # any sig_min < s < s_e
M, r = 4, 8
stride = 2 * k + k * r


def qparams(vsign):  # vsign: list of +-1 per component (mean mu + sign * v), or None = all at mu (midpoint)
    with torch.no_grad():
        q.net.out.weight.zero_()
        b = torch.zeros(M + M * stride)
        for m in range(M):
            o = M + m * stride
            b[o:o + k] = mu + (0 if vsign is None else vsign[m]) * 0.3 * s * e
            b[o + k:o + 2 * k] = math.log(math.expm1(s - 1e-3)) - 0.5413   # sd = sig_min + softplus(.) = s
        q.net.out.bias.copy_(b)


def H():
    with torch.no_grad():
        return float(-q(zs).sum(1).mean() / (k * (T - 1)))


qparams([1, -1, 1, -1]); HA = H()
qparams([-1, 1, -1, 1]); HB = H()
qparams(None); HM = H()
print(f'Proof 1 (q side)  H(A)={HA:.6f}  H(B)={HB:.6f}  H(mid)={HM:.6f}  gap={HM - (HA + HB) / 2:.6f}  (T constant: q0 = q1, J = 0)')
