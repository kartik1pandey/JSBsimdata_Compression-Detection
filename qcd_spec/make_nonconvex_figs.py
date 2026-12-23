"""Three small figures: why the loss is not convex (2026-12-15). Writes figures/nonconvex/N1-N3.png. py make_nonconvex_figs.py"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / 'figures' / 'nonconvex'
OUT.mkdir(parents=True, exist_ok=True)

# N1: two-layer product, L = (w1 w2 - 1)^2 (inside D = ||g(f(x)) - x||^2)
w = np.linspace(-2, 2, 400)
W1, W2 = np.meshgrid(w, w)
L = (W1 * W2 - 1) ** 2
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
cs = ax[0].contourf(W1, W2, np.sqrt(L), 30, cmap='Greens_r')
ax[0].plot([1, -1], [1, -1], 'm--', lw=2)
for p, s in [((1, 1), 'A: L=0'), ((-1, -1), 'B: L=0'), ((0, 0), 'midpoint: L=1')]:
    ax[0].plot(*p, 'o', color='m' if p == (0, 0) else 'w', mec='k', ms=8)
    ax[0].annotate(s, p, (p[0] + 0.12, p[1] + 0.15), fontsize=10)
ax[0].set(xlabel='w1', ylabel='w2', title='L(w1,w2) = (w1·w2 − 1)²   (dark = low)')
t = np.linspace(0, 1, 200)
a = np.array([1, 1]); b = np.array([-1, -1])
path = a[None] * (1 - t[:, None]) + b[None] * t[:, None]
ax[1].plot(t, (path[:, 0] * path[:, 1] - 1) ** 2, 'k', lw=2, label='loss along the straight path A→B')
ax[1].plot([0, 1], [0, 0], 'm--', lw=2, label='convex would need: below this line')
ax[1].set(xlabel='t  (θ = (1−t)A + tB)', ylabel='L', title='Midpoint is worse than both ends → not convex')
ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'N1_product.png', dpi=130); plt.close(fig)

# N2: T(J) = -log max(eps, J)
eps = 1e-3
J = np.linspace(-0.5, 2, 2000)
T = -np.log(np.maximum(eps, J))
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(J, T, 'k', lw=2)
ax[0].axvspan(-0.5, eps, color='m', alpha=0.12)
ax[0].text(-0.45, 7.3, 'flat: 6.9, gradient 0', color='m')
ax[0].set(xlabel='J', ylabel='T', title='T(J) = −log max(ε, J), ε = 0.001', ylim=(-1, 8.2))
Jz = np.linspace(-0.004, 0.006, 2000)
ax[1].plot(Jz, np.where(Jz > eps, -1 / np.maximum(Jz, eps), 0.0), 'k', lw=2)
ax[1].set(xlabel='J (zoom near ε)', ylabel="T'(J)", title="Slope drops from 0 to −1000 at J = ε → not convex\n(a convex function's slope can only increase)")
fig.tight_layout(); fig.savefig(OUT / 'N2_T_term.png', dpi=130); plt.close(fig)

# N3: mixture NLL is symmetric under swapping components (as in q0, q1)
rng = np.random.default_rng(0)
z = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
def nll(m1, m2):
    p = 0.5 * np.exp(-(z - m1) ** 2 / 0.5) + 0.5 * np.exp(-(z - m2) ** 2 / 0.5)
    return -np.mean(np.log(p / np.sqrt(np.pi * 0.5) + 1e-300))
m = np.linspace(-3.5, 3.5, 160)
G = np.array([[nll(x, y) for x in m] for y in m])
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
ax[0].contourf(m, m, np.minimum(G, 8), 30, cmap='Greens_r')
ax[0].plot([-2, 2], [2, -2], 'm--', lw=2)
for p, s in [((-2, 2), 'θ*'), ((2, -2), 'swapped θ*'), ((0, 0), 'midpoint')]:
    ax[0].plot(*p, 'o', color='m' if p == (0, 0) else 'w', mec='k', ms=8)
    ax[0].annotate(s, p, (p[0] + 0.15, p[1] + 0.2))
ax[0].set(xlabel='μ1', ylabel='μ2', title='Mixture NLL over the two means (dark = low)')
t = np.linspace(0, 1, 200)
ax[1].plot(t, [nll(-2 + 4 * s, 2 - 4 * s) for s in t], 'k', lw=2, label='NLL along θ* → swapped θ*')
ax[1].axhline(nll(-2, 2), color='m', ls='--', label='both ends (equal)')
ax[1].set(xlabel='t', ylabel='NLL', title='Two equal minima, a hill between → not convex')
ax[1].legend(fontsize=9)
fig.tight_layout(); fig.savefig(OUT / 'N3_mixture_swap.png', dpi=130); plt.close(fig)
print('done', round(nll(-2, 2), 3), round(nll(0, 0), 3))
