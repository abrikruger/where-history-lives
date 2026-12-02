"""Experiment 2d from METHODS.md: Experiment 2c with read-only probes.

Learning is frozen from the probe to the end of the response window (probed and
unprobed runs alike), and only links that exist in J0 can be learned. All four
variants are recalibrated. Saves readonly.png and readonly_results.npz.
"""

import os
from dataclasses import replace
from itertools import product
from pathlib import Path

import matplotlib
if os.environ.get("IDEA2_NO_SHOW"):     # set when running unattended: save plots, don't show
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment1 import frozen_params, P1
from model import run

HERE = Path(__file__).parent
T_EXP_END = 25.0
DELAYS = [5, 15, 30, 60, 100, 150]
WINDOW = 50.0
R = 400
TARGET = 0.25
N_NULL = 500
N_BOOT = 500
STATE_NEAR = 0.05

g2c = np.load(HERE / "gating_results.npz")
old2c = dict(zip(g2c["keys"], g2c["values"]))

base = frozen_params(c0=0.0, env="fixed", seed=6000, repeats=R,
                     t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
J0 = base.J
sparse_mask = np.zeros((5, 5))
for src, tgt in [(3, 1), (5, 1), (1, 2), (2, 3), (1, 5), (2, 5)]:      # 1-based, same as Experiment 2c
    sparse_mask[tgt - 1, src - 1] = 1.0
module = np.array([0, 0, 0, 1, 1])
modular_mask = (module[:, None] == module[None, :]).astype(float)
STRUCTURES = {
    "dense ungated": {"J": J0, "learn_gate": "none"},
    "input-gated": {"J": J0, "learn_gate": "input"},
    "random sparse": {"J": J0 * sparse_mask, "learn_gate": "none"},
    "modular": {"J": J0 * modular_mask, "learn_gate": "none"},
}
n_win = int(round(WINDOW / base.dt))
rng = np.random.default_rng(41)
size = lambda a: np.sqrt((a ** 2).sum(axis=(-2, -1)))


def stimulus(pattern, probe, t_probe):
    zero = np.zeros(5)

    def stim(t, p):
        s = pattern if (pattern is not None and 20.0 <= t < T_EXP_END) else zero
        if t_probe is not None and t_probe <= t < t_probe + 1.0:
            s = s + probe
        return s, s

    return stim


def runs_at(p, delay, feature, start):
    """Read-only probe at this delay: learning frozen over [t_p, t_p + WINDOW) in all four runs.
    Returns responses (runs, time, features) for experienced / naive, and the unprobed states at t_p."""
    t_p = T_EXP_END + delay
    pd = replace(p, learn_off=(t_p, t_p + WINDOW))
    i0 = int(round(t_p / p.dt))
    sl = slice(i0, i0 + n_win)
    probe = np.zeros(5)
    probe[feature] = 0.2
    dR, x_at = {}, {}
    for exp in (True, False):
        pat = P1 if exp else None
        un = run(pd, stimulus(pat, None, None), x_start=start)
        pr = run(pd, stimulus(pat, probe, t_p), x_start=start)
        dR[exp] = (pr["xA"][sl] - un["xA"][sl]).transpose(1, 0, 2)
        x_at[exp] = un["xA"][i0]
    return dR, x_at


def calibrate(p_struct):
    p_cal = replace(p_struct, repeats=100, t_max=T_EXP_END + 5 + WINDOW + 1.0)
    st = np.full((100, 5), 0.5)

    def f(v):
        dR, _ = runs_at(replace(p_cal, eta=v), 5, 0, st)
        return size(dR[True] - dR[False]).mean() / size(dR[False]).mean()

    lo, hi = 1e-4, 0.05
    while f(hi) < TARGET:
        hi *= 4
        if hi > 1e4:
            raise RuntimeError("cannot reach the target effect")
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < TARGET else (lo, mid)
    v = np.sqrt(lo * hi)
    print(f"    calibrated eta = {v:.4g} (effect {f(v):.3f})")
    return v


VARIANTS = {}
for name, s in STRUCTURES.items():
    p_struct = replace(base, learn_links="existing", **s)
    VARIANTS[name] = replace(p_struct, eta=calibrate(replace(p_struct, eta=1e-3)))
    print(f"  {name}: eta = {VARIANTS[name].eta:.4g}")

start = np.full((R, 5), 0.5)
res = {}
for name, p in VARIANTS.items():
    for d in DELAYS:
        for feat in (0, 4):
            dR, x_at = runs_at(p, d, feat, start)
            if feat == 0:
                noise = np.linalg.norm(x_at[False] - p.baseline, axis=1).mean()
                res[(name, "state", d)] = np.linalg.norm(x_at[True] - x_at[False], axis=1).mean() / noise
            diff = dR[True] - dR[False]
            ref = size(dR[False].mean(axis=0))
            signs = rng.choice([-1.0, 1.0], size=(N_NULL, R))
            idx = rng.integers(R, size=(N_BOOT, R))
            boots = np.array([size(diff[k].mean(axis=0)) / size(dR[False][k].mean(axis=0)) for k in idx])
            res[(name, feat, d)] = (
                size(diff).mean() / size(dR[False]).mean(),
                size(diff.mean(axis=0)) / ref,
                np.percentile(size(np.einsum("nr,rtf->ntf", signs, diff) / R) / ref, 95),
                *np.percentile(boots, [2.5, 97.5]),
            )
    print(f"  done {name}")

# ---- report --------------------------------------------------------------------

names = list(VARIANTS)
print("\nCalibrated eta (read-only probe): " + ", ".join(f"{n} {VARIANTS[n].eta:.4g}" for n in names))


def spec(n, d):
    a, b = res[(n, 0, d)], res[(n, 4, d)]
    return (a[1] / b[1], False) if b[1] > b[2] else (a[1] / b[2], True)


for feat in (0, 4):
    print(f"\nSystematic effect, probe feature {feat + 1}, % [95% CI] (* = above sign-flip null)")
    print(f"{'variant':15s}" + "".join(f"{'d=' + str(d):>22s}" for d in DELAYS))
    for n in names:
        row = f"{n:15s}"
        for d in DELAYS:
            _, sy, nu, lo, hi = res[(n, feat, d)]
            row += f"  {100 * sy:5.2f}{'*' if sy > nu else ' '}[{100 * lo:5.2f},{100 * hi:5.2f}]"
        print(row)

print("\nSystematic specificity (f1 / f5; '>' = f5 not above its null)")
for n in names:
    row = f"{n:15s}"
    for d in DELAYS:
        v, lower = spec(n, d)
        row += f"{('>' if lower else '') + format(v, '.2f'):>10s}"
    print(row)

print("\nRetained state (% of noise distance)")
for n in names:
    print(f"{n:15s}" + "".join(f"{100 * res[(n, 'state', d)]:10.1f}" for d in DELAYS))

print("\nAt delay 100:")
for n in names:
    st = res[(n, "state", 100)]
    _, sy, nu, _, _ = res[(n, 0, 100)]
    f5_now, f5_2c = res[(n, 4, 100)][1], old2c[f"{n}|4|100"][1]
    print(f"  {n:15s} state {100 * st:5.1f}% ({'below' if st < STATE_NEAR else 'not below'} 5%), "
          f"f1 systematic {100 * sy:5.2f}% ({'above' if sy > nu else 'not above'} null); "
          f"f5 systematic {100 * f5_now:5.2f}% vs 2c {100 * f5_2c:5.2f}%")
print("Systematic f1 effect kept, delay 5 -> 150: " + ", ".join(
    f"{n} {res[(n, 0, 150)][1] / res[(n, 0, 5)][1]:.0%}" for n in names))

np.savez(HERE / "readonly_results.npz",
         keys=np.array(["|".join(map(str, k)) for k in res]),
         values=np.array([np.atleast_1d(v).tolist() + [np.nan] * (5 - len(np.atleast_1d(v))) for v in res.values()]),
         etas=np.array([VARIANTS[n].eta for n in names]))

# ---- figure ----------------------------------------------------------------------

colors = {"dense ungated": "#8a8a8a", "input-gated": "#1f6fb4", "random sparse": "#c9a227", "modular": "#2a9d55"}
fig, ax = plt.subplots(1, 4, figsize=(20, 4.8), constrained_layout=True)
for a, feat in zip(ax[:2], (0, 4)):
    for n in names:
        a.plot(DELAYS, [100 * res[(n, feat, d)][1] for d in DELAYS], marker="o", color=colors[n], label=n)
        a.fill_between(DELAYS, [100 * res[(n, feat, d)][3] for d in DELAYS],
                       [100 * res[(n, feat, d)][4] for d in DELAYS], color=colors[n], alpha=0.12)
    a.set(title=f"Systematic effect, probe feature {feat + 1}", xlabel="delay after experience",
          ylabel="% change in response", xscale="log", yscale="log")
    a.legend(fontsize=8)
a = ax[2]
for n in names:
    a.plot(DELAYS, [spec(n, d)[0] for d in DELAYS], marker="o", color=colors[n], label=n)
    for d in DELAYS:
        v, lower = spec(n, d)
        if lower:
            a.annotate("", xy=(d, v * 1.6), xytext=(d, v), arrowprops=dict(arrowstyle="->", color=colors[n]))
a.axhline(3, color="k", lw=0.6, ls=":")
a.set(title="Systematic specificity (arrow = lower bound)", xlabel="delay after experience", xscale="log", yscale="log")
a.legend(fontsize=8)
a = ax[3]
for n in names:
    a.plot(DELAYS, [100 * res[(n, "state", d)] for d in DELAYS], marker="o", color=colors[n], label=n)
a.axhline(100 * STATE_NEAR, color="k", lw=0.6, ls=":")
a.set(title="Retained state (dotted = 5% bar)", xlabel="delay after experience", ylabel="% of noise distance",
      xscale="log", yscale="log")
a.legend(fontsize=8)
fig.suptitle("Experiment 2d: read-only probes, learning only on existing links")
fig.savefig(HERE / "readonly.png", dpi=120)
print("\nSaved readonly.png and readonly_results.npz")
plt.show()
