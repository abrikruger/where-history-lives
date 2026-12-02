"""Experiment 2c from METHODS.md: can plastic memory stay on the trained pathway?

Dense ungated (Experiment 2's plastic model) vs input-gated learning vs a random
sparse network vs a modular network, each calibrated to the same per-run effect.
Saves gating.png and gating_results.npz.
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

saved = np.load(HERE / "mechanisms_results.npz")
eta_dense = float(saved["eta"])
old2b = dict(zip(np.load(HERE / "specificity_results.npz")["keys"], np.load(HERE / "specificity_results.npz")["values"]))

base = frozen_params(c0=0.0, env="fixed", seed=6000, repeats=R,
                     t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
J0 = base.J
sparse_mask = np.zeros((5, 5))
for src, tgt in [(3, 1), (5, 1), (1, 2), (2, 3), (1, 5), (2, 5)]:      # 1-based, fixed in METHODS.md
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
rng = np.random.default_rng(31)


def stimulus(pattern, probe, t_probe):
    zero = np.zeros(5)

    def stim(t, p):
        s = pattern if (pattern is not None and 20.0 <= t < T_EXP_END) else zero
        if t_probe is not None and t_probe <= t < t_probe + 1.0:
            s = s + probe
        return s, s

    return stim


def responses(p, delay, feature, start, unprobed=None):
    """Probe-attributable responses (runs, time, features) for experienced and naive."""
    t_p = T_EXP_END + delay
    i0 = int(round(t_p / p.dt))
    sl = slice(i0, i0 + n_win)
    probe = np.zeros(5)
    probe[feature] = 0.2
    dR = {}
    for exp in (True, False):
        pat = P1 if exp else None
        un = unprobed[exp] if unprobed is not None else run(p, stimulus(pat, None, None), x_start=start)
        pr = run(p, stimulus(pat, probe, t_p), x_start=start)
        dR[exp] = (pr["xA"][sl] - un["xA"][sl]).transpose(1, 0, 2)
    return dR


size = lambda a: np.sqrt((a ** 2).sum(axis=(-2, -1)))


def calibrate(p_struct):
    p_cal = replace(p_struct, repeats=100, t_max=T_EXP_END + 5 + WINDOW + 1.0)
    st = np.full((100, 5), 0.5)

    def f(v):
        dR = responses(replace(p_cal, eta=v), 5, 0, st)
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
    p_struct = replace(base, **s)
    eta = eta_dense if name == "dense ungated" else calibrate(replace(p_struct, eta=1e-3))
    VARIANTS[name] = replace(p_struct, eta=eta)
    print(f"  {name}: eta = {eta:.4g}")

start = np.full((R, 5), 0.5)
res = {}
for name, p in VARIANTS.items():
    unprobed = {exp: run(p, stimulus(P1 if exp else None, None, None), x_start=start) for exp in (True, False)}
    for d in DELAYS:
        i0 = int(round((T_EXP_END + d) / p.dt))
        noise = np.linalg.norm(unprobed[False]["xA"][i0] - p.baseline, axis=1).mean()
        res[(name, "state", d)] = np.linalg.norm(unprobed[True]["xA"][i0] - unprobed[False]["xA"][i0], axis=1).mean() / noise
        for feat in (0, 4):
            dR = responses(p, d, feat, start, unprobed=unprobed)
            diff = dR[True] - dR[False]
            ref = size(dR[False].mean(axis=0))
            signs = rng.choice([-1.0, 1.0], size=(N_NULL, R))
            idx = rng.integers(R, size=(N_BOOT, R))
            boots = np.array([size(diff[k].mean(axis=0)) / size(dR[False][k].mean(axis=0)) for k in idx])
            res[(name, feat, d)] = (
                size(diff).mean() / size(dR[False]).mean(),                                       # per-run
                size(diff.mean(axis=0)) / ref,                                                      # systematic
                np.percentile(size(np.einsum("nr,rtf->ntf", signs, diff) / R) / ref, 95),         # null 95%
                *np.percentile(boots, [2.5, 97.5]),                                                 # CI
            )
    print(f"  done {name}")

# ---- report --------------------------------------------------------------------

names = list(VARIANTS)
rep = max(abs(res[("dense ungated", f, d)][1] - old2b[f"plastic|{f}|{d}"][1]) for f, d in product((0, 4), DELAYS))
print(f"\nCheck: dense ungated reproduces Experiment 2b's systematic effect (max difference {rep:.2e})")
print("\nCalibrated eta: " + ", ".join(f"{n} {VARIANTS[n].eta:.4g}" for n in names))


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
print("\nSystematic share at delay 100 (f1): " + ", ".join(
    f"{n} {res[(n, 0, 100)][1] / res[(n, 0, 100)][0]:.2f}" for n in names))
print("Retained state at delay 100 (% of noise distance): " + ", ".join(
    f"{n} {100 * res[(n, 'state', 100)]:.1f}" for n in names))
print("Systematic f1 effect kept, delay 5 -> 150: " + ", ".join(
    f"{n} {res[(n, 0, 150)][1] / res[(n, 0, 5)][1]:.0%}" for n in names))

np.savez(HERE / "gating_results.npz",
         keys=np.array(["|".join(map(str, k)) for k in res]),
         values=np.array([np.atleast_1d(v).tolist() + [np.nan] * (5 - len(np.atleast_1d(v))) for v in res.values()]),
         etas=np.array([VARIANTS[n].eta for n in names]))

# ---- figure ----------------------------------------------------------------------

colors = {"dense ungated": "#8a8a8a", "input-gated": "#1f6fb4", "random sparse": "#c9a227", "modular": "#2a9d55"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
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
    vals = [spec(n, d)[0] for d in DELAYS]
    a.plot(DELAYS, vals, marker="o", color=colors[n], label=n)
    for d, (v, lower) in zip(DELAYS, (spec(n, d) for d in DELAYS)):
        if lower:
            a.annotate("", xy=(d, v * 1.6), xytext=(d, v), arrowprops=dict(arrowstyle="->", color=colors[n]))
a.axhline(3, color="k", lw=0.6, ls=":")
a.set(title="Systematic specificity (arrow = lower bound; dotted = 3)", xlabel="delay after experience",
      xscale="log", yscale="log")
a.legend(fontsize=8)
fig.suptitle("Experiment 2c: keeping plastic memory on the trained pathway")
fig.savefig(HERE / "gating.png", dpi=120)
print("\nSaved gating.png and gating_results.npz")
plt.show()
