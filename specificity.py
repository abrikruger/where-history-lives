"""Experiment 2b from METHODS.md: systematic vs idiosyncratic memory effects.

Same runs as Experiment 2 (calibrated values read from mechanisms_results.npz),
measured two ways: per-run D_response (as before) and the systematic effect
(size of the average difference). Saves specificity.png.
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
N_NULL = 500
N_BOOT = 500

saved = np.load(HERE / "mechanisms_results.npz")
trace_gain, eta = float(saved["trace_gain"]), float(saved["eta"])
old = dict(zip(saved["keys"], saved["values"]))

base = frozen_params(c0=0.0, env="fixed", seed=6000, repeats=R,
                     t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
VARIANTS = {
    "fixed": base,
    "slow trace": replace(base, trace_gain=trace_gain),
    "plastic": replace(base, eta=eta),
}
n_win = int(round(WINDOW / base.dt))
start = np.full((R, 5), 0.5)
rng = np.random.default_rng(21)


def stimulus(pattern, probe, t_probe):
    zero = np.zeros(5)

    def stim(t, p):
        s = pattern if (pattern is not None and 20.0 <= t < T_EXP_END) else zero
        if t_probe is not None and t_probe <= t < t_probe + 1.0:
            s = s + probe
        return s, s

    return stim


def at_step(i0, action):
    def hook(i, t, s):
        if i == i0:
            action(s)
    return hook


def shuffle_action(p, seed):
    """Same rearrangement of each run's learned connection change as Experiment 2."""
    off = ~np.eye(p.n_features, dtype=bool)
    perms = [np.random.default_rng(seed + r).permutation(off.sum()) for r in range(p.repeats)]

    def act(s):
        for key in ("JA", "JB"):
            J = s[key]
            for r, perm in enumerate(perms):
                dJ = (J[r] - p.J)[off]
                J[r][off] = p.J[off] + dJ[perm]
    return act


def measure(p, delay, feature, hook=None, unprobed=None):
    """Per-run D_response and the systematic effect (with sign-flip null and bootstrap CI)."""
    t_p = T_EXP_END + delay
    i0 = int(round(t_p / p.dt))
    sl = slice(i0, i0 + n_win)
    probe = np.zeros(5)
    probe[feature] = 0.2
    dR = {}
    for exp in (True, False):
        pat = P1 if exp else None
        un = unprobed[exp] if (unprobed is not None and hook is None) else run(p, stimulus(pat, None, None), x_start=start, intervene=hook)
        pr = run(p, stimulus(pat, probe, t_p), x_start=start, intervene=hook)
        dR[exp] = (pr["xA"][sl] - un["xA"][sl]).transpose(1, 0, 2)      # (runs, time, features)
    diff = dR[True] - dR[False]
    size = lambda a: np.sqrt((a ** 2).sum(axis=(-2, -1)))
    per_run = size(diff).mean() / size(dR[False]).mean()
    ref = size(dR[False].mean(axis=0))
    systematic = size(diff.mean(axis=0)) / ref
    signs = rng.choice([-1.0, 1.0], size=(N_NULL, R))
    null = np.percentile(size(np.einsum("nr,rtf->ntf", signs, diff) / R) / ref, 95)
    idx = rng.integers(R, size=(N_BOOT, R))
    boots = np.array([size(diff[k].mean(axis=0)) / size(dR[False][k].mean(axis=0)) for k in idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return per_run, systematic, null, lo, hi


res = {}
for name, p in VARIANTS.items():
    unprobed = {exp: run(p, stimulus(P1 if exp else None, None, None), x_start=start) for exp in (True, False)}
    for d, feat in product(DELAYS, (0, 4)):
        res[(name, feat, d)] = measure(p, d, feat, unprobed=unprobed)
    print(f"  done {name}")
p = VARIANTS["plastic"]
for d, feat in product(DELAYS, (0, 4)):
    i0 = int(round((T_EXP_END + d) / p.dt))
    res[("shuffled plastic", feat, d)] = measure(p, d, feat, hook=at_step(i0, shuffle_action(p, seed=900)))
print("  done shuffled plastic")

# ---- report ------------------------------------------------------------------

names = ["fixed", "slow trace", "plastic", "shuffled plastic"]
mismatch = max(abs(res[(n, f, d)][0] - old[f"{n}|f{f + 1}|{d}"]) for n, f, d in product(names, (0, 4), DELAYS))
print(f"\nCheck: per-run D_response reproduces Experiment 2 (max difference {mismatch:.2e})")

for feat in (0, 4):
    print(f"\nProbe feature {feat + 1}: per-run D_response % | systematic % [95% CI] (sign-flip null 95%)")
    print(f"{'variant':18s}" + "".join(f"{'d=' + str(d):>30s}" for d in DELAYS))
    for n in names:
        row = f"{n:18s}"
        for d in DELAYS:
            pr, sy, nu, lo, hi = res[(n, feat, d)]
            mark = "*" if sy > nu else " "
            row += f"  {100 * pr:6.2f} | {100 * sy:5.2f}{mark}[{100 * lo:5.2f},{100 * hi:5.2f}]"
        print(row)

print("\nSpecificity (trained f1 / untrained f5): per-run | systematic")
for n in names:
    row = f"{n:18s}"
    for d in DELAYS:
        a, b = res[(n, 0, d)], res[(n, 4, d)]
        sys_spec = a[1] / b[1] if b[1] > b[2] else float("inf")
        row += f"   {a[0] / b[0]:5.2f} | {'>' + format(a[1] / b[2], '.1f') if b[1] <= b[2] else format(sys_spec, '5.2f')}"
    print(row)

print("\nSystematic share (systematic / per-run), probe f1 and f5")
for n in names:
    print(f"{n:18s}" + "".join(f"   {res[(n, 0, d)][1] / res[(n, 0, d)][0]:5.2f} / {res[(n, 4, d)][1] / res[(n, 4, d)][0]:5.2f}"
                               for d in DELAYS))

np.savez(HERE / "specificity_results.npz",
         keys=np.array(["|".join(map(str, k)) for k in res]), values=np.array(list(res.values())))

# ---- figure ------------------------------------------------------------------

colors = {"fixed": "#8a8a8a", "slow trace": "#c9a227", "plastic": "#1f6fb4", "shuffled plastic": "#2a9d55"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
for a, feat in zip(ax[:2], (0, 4)):
    for n in names:
        a.plot(DELAYS, [100 * res[(n, feat, d)][0] for d in DELAYS], ls=":", marker=".", color=colors[n])
        a.plot(DELAYS, [100 * res[(n, feat, d)][1] for d in DELAYS], ls="-", marker="o", color=colors[n], label=n)
        a.fill_between(DELAYS, [100 * res[(n, feat, d)][3] for d in DELAYS],
                       [100 * res[(n, feat, d)][4] for d in DELAYS], color=colors[n], alpha=0.12)
    a.set(title=f"Probe feature {feat + 1}: systematic (solid) vs per-run (dotted)", xlabel="delay after experience",
          ylabel="% change in response", xscale="log", yscale="log")
    a.legend(fontsize=8)
a = ax[2]
for n in names:
    vals = [res[(n, 0, d)][1] / max(res[(n, 4, d)][1], res[(n, 4, d)][2]) for d in DELAYS]
    a.plot(DELAYS, vals, marker="o", color=colors[n], label=n)
a.axhline(1, color="k", lw=0.6, ls=":")
a.set(title="Systematic specificity (trained / untrained)", xlabel="delay after experience", xscale="log", yscale="log")
a.legend(fontsize=8)
fig.suptitle("Experiment 2b: systematic vs per-run memory effects")
fig.savefig(HERE / "specificity.png", dpi=120)
print("\nSaved specificity.png and specificity_results.npz")
plt.show()
