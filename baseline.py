"""Experiment 1 baseline from METHODS.md: 3 x 2 x 2 conditions, 400 runs each.

Descriptive only (no hypothesis tested). Saves baseline_results.npz (per-run
outcomes, the reference for later experiments) and baseline.png.
"""

from itertools import product
import os
from pathlib import Path

import matplotlib
if os.environ.get("IDEA2_NO_SHOW"):     # set when running unattended: save plots, don't show
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment1 import frozen_params, run_condition, outcomes

HERE = Path(__file__).parent
EXPERIENCE = ["none", "same", "different"]
COUPLING = [0.0, 0.3]
ENV = ["fixed", "fluctuating"]
OUTCOMES = ["magnitude", "extent", "recovery", "cross", "retention"]
LABELS = {
    "magnitude": "Response magnitude",
    "extent": "Propagation extent (of 9)",
    "recovery": "Recovery time",
    "cross": "Cross-system influence (B/A)",
    "retention": "Retention ||A(100) - rest||",
}
N_PERM = 500
R = 400


def eta_squared(Y):
    """Balanced 3-way factorial. Y shape (a, b, c, n). Returns {effect: eta^2}."""
    n = Y.shape[3]
    na, nb, nc = Y.shape[:3]
    g = Y.mean()
    m = Y.mean(axis=3)
    ma, mb, mc = m.mean(axis=(1, 2)), m.mean(axis=(0, 2)), m.mean(axis=(0, 1))
    mab, mac, mbc = m.mean(axis=2), m.mean(axis=1), m.mean(axis=0)
    ss = {
        "experience": n * nb * nc * ((ma - g) ** 2).sum(),
        "coupling": n * na * nc * ((mb - g) ** 2).sum(),
        "surroundings": n * na * nb * ((mc - g) ** 2).sum(),
        "exp x coup": n * nc * ((mab - ma[:, None] - mb[None, :] + g) ** 2).sum(),
        "exp x surr": n * nb * ((mac - ma[:, None] - mc[None, :] + g) ** 2).sum(),
        "coup x surr": n * na * ((mbc - mb[:, None] - mc[None, :] + g) ** 2).sum(),
        "3-way": n * ((m - mab[:, :, None] - mac[:, None, :] - mbc[None, :, :]
                       + ma[:, None, None] + mb[None, :, None] + mc[None, None, :] - g) ** 2).sum(),
    }
    total = ((Y - g) ** 2).sum()
    eta = {k: v / total for k, v in ss.items()}
    eta["noise (residual)"] = 1 - sum(eta.values())
    return eta


start = np.full((R, 5), 0.5)
data = {o: np.empty((3, 2, 2, R)) for o in OUTCOMES}
seed = 1000
for (i, exp), (j, c0), (k, env) in product(enumerate(EXPERIENCE), enumerate(COUPLING), enumerate(ENV)):
    p = frozen_params(c0=c0, env=env, seed=seed)
    seed += 1
    on, off = run_condition(p, exp, start)
    res = outcomes(on, off, p)
    for o in OUTCOMES:
        data[o][i, j, k] = res[o]
    print(f"  ran experience={exp:9s} coupling={c0:.1f} surroundings={env}")

np.savez(HERE / "baseline_results.npz", **data)

# ---- variance shares --------------------------------------------------------

rng = np.random.default_rng(5)
effects = list(eta_squared(data["magnitude"]).keys())
print("\nShare of variance (eta^2) by outcome; * = above the 95th percentile of the permutation null")
header = f"{'effect':18s}" + "".join(f"{o:>12s}" for o in OUTCOMES)
print(header)
table = {}
for o in OUTCOMES:
    Y = data[o]
    obs = eta_squared(Y)
    flat = Y.reshape(-1)
    null = {e: [] for e in effects}
    for _ in range(N_PERM):
        perm = eta_squared(rng.permutation(flat).reshape(Y.shape))
        for e in effects:
            null[e].append(perm[e])
    table[o] = {e: (obs[e], obs[e] > np.percentile(null[e], 95)) for e in effects}
for e in effects:
    row = f"{e:18s}"
    for o in OUTCOMES:
        v, sig = table[o][e]
        mark = "" if e == "noise (residual)" else ("*" if sig else " ")
        row += f"{100 * v:10.1f}%{mark}"
    print(row)

print("\nTrial-to-trial SD (outcome 6), by condition")
print(f"{'experience':10s} {'coup':>5s} {'surr':>12s}" + "".join(f"{o:>11s}" for o in OUTCOMES))
for (i, exp), (j, c0), (k, env) in product(enumerate(EXPERIENCE), enumerate(COUPLING), enumerate(ENV)):
    row = f"{exp:10s} {c0:5.1f} {env:>12s}"
    for o in OUTCOMES:
        row += f"{data[o][i, j, k].std():11.4f}"
    print(row)

# ---- figure -----------------------------------------------------------------

colors = {("0.0", "fixed"): "#8a8a8a", ("0.0", "fluctuating"): "#c9a227",
          ("0.3", "fixed"): "#1f6fb4", ("0.3", "fluctuating"): "#2a9d55"}
fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
x = np.arange(3)
for ax, o in zip(axes.flat, OUTCOMES):
    for (j, c0), (k, env) in product(enumerate(COUPLING), enumerate(ENV)):
        y = data[o][:, j, k]
        mean = y.mean(axis=1)
        se = y.std(axis=1) / np.sqrt(R)
        ls = "-" if env == "fixed" else "--"
        ax.errorbar(x + 0.04 * (2 * j + k - 1.5), mean, yerr=1.96 * se, marker="o", ls=ls,
                    color=colors[(f"{c0:.1f}", env)], capsize=3,
                    label=f"coupling {'on' if c0 else 'off'}, {env}")
    ax.set_xticks(x, EXPERIENCE)
    ax.set(title=LABELS[o], xlabel="experience")
axes[0, 0].legend(fontsize=8)

ax = axes.flat[5]
for (j, c0), (k, env) in product(enumerate(COUPLING), enumerate(ENV)):
    sd = data["magnitude"][:, j, k].std(axis=1)
    ls = "-" if env == "fixed" else "--"
    ax.plot(x, sd, marker="o", ls=ls, color=colors[(f"{c0:.1f}", env)])
ax.set_xticks(x, EXPERIENCE)
ax.set(title="Trial-to-trial SD of response magnitude", xlabel="experience")

fig.suptitle("Experiment 1 baseline: 12 conditions x 400 runs (means with 95% CI)")
fig.savefig(HERE / "baseline.png", dpi=120)
print("\nSaved baseline.png and baseline_results.npz")
plt.show()
