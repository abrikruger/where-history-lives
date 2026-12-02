"""Experiment 1b from METHODS.md: multi-delay probes with paired noise.

Separates retained state (D_state) from changed responsiveness (D_response).
Saves delays.png and delays_results.npz.
"""

from itertools import product
import os
from pathlib import Path

import matplotlib
if os.environ.get("IDEA2_NO_SHOW"):     # set when running unattended: save plots, don't show
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment1 import frozen_params, P1, P2, PROBE
from model import run

HERE = Path(__file__).parent
DELAYS = [0.5, 2, 5, 15, 30, 60, 100]
COUPLING = [0.0, 0.05, 0.3]
ENV = ["fixed", "fluctuating"]
EXPERIENCE = ["none", "same", "different"]
T_EXP_END = 25.0
WINDOW = 50.0
R = 400
N_BOOT = 1000
STATE_NEAR = 0.05
RESP_CHANGED = 0.01


def make_stimulus(experience, t_probe):
    zero = np.zeros(5)

    def stim(t, p):
        sA, sB = zero, zero
        if 20.0 <= t < T_EXP_END and experience != "none":
            sA = P1
            sB = P1 if experience == "same" else P2
        if t_probe is not None and t_probe <= t < t_probe + 1.0:
            sA = sA + PROBE
        return sA, sB

    return stim


def ratio_ci(num, den, rng):
    """95% bootstrap CI of mean(num) / mean(den), resampling runs."""
    idx = rng.integers(len(num), size=(N_BOOT, len(num)))
    boots = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    return np.percentile(boots, [2.5, 97.5])


rng = np.random.default_rng(9)
start = np.full((R, 5), 0.5)
t_max = T_EXP_END + max(DELAYS) + WINDOW + 1.0
n_win = int(round(WINDOW / 0.1))
shape = (len(COUPLING), len(ENV), 2, len(DELAYS))     # experience: same, different
res = {k: np.empty(shape) for k in
       ["state", "state_lo", "state_hi", "resp", "resp_lo", "resp_hi", "respB", "respB_lo", "respB_hi"]}

for (ci, c0), (ei, env) in product(enumerate(COUPLING), enumerate(ENV)):
    p = frozen_params(c0=c0, env=env, seed=3000 + 10 * ci + ei, t_max=t_max)
    unprobed = {e: run(p, stimulus=make_stimulus(e, None), x_start=start) for e in EXPERIENCE}
    for di, tau in enumerate(DELAYS):
        t_p = T_EXP_END + tau
        i0 = int(round(t_p / p.dt))
        sl = slice(i0, i0 + n_win)
        dR, dRB = {}, {}
        for e in EXPERIENCE:
            pr = run(p, stimulus=make_stimulus(e, t_p), x_start=start)
            dR[e] = pr["xA"][sl] - unprobed[e]["xA"][sl]
            dRB[e] = pr["xB"][sl] - unprobed[e]["xB"][sl]
        noise_dist = np.linalg.norm(unprobed["none"]["xA"][i0] - p.baseline, axis=1)
        ref = np.sqrt((dR["none"] ** 2).sum(axis=(0, 2)))
        refB = np.sqrt((dRB["none"] ** 2).sum(axis=(0, 2)))
        for xi, e in enumerate(["same", "different"]):
            ds = np.linalg.norm(unprobed[e]["xA"][i0] - unprobed["none"]["xA"][i0], axis=1)
            dr = np.sqrt(((dR[e] - dR["none"]) ** 2).sum(axis=(0, 2)))
            res["state"][ci, ei, xi, di] = ds.mean() / noise_dist.mean()
            res["state_lo"][ci, ei, xi, di], res["state_hi"][ci, ei, xi, di] = ratio_ci(ds, noise_dist, rng)
            res["resp"][ci, ei, xi, di] = dr.mean() / ref.mean()
            res["resp_lo"][ci, ei, xi, di], res["resp_hi"][ci, ei, xi, di] = ratio_ci(dr, ref, rng)
            if c0 > 0:
                drB = np.sqrt(((dRB[e] - dRB["none"]) ** 2).sum(axis=(0, 2)))
                res["respB"][ci, ei, xi, di] = drB.mean() / refB.mean()
                lo, hi = ratio_ci(drB, refB, rng)
            else:
                res["respB"][ci, ei, xi, di] = lo = hi = np.nan
            res["respB_lo"][ci, ei, xi, di], res["respB_hi"][ci, ei, xi, di] = lo, hi
    print(f"  done coupling={c0} surroundings={env}")

np.savez(HERE / "delays_results.npz", delays=DELAYS, coupling=COUPLING, **res)

# ---- report -----------------------------------------------------------------

def classify(state, resp_lo):
    near = state < STATE_NEAR
    changed = resp_lo > RESP_CHANGED
    if near and changed:
        return "state fades, response persists"
    if not near and changed:
        return "state and response both present"
    if not near and not changed:
        return "state persists, response faded"
    return "both faded"


for xi, e in enumerate(["same", "different"]):
    print(f"\nExperience = {e} (relative to no experience). state = D_state / noise distance; "
          f"resp = D_response / response size, [95% CI]")
    for (ci, c0), (ei, env) in product(enumerate(COUPLING), enumerate(ENV)):
        print(f"  coupling {c0:<4} {env}")
        for di, tau in enumerate(DELAYS):
            s = res["state"][ci, ei, xi, di]
            r, lo, hi = (res[k][ci, ei, xi, di] for k in ("resp", "resp_lo", "resp_hi"))
            line = f"    tau {tau:>5}: state {100 * s:6.2f}%   resp {100 * r:6.3f}% [{100 * lo:6.3f}, {100 * hi:6.3f}]"
            if c0 > 0:
                line += f"   B resp {100 * res['respB'][ci, ei, xi, di]:6.3f}%"
            print(line + f"   -> {classify(s, lo)}")

# ---- figure -----------------------------------------------------------------

colors = {0.0: "#8a8a8a", 0.05: "#c9a227", 0.3: "#1f6fb4"}
fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
for ei, env in enumerate(ENV):
    for col, (key, title) in enumerate([("state", "Retained state (D_state / noise distance)"),
                                        ("resp", "Changed response of A (D_response / response)"),
                                        ("respB", "Changed response of B (cross-system)")]):
        ax = axes[ei, col]
        for (ci, c0), (xi, e) in product(enumerate(COUPLING), enumerate(["same", "different"])):
            if key == "respB" and c0 == 0:
                continue
            y = 100 * res[key][ci, ei, xi]
            lo = 100 * res[key + "_lo"][ci, ei, xi]
            hi = 100 * res[key + "_hi"][ci, ei, xi]
            ls = "-" if e == "same" else "--"
            ax.plot(DELAYS, y, marker="o", ls=ls, color=colors[c0], label=f"c={c0}, {e}")
            ax.fill_between(DELAYS, lo, hi, color=colors[c0], alpha=0.12)
        thr = STATE_NEAR if key == "state" else RESP_CHANGED
        ax.axhline(100 * thr, color="k", lw=0.7, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set(title=f"{title}\n{env} surroundings", xlabel="delay after experience", ylabel="%")
axes[0, 0].legend(fontsize=8)
fig.suptitle("Experiment 1b: experience effect on state vs on responsiveness, by delay (dotted = pre-registered threshold)")
fig.savefig(HERE / "delays.png", dpi=120)
print("\nSaved delays.png and delays_results.npz")
plt.show()
