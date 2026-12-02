"""Experiment 1d from METHODS.md: joint A+B readout and history decoding.

Is history blended by coupling lost, or redistributed into the pair?
Saves decoding.png and decoding_results.npz.
"""

import os
from itertools import product
from pathlib import Path

import matplotlib
if os.environ.get("IDEA2_NO_SHOW"):     # set when running unattended: save plots, don't show
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment1 import frozen_params, P1, P2, PROBE
from model import run

HERE = Path(__file__).parent
COUPLING = [0.0, 0.05, 0.3]
DELAYS = [5, 15, 30, 60]
T_EXP_END = 25.0
R = 300
N_NULL = 200
HISTORIES = [(P1, P1), (P1, P2), (P2, P1), (P2, P2)]   # (A's, B's); index h -> A = h // 2, B = h % 2
SAMPLE_EVERY = 50                                       # steps (5 time units)
N_SAMPLES = 5


def stimulus(pa, pb, t_probe):
    zero = np.zeros(5)

    def stim(t, p):
        exp = 20.0 <= t < T_EXP_END
        sA = pa if exp else zero
        sB = pb if exp else zero
        if t_probe is not None and t_probe <= t < t_probe + 1.0:
            sA = sA + PROBE
        return sA, sB

    return stim


def accuracy(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_score(clf, X, y, cv=cv).mean()


# ---- simulate ------------------------------------------------------------------

feats = {}          # (c, delay, readout) -> (4R, d)
mode_signal = {}    # c -> (t, sum-mode signal, diff-mode signal)
t_max = T_EXP_END + max(DELAYS) + N_SAMPLES * 5 + 1
for ci, c0 in enumerate(COUPLING):
    per_h = []
    for h, (pa, pb) in enumerate(HISTORIES):
        p = frozen_params(c0=c0, env="fixed", repeats=R, seed=5000 + 100 * ci + h, t_max=t_max)
        start = np.full((R, 5), 0.5)
        un = run(p, stimulus=stimulus(pa, pb, None), x_start=start)
        rows = {"un": un}
        for d in DELAYS:
            t_p = T_EXP_END + d
            i0 = int(round(t_p / p.dt))
            pr = run(p, stimulus=stimulus(pa, pb, t_p), x_start=start)
            idx = [i0 + SAMPLE_EVERY * k for k in range(1, N_SAMPLES + 1)]
            rows[d] = {
                "A": un["xA"][i0], "B": un["xB"][i0],
                "rA": (pr["xA"][idx] - un["xA"][idx]).transpose(1, 0, 2).reshape(R, -1),
                "rB": (pr["xB"][idx] - un["xB"][idx]).transpose(1, 0, 2).reshape(R, -1),
            }
        per_h.append(rows)
    for d in DELAYS:
        A = np.concatenate([per_h[h][d]["A"] for h in range(4)])
        B = np.concatenate([per_h[h][d]["B"] for h in range(4)])
        rA = np.concatenate([per_h[h][d]["rA"] for h in range(4)])
        rB = np.concatenate([per_h[h][d]["rB"] for h in range(4)])
        feats[(c0, d, "A state")] = A
        feats[(c0, d, "B state")] = B
        feats[(c0, d, "A+B state")] = np.hstack([A, B])
        feats[(c0, d, "sum mode")] = (A + B) / 2
        feats[(c0, d, "diff mode")] = (A - B) / 2
        feats[(c0, d, "A response")] = rA
        feats[(c0, d, "A+B response")] = np.hstack([rA, rB])
    t = per_h[0]["un"]["t"]
    mean = lambda h, key: per_h[h]["un"][key].mean(axis=1)
    s_sig = np.linalg.norm((mean(0, "xA") + mean(0, "xB")) / 2 - (mean(3, "xA") + mean(3, "xB")) / 2, axis=1)
    d_sig = np.linalg.norm((mean(1, "xA") - mean(1, "xB")) / 2 - (mean(2, "xA") - mean(2, "xB")) / 2, axis=1)
    mode_signal[c0] = (t, s_sig, d_sig)
    print(f"  simulated coupling {c0}")

h_lab = np.repeat(np.arange(4), R)
TARGETS = {
    "A's history": (np.ones(4 * R, bool), h_lab // 2),
    "B's history": (np.ones(4 * R, bool), h_lab % 2),
    "who got which": ((h_lab == 1) | (h_lab == 2), (h_lab == 1).astype(int)),
}
READOUTS = ["A state", "B state", "A+B state", "sum mode", "diff mode", "A response", "A+B response"]

# ---- chance levels (label shuffles, per target and readout, at c = 0.3, delay 60) ----

rng = np.random.default_rng(11)
null95 = {}
for (tname, (mask, y)), r in product(TARGETS.items(), READOUTS):
    X = feats[(0.3, 60, r)][mask]
    null95[(tname, r)] = np.percentile(
        [accuracy(X, rng.permutation(y[mask]), seed=k) for k in range(N_NULL)], 95)
print("  chance levels done")

# ---- decode --------------------------------------------------------------------

acc = {}
for c0, d, (tname, (mask, y)), r in product(COUPLING, DELAYS, TARGETS.items(), READOUTS):
    acc[(c0, d, tname, r)] = accuracy(feats[(c0, d, r)][mask], y[mask])

for tname in TARGETS:
    print(f"\nDecoding {tname!r}: cross-validated accuracy (chance 0.5; * = above 95% of shuffled labels)")
    print(f"{'readout':14s} {'c':>5s}" + "".join(f"{'d=' + str(d):>9s}" for d in DELAYS))
    for r, c0 in product(READOUTS, COUPLING):
        row = f"{r:14s} {c0:5.2f}"
        for d in DELAYS:
            a = acc[(c0, d, tname, r)]
            row += f"{a:8.3f}{'*' if a > null95[(tname, r)] else ' '}"
        print(row)

print("\nMode decay (log-linear fit of the history signal from delay 1 to 15)")
k_base = frozen_params().k_base
for c0 in COUPLING:
    t, s_sig, d_sig = mode_signal[c0]
    w = (t >= T_EXP_END + 1) & (t <= T_EXP_END + 15)
    rate_s = -np.polyfit(t[w], np.log(s_sig[w]), 1)[0]
    rate_d = -np.polyfit(t[w], np.log(d_sig[w]), 1)[0]
    print(f"  c = {c0:4.2f}: sum mode {rate_s:.3f}/time, difference mode {rate_d:.3f}/time "
          f"(linear estimate {k_base + 2 * c0:.2f})")

np.savez(HERE / "decoding_results.npz",
         keys=np.array(["|".join(map(str, k)) for k in acc]), values=np.array(list(acc.values())))

# ---- figure --------------------------------------------------------------------

colors = {0.0: "#8a8a8a", 0.05: "#c9a227", 0.3: "#1f6fb4"}
fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
panels = [
    (ax[0, 0], "A's history", [("A state", "-"), ("A+B state", "--")], "A's own history: A alone vs the pair (state)"),
    (ax[0, 1], "who got which", [("sum mode", ":"), ("diff mode", "-"), ("A+B state", "--")], "Who got which: sum vs difference mode"),
    (ax[1, 0], "A's history", [("A response", "-"), ("A+B response", "--")], "A's own history from probe responses"),
    (ax[1, 1], "B's history", [("A state", "-"), ("A response", "--")], "B's history read from A"),
]
for a, tname, readouts, title in panels:
    for (r, ls), c0 in product(readouts, COUPLING):
        a.plot(DELAYS, [acc[(c0, d, tname, r)] for d in DELAYS], ls=ls, marker="o",
               color=colors[c0], label=f"{r}, c={c0}")
    a.axhline(max(null95[(tname, r)] for r, _ in readouts), color="k", lw=0.7, ls=":")
    a.set(title=title, xlabel="delay after experience", ylabel="accuracy", ylim=(0.4, 1.02), xscale="log")
    a.legend(fontsize=7, ncol=2)
fig.suptitle("Experiment 1d: is blended history lost or redistributed? (dotted = chance, 95% of shuffled labels)")
fig.savefig(HERE / "decoding.png", dpi=120)
print("\nSaved decoding.png and decoding_results.npz")
plt.show()
