"""Experiment 1c from METHODS.md: why does the history effect peak near delay 15?

Frozen model, uncoupled, fixed surroundings, experience "same" vs none, paired
noise. Saves peak_test.png and prints the tables.
"""

from dataclasses import replace
import os
from pathlib import Path

import matplotlib
if os.environ.get("IDEA2_NO_SHOW"):     # set when running unattended: save plots, don't show
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment1 import frozen_params, P1
from model import run

HERE = Path(__file__).parent
DELAYS = [0.5, 2, 5, 10, 15, 20, 30, 60]
RESET_DELAYS = [5, 15, 30]
T_EXP_END = 25.0
WINDOW = 50.0
R = 400


def stimulus(experienced, probe_feature, t_probe):
    zero = np.zeros(5)
    probe = np.zeros(5)
    if probe_feature is not None:
        probe[probe_feature] = 0.2

    def stim(t, p):
        sA = P1 if (experienced and 20.0 <= t < T_EXP_END) else zero
        if t_probe is not None and t_probe <= t < t_probe + 1.0:
            sA = sA + probe
        return sA, P1 if (experienced and 20.0 <= t < T_EXP_END) else zero

    return stim


base = frozen_params(c0=0.0, env="fixed", seed=4000, t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
J = base.J
slope = 1 / (4 * base.width)
J_cut = J.copy()
J_cut[2, 0] = J_cut[2, 1] = 0.0        # J[i, j] is the influence of feature j on feature i
VARIANTS = {
    "frozen": base,
    "cut 1-2 -> 3": replace(base, J=J_cut),
    "no network": replace(base, J=np.zeros_like(J)),
    "thresholds off": replace(base, J=J * slope, nonlinear=False),
    "saturation off": replace(base, stim_gain="linear"),
    "both off": replace(base, J=J * slope, nonlinear=False, stim_gain="linear"),
}
PROBES = {"frozen": [0, 2, 4], "cut 1-2 -> 3": [0, 2, 4]}
start = np.full((R, 5), 0.5)
n_win = int(round(WINDOW / base.dt))


def response_effect(p, feat, t_p, unprobed):
    """Relative D_response (mean over runs) for a probe of `feat` at t_p."""
    i0 = int(round(t_p / p.dt))
    sl = slice(i0, i0 + n_win)
    dR = {}
    for exp in (False, True):
        pr = run(p, stimulus=stimulus(exp, feat, t_p), x_start=start)
        dR[exp] = pr["xA"][sl] - unprobed[exp]["xA"][sl]
    diff = np.sqrt(((dR[True] - dR[False]) ** 2).sum(axis=(0, 2)))
    ref = np.sqrt((dR[False] ** 2).sum(axis=(0, 2)))
    return diff.mean() / ref.mean()


results = {}
unprobed_store = {}
for name, p in VARIANTS.items():
    unprobed = {exp: run(p, stimulus=stimulus(exp, None, None), x_start=start) for exp in (False, True)}
    unprobed_store[name] = unprobed
    for feat in PROBES.get(name, [2]):
        results[(name, feat)] = [response_effect(p, feat, T_EXP_END + d, unprobed) for d in DELAYS]
    print(f"  done {name}")

# ---- part 1: per-feature state difference and echo ---------------------------

t = unprobed_store["frozen"][True]["t"]
state_diff = {name: np.abs(unprobed_store[name][True]["xA"] - unprobed_store[name][False]["xA"]).mean(axis=1)
              for name in ["frozen", "cut 1-2 -> 3"]}
h = np.zeros_like(t)
for i in range(1, len(t)):
    s = 0.06 if 20.0 <= t[i - 1] < T_EXP_END else 0.0
    h[i] = h[i - 1] + base.dt * (-h[i - 1] / base.tau_echo + s)

print("\nPart 1: delay after experience at which each feature's state difference peaks (frozen)")
after = t >= T_EXP_END
for f in range(5):
    sd = state_diff["frozen"][:, f]
    k = np.argmax(np.where(after, sd, -1))
    print(f"  feature {f + 1}: peak {sd[k]:.4f} at delay {t[k] - T_EXP_END:5.1f}")
print(f"  echo (features 1-2): peaks at delay {t[np.argmax(h)] - T_EXP_END:.1f}, "
      f"{h[int(round((T_EXP_END + 15) / base.dt))] / h.max():.0%} of max left at delay 15")

# ---- parts 2-4: response effect by delay ------------------------------------

print("\nParts 2-4: changed response (D_response / response, %) by delay")
print(f"{'variant':16s} {'probe':>6s}" + "".join(f"{d:>8}" for d in DELAYS) + "   peak at")
for (name, feat), vals in results.items():
    row = f"{name:16s} {'f' + str(feat + 1):>6s}" + "".join(f"{100 * v:8.3f}" for v in vals)
    print(row + f"   {DELAYS[int(np.argmax(vals))]}")

# ---- part 5: state reset (mediation) ----------------------------------------

print("\nPart 5: state reset just before the probe (feature 3), frozen model")
p = VARIANTS["frozen"]
unprobed = unprobed_store["frozen"]
reset_res = {}
for d in RESET_DELAYS:
    t_p = T_EXP_END + d
    i0 = int(round(t_p / p.dt))
    sl = slice(i0, i0 + n_win)
    ctrl_x = unprobed[False]["xA"][i0].copy()
    ctrl_xB = unprobed[False]["xB"][i0].copy()
    pr_none = run(p, stimulus=stimulus(False, 2, t_p), x_start=start)
    dR_none = pr_none["xA"][sl] - unprobed[False]["xA"][sl]
    ref = np.sqrt((dR_none ** 2).sum(axis=(0, 2))).mean()
    row = {}
    for mode in ["none", "x only", "x and echo"]:
        def reset(i, tt, s, mode=mode, i0=i0):
            if i == i0 and mode != "none":
                s["xA"][:] = ctrl_x
                s["xB"][:] = ctrl_xB
                if mode == "x and echo":
                    s["hA"][:] = 0.0
                    s["hB"][:] = 0.0
        un = run(p, stimulus=stimulus(True, None, None), x_start=start, intervene=reset)
        pr = run(p, stimulus=stimulus(True, 2, t_p), x_start=start, intervene=reset)
        dR = pr["xA"][sl] - un["xA"][sl]
        row[mode] = np.sqrt(((dR - dR_none) ** 2).sum(axis=(0, 2))).mean() / ref
    reset_res[d] = row
    print(f"  delay {d:>3}: no reset {100 * row['none']:.3f}%   reset x only {100 * row['x only']:.3f}%   "
          f"reset x and echo {100 * row['x and echo']:.2e}%")

# ---- figure -----------------------------------------------------------------

fig, ax = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
cols = ["#1f6fb4", "#2a9d55", "#8a8a8a", "#c9a227", "#b0413e"]

a = ax[0, 0]
win = (t >= 15) & (t <= T_EXP_END + 80)
for f in range(5):
    a.plot(t[win] - T_EXP_END, state_diff["frozen"][win, f], color=cols[f], lw=2, label=f"feature {f + 1}")
a2 = a.twinx()
a2.plot(t[win] - T_EXP_END, h[win], color="k", ls=":", lw=1.2, label="echo h (features 1-2)")
a2.set_ylabel("echo h")
a.axvline(0, color="k", lw=0.5)
a.set(title="Part 1: state difference per feature (experienced - none), frozen",
      xlabel="time since experience ended", ylabel="mean |difference|", yscale="log", ylim=(1e-4, None))
a.legend(fontsize=8, loc="upper right")
a2.legend(fontsize=8, loc="lower left")

a = ax[0, 1]
for k, feat in enumerate([0, 2, 4]):
    a.plot(DELAYS, 100 * np.array(results[("frozen", feat)]), marker="o", color=cols[k * 2],
           label=f"probe f{feat + 1}, frozen")
    a.plot(DELAYS, 100 * np.array(results[("cut 1-2 -> 3", feat)]), marker="s", ls="--", color=cols[k * 2],
           label=f"probe f{feat + 1}, cut 1-2->3")
a.set(title="Part 2-3: which feature is probed, and cutting 1-2 -> 3", xlabel="delay", ylabel="% change in response",
      xscale="log", yscale="log")
a.legend(fontsize=8)

a = ax[1, 0]
for k, name in enumerate(["frozen", "cut 1-2 -> 3", "no network", "thresholds off", "saturation off", "both off"]):
    vals = 100 * np.array(results[(name, 2)])
    vals = np.where(vals > 0, vals, np.nan)
    a.plot(DELAYS, vals, marker="o", label=name, color=(cols + ["#6a4c93"])[k])
a.set(title="Part 3-4: probe feature 3, network and nonlinearity switches", xlabel="delay",
      ylabel="% change in response", xscale="log", yscale="log")
a.legend(fontsize=8)

a = ax[1, 1]
w = 0.25
x = np.arange(len(RESET_DELAYS))
for k, mode in enumerate(["none", "x only", "x and echo"]):
    a.bar(x + (k - 1) * w, [100 * reset_res[d][mode] for d in RESET_DELAYS], w, label=f"reset: {mode}",
          color=["#8a8a8a", "#c9a227", "#1f6fb4"][k])
a.set_xticks(x, [f"delay {d}" for d in RESET_DELAYS])
a.set(title="Part 5: state reset before the probe (feature 3)", ylabel="% change in response")
a.legend(fontsize=8)

fig.suptitle("Experiment 1c: explaining the delayed peak")
fig.savefig(HERE / "peak_test.png", dpi=120)
print("\nSaved peak_test.png")
plt.show()
