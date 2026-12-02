"""Experiment 2 from METHODS.md: memory mechanisms compared at matched strength.

Fixed network vs slow trace vs plastic connections vs shuffled plastic.
Saves mechanisms.png and mechanisms_results.npz.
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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment1 import frozen_params, P1, P2
from model import run

HERE = Path(__file__).parent
T_EXP_END = 25.0
DELAYS = [5, 15, 30, 60, 100, 150]
WINDOW = 50.0
R = 400
TARGET = 0.25           # matched response effect, probe feature 1, delay 5
SPECIAL_DELAY = 100     # reset, transfer and decoding
N_DEC = 200
N_NULL = 200

base = frozen_params(c0=0.0, env="fixed", seed=6000, repeats=R,
                     t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
n_win = int(round(WINDOW / base.dt))


def probe_vec(feature, size=0.2):
    v = np.zeros(5)
    if feature == "all":
        v[:] = 0.1
    else:
        v[feature] = size
    return v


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
    """Rearrange each run's learned change (J - J0, off-diagonal) among the links."""
    F = p.n_features
    off = ~np.eye(F, dtype=bool)
    perms = [np.random.default_rng(seed + r).permutation(off.sum()) for r in range(p.repeats)]

    def act(s):
        for key in ("JA", "JB"):
            J = s[key]
            for r, perm in enumerate(perms):
                dJ = (J[r] - p.J)[off]
                J[r][off] = p.J[off] + dJ[perm]
    return act


def response_effect(p, delay, feature, hook_exp=None, hook_none=None, runs=None):
    """Relative D_response: experienced vs none, probe-attributable, paired noise."""
    t_p = T_EXP_END + delay
    i0 = int(round(t_p / p.dt))
    sl = slice(i0, i0 + n_win)
    pv = probe_vec(feature)
    dR = {}
    for exp, hook in ((True, hook_exp), (False, hook_none)):
        pat = P1 if exp else None
        un = runs[exp] if (runs is not None and hook is None) else run(p, stimulus(pat, None, None), x_start=start, intervene=hook)
        pr = run(p, stimulus(pat, pv, t_p), x_start=start, intervene=hook)
        dR[exp] = pr["xA"][sl] - un["xA"][sl]
    diff = np.sqrt(((dR[True] - dR[False]) ** 2).sum(axis=(0, 2)))
    ref = np.sqrt((dR[False] ** 2).sum(axis=(0, 2)))
    return diff.mean() / ref.mean()


# ---- calibration --------------------------------------------------------------

def calibrate(key, lo, hi):
    p_cal = replace(base, repeats=100, t_max=T_EXP_END + 5 + WINDOW + 1.0)
    global start
    start = np.full((100, 5), 0.5)
    f = lambda v: response_effect(replace(p_cal, **{key: v}), 5, 0)
    while f(hi) < TARGET:
        hi *= 4
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < TARGET else (lo, mid)
    v = np.sqrt(lo * hi)
    print(f"  calibrated {key} = {v:.4g} (effect {f(v):.3f})")
    return v


start = np.full((100, 5), 0.5)
p_fixed_effect = response_effect(replace(base, repeats=100, t_max=T_EXP_END + 5 + WINDOW + 1.0), 5, 0)
print(f"  fixed model effect at delay 5 (probe f1): {p_fixed_effect:.3f}")
trace_gain = calibrate("trace_gain", 1e-4, 0.01)
eta = calibrate("eta", 1e-3, 0.1)
start = np.full((R, 5), 0.5)

VARIANTS = {
    "fixed": base,
    "slow trace": replace(base, trace_gain=trace_gain),
    "plastic": replace(base, eta=eta),
}

# ---- delay curves --------------------------------------------------------------

res = {}
unprobed = {}
for name, p in VARIANTS.items():
    unprobed[name] = {exp: run(p, stimulus(P1 if exp else None, None, None), x_start=start) for exp in (True, False)}
    u = unprobed[name]
    for d in DELAYS:
        i0 = int(round((T_EXP_END + d) / p.dt))
        noise = np.linalg.norm(u[False]["xA"][i0] - p.baseline, axis=1).mean()
        res[(name, "state", d)] = np.linalg.norm(u[True]["xA"][i0] - u[False]["xA"][i0], axis=1).mean() / noise
        for feat in (0, 4):
            res[(name, f"f{feat + 1}", d)] = response_effect(p, d, feat, runs=u)
    print(f"  done {name}")

p = VARIANTS["plastic"]
for d in DELAYS:
    i0 = int(round((T_EXP_END + d) / p.dt))
    res[("shuffled plastic", "state", d)] = res[("plastic", "state", d)]
    for feat in (0, 4):
        hook = at_step(i0, shuffle_action(p, seed=900))
        res[("shuffled plastic", f"f{feat + 1}", d)] = response_effect(p, d, feat, hook_exp=hook, hook_none=hook)
print("  done shuffled plastic")

# ---- reset and transfer at delay 100 --------------------------------------------

d = SPECIAL_DELAY
special = {}
for name, p in VARIANTS.items():
    i0 = int(round((T_EXP_END + d) / p.dt))
    ctrl = unprobed[name][False]
    cx, cxB = ctrl["xA"][i0].copy(), ctrl["xB"][i0].copy()

    def reset(s, cx=cx, cxB=cxB):
        s["xA"][:] = cx
        s["xB"][:] = cxB
        for k in ("hA", "hB", "mA", "mB"):
            s[k][:] = 0.0

    special[(name, "no reset")] = res[(name, "f1", d)]
    special[(name, "reset")] = response_effect(p, d, 0, hook_exp=at_step(i0, reset))

p = VARIANTS["plastic"]
i0 = int(round((T_EXP_END + d) / p.dt))
captured = {}
run(p, stimulus(P1, None, None), x_start=start,
    intervene=at_step(i0, lambda s: captured.update(JA=s["JA"].copy(), JB=s["JB"].copy())))


def transplant(s):
    s["JA"][:] = captured["JA"]
    s["JB"][:] = captured["JB"]


# naive system (no experience) with the experienced connections, vs plain naive
pv = probe_vec(0)
sl = slice(i0, i0 + n_win)
dR = {}
for label, hook in (("transplant", at_step(i0, transplant)), ("naive", None)):
    un = run(p, stimulus(None, None, None), x_start=start, intervene=hook)
    pr = run(p, stimulus(None, pv, T_EXP_END + d), x_start=start, intervene=hook)
    dR[label] = pr["xA"][sl] - un["xA"][sl]
special[("plastic", "transfer")] = (np.sqrt(((dR["transplant"] - dR["naive"]) ** 2).sum(axis=(0, 2))).mean()
                                    / np.sqrt((dR["naive"] ** 2).sum(axis=(0, 2))).mean())
print("  done reset and transfer")

# ---- decoding at delay 100 -------------------------------------------------------

def accuracy(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed)).mean()


dec = {}
rng = np.random.default_rng(13)
for name, p0 in VARIANTS.items():
    t_p = T_EXP_END + d
    i0 = int(round(t_p / p0.dt))
    idx = [i0 + 50 * k for k in range(1, 6)]
    X_state, X_resp, y = [], [], []
    for lab, pat in enumerate((P1, P2)):
        p = replace(p0, repeats=N_DEC, seed=7000 + lab, t_max=t_p + 26.0)
        st = np.full((N_DEC, 5), 0.5)
        un = run(p, stimulus(pat, None, None), x_start=st)
        pr = run(p, stimulus(pat, probe_vec("all"), t_p), x_start=st)
        X_state.append(un["xA"][i0])
        X_resp.append((pr["xA"][idx] - un["xA"][idx]).transpose(1, 0, 2).reshape(N_DEC, -1))
        y.append(np.full(N_DEC, lab))
    y = np.concatenate(y)
    for readout, X in (("state", np.concatenate(X_state)), ("response", np.concatenate(X_resp))):
        a = accuracy(X, y)
        null = np.percentile([accuracy(X, rng.permutation(y), seed=k) for k in range(N_NULL)], 95)
        dec[(name, readout)] = (a, null)
print("  done decoding")

# ---- report ----------------------------------------------------------------------

names = ["fixed", "slow trace", "plastic", "shuffled plastic"]
print(f"\nMatched strength: trace_gain = {trace_gain:.4g}, eta = {eta:.4g} "
      f"(target {TARGET:.0%} effect, probe f1, delay 5; fixed model {p_fixed_effect:.1%})")
for key, label in (("state", "Retained state (D_state / noise distance)"),
                   ("f1", "Changed response, probe trained feature 1"),
                   ("f5", "Changed response, probe untrained feature 5")):
    print(f"\n{label}, %")
    print(f"{'variant':18s}" + "".join(f"{'d=' + str(d):>9s}" for d in DELAYS))
    for n in names:
        print(f"{n:18s}" + "".join(f"{100 * res[(n, key, d)]:9.2f}" for d in DELAYS))
print("\nSpecificity (f1 effect / f5 effect)")
for n in names:
    print(f"{n:18s}" + "".join(f"{res[(n, 'f1', d)] / res[(n, 'f5', d)]:9.2f}" for d in DELAYS))
print(f"\nAt delay {SPECIAL_DELAY}, probe f1 (% change in response):")
for n in VARIANTS:
    print(f"  {n:12s} no reset {100 * special[(n, 'no reset')]:6.2f}   reset activity {100 * special[(n, 'reset')]:6.2f}")
print(f"  plastic transfer to a naive system: {100 * special[('plastic', 'transfer')]:.2f}")
print(f"\nDecoding P1 vs P2 at delay {SPECIAL_DELAY} (accuracy; chance 95% level in brackets)")
for n in VARIANTS:
    print(f"  {n:12s} state {dec[(n, 'state')][0]:.3f} [{dec[(n, 'state')][1]:.3f}]   "
          f"response {dec[(n, 'response')][0]:.3f} [{dec[(n, 'response')][1]:.3f}]")

np.savez(HERE / "mechanisms_results.npz",
         keys=np.array(["|".join(map(str, k)) for k in res]), values=np.array(list(res.values())),
         trace_gain=trace_gain, eta=eta)

# ---- figure ------------------------------------------------------------------------

colors = {"fixed": "#8a8a8a", "slow trace": "#c9a227", "plastic": "#1f6fb4", "shuffled plastic": "#2a9d55"}
fig, ax = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
for a, key, title in ((ax[0, 0], "state", "Retained state"), (ax[0, 1], "f1", "Changed response: trained feature 1"),
                      (ax[0, 2], "f5", "Changed response: untrained feature 5")):
    for n in names:
        if key == "state" and n == "shuffled plastic":
            continue
        a.plot(DELAYS, [100 * res[(n, key, d)] for d in DELAYS], marker="o", color=colors[n], label=n)
    a.set(title=title, xlabel="delay after experience", ylabel="%", xscale="log", yscale="log")
    a.legend(fontsize=8)

a = ax[1, 0]
for n in names:
    a.plot(DELAYS, [res[(n, "f1", d)] / res[(n, "f5", d)] for d in DELAYS], marker="o", color=colors[n], label=n)
a.axhline(1, color="k", lw=0.6, ls=":")
a.set(title="Specificity (trained / untrained effect)", xlabel="delay after experience", xscale="log")
a.legend(fontsize=8)

a = ax[1, 1]
x = np.arange(3)
a.bar(x - 0.2, [100 * special[(n, "no reset")] for n in VARIANTS], 0.4, label="no reset", color="#8a8a8a")
a.bar(x + 0.2, [100 * special[(n, "reset")] for n in VARIANTS], 0.4, label="activity reset", color="#1f6fb4")
a.bar([3], [100 * special[("plastic", "transfer")]], 0.4, label="plastic: transfer to naive", color="#2a9d55")
a.set_xticks(list(x) + [3], list(VARIANTS) + ["transfer"])
a.set(title=f"Delay {SPECIAL_DELAY}: reset and transfer (probe f1)", ylabel="% change in response")
a.legend(fontsize=8)

a = ax[1, 2]
for k, readout in enumerate(("state", "response")):
    a.bar(x + (k - 0.5) * 0.4, [dec[(n, readout)][0] for n in VARIANTS], 0.4, label=f"from {readout}",
          color=["#c9a227", "#1f6fb4"][k])
a.axhline(max(v[1] for v in dec.values()), color="k", lw=0.7, ls=":")
a.set_xticks(x, list(VARIANTS))
a.set(title=f"Decoding P1 vs P2 at delay {SPECIAL_DELAY} (dotted = chance)", ylabel="accuracy", ylim=(0.4, 1.02))
a.legend(fontsize=8)

fig.suptitle("Experiment 2: memory mechanisms at matched strength")
fig.savefig(HERE / "mechanisms.png", dpi=120)
print("\nSaved mechanisms.png and mechanisms_results.npz")
plt.show()
