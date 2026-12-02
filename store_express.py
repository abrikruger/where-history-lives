"""Experiment 4 from METHODS.md: store vs express (thresholds x saturation).

For the fixed model and the plastic model (dense, eta 0.011, read-only probe,
existing links): is history stored (state, learned connections) and is it
expressed (systematic response effect), in each of the four nonlinearity cells?
Saves store_express_results.npz and prints the tables.
"""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from experiment1 import frozen_params, P1
from tools import T_EXP_END, WINDOW, at_step, response, effects

HERE = Path(__file__).parent
R = 400
DELAY = 15
ETA = 0.011

base = frozen_params(c0=0.0, env="fixed", seed=6000, repeats=R, t_max=T_EXP_END + DELAY + WINDOW + 1.0)
slope = 1 / (4 * base.width)
rng = np.random.default_rng(61)
start = np.full((R, 5), 0.5)
t_p = T_EXP_END + DELAY
i0 = int(round(t_p / base.dt))


def cell(thresholds, saturation):
    p = base if thresholds else replace(base, J=base.J * slope, nonlinear=False)
    return replace(p, stim_gain="saturating" if saturation else "linear")


res = {}
for model, thr, sat in product(("fixed", "plastic"), (True, False), (True, False)):
    p = cell(thr, sat)
    if model == "plastic":
        p = replace(p, eta=ETA, learn_links="existing")
    captured = {}
    hooks = {exp: (at_step(i0, lambda s, exp=exp: captured.update({exp: s["JA"].copy()})) if model == "plastic" else None)
             for exp in (True, False)}
    dR_exp, un_exp = response(p, P1, 0, t_p, start, hook=hooks[True], readonly=(model == "plastic"))
    dR_none, un_none = response(p, None, 0, t_p, start, hook=hooks[False], readonly=(model == "plastic"))
    noise = np.linalg.norm(un_none["xA"][i0] - p.baseline, axis=1).mean()
    state = np.linalg.norm(un_exp["xA"][i0] - un_none["xA"][i0], axis=1).mean() / noise
    dJ = np.linalg.norm((captured[True] - captured[False]).mean(axis=0)) if model == "plastic" else np.nan
    res[(model, thr, sat)] = (state, dJ, *effects(dR_exp, dR_none, rng))
    print(f"  done {model} thresholds={'on' if thr else 'off'} saturation={'on' if sat else 'off'}")

print(f"\nProbe feature 1 at delay {DELAY}. Stored: state (% of noise distance), learned change ||mean dJ|| x1000.")
print("Expressed: systematic response effect % (* = above sign-flip null).\n")
print(f"{'model':8s} {'thresholds':>10s} {'saturation':>10s} {'state':>8s} {'dJ':>8s} {'systematic':>12s} {'null':>7s} {'per-run':>8s}")
for (model, thr, sat), (state, dJ, pr, sy, nu, lo, hi) in res.items():
    print(f"{model:8s} {'on' if thr else 'off':>10s} {'on' if sat else 'off':>10s} {100 * state:8.1f} "
          f"{1000 * dJ:8.3f} {100 * sy:11.3f}{'*' if sy > nu else ' '} {100 * nu:7.3f} {100 * pr:8.3f}")
for model in ("fixed", "plastic"):
    s = lambda thr, sat: res[(model, thr, sat)][3]
    inter = s(True, True) - s(True, False) - s(False, True) + s(False, False)
    print(f"\n{model}: main effect of thresholds {100 * ((s(True, True) + s(True, False)) - (s(False, True) + s(False, False))) / 2:+.3f} pts, "
          f"saturation {100 * ((s(True, True) + s(False, True)) - (s(True, False) + s(False, False))) / 2:+.3f} pts, "
          f"interaction {100 * inter:+.3f} pts")

np.savez(HERE / "store_express_results.npz", keys=np.array(["|".join(map(str, k)) for k in res]),
         values=np.array([list(v) for v in res.values()]))
print("\nSaved store_express_results.npz")
