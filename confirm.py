"""Experiment 2f from METHODS.md: confirming "state fades, response persists".

2e protocol on new noise (seed 6100), delays 100-200, stricter criterion, with the
fixed and dense models as negative controls and an activity reset at delay 150.
Saves confirm_results.npz and prints the tables.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from experiment1 import frozen_params, P1
from tools import T_EXP_END, WINDOW, N_BOOT, at_step, response, effects

HERE = Path(__file__).parent
DELAYS = [100, 125, 150, 175, 200]
RESET_DELAY = 150
R = 400
STATE_BAR = 0.05
MIN_EFFECT = 0.01

etas = np.load(HERE / "gating_results.npz")["etas"]          # dense, input-gated, random sparse, modular
base = frozen_params(c0=0.0, env="fixed", seed=6100, repeats=R, t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
sparse_mask = np.zeros((5, 5))
for src, tgt in [(3, 1), (5, 1), (1, 2), (2, 3), (1, 5), (2, 5)]:
    sparse_mask[tgt - 1, src - 1] = 1.0
VARIANTS = {
    "random sparse": replace(base, J=base.J * sparse_mask, eta=etas[2], learn_links="existing"),
    "input-gated": replace(base, learn_gate="input", eta=etas[1], learn_links="existing"),
    "fixed": base,
    "dense ungated": replace(base, eta=etas[0], learn_links="existing"),
}

rng = np.random.default_rng(81)
start = np.full((R, 5), 0.5)
res = {}
for name, p in VARIANTS.items():
    for d in DELAYS:
        t_p = T_EXP_END + d
        i0 = int(round(t_p / p.dt))
        dR_exp, un_exp = response(p, P1, 0, t_p, start, readonly=True)
        dR_none, un_none = response(p, None, 0, t_p, start, readonly=True)
        ds = np.linalg.norm(un_exp["xA"][i0] - un_none["xA"][i0], axis=1)
        noise = np.linalg.norm(un_none["xA"][i0] - p.baseline, axis=1)
        idx = rng.integers(R, size=(N_BOOT, R))
        st_boot = ds[idx].mean(axis=1) / noise[idx].mean(axis=1)
        eff = effects(dR_exp, dR_none, rng)
        res[(name, d)] = {"state": ds.mean() / noise.mean(), "state_hi": np.percentile(st_boot, 97.5),
                          "sys": eff[1], "null": eff[2], "lo": eff[3], "hi": eff[4]}
        if d == RESET_DELAY:
            cx, cxB = un_none["xA"][i0].copy(), un_none["xB"][i0].copy()

            def reset(s, cx=cx, cxB=cxB):
                s["xA"][:] = cx
                s["xB"][:] = cxB
                for k in ("hA", "hB", "mA", "mB"):
                    s[k][:] = 0.0

            dR_reset, _ = response(p, P1, 0, t_p, start, hook=at_step(i0, reset), readonly=True)
            res[(name, "reset")] = effects(dR_reset, dR_none, rng)[1]
    print(f"  done {name}")


def meets(r):
    return r["state_hi"] < STATE_BAR and r["sys"] > r["null"] and r["sys"] >= MIN_EFFECT


print("\nPer delay: state % [upper 95%], systematic feature-1 effect % (null), criterion met?")
for name in VARIANTS:
    print(f"\n  {name}")
    for d in DELAYS:
        r = res[(name, d)]
        print(f"    delay {d:3d}: state {100 * r['state']:5.2f} [{100 * r['state_hi']:5.2f}]   "
              f"effect {100 * r['sys']:6.3f} (null {100 * r['null']:.3f}) [{100 * r['lo']:.3f}, {100 * r['hi']:.3f}]   "
              f"{'MEETS' if meets(r) else '-'}")
    n = sum(meets(res[(name, d)]) for d in DELAYS)
    kept = res[(name, "reset")] / res[(name, RESET_DELAY)]["sys"] if res[(name, RESET_DELAY)]["sys"] > 0 else np.nan
    print(f"    meets at {n}/5 delays; activity reset at {RESET_DELAY} keeps {kept:.0%} of the systematic effect")

np.savez(HERE / "confirm_results.npz",
         keys=np.array([f"{n}|{d}" for n, d in res if d != "reset"]),
         values=np.array([[v["state"], v["state_hi"], v["sys"], v["null"], v["lo"], v["hi"]]
                          for k, v in res.items() if k[1] != "reset"]),
         resets=np.array([res[(n, "reset")] for n in VARIANTS]))
print("\nSaved confirm_results.npz")
