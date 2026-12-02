"""Experiment 5 from METHODS.md: does history persist in the environment?

Uncoupled systems in one shared surrounding layer E (passive or active).
Just before the probe, E is swapped between experienced and naive runs to split
the history effect into what the systems carry and what the environment carries.
Saves envswap_results.npz and prints the tables.
"""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from experiment1 import frozen_params, P1
from tools import T_EXP_END, WINDOW, at_step, response, effects

HERE = Path(__file__).parent
R = 400
DELAYS = [15, 60]

rng = np.random.default_rng(71)
start = np.full((R, 5), 0.5)
res = {}
for active, d in product((False, True), DELAYS):
    p = frozen_params(c0=0.0, env="fixed", env_active=active, seed=9000, repeats=R,
                      t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
    t_p = T_EXP_END + d
    i0 = int(round(t_p / p.dt))
    probe_kw = dict(probe_B=False)
    dR_exp, un_exp = response(p, P1, 0, t_p, start, **probe_kw)
    dR_none, un_none = response(p, None, 0, t_p, start, **probe_kw)
    E_exp, E_none = un_exp["E"][i0].copy(), un_none["E"][i0].copy()

    def give(E):
        def act(s):
            s["E"][:] = E
        return at_step(i0, act)

    dR_envT, _ = response(p, None, 0, t_p, start, hook=give(E_exp), **probe_kw)     # naive system, experienced E
    dR_sysT, _ = response(p, P1, 0, t_p, start, hook=give(E_none), **probe_kw)      # experienced system, naive E
    mode = "active" if active else "passive"
    res[(mode, d, "full")] = effects(dR_exp, dR_none, rng)
    res[(mode, d, "environment transplant")] = effects(dR_envT, dR_none, rng)
    res[(mode, d, "system only")] = effects(dR_sysT, dR_none, rng)
    res[(mode, d, "E difference")] = (np.linalg.norm(E_exp - E_none, axis=1).mean(),) + (np.nan,) * 4
    print(f"  done {mode} delay {d}")

print("\nSystematic effect of history on A's response to a feature-1 probe, % (* = above sign-flip null)")
for mode, d in product(("passive", "active"), DELAYS):
    full = res[(mode, d, "full")][1]
    row = f"  {mode:8s} delay {d:>3}: "
    for part in ("full", "environment transplant", "system only"):
        _, sy, nu, lo, hi = res[(mode, d, part)]
        row += f"{part} {100 * sy:6.3f}{'*' if sy > nu else ' '} [{100 * lo:.3f}, {100 * hi:.3f}]   "
    env = res[(mode, d, "environment transplant")][1]
    print(row + f"environment share {env / full:.2f}; mean |E_exp - E_none| {res[(mode, d, 'E difference')][0]:.4f}")

np.savez(HERE / "envswap_results.npz", keys=np.array(["|".join(map(str, k)) for k in res]),
         values=np.array([list(v) for v in res.values()]))
print("\nSaved envswap_results.npz")
