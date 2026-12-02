"""Experiment 2e from METHODS.md: read-only probes at the 2c learning rates.

Same as Experiment 2d but without recalibration, so only the probe differs from
2c. Saves fixedrate_results.npz and prints the tables.
"""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from experiment1 import frozen_params, P1
from tools import T_EXP_END, WINDOW, response, effects

HERE = Path(__file__).parent
DELAYS = [5, 15, 30, 60, 100, 150]
R = 400

etas = np.load(HERE / "gating_results.npz")["etas"]          # dense, input-gated, random sparse, modular
base = frozen_params(c0=0.0, env="fixed", seed=6000, repeats=R, t_max=T_EXP_END + max(DELAYS) + WINDOW + 1.0)
J0 = base.J
sparse_mask = np.zeros((5, 5))
for src, tgt in [(3, 1), (5, 1), (1, 2), (2, 3), (1, 5), (2, 5)]:
    sparse_mask[tgt - 1, src - 1] = 1.0
module = np.array([0, 0, 0, 1, 1])
modular_mask = (module[:, None] == module[None, :]).astype(float)
VARIANTS = {
    "dense ungated": replace(base, J=J0, learn_gate="none", eta=etas[0]),
    "input-gated": replace(base, J=J0, learn_gate="input", eta=etas[1]),
    "random sparse": replace(base, J=J0 * sparse_mask, learn_gate="none", eta=etas[2]),
    "modular": replace(base, J=J0 * modular_mask, learn_gate="none", eta=etas[3]),
}
VARIANTS = {n: replace(p, learn_links="existing") for n, p in VARIANTS.items()}

rng = np.random.default_rng(51)
start = np.full((R, 5), 0.5)
res = {}
for name, p in VARIANTS.items():
    for d, feat in product(DELAYS, (0, 4)):
        t_p = T_EXP_END + d
        dR_exp, un_exp = response(p, P1, feat, t_p, start, readonly=True)
        dR_none, un_none = response(p, None, feat, t_p, start, readonly=True)
        res[(name, feat, d)] = effects(dR_exp, dR_none, rng)
        if feat == 0:
            i0 = int(round(t_p / p.dt))
            noise = np.linalg.norm(un_none["xA"][i0] - p.baseline, axis=1).mean()
            res[(name, "state", d)] = np.linalg.norm(un_exp["xA"][i0] - un_none["xA"][i0], axis=1).mean() / noise
    print(f"  done {name}")

names = list(VARIANTS)


def spec(n, d):
    a, b = res[(n, 0, d)], res[(n, 4, d)]
    return (a[1] / b[1], "") if b[1] > b[2] else (a[1] / b[2], ">")


print("\nLearning rates (2c values): " + ", ".join(f"{n} {VARIANTS[n].eta:.4g}" for n in names))
for feat in (0, 4):
    print(f"\nSystematic effect, probe feature {feat + 1}, % (* = above sign-flip null)")
    print(f"{'variant':15s}" + "".join(f"{'d=' + str(d):>10s}" for d in DELAYS))
    for n in names:
        print(f"{n:15s}" + "".join(f"{100 * res[(n, feat, d)][1]:9.2f}{'*' if res[(n, feat, d)][1] > res[(n, feat, d)][2] else ' '}"
                                   for d in DELAYS))
print("\nSystematic specificity (f1 / f5)")
for n in names:
    print(f"{n:15s}" + "".join(f"{spec(n, d)[1] + format(spec(n, d)[0], '.2f'):>10s}" for d in DELAYS))
print("\nRetained state (% of noise distance)")
for n in names:
    print(f"{n:15s}" + "".join(f"{100 * res[(n, 'state', d)]:10.1f}" for d in DELAYS))
print("\nSelf-reinforcing (systematic f1 at delay 150 > delay 5): " + ", ".join(
    f"{n} {'yes' if res[(n, 0, 150)][1] > res[(n, 0, 5)][1] else 'no'}" for n in names))
print("Systematic f1 kept, delay 5 -> 150: " + ", ".join(
    f"{n} {res[(n, 0, 150)][1] / res[(n, 0, 5)][1]:.0%}" for n in names))
print("At delay 100, input-gated: state " + f"{100 * res[('input-gated', 'state', 100)]:.1f}%, f1 systematic "
      f"{100 * res[('input-gated', 0, 100)][1]:.2f}% (null {100 * res[('input-gated', 0, 100)][2]:.2f}%)")

np.savez(HERE / "fixedrate_results.npz", keys=np.array(["|".join(map(str, k)) for k in res]),
         values=np.array([np.atleast_1d(v).tolist() + [np.nan] * (5 - len(np.atleast_1d(v))) for v in res.values()]))
print("\nSaved fixedrate_results.npz")
