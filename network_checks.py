"""Test 5 from METHODS.md: network and environment checks (5a is re-running
sanity_check.py and coupling_checks.py)."""

import numpy as np

from experiment1 import frozen_params, run_condition, outcomes, T_PROBE
from model import shared_part


def verdict(ok):
    return "PASS" if ok else "FAIL"


def derangement(n, rng):
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


R = 400
start = np.full((R, 5), 0.5)

# 5b: passive surroundings cannot carry A -> B influence.
print("Test 5b  uncoupled, passive surroundings, probe A")
worst = 0.0
for env in ["fixed", "fluctuating"]:
    p = frozen_params(c0=0.0, env=env)
    on, off = run_condition(p, "same", start)
    leak = np.abs(on["xB"] - off["xB"]).max()
    worst = max(worst, leak)
    print(f"  {env:12s} B max |response| = {leak:.2e}")
print(f"  {verdict(worst < 1e-12)}")

# 5c: linear superposition - history cannot change the probe response.
print("\nTest 5c  probe response magnitude by experience (coupled, fixed surroundings)")
for nonlinear in [False, True]:
    mags = {}
    for exp in ["none", "same", "different"]:
        p = frozen_params(nonlinear=nonlinear, c0=0.3)
        on, off = run_condition(p, exp, start)
        mags[exp] = outcomes(on, off, p)["magnitude"].mean()
    spread = (max(mags.values()) - min(mags.values())) / mags["none"]
    label = "thresholds + saturation" if nonlinear else "linear"
    vals = "  ".join(f"{k} {v:.5f}" for k, v in mags.items())
    if nonlinear:
        print(f"  {label:24s} {vals}   spread {spread:.2%} (reported)")
    else:
        print(f"  {label:24s} {vals}   spread {spread:.3%}  {verdict(spread < 0.01)}")

# 5d: a shared environment alone makes unrelated systems look related.
print("\nTest 5d  uncoupled, fluctuating surroundings, no experience")
p = frozen_params(c0=0.0, env="fluctuating")
_, off = run_condition(p, "none", start)
i0 = int(np.argmin(np.abs(off["t"] - T_PROBE[0])))
A, B = off["xA"][i0:i0 + 1], off["xB"][i0:i0 + 1]
dep = shared_part(A, B)[0]
rng = np.random.default_rng(3)
null = np.array([shared_part(A, B[:, derangement(R, rng)])[0] for _ in range(1000)])
hi = np.percentile(null, 97.5)
print(f"  A-B dependence at t = 100: {dep:.3f} vs scrambled null 97.5% = {hi:.3f}  "
      f"{verdict(dep > hi)} (confound present, as expected)")
p_fixed = frozen_params(c0=0.0, env="fixed")
_, off_f = run_condition(p_fixed, "none", start)
dep_f = shared_part(off_f["xA"][i0:i0 + 1], off_f["xB"][i0:i0 + 1])[0]
print(f"  same with fixed surroundings (reported): {dep_f:.3f}")
