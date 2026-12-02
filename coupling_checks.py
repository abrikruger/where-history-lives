"""Tests 2-4 from METHODS.md: does coupling do what the equations say?

    Test 2  fixed positive coupling: a poke to A reaches B
    Test 3  positive coupling, no renewal: coupling decays by its rule
    Test 4  zero coupling, positive renewal: can renewal create coupling from zero?

Saves coupling_checks.png next to this script.
"""

from dataclasses import replace
import os
from pathlib import Path

import matplotlib
if os.environ.get("IDEA2_NO_SHOW"):     # set when running unattended: save plots, don't show
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import Params, run

HERE = Path(__file__).parent


def verdict(ok):
    return "PASS" if ok else "FAIL"


def poke_A(t, p):
    """Stimulus to A only: 0.2 per time unit for t in [50, 51)."""
    sA = np.full(p.n_features, 0.2) if 50 <= t < 51 else np.zeros(p.n_features)
    return sA, np.zeros(p.n_features)


# ---- Test 2: fixed coupling, poke --------------------------------------------

fixed = Params(c0=0.3, decay=0.0, renewal=0.0, reshape=0.0)
resp = {}
for label, c0 in [("coupled", 0.3), ("uncoupled", 0.0)]:
    p = replace(fixed, c0=c0)
    off, on = run(p), run(p, stimulus=poke_A)      # same seed -> same noise
    resp[label] = {
        "A": (on["xA"] - off["xA"]).mean(axis=(1, 2)),
        "B": (on["xB"] - off["xB"]).mean(axis=(1, 2)),
        "c": on["c"].mean(axis=1),
    }
t = on["t"]
peak_B = resp["coupled"]["B"].max()
leak_B = np.abs(resp["uncoupled"]["B"]).max()
c_const = np.ptp(resp["coupled"]["c"])
ok2 = peak_B > 0.005 and leak_B < 1e-12
print("Test 2  fixed coupling 0.3, poke to A at t = 50")
print(f"  coupled:   A peak response {resp['coupled']['A'].max():.4f}, "
      f"B peak response {peak_B:.4f} at t = {t[resp['coupled']['B'].argmax()]:.1f}")
print(f"  uncoupled: B max |response| = {leak_B:.2e}")
print(f"  coupling stayed constant (range {c_const:.1e})  {verdict(ok2)}")

# ---- Test 3: positive coupling, no renewal -----------------------------------

dec = Params(c0=0.5, decay=0.02, renewal=0.0, reshape=0.0)
c_pure = run(dec)["c"].mean(axis=1)
n = np.round(t / dec.dt)
c_exact = 0.5 * (1 - dec.decay * dec.dt) ** n
err3 = np.abs(c_pure - c_exact).max()
c_reshape = run(replace(dec, reshape=0.5))["c"]
above = (c_reshape - c_exact[:, None]).max()
ok3 = err3 < 1e-12 and above <= 1e-12
print("\nTest 3  coupling 0.5, decay 0.02, no renewal")
print(f"  reshape 0:   max |c - exact decay| = {err3:.1e}; c(200) = {c_pure[-1]:.4f}")
print(f"  reshape 0.5: c(200) = {c_reshape[-1].mean():.4f}; "
      f"max amount above pure decay = {above:.1e}  {verdict(ok3)}")

# ---- Test 4: zero coupling, positive renewal ---------------------------------

ren = Params(c0=0.0, decay=0.02, renewal=0.02, reshape=0.0)
c_simple = run(replace(ren, renewal_rule="simple"))["c"].mean(axis=1)
c_dep = run(replace(ren, renewal_rule="dependent"))["c"].mean(axis=1)
c_simple_rs = run(replace(ren, renewal_rule="simple", reshape=0.5))["c"].mean(axis=1)
fixed_pt = ren.renewal / (ren.renewal + ren.decay)
ok4 = abs(c_simple[-1] - fixed_pt) < 0.01 and c_dep.max() == 0.0
print("\nTest 4  coupling 0, renewal = decay = 0.02")
print(f"  simple rule:    c(200) = {c_simple[-1]:.4f} (fixed point {fixed_pt:.2f})")
print(f"  dependent rule: max c = {c_dep.max():.4f} (c = 0 is absorbing)  {verdict(ok4)}")
print(f"  simple rule with reshape 0.5 (reported): c(200) = {c_simple_rs[-1]:.4f}")

# ---- Figure ------------------------------------------------------------------

blue, grey, green = "#1f6fb4", "#8a8a8a", "#2a9d55"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)

a0 = ax[0]
win = (t >= 40) & (t <= 150)
a0.plot(t[win], resp["coupled"]["A"][win], color=blue, lw=2, label="A (poked), coupled")
a0.plot(t[win], resp["coupled"]["B"][win], color=green, lw=2, label="B, coupled")
a0.plot(t[win], resp["uncoupled"]["B"][win], color=grey, lw=1.5, ls="--", label="B, uncoupled")
a0.axvline(50, color="k", lw=0.6, ls=":")
a0.set(title="Test 2: poke A, watch B (poked - unpoked)", xlabel="time", ylabel="mean response")
a0.legend()

a1 = ax[1]
a1.plot(t, c_pure, color=blue, lw=2, label="reshape 0")
a1.plot(t, c_exact, color="k", lw=1, ls="--", label="exact decay rule")
a1.plot(t, c_reshape.mean(axis=1), color=green, lw=2, label="reshape 0.5 (mean)")
a1.set(title="Test 3: coupling with no renewal", xlabel="time", ylabel="coupling", ylim=(0, 0.52))
a1.legend()

a2 = ax[2]
a2.plot(t, c_simple, color=blue, lw=2, label="simple rule")
a2.plot(t, c_simple_rs, color=blue, lw=1.5, ls="--", label="simple, reshape 0.5")
a2.plot(t, c_dep, color=green, lw=2, label="dependent rule")
a2.axhline(fixed_pt, color="k", lw=0.6, ls=":")
a2.set(title="Test 4: start at zero coupling, renewal on", xlabel="time", ylabel="coupling",
       ylim=(-0.02, 0.6))
a2.legend()

fig.savefig(HERE / "coupling_checks.png", dpi=120)
print("\nSaved coupling_checks.png")
plt.show()
