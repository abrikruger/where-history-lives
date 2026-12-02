"""Tests 0 and 1 from METHODS.md: no noise, then no coupling / no renewal with
unrelated and scrambled controls.

Test 1 checks whether statistical dependence that comes from shared initial
conditions fades. It does not test the decay of an existing interaction.
Saves sanity_check.png next to this script.
"""

from dataclasses import replace
import os
from pathlib import Path

import matplotlib
if os.environ.get("IDEA2_NO_SHOW"):     # set when running unattended: save plots, don't show
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import Params, run, similarity, feature_dependence, shared_part

HERE = Path(__file__).parent
N_PERM = 1000
N_BOOT = 1000
DELTA_S = 0.02
DELTA_DEP = 0.1
EVERY = 10          # statistics use every 10th time step


def verdict(ok):
    return "PASS" if ok else "FAIL"


def derangement(n, rng):
    """Random permutation with no fixed points."""
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


# ---- Test 0: no noise --------------------------------------------------------

base = Params(repeats=400, c0=0.0, renewal=0.0)
quiet = run(replace(base, noise_sd=0.0))
max_gap = np.abs(quiet["xA"] - quiet["xB"]).max()
print(f"Test 0  no noise: largest A-B gap = {max_gap:.2e}  {verdict(max_gap < 1e-12)}")

# ---- Test 1: runs ------------------------------------------------------------

R, F = base.repeats, base.n_features
starts = np.random.default_rng(100)
start_A = starts.uniform(0, 1, size=(R, F))
start_U = starts.uniform(0, 1, size=(R, F))

rel = run(base, x_start=start_A)
unr = run(replace(base, seed=1), x_start=start_A, x_start_B=start_U)

t = rel["t"][::EVERY]
rA, rB = rel["xA"][::EVERY], rel["xB"][::EVERY]
uA, uB = unr["xA"][::EVERY], unr["xB"][::EVERY]
late = t >= 0.75 * base.t_max
rng = np.random.default_rng(7)

S_rel, S_unr = similarity(rA, rB), similarity(uA, uB)
D_rel, D_unr = shared_part(rA, rB), shared_part(uA, uB)
diff_S = S_rel.mean(axis=1) - S_unr.mean(axis=1)
diff_D = D_rel - D_unr

# Permutation null for related-vs-unrelated differences: shuffle group labels
# between whole runs (each run keeps its own A-B pair and full trajectory).
pool_A = np.concatenate([rA, uA], axis=1)
pool_B = np.concatenate([rB, uB], axis=1)
pool_S = np.concatenate([S_rel, S_unr], axis=1)
null_S = np.empty((N_PERM, len(t)))
null_D = np.empty((N_PERM, len(t)))
for k in range(N_PERM):
    idx = rng.permutation(2 * R)
    g1, g2 = idx[:R], idx[R:]
    null_S[k] = pool_S[:, g1].mean(axis=1) - pool_S[:, g2].mean(axis=1)
    null_D[k] = shared_part(pool_A[:, g1], pool_B[:, g1]) - shared_part(pool_A[:, g2], pool_B[:, g2])

# Scrambled null: related runs with B re-paired by a derangement.
scr_D = np.empty((N_PERM, len(t)))
scr_S = np.empty((N_PERM, len(t)))
for k in range(N_PERM):
    p = derangement(R, rng)
    scr_D[k] = shared_part(rA, rB[:, p])
    scr_S[k] = similarity(rA, rB[:, p]).mean(axis=1)

# Analytic dependence for the related pair (exact for the discrete scheme, no clipping).
a = 1 - base.k_base * base.dt
n = np.round(t / base.dt)
v0 = 1 / 12
cov_th = v0 * a ** (2 * n)
var_th = cov_th + base.noise_sd ** 2 * base.dt * (1 - a ** (2 * n)) / (1 - a ** 2)
D_theory = cov_th / var_th

# Bootstrap for equivalence: resample whole runs within each group.
boot_S = np.empty(N_BOOT)
boot_D = np.empty(N_BOOT)
for b in range(N_BOOT):
    i = rng.integers(R, size=R)
    j = rng.integers(R, size=R)
    boot_S[b] = S_rel[late][:, i].mean() - S_unr[late][:, j].mean()
    boot_D[b] = (shared_part(rA[late][:, i], rB[late][:, i]).mean()
                 - shared_part(uA[late][:, j], uB[late][:, j]).mean())

# ---- Test 1: verdicts --------------------------------------------------------

print("\nTest 1  no coupling, no renewal (400 runs per group)")

s0_unr = S_unr[0].mean()
hi0 = np.percentile(null_S[:, 0], 97.5)
ok_1a = abs(s0_unr - 2 / 3) < 0.02 and diff_S[0] > hi0
print(f"  1a start: unrelated S(0) = {s0_unr:.3f} (expected 0.667); "
      f"related - unrelated = {diff_S[0]:.3f} vs null 97.5% = {hi0:.3f}  {verdict(ok_1a)}")

dev = np.abs(D_rel - D_theory).max()
print(f"  1b analytic: max |simulated - analytic dependence| = {dev:.3f}  {verdict(dev < 0.1)}")

scr_hi0 = np.percentile(scr_D[:, 0], 97.5)
scr_late = scr_D[:, late].mean(axis=1)
lo_l, hi_l = np.percentile(scr_late, [2.5, 97.5])
rel_late = D_rel[late].mean()
ok_1c = D_rel[0] > scr_hi0 and lo_l <= rel_late <= hi_l
print(f"  1c scrambled: related dep(0) = {D_rel[0]:.3f} vs null 97.5% = {scr_hi0:.3f}; "
      f"late related = {rel_late:.3f} vs null [{lo_l:.3f}, {hi_l:.3f}]  {verdict(ok_1c)}")

ciS = np.percentile(boot_S, [5, 95])
ciD = np.percentile(boot_D, [5, 95])
ok_S = -DELTA_S < ciS[0] and ciS[1] < DELTA_S
ok_D = -DELTA_DEP < ciD[0] and ciD[1] < DELTA_DEP
print(f"  1d equivalence (late): S diff = {S_rel[late].mean() - S_unr[late].mean():+.4f}, "
      f"90% CI [{ciS[0]:+.4f}, {ciS[1]:+.4f}] within +/-{DELTA_S}  {verdict(ok_S)}")
print(f"                        dep diff = {rel_late - D_unr[late].mean():+.4f}, "
      f"90% CI [{ciD[0]:+.4f}, {ciD[1]:+.4f}] within +/-{DELTA_DEP}  {verdict(ok_D)}")

print("\n  Reported, not predicted:")
print(f"    late similarity: related {S_rel[late].mean():.3f}, unrelated {S_unr[late].mean():.3f}")
per_f = feature_dependence(rA, rB)
print("    late dependence per feature (related):",
      " ".join(f"{v:+.3f}" for v in per_f[late].mean(axis=0)))
fade = t[np.argmax(D_rel < np.percentile(scr_D, 97.5, axis=0))]
print(f"    related dependence first enters the scrambled null band at t = {fade:.0f}")
print(f"    coupling max = {rel['c'].max():.3f}")

# ---- Figure ------------------------------------------------------------------

blue, grey = "#1f6fb4", "#8a8a8a"
fig, ax = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

a0 = ax[0, 0]
a0.plot(t, S_rel.mean(axis=1), color=blue, lw=2, label="related")
a0.plot(t, S_unr.mean(axis=1), color=grey, lw=2, label="unrelated")
a0.plot(t, scr_S.mean(axis=0), color=grey, lw=1.5, ls="--", label="scrambled (mean)")
a0.set(title="State similarity  S = 1 - mean|A - B|", xlabel="time", ylim=(0.5, 1.02))
a0.legend()

a1 = ax[0, 1]
lo, hi = np.percentile(null_S, [2.5, 97.5], axis=0)
a1.fill_between(t, lo, hi, color=grey, alpha=0.3, label="permutation null 95%")
a1.plot(t, diff_S, color=blue, lw=2, label="related - unrelated")
a1.axhspan(-DELTA_S, DELTA_S, color="#2a9d55", alpha=0.12, label=f"equivalence zone +/-{DELTA_S}")
a1.axhline(0, color="k", lw=0.6)
a1.set(title="Similarity difference", xlabel="time")
a1.legend()

a2 = ax[1, 0]
lo, hi = np.percentile(scr_D, [2.5, 97.5], axis=0)
a2.fill_between(t, lo, hi, color=grey, alpha=0.3, label="scrambled null 95%")
a2.plot(t, D_rel, color=blue, lw=2, label="related")
a2.plot(t, D_unr, color=grey, lw=1.5, label="unrelated")
a2.plot(t, D_theory, color="k", lw=1, ls="--", label="analytic (related)")
a2.axhline(0, color="k", lw=0.6)
a2.set(title="Dependence (feature-wise correlation across runs, averaged)",
       xlabel="time", ylim=(-0.25, 1.02))
a2.legend()

a3 = ax[1, 1]
lo, hi = np.percentile(null_D, [2.5, 97.5], axis=0)
a3.fill_between(t, lo, hi, color=grey, alpha=0.3, label="permutation null 95%")
a3.plot(t, diff_D, color=blue, lw=2, label="related - unrelated")
a3.axhspan(-DELTA_DEP, DELTA_DEP, color="#2a9d55", alpha=0.12, label=f"equivalence zone +/-{DELTA_DEP}")
a3.axhline(0, color="k", lw=0.6)
a3.set(title="Dependence difference", xlabel="time")
a3.legend()

fig.suptitle("Test 1: no coupling, no renewal - related vs unrelated vs scrambled (400 runs each)")
fig.savefig(HERE / "sanity_check.png", dpi=120)
print("\nSaved sanity_check.png")
plt.show()
