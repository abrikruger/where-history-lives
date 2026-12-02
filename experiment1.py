"""Shared setup for Test 5 and the Experiment 1 baseline (see METHODS.md).

Defines the frozen model settings, the stimulus protocol (early experience,
identical probe to A) and the six outcome measures.
"""

from dataclasses import replace

import numpy as np

from model import Params, make_network, run

T_EXP = (20.0, 25.0)      # experience window
T_PROBE = (100.0, 101.0)  # probe window
PROBE_FEATURE = 2         # feature 3 (0-based index 2)
EXTENT_THRESHOLD = 0.005

P1 = np.array([0.06, 0.06, 0.0, 0.0, 0.0])   # pushes features 1-2
P2 = np.array([0.0, 0.0, 0.0, 0.06, 0.06])   # pushes features 4-5
PROBE = np.zeros(5)
PROBE[PROBE_FEATURE] = 0.2


def frozen_params(nonlinear=True, **changes):
    """The Experiment 1 model. Network strength (linearised) = half of k_base
    either way, so the linear and threshold versions are comparable."""
    base = Params(repeats=400, t_max=200.0, c0=0.0, decay=0.0, renewal=0.0, reshape=0.0)
    slope = 1 / (4 * base.width) if nonlinear else 1.0
    J = make_network(base.n_features, seed=11, strength=0.5 * base.k_base / slope)
    p = replace(base, J=J, nonlinear=nonlinear,
                stim_gain="saturating" if nonlinear else "linear", env="fixed")
    return replace(p, **changes)


def make_stimulus(experience, probe):
    """experience: "none", "same" or "different"."""
    zero = np.zeros(5)

    def stim(t, p):
        sA, sB = zero, zero
        if T_EXP[0] <= t < T_EXP[1] and experience != "none":
            sA = P1
            sB = P1 if experience == "same" else P2
        if probe and T_PROBE[0] <= t < T_PROBE[1]:
            sA = sA + PROBE
        return sA, sB

    return stim


def run_condition(p, experience, x_start):
    """Probed and unprobed runs with the same seed (same noise)."""
    on = run(p, stimulus=make_stimulus(experience, probe=True), x_start=x_start)
    off = run(p, stimulus=make_stimulus(experience, probe=False), x_start=x_start)
    return on, off


def outcomes(on, off, p):
    """The five per-run outcomes. Each is an array of shape (repeats,)."""
    t = on["t"]
    i0 = int(np.argmin(np.abs(t - T_PROBE[0])))
    tw = t[i0:]
    dA = on["xA"][i0:] - off["xA"][i0:]
    dB = on["xB"][i0:] - off["xB"][i0:]
    normA = np.linalg.norm(dA, axis=2)
    normB = np.linalg.norm(dB, axis=2)

    peakA = normA.max(axis=0)
    ipk = normA.argmax(axis=0)

    others = np.delete(np.abs(dA).max(axis=0), PROBE_FEATURE, axis=1)
    extent = (others > EXTENT_THRESHOLD).sum(axis=1) + (np.abs(dB).max(axis=0) > EXTENT_THRESHOLD).sum(axis=1)

    R = normA.shape[1]
    recovery = np.empty(R)
    for r in range(R):
        after = np.nonzero(normA[ipk[r]:, r] < 0.1 * peakA[r])[0]
        end = ipk[r] + after[0] if after.size else len(tw) - 1
        recovery[r] = tw[end] - tw[ipk[r]]

    cross = normB.max(axis=0) / (peakA + 1e-12)
    retention = np.linalg.norm(off["xA"][i0] - p.baseline, axis=1)

    return {
        "magnitude": peakA,
        "extent": extent.astype(float),
        "recovery": recovery,
        "cross": cross,
        "retention": retention,
    }
