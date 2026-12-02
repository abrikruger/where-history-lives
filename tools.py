"""Shared protocol pieces for Experiments 2e, 3, 4 and 5: stimuli, probe
responses with paired noise, and the systematic-effect measure (Experiment 2b)."""

from dataclasses import replace

import numpy as np

from model import run

T_EXP_END = 25.0          # the experience runs from t = 20 to 25
WINDOW = 50.0             # response window after a probe
N_NULL = 500
N_BOOT = 500


def stimulus(pattern_A, pattern_B=None, probe=None, t_probe=None, probe_B=True):
    """Experience patterns for A and B (B defaults to A's), and an optional probe
    (a vector) from t_probe for 1 time unit, to A and, if probe_B, to B."""
    zero = np.zeros(5)
    pattern_B = pattern_A if pattern_B is None else pattern_B

    def stim(t, p):
        exp = 20.0 <= t < T_EXP_END
        sA = pattern_A if (exp and pattern_A is not None) else zero
        sB = pattern_B if (exp and pattern_B is not None) else zero
        if probe is not None and t_probe <= t < t_probe + 1.0:
            sA = sA + probe
            if probe_B:
                sB = sB + probe
        return sA, sB

    return stim


def probe_vec(feature, size=0.2):
    v = np.zeros(5)
    v[feature] = size
    return v


def at_step(i0, action):
    """Intervention hook that runs `action(state)` once, at step i0."""
    def hook(i, t, s):
        if i == i0:
            action(s)
    return hook


def size(a):
    """Size of a response (or a difference): over time and features."""
    return np.sqrt((a ** 2).sum(axis=(-2, -1)))


def response(p, pattern, feature, t_probe, start, hook=None, readonly=False, probe_B=True, unprobed=None):
    """Probe-attributable response of A, shape (runs, time, features), and the unprobed run.
    readonly freezes learning over the probe and its response window."""
    if readonly:
        p = replace(p, learn_off=(t_probe, t_probe + WINDOW))
    i0 = int(round(t_probe / p.dt))
    sl = slice(i0, i0 + int(round(WINDOW / p.dt)))
    un = unprobed if unprobed is not None else run(p, stimulus(pattern), x_start=start, intervene=hook)
    pr = run(p, stimulus(pattern, probe=probe_vec(feature), t_probe=t_probe, probe_B=probe_B),
             x_start=start, intervene=hook)
    return (pr["xA"][sl] - un["xA"][sl]).transpose(1, 0, 2), un


def effects(dR_test, dR_ref, rng):
    """(per-run effect, systematic effect, sign-flip null 95%, CI low, CI high), all
    relative to the reference response."""
    R = dR_ref.shape[0]
    diff = dR_test - dR_ref
    ref = size(dR_ref.mean(axis=0))
    signs = rng.choice([-1.0, 1.0], size=(N_NULL, R))
    idx = rng.integers(R, size=(N_BOOT, R))
    boots = np.array([size(diff[k].mean(axis=0)) / size(dR_ref[k].mean(axis=0)) for k in idx])
    return (size(diff).mean() / size(dR_ref).mean(),
            size(diff.mean(axis=0)) / ref,
            np.percentile(size(np.einsum("nr,rtf->ntf", signs, diff) / R) / ref, 95),
            *np.percentile(boots, [2.5, 97.5]))
