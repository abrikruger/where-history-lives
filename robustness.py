"""Experiment 3 from METHODS.md: do the key findings hold across 10 random networks?

R1 propagation lag, R2 mediation, R3 modes, R4 persistence, R5 reset survival,
R6 specificity; each on networks seeds 101-110. A finding is robust if it holds in
at least 8 of 10. Networks run in parallel. Saves robustness_results.npz.
"""

import os
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiment1 import frozen_params, P1, P2
from model import make_network, run
from tools import T_EXP_END, WINDOW, at_step, response, effects, size, stimulus

HERE = Path(__file__).parent
SEEDS = list(range(101, 111))
R = 200
TARGET = 0.25


def network_params(seed, **changes):
    p = frozen_params(c0=0.0, env="fixed", repeats=R, seed=8000 + seed, **changes)
    slope = 1 / (4 * p.width)
    return replace(p, J=make_network(5, seed, 0.5 * p.k_base / slope))


def calibrate(p, key):
    p_cal = replace(p, repeats=100, t_max=T_EXP_END + 5 + WINDOW + 1.0)
    st = np.full((100, 5), 0.5)

    def f(v):
        q = replace(p_cal, **{key: v})
        a, _ = response(q, P1, 0, T_EXP_END + 5, st)
        b, _ = response(q, None, 0, T_EXP_END + 5, st)
        return size(a - b).mean() / size(b).mean()

    lo, hi = 1e-4, 0.01
    while f(hi) < TARGET:
        hi *= 4
        if hi > 1e4:
            return np.nan
    for _ in range(12):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) < TARGET else (lo, mid)
    return np.sqrt(lo * hi)


def one_network(seed):
    rng = np.random.default_rng(seed)
    start = np.full((R, 5), 0.5)
    out = {}

    # R1: per-feature state-difference peak delays (fixed model)
    p = network_params(seed, t_max=T_EXP_END + 80.0)
    ue = run(p, stimulus(P1), x_start=start)
    un = run(p, stimulus(None), x_start=start)
    diff = np.abs(ue["xA"] - un["xA"]).mean(axis=1)
    after = ue["t"] >= T_EXP_END
    peaks = ue["t"][after][np.argmax(diff[after], axis=0)] - T_EXP_END
    out["R1 lag"] = peaks[2:].mean() - peaks[:2].mean()

    # R2: reset of x before a feature-1 probe at delay 15 (fixed model)
    t_p = T_EXP_END + 15
    i0 = int(round(t_p / p.dt))
    cx, cxB = un["xA"][i0].copy(), un["xB"][i0].copy()

    def reset(s):
        s["xA"][:] = cx
        s["xB"][:] = cxB

    dR_exp, _ = response(p, P1, 0, t_p, start, unprobed=ue)
    dR_none, _ = response(p, None, 0, t_p, start, unprobed=un)
    dR_reset, _ = response(p, P1, 0, t_p, start, hook=at_step(i0, reset))
    out["R2 removed"] = 1 - size(dR_reset - dR_none).mean() / size(dR_exp - dR_none).mean()

    # R3: sum- and difference-mode decay rates at coupling 0 and 0.3
    rates = {}
    for c0 in (0.0, 0.3):
        q = replace(network_params(seed, t_max=T_EXP_END + 16.0), c0=c0)
        m = {}
        for key, (pa, pb) in {"11": (P1, P1), "22": (P2, P2), "12": (P1, P2), "21": (P2, P1)}.items():
            r = run(q, stimulus(pa, pb), x_start=start)
            m[key] = (r["xA"].mean(axis=1), r["xB"].mean(axis=1), r["t"])
        t = m["11"][2]
        s_sig = np.linalg.norm((m["11"][0] + m["11"][1]) / 2 - (m["22"][0] + m["22"][1]) / 2, axis=1)
        d_sig = np.linalg.norm((m["12"][0] - m["12"][1]) / 2 - (m["21"][0] - m["21"][1]) / 2, axis=1)
        w = (t >= T_EXP_END + 1) & (t <= T_EXP_END + 15)
        rates[c0] = (-np.polyfit(t[w], np.log(s_sig[w]), 1)[0], -np.polyfit(t[w], np.log(d_sig[w]), 1)[0])
    out["R3 diff ratio"] = rates[0.3][1] / rates[0.0][1]
    out["R3 sum change"] = abs(rates[0.3][0] / rates[0.0][0] - 1)

    # R4-R6: Experiment 2 protocol (calibrated to 25%, probe writing allowed)
    p2 = network_params(seed, t_max=T_EXP_END + 150 + WINDOW + 1.0)
    mech = {"trace": replace(p2, trace_gain=calibrate(p2, "trace_gain")),
            "plastic": replace(p2, eta=calibrate(p2, "eta"))}
    for name, q in mech.items():
        ue = run(q, stimulus(P1), x_start=start)
        un = run(q, stimulus(None), x_start=start)
        sysf = {}
        for d, feat in ((5, 0), (100, 0), (150, 0), (100, 4)):
            a, _ = response(q, P1, feat, T_EXP_END + d, start, unprobed=ue)
            b, _ = response(q, None, feat, T_EXP_END + d, start, unprobed=un)
            sysf[(d, feat)] = effects(a, b, rng)
            if (d, feat) == (100, 0):
                ref_pair = (a, b)
        i0 = int(round((T_EXP_END + 100) / q.dt))
        cx, cxB = un["xA"][i0].copy(), un["xB"][i0].copy()

        def full_reset(s, cx=cx, cxB=cxB):
            s["xA"][:] = cx
            s["xB"][:] = cxB
            for k in ("hA", "hB", "mA", "mB"):
                s[k][:] = 0.0

        a_reset, _ = response(q, P1, 0, T_EXP_END + 100, start, hook=at_step(i0, full_reset))
        a, b = ref_pair
        out[f"{name} kept"] = sysf[(150, 0)][1] / sysf[(5, 0)][1]
        out[f"{name} reset kept"] = size(a_reset - b).mean() / size(a - b).mean()
        f5 = sysf[(100, 4)]
        out[f"{name} specificity"] = sysf[(100, 0)][1] / max(f5[1], f5[2])
        out[f"{name} self-reinforcing"] = float(sysf[(150, 0)][1] > sysf[(5, 0)][1])
        out[f"{name} value"] = q.trace_gain if name == "trace" else q.eta
    return seed, out


if __name__ == "__main__":
    workers = max(1, min(len(SEEDS), (os.cpu_count() or 2) - 1))
    with Pool(workers) as pool:
        results = dict(pool.map(one_network, SEEDS))

    checks = {
        "R1 propagation lag >= 5": lambda o: o["R1 lag"] >= 5,
        "R2 reset removes >= 70%": lambda o: o["R2 removed"] >= 0.70,
        "R3 diff mode >= 2x faster, sum mode < 30% change": lambda o: o["R3 diff ratio"] >= 2 and o["R3 sum change"] < 0.30,
        "R4 plastic keeps more than trace": lambda o: o["plastic kept"] > o["trace kept"],
        "R5 plastic reset >= 50%, trace <= 5%": lambda o: o["plastic reset kept"] >= 0.5 and o["trace reset kept"] <= 0.05,
        "R6 plastic specificity < trace": lambda o: o["plastic specificity"] < o["trace specificity"],
    }
    print("\nPer network:")
    cols = ["R1 lag", "R2 removed", "R3 diff ratio", "R3 sum change", "trace kept", "plastic kept",
            "trace reset kept", "plastic reset kept", "trace specificity", "plastic specificity", "plastic self-reinforcing"]
    print(f"{'seed':>5s}" + "".join(f"{c:>16s}" for c in cols))
    for s in SEEDS:
        print(f"{s:5d}" + "".join(f"{results[s][c]:16.3f}" for c in cols))
    print("\nRobustness (holds in at least 8 of 10 networks):")
    for label, ok in checks.items():
        n = sum(bool(ok(results[s])) for s in SEEDS)
        print(f"  {label:52s} {n:2d}/10  {'ROBUST' if n >= 8 else 'NOT ROBUST'}")
    np.savez(HERE / "robustness_results.npz", seeds=SEEDS, cols=np.array(cols),
             values=np.array([[results[s][c] for c in cols] for s in SEEDS]))
    print("\nSaved robustness_results.npz")
