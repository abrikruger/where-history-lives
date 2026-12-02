"""Idea 2: two coupled systems whose relationship can persist or fade.

Each system (A and B) has five features on a 0-1 scale. At every time step all
features, the coupling and the surroundings update together:

    pull back to baseline      -k_base * (x - baseline)
    internal network           +J (sigma(x) - sigma(baseline))   features influence each other
    pull toward the partner    +c * (x_partner - x)
    pull toward surroundings   +g_env * (E - x)
    stimulus                   +gain(x) * s(t)
    fading echo of past input  +echo_gain * h,  where h collects every past
                               input and fades smoothly at rate 1/tau_echo
    noise                      independent random kicks for A and B

The coupling c (0-1, one value for the pair) decays, is renewed, and is worn
down by mismatch between A and B (what passes through it reshapes it).

Two renewal rules:
    "simple"     renewal * (1 - c)        constant upkeep
    "dependent"  renewal * c * (1 - c)    upkeep grows with current strength,
                                          so a tipping point is possible

Surroundings E (one value per feature, shared by A and B):
    "off"          not present (g_env ignored)
    "fixed"        E stays at baseline
    "fluctuating"  E wanders on its own (shared external disturbance)
    env_active     systems also reshape E (not used in the baseline yet)

With J = None, nonlinear = False, stim_gain = "linear" and env = "off" this is
exactly the original five-feature benchmark.

All repeats run in parallel: state arrays have shape (repeats, features).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Params:
    n_features: int = 5
    dt: float = 0.1
    t_max: float = 200.0
    repeats: int = 100

    baseline: float = 0.5
    k_base: float = 0.05          # pull back to baseline
    noise_sd: float = 0.03        # per sqrt(time unit)

    tau_echo: float = 20.0        # how long past inputs keep echoing
    echo_gain: float = 0.05

    c0: float = 0.0               # starting coupling
    decay: float = 0.02           # coupling decay rate
    renewal: float = 0.0          # coupling renewal rate
    renewal_rule: str = "simple"  # "simple" or "dependent"
    reshape: float = 0.5          # how strongly mismatch wears coupling down

    J: np.ndarray = None          # internal network (features x features), None = no network
    nonlinear: bool = False       # network acts through thresholds sigma(x)
    theta: float = 0.5            # threshold position
    width: float = 0.1            # threshold softness
    stim_gain: str = "linear"     # "linear" or "saturating"

    env: str = "off"              # "off", "fixed" or "fluctuating"
    env_active: bool = False      # systems reshape their surroundings
    g_env: float = 0.05           # pull toward surroundings
    k_env: float = 0.02           # surroundings' pull back to baseline
    env_noise_sd: float = 0.03    # surroundings' own fluctuation
    a_env: float = 0.02           # how strongly systems reshape surroundings

    trace_gain: float = 0.0       # slow trace: hidden per-feature memory of input (0 = off)
    tau_m: float = 200.0          # slow trace lifetime
    eta: float = 0.0              # plastic connections: co-activity learning rate (0 = off)
    lam: float = 0.005            # plastic connections: relaxation back to J (1 / lifetime)
    learn_gate: str = "none"      # "none" (always learn) or "input" (learn only while input is on)
    learn_off: tuple = None       # (t_start, t_end): no learning in this window (read-only probe)
    learn_links: str = "all"      # "all" or "existing" (only links nonzero in J can be learned)

    seed: int = 0


def sigma(x, p):
    return 1.0 / (1.0 + np.exp(-(x - p.theta) / p.width))


def make_network(n_features, seed, strength):
    """Random internal network, zero diagonal, scaled so its spectral radius
    equals `strength`."""
    rng = np.random.default_rng(seed)
    J = rng.standard_normal((n_features, n_features))
    np.fill_diagonal(J, 0.0)
    return J * strength / np.abs(np.linalg.eigvals(J)).max()


def no_stimulus(t, p):
    """Stimulus function signature: (time, params) -> (s_A, s_B), each shape (features,)."""
    z = np.zeros(p.n_features)
    return z, z


def run(p: Params, stimulus=no_stimulus, x_start=None, x_start_B=None, intervene=None):
    """Simulate A and B for every repeat.

    x_start: A's starting state, shape (repeats, features). Defaults to a
    random draw per repeat.
    x_start_B: B's starting state. Defaults to a copy of A's (identical,
    inherited start); pass a separate draw for an unrelated pair.
    intervene: optional (step, t, state) -> None, called at the start of each
    step with a dict of the live arrays (xA, xB, hA, hB, mA, mB, c, E, and JA,
    JB when connections are plastic), which it may overwrite in place (resets,
    transplants). Does nothing to the dynamics.

    Returns a dict of time series:
        t        (steps,)
        xA, xB   (steps, repeats, features)
        c        (steps, repeats)
        E        (steps, repeats, features)   surroundings (baseline if env is "off")
    """
    rng = np.random.default_rng(p.seed)
    steps = int(round(p.t_max / p.dt)) + 1
    R, F = p.repeats, p.n_features

    if x_start is None:
        x_start = rng.uniform(0.0, 1.0, size=(R, F))
    xA = x_start.copy()
    xB = x_start.copy() if x_start_B is None else x_start_B.copy()
    hA = np.zeros((R, F))
    hB = np.zeros((R, F))
    c = np.full(R, p.c0)
    E = np.full((R, F), p.baseline)
    mA = np.zeros((R, F))
    mB = np.zeros((R, F))
    use_env = p.env != "off"

    if p.J is not None:
        f_rest = sigma(p.baseline, p) if p.nonlinear else p.baseline
    plastic = p.eta > 0
    if plastic:
        JA = np.broadcast_to(p.J, (R, F, F)).copy()
        JB = JA.copy()
        off_diag = 1.0 - np.eye(F)
        learnable = off_diag * (p.J != 0) if p.learn_links == "existing" else off_diag

    def network(x, Jr=None):
        if p.J is None:
            return 0.0
        f = sigma(x, p) - f_rest if p.nonlinear else x - f_rest
        if Jr is None:
            return f @ p.J.T
        return np.einsum("rij,rj->ri", Jr, f)

    def gain(x, s):
        if p.stim_gain == "linear":
            return s
        return np.where(s > 0, s * (1.0 - x), s * x)

    out_t = np.arange(steps) * p.dt
    out_A = np.empty((steps, R, F))
    out_B = np.empty((steps, R, F))
    out_c = np.empty((steps, R))
    out_E = np.empty((steps, R, F))
    sq_dt = np.sqrt(p.dt)

    for i, t in enumerate(out_t):
        if intervene is not None:
            live = {"xA": xA, "xB": xB, "hA": hA, "hB": hB, "mA": mA, "mB": mB, "c": c, "E": E}
            if plastic:
                live.update(JA=JA, JB=JB)
            intervene(i, t, live)
        out_A[i], out_B[i], out_c[i], out_E[i] = xA, xB, c, E

        sA, sB = stimulus(t, p)
        cc = c[:, None]

        dA = (-p.k_base * (xA - p.baseline) + network(xA, JA if plastic else None) + cc * (xB - xA)
              + gain(xA, sA) + p.echo_gain * hA)
        dB = (-p.k_base * (xB - p.baseline) + network(xB, JB if plastic else None) + cc * (xA - xB)
              + gain(xB, sB) + p.echo_gain * hB)
        if p.trace_gain:
            dA = dA + p.trace_gain * mA
            dB = dB + p.trace_gain * mB
        if use_env:
            dA = dA + p.g_env * (E - xA)
            dB = dB + p.g_env * (E - xB)

        if p.renewal_rule == "simple":
            renew = p.renewal * (1.0 - c)
        elif p.renewal_rule == "dependent":
            renew = p.renewal * c * (1.0 - c)
        else:
            raise ValueError(f"unknown renewal_rule {p.renewal_rule!r}")
        mismatch = np.abs(xA - xB).mean(axis=1)
        dc = -p.decay * c + renew - p.reshape * mismatch * c

        xA_old, xB_old = xA, xB
        xA = xA + p.dt * dA + p.noise_sd * sq_dt * rng.standard_normal((R, F))
        xB = xB + p.dt * dB + p.noise_sd * sq_dt * rng.standard_normal((R, F))
        hA = hA + p.dt * (-hA / p.tau_echo + sA)
        hB = hB + p.dt * (-hB / p.tau_echo + sB)
        mA = mA + p.dt * (-mA / p.tau_m + sA)
        mB = mB + p.dt * (-mB / p.tau_m + sB)
        c = c + p.dt * dc

        if plastic:
            aA = xA_old - p.baseline
            aB = xB_old - p.baseline
            gA = 1.0 if p.learn_gate == "none" or np.any(sA) else 0.0
            gB = 1.0 if p.learn_gate == "none" or np.any(sB) else 0.0
            if p.learn_off is not None and p.learn_off[0] <= t < p.learn_off[1]:
                gA = gB = 0.0
            JA = JA + p.dt * (gA * p.eta * learnable * aA[:, :, None] * aA[:, None, :] - off_diag * p.lam * (JA - p.J))
            JB = JB + p.dt * (gB * p.eta * learnable * aB[:, :, None] * aB[:, None, :] - off_diag * p.lam * (JB - p.J))

        if p.env == "fluctuating" or p.env_active:
            dE = -p.k_env * (E - p.baseline)
            if p.env_active:
                dE = dE + p.a_env * (0.5 * (xA_old + xB_old) - E)
            E = E + p.dt * dE
            if p.env == "fluctuating":
                E = E + p.env_noise_sd * sq_dt * rng.standard_normal((R, F))

        np.clip(xA, 0.0, 1.0, out=xA)
        np.clip(xB, 0.0, 1.0, out=xB)
        np.clip(c, 0.0, 1.0, out=c)

    return {"t": out_t, "xA": out_A, "xB": out_B, "c": out_c, "E": out_E}


# ---- measures -------------------------------------------------------------
# All measures take arrays shaped (steps, repeats, features).

def similarity(xA, xB):
    """S = 1 - (1/F) sum_i |A_i - B_i|, per time and repeat. Shape (steps, repeats)."""
    return 1.0 - np.abs(xA - xB).mean(axis=2)


def feature_dependence(xA, xB):
    """Per-feature Pearson correlation of A_i with B_i across repeats.

    Computed separately for each feature (never pooled). Shape (steps, features).
    """
    A = xA - xA.mean(axis=1, keepdims=True)
    B = xB - xB.mean(axis=1, keepdims=True)
    cov = (A * B).mean(axis=1)
    return cov / (A.std(axis=1) * B.std(axis=1) + 1e-12)


def shared_part(xA, xB):
    """The relationship: mean of the five feature-specific dependences. Shape (steps,)."""
    return feature_dependence(xA, xB).mean(axis=1)


def joint_matrix(xA, xB):
    """Full joint state: 5x5 correlation of each A feature with each B feature
    across repeats. Shape (steps, F, F)."""
    A = xA - xA.mean(axis=1, keepdims=True)
    B = xB - xB.mean(axis=1, keepdims=True)
    cov = np.einsum("trf,trg->tfg", A, B) / A.shape[1]
    sdA = A.std(axis=1)
    sdB = B.std(axis=1)
    return cov / (sdA[:, :, None] * sdB[:, None, :] + 1e-12)
