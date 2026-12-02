# Where History Lives: Idea 2 Simulation

**Same present, different past, different future.** This project is a simulation of two coupled systems. It asks where a record of past input is kept after the input is gone: in each system's own state, in the connections between them, or in their shared environment.

It is part of an independent research project on *experience-dependent persistent states* in cells (September 2026 to now). The model is abstract and uses placeholder parameters. It is a tool for sharpening questions and controls, not a claim about real tissue.

![Memory mechanisms compared at matched strength](mechanisms.png)

## Key findings

Every experiment was planned in [`METHODS.md`](METHODS.md), with its predictions and pass criteria written down before it ran. Failed predictions are kept and reported.

| Finding | Evidence |
| --- | --- |
| A shared fluctuating environment alone makes uncoupled systems look related | Dependence 0.535 vs null 0.044, so it must be controlled for |
| Learned connections can carry history after the state has faded | Confirmatory run on new noise: criterion met at 5 of 5 delays (random sparse network) and 4 of 5 (input-gated learning) |
| The persisting response is held in the connections | Resetting all activity before the probe kept 100% of the effect |
| A changed network responds differently even when fully linear | Effect 8.08% vs null 0.95% with both nonlinearities off |
| An active environment keeps a small but long-lasting trace | Environment effect 0.26% → 0.23% while the systems' own effect fell 12.45% → 3.85% |
| Core findings are robust across networks | Six findings held across 10 random networks |

**Limits:** several pre-specified predictions failed. For example, input-gated specificity fell short of its bar. All results use placeholder parameters, and the confirmatory test used one network.

## The model

Two systems, A and B, with five features each in [0, 1]. Each is pulled toward a baseline, coupled to the other through `c`, driven by input, and echoed by a fading trace of past input. The coupling itself decays, renews, and is reshaped by how different A and B are. Later experiments add an internal network, thresholds, saturating input, plastic connections and a shared environment, all behind switches. With every switch off, the model is exactly the original benchmark. The full equations are in [`METHODS.md`](METHODS.md).

## Running it

Requires Python 3 with:

```
pip install numpy matplotlib scikit-learn
```

Each script runs on its own (`python sanity_check.py`). It saves a `*_results.npz` file and, for most experiments, a `.png` figure next to itself. Some later experiments load earlier results, so run them in this order:

1. **Checks:** `sanity_check.py` (Tests 0–1), `coupling_checks.py` (Tests 2–4), `network_checks.py` (Test 5)
2. **Experiment 1, history effects:** `baseline.py`, `delays.py`, `peak_test.py`, `decoding.py`
3. **Experiment 2, memory mechanisms:** `mechanisms.py` → `specificity.py` → `gating.py` → `readonly.py`, `fixedrate.py`, `confirm.py`
4. **Experiments 3–5:** `robustness.py`, `store_express.py`, `envswap.py`

Several experiments run hundreds of simulations in parallel and can take a while.

## Files

| File | What it is |
| --- | --- |
| `model.py` | The coupled-systems model |
| `experiment1.py` | Shared setup for Test 5 and Experiment 1 |
| `tools.py` | Shared stimuli and probe protocol for Experiments 2e, 3, 4 and 5 |
| `sanity_check.py` | Tests 0–1: no noise, then no coupling or renewal |
| `coupling_checks.py` | Tests 2–4: does coupling do what the equations say? |
| `network_checks.py` | Test 5: network and environment checks |
| `baseline.py` | Experiment 1 baseline: 3 × 2 × 2 conditions, 400 runs each |
| `delays.py` | 1b: multi-delay probes with paired noise |
| `peak_test.py` | 1c: why the history effect peaks near delay 15 |
| `decoding.py` | 1d: joint A+B readout and history decoding |
| `mechanisms.py` | 2: memory mechanisms compared at matched strength |
| `specificity.py` | 2b: systematic vs idiosyncratic memory effects |
| `gating.py` | 2c: can plastic memory stay on the trained pathway? |
| `readonly.py` | 2d: 2c with read-only probes |
| `fixedrate.py` | 2e: read-only probes at the 2c learning rates |
| `confirm.py` | 2f: confirming "state fades, response persists" |
| `robustness.py` | 3: do the key findings hold across 10 random networks? |
| `store_express.py` | 4: store vs express (thresholds × saturation) |
| `envswap.py` | 5: does history persist in the environment? |
| `METHODS.md` | Pre-specified methods, pass criteria and change log |
| `*.png` | Result figures |
| `Where History Lives - Full Report.pdf` | Full report |
| `Project Summary - Relational Cellular Persistence.pdf` | Summary of the wider research project |

## Notes

Every result was checked against the pre-specified criteria and logged in `METHODS.md`.

Author: Abri Kruger
