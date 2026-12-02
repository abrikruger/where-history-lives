# Idea 2 simulation: methods and pre-registered checks

Written before running the expanded controls (October 24, 2026). Changes after a
run are logged at the bottom, never edited in place.

## Model (model.py)

Two systems, A and B, five features each, every feature on [0, 1].
Euler-Maruyama steps of dt = 0.1. Per step, for A (B is symmetric):

    dA = -k_base (A - baseline) + c (B - A) + s_A(t) + echo_gain * h_A
    A  <- A + dt * dA + noise_sd * sqrt(dt) * N(0, 1)      (independent draws for A and B)
    h_A <- h_A + dt * (-h_A / tau_echo + s_A(t))           (fading echo of past input)
    A is clipped to [0, 1]

Coupling c (one value per pair, clipped to [0, 1]):

    dc = -decay * c + renew - reshape * mean_i |A_i - B_i| * c
    renew = renewal * (1 - c)        "simple" rule
    renew = renewal * c * (1 - c)    "dependent" rule

Placeholder parameters: baseline 0.5, k_base 0.05, noise_sd 0.03, tau_echo 20,
echo_gain 0.05, t_max 200.

## Measures

**State similarity** (per run, per time):

    S = 1 - (1/5) * sum_i |A_i - B_i|

**Dependence (shared part)**: for each feature i separately, the Pearson
correlation between A_i and B_i *across independent runs* at each time. The five
feature-specific estimates are then averaged. Features are never pooled.
Per-feature values are kept and reported.

## Starting states

All starts are drawn from Uniform(0, 1) independently per feature.
- Related pair: B starts identical to A.
- Unrelated pair: B starts from its own independent draw.

Expected similarity at t = 0: related S = 1; unrelated E[S] = 1 - E|U - V| = 1 - 1/3 = 2/3.
No value is predicted for the late unrelated similarity; it depends on noise,
dt, baseline pull and clipping, and is reported as observed.

## Test 0: no noise
No noise, no coupling: A and B must stay identical (max gap < 1e-12).

## Test 1: no coupling, no renewal (400 runs per group)

What this tests: whether statistical dependence that comes from shared initial
conditions fades. It does not test the decay of an existing interaction (there
is none).

Groups: related, unrelated (separate noise seed), scrambled.
Scrambled = the related runs with B re-paired to another run's A by a
derangement (no run keeps its own partner), repeated over 1000 derangements to
form an empirical null distribution.

Statistics use every 10th time step. "Late" = last quarter (t >= 150).

Pass criteria:
- **1a, start:** unrelated mean S at t = 0 is within 0.02 of 2/3, and the related
  minus unrelated difference at t = 0 lies above the 97.5th percentile of its
  permutation null.
- **1b, analytic check:** without clipping, the related dependence follows
  exactly cov / var with cov = v0 a^(2n), var = v0 a^(2n) + noise_sd^2 dt (1 - a^(2n)) / (1 - a^2),
  a = 1 - k_base dt, v0 = 1/12. Max absolute deviation of simulation from this
  curve < 0.1 (sampling SE with 400 runs is about 0.05).
- **1c, scrambled null:** related dependence at t = 0 is above the 97.5th
  percentile of the scrambled null. The late-mean related dependence lies within
  the 2.5th-97.5th percentile of the scrambled null's late means.
- **1d, equivalence (late):** the 90% bootstrap CI of (related - unrelated) late
  mean lies entirely inside +/- delta (two one-sided tests at alpha = 0.05).
  Bootstrap resamples whole runs within each group.
  - delta for S = 0.02 (2% of the 0-1 scale; 6% of the 1/3 starting gap)
  - delta for dependence = 0.1 (conventionally a negligible correlation)
  A CI that merely contains zero is not counted as equivalence.

The permutation null (labels shuffled between related and unrelated runs, 1000
times) is used to test *differences*; the bootstrap CI is used only for the
equivalence test. The two are kept separate.

## Test 2: fixed positive coupling, poke
c0 = 0.3, decay = renewal = reshape = 0 (coupling is constant). Two runs with the
same seed, one with a poke to A only (stimulus 0.2 per time unit for t in [50, 51)).
Response = poked minus unpoked trajectory, averaged over features and runs.
- Pass: mean B response peaks above 0.005 when coupled; with c0 = 0 the B
  response is exactly 0 (max |.| < 1e-12).

## Test 3: positive coupling, no renewal
c0 = 0.5, decay = 0.02, renewal = 0.
- With reshape = 0: c matches the exact discrete decay 0.5 (1 - decay dt)^n
  (max error < 1e-12).
- With reshape = 0.5: c is never above the reshape = 0 curve.

## Test 4: zero coupling, positive renewal
c0 = 0, renewal = decay = 0.02, reshape = 0.
- Expected: "simple" regenerates toward renewal / (renewal + decay) = 0.5 (within
  0.01 of the exact discrete fixed point by the end); "dependent" stays at exactly
  0, because c = 0 is an absorbing state of that rule.
- Open modelling decision (not a pass/fail): whether that absorbing state is
  intended.

## Model extension for Experiment 1 (added before any Experiment 1 run)

All new parts are switches; with every switch off the model is exactly the
original five-feature benchmark (checked by re-running Tests 0-4 unchanged).

    dA = -k_base (A - b) + J (sigma(A) - sigma(b)) + c (B - A) + g_env (E - A)
         + gain(A) * s_A(t) + echo_gain * h_A

- **Internal network J** (5 x 5, zero diagonal, the same for A and B): every
  feature can influence every other. Nodes are abstract internal processes, not
  space. Random off-diagonal weights (seed 11), rescaled so the network's
  linearised strength is half of k_base (keeps the system stable). A lattice is
  a later special case (neighbour-only J).
- **Thresholds** sigma(x) = 1 / (1 + exp(-(x - 0.5) / 0.1)): influence through
  the network saturates away from the resting state.
- **Saturating input** gain(x) = 1 - x for a positive input, x for a negative
  one: a feature already pushed high responds less to further pushes.
- **Surrounding layer E** (one value per feature), pull g_env = 0.05.
  - fixed: E stays at b.
  - fluctuating (passive): dE = -k_env (E - b) dt + env_noise_sd sqrt(dt) N, the
    same E acts on A and B (shared external disturbance). k_env 0.02,
    env_noise_sd 0.03.
  - active (switch, not run tonight): adds a_env (mean(A, B) - E), so the
    systems reshape their surroundings.

Why the nonlinearity is needed: in a purely linear model, the response to a
probe is the same whatever happened before (superposition: effects simply add).
History could change the state but never how the system responds to something
new. Test 5c checks this directly.

Three kinds of disturbance are kept separate: internal noise (independent per
system), shared external disturbance (fluctuating E) and lasting changes to the
surroundings (active E only).

## Test 5: network and environment checks
- **5a regression:** Tests 0-4 pass unchanged with the extended model.
- **5b passive surroundings cannot carry A -> B influence:** uncoupled, fixed or
  fluctuating E, probe A: B's response (probed minus unprobed, same seed) is
  exactly 0 (max |.| < 1e-12).
- **5c linear superposition:** with the network linear (no thresholds, linear
  input gain), the mean probe response magnitude differs across experience
  conditions by < 1%. With thresholds and saturation it is allowed to differ
  (reported).
- **5d shared-environment confound (demonstration):** uncoupled, fluctuating E,
  no experience: A-B dependence at the probe time is above the scrambled null.
  This shows a shared environment alone can make unrelated systems look related.

## Experiment 1: baseline (descriptive, no hypothesis tested)

Design 3 x 2 x 2 = 12 conditions, 400 runs each, independent noise per
condition; the network model with thresholds and saturation.
- Experience: none / same (A and B both get pattern P1) / different (A gets P1,
  B gets P2). P1 pushes features 1-2, P2 pushes features 4-5, both 0.06 per time
  unit for t in [20, 25). Equal size, different pattern.
- Coupling: off (0) / on (0.3), fixed (no decay, renewal or reshaping).
- Surroundings: fixed / fluctuating (passive).
- Both systems start at the resting state.
- Probe (identical in every condition): A only, feature 3, 0.2 per time unit for
  t in [100, 101). Each run is paired with an unprobed run with the same seed;
  response = probed minus unprobed.

Outcomes per run (A unless stated; response window t = 100-200):
1. Response magnitude: peak of ||response_A(t)||.
2. Propagation extent: number of the other 9 features (A's other 4 plus B's 5)
   whose peak |response| exceeds 0.005.
3. Recovery time: time from the peak until ||response_A|| falls below 10% of it.
4. Cross-system influence: peak ||response_B|| / peak ||response_A||.
5. Retention: ||A(100) - b||, how far from rest A is when probed.
6. Trial-to-trial variance: SD across runs of outcomes 1-5, per condition.

Analysis: for each outcome, the share of variance (eta squared, balanced
factorial sums of squares) for each factor and each interaction, with a
permutation null (labels shuffled across all 4800 runs, 500 times). These are
effects on named outcomes, not "the percentage of all change". The result is the
reference for later experiments, which must use the same model and settings.

## Results log

**Oct 24, Tests 5a-5d:** all pass. 5c: linear network, probe response identical
across experience (0.000% spread); with thresholds and saturation, 0.63%. 5d: a
shared fluctuating environment alone gives uncoupled systems an A-B dependence
of 0.535 (null 97.5% = 0.044); fixed surroundings give 0.000.

**Oct 24, Experiment 1 baseline (baseline.py, baseline_results.npz):**
experience explains 0.0% of every outcome. Coupling dominates cross-system
influence (99.4%), recovery (78.5%), extent (31.0%) and magnitude (20.6%).
Surroundings mainly set retention (27.4%). Most of magnitude, extent and
retention variance is run-to-run noise.
Interpretation: the experience (t = 20-25) has faded by the probe (t = 100).
With k_base 0.05 and tau_echo 20, about 2% of it is left. The baseline is valid
for this delay but cannot yet speak to memory. Next step (to be pre-registered
before running): probe at several delays after the experience.

## Experiment 1b: multi-delay probes with paired noise (pre-registered Oct 24, before running)

Question: how does the influence of prior experience on internal state and on
future responsiveness change with time, coupling strength and environment?
Model frozen exactly as in Experiment 1 (no plasticity, no new mechanism).

Design:
- Experience none / same / different (as Experiment 1), ending at t = 25.
- Probe (identical, A only, feature 3, 0.2 per time unit for 1 time unit) at
  delays tau = 0.5, 2, 5, 15, 30, 60, 100 after the experience ends.
- Coupling 0 / 0.05 / 0.3 (fixed). Surroundings fixed / fluctuating (passive).
- 400 runs. **Paired noise:** within each coupling x surroundings cell, every
  experience level and every probed/unprobed run uses the same random stream,
  so runs differ only in what was done to them.

Measures at each delay (A unless stated; run-wise, then averaged over runs):
- **D_state(tau)** = ||A_experienced(t_p) - A_none(t_p)||, the state difference
  at the probe time left by experience (unprobed runs). Reported relative to the
  typical noise distance from rest, ||A_none(t_p) - rest||.
- **D_response(tau)** = ||dR_experienced - dR_none|| over the 50 time units after
  the probe, where dR = probed minus unprobed trajectory (probe-attributable
  response). Reported relative to ||dR_none||. Same for B (cross-system).
- 95% bootstrap CIs over runs.

Thresholds (fixed now): state counted as "near baseline" when relative
D_state < 5%; response counted as "changed" when the lower 95% bound of
relative D_response > 1%.

Possible outcomes and what each would mean:

| Result | Interpretation |
|---|---|
| Both state and response differences fade | Transient history dependence |
| State persists, response fades | Retained state not expressed by this probe |
| State fades, response persists | Possible hidden or structural memory; check unmeasured variables (echo, coupling, surroundings) before any claim |

Priority result: whether history changes the response to an identical probe at
delays where the state is already near baseline.

Deferred to later steps (professor's order): mechanism comparison (fixed vs
slow trace vs plastic, plus shuffled-plasticity control), nonlinearity 2 x 2
with interactions and store-vs-express distinction, specificity / negative-
control stimulus, independent-environment control and environment replay.

**Oct 24, Experiment 1b results (delays.py, delays_results.npz, delays.png):**
- Pre-registered outcome: **"state fades, response persists" never occurred.**
  In every condition the changed responsiveness fades together with, and
  slightly before, the retained state (response under 1% by tau = 60 while state
  is still 7-23% of noise distance; both gone by tau = 100). In this frozen
  model, history affects responsiveness only through the state it leaves
  behind. No hidden memory. This is the null that a later slow-trace or
  plastic mechanism has to beat.
- The response change is small (at most about 2% of the response) and peaks at
  a delay of about 15, not right after the experience. Unconfirmed hypothesis:
  the network carries the experience from features 1-2 into the probed feature
  3 with a lag. To check: per-feature D_state.
- Coupling barely changes A's history effect when both systems shared the
  experience. When B's experience differed, coupling **dilutes** A's history
  effect (strong coupling: about 0.4-0.7% vs 1-2% uncoupled): the relationship
  blends the two histories.
- Through coupling, B's response to a probe of A also carries the history
  (cross-system history effect), at a similar size to A's.
- Sanity: uncoupled "different" equals "same" exactly for A, as it must (A
  cannot see B's experience).
- Caveat: the pre-registered 1% response threshold sits inside the range of the
  effect, so the classification flips near 1% (e.g. tau = 0.5) and is fragile
  there. The curves are more informative than the labels.

**Correction to the 1b wording (professor's review, Oct 24):**
- "No hidden memory" is too strong. Correct statement: with these measures and
  this probe, no persistent change in responsiveness was detected after the
  measured state difference faded.
- "Both gone" means both fell below the detection threshold of this protocol.
- 1b shows state and response decay together. It does not show the state
  *causes* the response difference (mediation). That needs a reset test (1c).
- Note: D_state measured only the features x. The echo h is also part of the
  state and was not measured, so it is a candidate hidden variable.

## Experiment 1c: explaining the delayed peak (pre-registered Oct 24, before running)

Frozen model. To isolate within-system effects: coupling 0, fixed
surroundings, experience "same" (A gets P1 on features 1-2) vs none, paired
noise, 400 runs. Delays 0.5, 2, 5, 10, 15, 20, 30, 60 after the experience.

Parts:
1. **Per-feature state difference** |A_i,experienced - A_i,none| over time, and
   the echo h, for the frozen model.
2. **Targeted probes:** probe feature 1 (trained), feature 3 (the original
   probe) or feature 5 (untrained), same size.
3. **Network interventions:** (a) cut the links from features 1-2 into
   feature 3, (b) remove the network entirely (J = 0).
4. **Nonlinearity switches:** thresholds off (network linear, rescaled to the
   same linearised strength), saturation off, both off.
5. **State reset (mediation test)** at delays 5, 15, 30: just before the probe,
   set the experienced system's features to the control's values (x only), or
   features and echo (x and h). Same noise afterwards.

Competing explanations and what each predicts:
- **Propagation through the network:** feature 3's state difference peaks late
  (near 15); with J = 0 the feature-3 probe shows no history effect at all;
  cutting 1-2 -> 3 removes or delays the peak; probing trained feature 1 shows
  an early peak (no lag).
- **Nonlinear responsiveness (thresholds or saturation):** the late peak
  survives cutting the 1-2 -> 3 links and shifts or disappears when the
  relevant nonlinearity is switched off.
- **Mediation:** resetting x and h removes the response difference exactly (it
  must, since state and noise are then identical). Resetting x only tells
  whether the visible features carry the effect or the echo (a hidden
  variable) does: if a clear response difference remains after resetting x
  only, part of the history is carried by the echo.

**Oct 24, Experiment 1c results (peak_test.py, peak_test.png):**
- **Propagation explains the lag (supported).** After the experience, features
  1-2 differ at once (peak at delay 0-3), while features 3, 4 and 5 peak at
  delay 14-18: the difference travels through the network. Probing trained
  feature 1 gives a large, immediate effect (15% at delay 0.5, no lag).
  Cutting the 1-2 -> 3 links cuts the feature-3 effect about 8-fold (1.9% to
  0.16% at delay 15) and removes the lag (peak moves to 0.5). Feature 5's
  effect is unchanged by that cut. With no network, the feature-3 effect is
  exactly 0.
- **Store vs express.** Thresholds off: the late peak remains (moves to 20), so
  thresholds are not needed for it. Saturation off: the late peak disappears
  and the effect only decays from 0.9%. Both off: 0. Reading: the network
  *transports* the history into feature 3 as a state difference, and
  saturation at the probed feature mainly *expresses* it in the response.
- **Mediation (reset test).** Resetting the features x just before the probe
  removes most of the effect (delay 15: 1.94% to 0.17%; delay 5: 1.50% to
  0.29%). Resetting x and the echo removes it exactly. So the visible state
  carries roughly 80-95% of the effect, and the echo, a hidden variable that
  D_state did not measure, carries the rest, shrinking as the echo fades.

## Experiment 1d: joint readout and history decoding (pre-registered Oct 24, before running)

Question: when coupling blends two histories, is the information lost, or
redistributed into the pair? Frozen model, fixed surroundings.

Design:
- Four histories: A gets P1 or P2, B gets P1 or P2, independently (t = 20-25).
- Coupling 0 / 0.05 / 0.3. 300 runs per history, independent noise per
  history. Each run is paired with an unprobed run with the same seed.
- Readouts at delays 5, 15, 30, 60 after the experience:
  - **state:** A alone (5 values), B alone (5), A+B (10), sum mode
    (A+B)/2 (5), difference mode (A-B)/2 (5);
  - **probe response:** identical probe to A (feature 3), response = probed
    minus unprobed, sampled every 5 time units for 25 time units (25 values
    per system).
- Decoding targets: A's history (P1 vs P2), B's history (P1 vs P2), and
  "who got which" (mixed histories only: A P1 / B P2 vs A P2 / B P1).
- Classifier: standardised logistic regression, 5-fold stratified
  cross-validated accuracy. Chance: 200 label shuffles, 95th percentile.

Predictions:
1. **Blending:** with coupling 0.3, decoding A's own history from A alone is
   less accurate than with coupling 0 at the same delay.
2. **Modes:** the sum mode cannot tell "who got which" at any coupling (its
   value is the same either way), so that accuracy stays at chance. The
   difference mode carries "who got which" and loses it faster as coupling
   grows (linear estimate: decay rate k_base + 2c, i.e. 0.05 vs 0.65 per time
   unit at c = 0.3).
3. With coupling 0, A alone cannot decode B's history (chance).

| Result | Interpretation |
|---|---|
| A alone falls with coupling, A+B stays high | Information redistributed into the pair |
| A alone and A+B both fall | Information lost |
| A+B still tells *what happened* but not *who got which* | Partly redistributed: the pair remembers the events, not their owner |

Deviation logged before running: to keep run time reasonable, the shuffled-label
chance level is computed once per target and readout (at coupling 0.3, delay
60, 200 shuffles) and applied to all conditions.

**Oct 24, Experiment 1d results (decoding.py, decoding.png):**
- **Prediction 1 (blending) supported.** Decoding A's own history from A
  alone drops with coupling (delay 5: 0.96 uncoupled, 0.80 at c = 0.3). The
  pair (A+B) keeps a little more (0.86) but also drops.
- **Prediction 2 (modes), qualitative part supported.** The sum mode never
  tells "who got which" (0.45-0.51 at every coupling and delay). The
  difference mode carries it and loses it faster with coupling (delay 15:
  0.98 / 0.92 / 0.71 for c = 0 / 0.05 / 0.3; at chance by delay 30 for
  c = 0.3).
- **Quantitative part not supported.** The measured decay rate of the
  difference mode rises with coupling (0.013 / 0.053 / 0.072 per time unit)
  but far less than the linear estimate (0.05 / 0.15 / 0.65), and the sum mode
  decays at 0.015, not k_base. Likely reason (unconfirmed): the echo keeps
  feeding each system's own input for about 20 time units, so it sets the
  pace, not the coupling.
- **Prediction 3 supported.** Uncoupled, A does not carry B's history (about
  chance; 0.536 at delay 5 is a marginal hit among many tests). Coupled, it
  does (about 0.69-0.71 at c = 0.3): history crosses between the systems.
- **Overall: the third row of the table.** With strong coupling the pair still
  tells *what happened* about as well as without coupling (the sum mode is
  unaffected by coupling), but it loses *who got which*. The relationship
  keeps the events and blurs their owner.
- Probe responses carried less history information than the state itself at
  every delay.

## Experiment 2: memory mechanisms compared (pre-registered Oct 24, before running)

Question: does memory stored in the connections (plasticity) do anything that
a generic slow memory variable cannot, when both are matched in strength and
lifetime?

Model extension (switches, off by default; Tests 0-5 re-run unchanged):
- **Slow trace:** a hidden variable per feature, m <- m + dt (-m / tau_m + s),
  adding trace_gain * m to the feature's change. tau_m = 200.
- **Plastic connections:** each run has its own network J, changed by
  co-activity and relaxing back to the original: dJ_ij = eta a_i a_j -
  lam (J_ij - J0_ij) for i != j, a = x - rest, lam = 1/200 (same lifetime as
  the trace).

Variants (uncoupled, fixed surroundings, experience P1 on features 1-2 vs none,
paired noise, 400 runs):
1. **Fixed** (the frozen model).
2. **Slow trace** (no plasticity).
3. **Plastic** (no trace).
4. **Shuffled plastic:** plastic, but just before the probe each run's learned
   change (J - J0, off-diagonal) is randomly rearranged among the links. Same
   total change, organisation destroyed.

Matching: trace_gain and eta are each set by bisection (100 runs) so that the
response effect for a probe of trained feature 1 at delay 5 is 25% (fixed model
about 15%). Same lifetime (200) for both.

Measures at delays 5, 15, 30, 60, 100, 150: D_state (relative to noise
distance), D_response for a probe of trained feature 1 and untrained feature 5,
and specificity (feature 1 effect / feature 5 effect). At delay 100 also:
- **Reset:** set all activity variables (features, echo, trace) to the
  control's values just before the probe; connections untouched.
- **Transfer** (plastic only): give a naive system the experienced system's
  connections just before the probe.
- **Decoding:** histories P1 vs P2 (200 runs each); a broad probe (0.1 on
  every feature); decode the history from the state (5 values) and from the
  response pattern (25 values), cross-validated, shuffled-label chance.

Predictions (several follow from how the mechanisms are built; the informative
parts are the signatures that differ at matched strength):
1. Fixed: state and response both fade (as in 1b).
2. Slow trace: state and response both persist; reset removes the effect.
3. Plastic: **state fades, response persists**; the effect survives the reset
   and transfers to a naive system.
4. Shuffled plastic: the trained-pathway (feature 1) effect drops and
   specificity falls toward 1.
5. Decoding at delay 100: fixed near chance; trace decodable from state and
   response; plastic decodable from the response but not from the state.

**Oct 24, Experiment 2 results (mechanisms.py, mechanisms.png):**
Calibration matched both mechanisms at 25.0% (fixed model 14.6%):
trace_gain = 0.0763, eta = 0.011.
- **Prediction 1 (fixed) supported:** state 2.6% and response 0.27% of the
  original effect left by delay 100.
- **Prediction 2 (slow trace) supported:** the state stays displaced (160% of
  noise distance at delay 100, 123% at 150) and the response effect persists
  (11.0% at 100); the activity reset removes it exactly.
- **Prediction 3 (plastic) partly supported.** The response effect barely
  decays (25.7% to 20.2% over 150 time units, vs 25.4% to 8.5% for the trace
  with the same lifetime). It survives the activity reset (30.3%) and
  transfers to a naive system (30.3%, the same number, as it must be: the two
  are the same intervention). But the state does not return near baseline
  (21.5% of noise distance at delay 100, 31.7% at 150; the pre-registered bar
  was 5%), so "state fades, response persists" is not met by the criterion.
  Relative to its state footprint, though, plastic memory shows up mostly as
  changed responsiveness (response/state about 1.0 at delay 100, vs about 0.07
  for the trace).
- **Prediction 4 (shuffled plastic) supported:** rearranging the learned
  changes cuts the trained-pathway effect from 21.7% to 9.9% at delay 100, and
  specificity falls below 1 (0.74).
- **Unexpected: plastic memory is not pathway-specific.** The untrained
  feature-5 effect is almost as large as feature 1's (specificity 1.1-1.5,
  vs 4-8 for the trace). Likely reason (unconfirmed): learning also runs on
  noise, so experienced and naive runs drift into different connection patterns,
  and D_response (mean of per-run differences) counts that idiosyncratic
  divergence. A systematic-effect measure (difference of means) is needed to
  separate the two.
- **Prediction 5 partly supported:** decoding P1 vs P2 at delay 100 is at
  chance for fixed (0.555 / 0.532), near perfect for the trace (0.995 / 0.995),
  and for plastic better from the response (0.693) than from the state (0.587,
  slightly above chance 0.545, so not "not from the state").
- Caveat: several of these outcomes follow from how the mechanisms are built.
  The informative contrasts at matched strength are the persistence gap, the
  reset/transfer survival, the response-over-state decoding, the shuffle effect
  and the specificity puzzle.

## Experiment 2b: systematic vs idiosyncratic effects (pre-registered Oct 24, before running)

Question: is plastic memory's missing pathway specificity real, or an artifact
of D_response counting run-by-run divergence?

D_response is the mean over runs of the size of each run's difference
(experienced minus naive probe response). It counts any difference, including
differences in random directions that cancel on average. New measure:
- **Systematic effect** = size of the *average* difference across runs,
  ||mean_r (dR_exp - dR_none)||, relative to ||mean_r dR_none||. Only a change
  that points the same way in every run survives the averaging.
- Noise floor: sign-flip null (each run's difference multiplied by a random
  +1 / -1, 500 times); the systematic effect counts only above its 95th
  percentile. 95% bootstrap CI over runs.
- **Systematic specificity** = systematic effect for trained feature 1 /
  systematic effect for untrained feature 5.

Same model, the same calibrated trace_gain and eta (read from
mechanisms_results.npz), the same seeds, variants, probes and delays as
Experiment 2, so the old per-run numbers must reproduce exactly (a check).

Predictions (from the noise-drift explanation):
1. For plastic, the systematic feature-5 effect is much smaller than its
   per-run effect, and systematic specificity is well above 1 (at least 3).
2. For fixed and slow trace, systematic and per-run measures tell the same
   story (systematic specificity above 1, like the per-run one).
3. Shuffled plastic: the systematic feature-1 effect drops compared with
   plastic.

If prediction 1 fails (plastic's systematic specificity stays near 1), the
plastic memory really does spread to the untrained pathway, and the
noise-drift explanation is wrong.

**Oct 24, Experiment 2b results (specificity.py, specificity.png):**
- Check passed: the per-run D_response reproduces Experiment 2 exactly
  (max difference 0).
- **Prediction 1 failed.** Plastic's systematic specificity is 1.15-1.98
  (bar: at least 3). The systematic feature-5 effect stays large (8.6-14.6%,
  all above the sign-flip null). Run-by-run drift is real but secondary: the
  systematic share is 0.58-0.84 for feature 1 and 0.50-0.74 for feature 5. So
  the noise-drift explanation is wrong; plastic memory really does reach the
  untrained feature.
- Why (follow-up check, mean learned change experienced minus naive at delay
  100, x1000): the intended 1<->2 link changed most (+4.56), but the links
  between features 1-2 and feature 5 also changed systematically (-1.92,
  -1.51). The original network has strong negative links from features 1-2 to
  feature 5 (-4.67, -8.12), so the experience drives feature 5 the opposite
  way, and co-activity learning writes that anti-correlation into the
  connections. In a connected network there is no untrained pathway: the
  network recruits other features and plasticity records them too.
- **Prediction 2 supported.** For fixed and slow trace, systematic and per-run
  measures agree (systematic share 0.85-0.99; specificities 2.1-7.8 either
  way).
- **Prediction 3 supported, more strongly than before.** Shuffled plastic's
  systematic feature-1 effect falls to 2.6% at delay 100 (plastic: 15.0%).
  Most of its per-run effect at long delays is idiosyncratic (systematic share
  0.26).
- Persistence re-read with the systematic measure: from delay 5 to 150, plastic
  keeps 55% of its feature-1 effect (21.7% to 11.8%) and the slow trace 37%
  (22.5% to 8.4%). The ranking holds; the gap is smaller than the per-run
  figures (79% vs 33%) suggested.

## Experiment 2c: can plastic memory stay on the trained pathway? (pre-registered Oct 24, before running)

Question: does a sparser network, or learning that happens only during input,
keep plastic memory on the trained pathway (features 1-2) instead of spreading
to feature 5?

Variants (all plastic, uncoupled, fixed surroundings, experience P1 vs none,
paired noise, 400 runs, same seeds and probes as Experiment 2):
1. **Dense, ungated:** Experiment 2's plastic model (replication).
2. **Input-gated learning:** connections learn only while the system receives
   input (any stimulus on), dJ = gate(t) * eta a_i a_j - lam (J - J0). The
   experience lasts 5 time units, before the network has carried it to feature
   5 (that took about 15 in 1c). Relaxation runs all the time. Note: the probe
   is also input, so probed runs learn for its 1 time unit, equally for
   experienced and naive runs.
3. **Random sparse network:** J0 kept on 6 of its 20 links, chosen at random
   (seed 12) before running, weights unchanged. Kept links (source -> target):
   3->1, 5->1, 1->2, 2->3, 1->5, 2->5. Feature 5 is still directly reachable
   from features 1-2.
4. **Modular network (positive control):** J0 kept only within the module
   {1, 2, 3} and within {4, 5}, weights unchanged. No path from features 1-2
   to feature 5.

Each variant's eta is calibrated by bisection (100 runs) to the same per-run
effect as Experiment 2: 25% for a probe of feature 1 at delay 5.

Measures: the systematic effect (Experiment 2b) for probes of features 1 and 5
at delays 5, 15, 30, 60, 100, 150, with sign-flip null and bootstrap CI;
systematic specificity (f1 / f5; reported as ">x" when the f5 effect is not
above its null); per-run D_response; systematic share; D_state.

Predictions:
1. Dense ungated replicates Experiment 2b (systematic specificity below 2 at
   delay 100).
2. **Input-gated learning raises systematic specificity to at least 3 at
   delay 100**, because learning stops before feature 5 is recruited.
3. **Random sparse does not help** (specificity below 2 at delay 100): its
   direct 1,2 -> 5 links survive, and spread follows paths, not link count.
4. **Modular: the feature-5 systematic effect is not above its null** at
   delays 30-150.
5. Input-gated learning has a higher systematic share than dense ungated (less
   noise-driven drift), at delay 100.

What would count against the path explanation: random sparse becomes
specific (above 3), or modular still spreads to feature 5.

**Oct 24, Experiment 2c results (gating.py, gating.png):**
Calibrated eta: input-gated 0.0759, random sparse 0.0138, modular 0.0131
(dense 0.011, reused). Dense ungated reproduced Experiment 2b exactly.

| Systematic specificity | d=5 | 15 | 30 | 60 | 100 | 150 |
|---|---|---|---|---|---|---|
| dense ungated | 1.98 | 1.93 | 1.66 | 1.26 | 1.15 | 1.38 |
| input-gated | 2.85 | 3.60 | 3.52 | 2.45 | 2.17 | 2.08 |
| random sparse | 2.10 | 2.39 | 2.26 | 1.62 | 1.75 | 2.16 |
| modular | 1.62 | 2.15 | 3.14 | 3.52 | 3.78 | >4.32 |

- **Prediction 1 supported** (exact replication; 1.15 at delay 100).
- **Prediction 2 failed:** input-gated specificity is 2.17 at delay 100 (bar
  3). It was above 3 only at delays 15-30. Gated memory is also short-lived:
  its systematic feature-1 effect fell from 19.1% to 2.4% (12% kept, vs 55%
  dense), because learning had only 5 time units and most of the early effect
  came from the state. Its state came closest to baseline of any plastic
  variant (5.2% of noise distance at delay 100, just above the 5% bar), with a
  small response effect still above null (3.2%): the nearest yet to "state
  fades, response persists", but not past the bar.
- **Prediction 3 supported:** random sparse stays below 2 at delay 100
  (1.75). Removing 14 of 20 links barely helped while the direct 1,2 -> 5
  links remained.
- **Prediction 4 failed:** the modular network's feature-5 effect stayed above
  null at delays 30-100 (5.2%, 3.8%, 3.2%), though specificity rose with delay
  (3.1 to above 4.3) and the effect was gone by 150.
- **Why (diagnostic, confirmed):** learning was allowed on all 20 links, and
  the probe itself is input. Before the probe, the modular network had learned
  essentially no cross-module links (about -0.1 x10^-3). Twenty time units
  after a probe of feature 5, links between features 1-2 and 5 had grown
  (+1.0 and +0.75 x10^-3) in experienced runs only: the probe makes feature 5
  active while features 1-2 are still raised from the experience, and
  co-activity learning links them. **The measurement writes into the system.**
  This likely also inflates the feature-5 effect in the other plastic variants.
- **Prediction 5 failed:** systematic share at delay 100 was 0.63 for
  input-gated vs 0.69 dense.
- Overall: the path explanation survives (random sparse with the direct links
  did not help), but the test of it was contaminated by learning during the
  probe. Next: a read-only probe (learning frozen during the probe and
  response window), and learning restricted to links that exist in J0.

## Experiment 2d: Experiment 2c with read-only probes (pre-registered Oct 24, before running)

Question: once the probe can no longer write into the connections, do the
structure and gating results from 2c hold?

Two changes, applied to every variant (otherwise as Experiment 2c):
- **Read-only probe:** learning is switched off from the start of the probe
  to the end of the 50-time-unit response window, in probed and unprobed runs
  alike. Relaxation of the connections continues.
- **Learning only on existing links:** connections that are zero in J0 can
  never be learned. For the dense network this changes nothing; for random
  sparse and modular it keeps the structure fixed.

All four variants (dense ungated, input-gated, random sparse, modular) are
recalibrated by bisection to the same 25% per-run effect (feature-1 probe,
delay 5), with the read-only probe in place. Same seeds, probes, delays and
measures (systematic effect with sign-flip null and bootstrap CI, systematic
specificity, per-run effect, systematic share, D_state) as 2c.

Predictions:
1. **Modular (positive control):** the feature-5 systematic effect is not
   above its null at any delay from 15 on.
2. **Random sparse:** still spreads; systematic specificity below 2 at delay
   100 (the direct 1,2 -> 5 links remain).
3. **Dense ungated:** specificity stays below 2 at delay 100. Its spread comes
   from recruitment during the experience, not from the probe.
4. **Input-gated:** specificity at least 3 at delay 100 (it learns only during
   the experience, before feature 5 is recruited, and the probe no longer
   writes).
5. **Input-gated meets "state fades, response persists" at delay 100:** state
   below 5% of noise distance and a systematic feature-1 effect above its null.
6. For every variant, the feature-5 systematic effect at delay 100 is lower
   than in 2c.

If prediction 1 fails, something other than paths and probe-writing carries
memory to feature 5, and both explanations need revisiting.

**Oct 24, Experiment 2d results (readonly.py, readonly.png):**
Calibrated eta with the read-only probe: dense 0.0572, input-gated 0.276,
random sparse 0.109, modular 0.0862, about 5 times the 2c values (0.011,
0.0759, 0.0138, 0.0131). In 2c, learning during the probe had supplied part of
the matched 25% effect; with it removed, the pre-registered calibration rule
raised eta to make up the difference.

**This changed the regime (unplanned, reported as found).** At these rates
learning reinforces itself in the dense, sparse and modular networks: the
systematic feature-1 effect *grows* after the experience (dense 18.3% at
delay 5 to 82.2% at 100; 334-446% of its delay-5 value by 150) and the state
moves far from rest (122-284% of noise distance). Only input-gated learning,
which stops when the input stops, stays in the 2c regime (20.0% to 10.4%,
52% kept). Late-delay comparisons with 2c are therefore not like for like.

| At delay 100 | dense | input-gated | random sparse | modular |
|---|---|---|---|---|
| systematic f1 effect | 82.2% | 12.6% | 67.9% | 79.7% |
| systematic f5 effect | 82.4% | 9.3% | 65.8% | exactly 0 |
| systematic specificity | 1.00 | 1.36 | 1.03 | unbounded (f5 = 0) |
| state (% of noise distance) | 150 | 36 | 226 | 189 |

- **Prediction 1 supported, exactly.** In the modular network the feature-5
  effect is exactly 0 at every delay: with no path, no learnable cross-links
  and no learning during the probe, feature 4-5 trajectories are identical with
  and without the experience. Paths plus probe-writing fully account for the
  modular spread seen in 2c.
- **Predictions 2 and 3 supported** (random sparse 1.03, dense 1.00 at delay
  100), but in the self-reinforcing regime, so they say little about 2c's
  question.
- **Prediction 4 failed:** input-gated specificity 1.36 at delay 100 (bar 3),
  lower than in 2c (2.17). With eta 3.6 times higher, the 5 time units of
  learning were enough to write the links to feature 5 too.
- **Prediction 5 failed:** input-gated state 36.2% at delay 100 (bar 5%).
- **Prediction 6 failed** except for modular: feature-5 effects rose sharply
  for dense, sparse and gated (e.g. dense 82.4% vs 13.1% in 2c), because of
  the regime change.
- Lesson: matching mechanisms on effect size at one delay can push a learning
  rule into a different dynamical regime. Next: repeat 2d at the 2c learning
  rates (no recalibration), so only the probe changes; and report whether
  learning is self-reinforcing as part of every plastic result.

## Experiments 2e, 3, 4 and 5 (all pre-registered Oct 24, before any of them ran)

Every plastic result below also reports whether learning was
self-reinforcing: the systematic feature-1 effect at the last delay is larger
than at delay 5.

### Experiment 2e: read-only probes at the 2c learning rates

Exactly Experiment 2d (read-only probe, learning only on existing links, same
seeds, probes, delays, measures), but with each variant's learning rate fixed at
its 2c value (dense 0.011, input-gated 0.0759, random sparse 0.0138, modular
0.0131), no recalibration. Only the probe differs from 2c.

Predictions:
1. No variant is self-reinforcing.
2. Modular: feature-5 systematic effect exactly 0 at every delay.
3. Input-gated: systematic specificity at least 3 at delay 100.
4. Input-gated meets "state fades, response persists" at delay 100: state below
   5% of noise distance, systematic feature-1 effect above its null.
5. Dense and random sparse: specificity below 2 at delay 100.

### Experiment 3: robustness across 10 random networks

The key findings, re-run on 10 new random internal networks (seeds 101-110,
same strength scaling as seed 11). A finding counts as robust if it holds in
at least 8 of 10 networks. 200 runs per condition.

- **R1 (propagation lag, 1c):** in the fixed model after experience P1, the
  mean peak delay of the per-feature state difference of features 3-5 is at
  least 5 time units later than that of features 1-2.
- **R2 (mediation, 1c):** resetting the features (x only) just before a
  feature-1 probe at delay 15 removes at least 70% of the per-run effect.
- **R3 (modes, 1d):** the history signal of the difference mode decays at
  least twice as fast at coupling 0.3 as at 0; the sum mode's rate changes by
  less than 30%. Rates fitted from delay 1 to 15 as in 1d.
- **R4 (persistence, Exp 2):** with the Experiment 2 protocol (calibrated to
  25%, probe writing allowed), plastic keeps a larger share of its systematic
  feature-1 effect from delay 5 to 150 than the slow trace.
- **R5 (reset, Exp 2):** at delay 100, plastic keeps at least 50% of its
  per-run feature-1 effect after a full activity reset; the slow trace keeps
  at most 5%.
- **R6 (specificity, 2b):** at delay 100, plastic's systematic specificity is
  below the slow trace's.

### Experiment 4: store vs express (nonlinearity 2 x 2)

Thresholds on/off x saturation on/off (thresholds off = linear network
rescaled to the same linearised strength, as in 1c), for two models: the
frozen fixed model and the plastic model (dense, eta 0.011, read-only probe,
existing links). Experience P1 vs none, uncoupled, 400 runs, paired noise.
Probe feature 1 at delay 15.
- Stored: D_state (fixed and plastic) and, for plastic, the size of the mean
  learned change ||mean(J_exp - J_none)||.
- Expressed: systematic response effect with sign-flip null.
- Interaction = (both on) - (thresholds only) - (saturation only) + (both
  off), on the systematic effect.

Predictions:
1. Fixed: a state difference exists in all four cells (storage does not need
   nonlinearity).
2. Fixed: with both off, the systematic response effect is below its null
   (superposition, as in 5c); the cells with saturation on have larger
   effects than thresholds-only.
3. Plastic: a learned connection change exists in all four cells.
4. Plastic: with both off, the systematic response effect is still above its
   null (a changed network responds differently even when linear).

### Experiment 5: does history persist in the environment? (swap test)

Uncoupled systems (c = 0) in one shared surrounding layer E, fixed baseline.
Experience "same" (A and B both get P1) vs none, paired noise, 400 runs.
Probe A, feature 1, at delays 15 and 60. Two settings: passive E (E never
changes) and active E (the systems reshape E: a_env 0.02; E relaxes at k_env
0.02). Just before the probe:
- **full:** experienced vs naive (as usual);
- **environment transplant:** a naive system given the experienced run's E,
  vs naive;
- **system only:** an experienced system given the naive run's E, vs naive.
Systematic effect with sign-flip null for each.

Predictions:
1. Passive: the environment-transplant effect is exactly 0.
2. Active: the environment-transplant effect is above its null at delays 15
   and 60.
3. Active: the environment's share (transplant / full) is larger at delay 60
   than at 15 (E relaxes more slowly than the systems' state).

### Results, Oct 24 (fixedrate.py, robustness.py, store_express.py, envswap.py)

**Experiment 2e (read-only probes at 2c rates):**

| At delay 100 | dense | input-gated | random sparse | modular |
|---|---|---|---|---|
| systematic f1 | 10.33% | 3.02% | 6.50% | 8.00% |
| systematic f5 | 8.40% | 1.52% | 1.96% | exactly 0 |
| systematic specificity | 1.23 | 1.99 | 3.32 | unbounded |
| state (% of noise distance) | 21.5 | 5.2 | 4.6 | 8.2 |

- Prediction 1 supported: no variant self-reinforcing.
- Prediction 2 supported: modular feature-5 effect exactly 0 at every delay.
- Prediction 3 failed: input-gated specificity 1.99 at delay 100 (bar 3).
- Prediction 4 failed narrowly: input-gated state 5.2% at delay 100 (bar 5%),
  with its feature-1 effect above null (3.02% vs null 0.52%).
- Prediction 5 failed for random sparse: it became specific (3.32 at delay
  100; dense 1.23 as predicted). In 2c, its spread was partly written by the
  probe; with read-only probes, the surviving direct 1,2 -> 5 links carried
  only a small effect (1.96%). Having a path is not enough for strong spread;
  the dense network's extra paths and loops matter.
- **Exploratory, not pre-registered:** the "state fades, response persists"
  criterion (state below 5%, systematic feature-1 effect above null) is met by
  random sparse at delay 100 (4.6%, 6.50%) and 150 (3.2%, 5.33%), and by
  input-gated at delay 150 (3.2%, 2.33%). First time any variant meets it;
  needs confirming in its own pre-registered run.

**Experiment 3 (robustness, 10 networks):** all six findings robust.
R1 propagation lag 10/10 (12.4-18.0 time units); R2 reset removes 85-95%
10/10; R3 difference mode 2.6-5.4 times faster at c = 0.3, sum mode within
2.4%, 10/10; R4 plastic keeps more than trace 8/10 (exceptions: seeds 104,
106); R5 plastic keeps 95-297% after reset, trace 0%, 10/10; R6 plastic
specificity (1.4-5.6) below trace (3.4-16.1) 10/10. Plastic learning was not
self-reinforcing in any network under the Experiment 2 protocol.

**Experiment 4 (store vs express), probe feature 1 at delay 15:**

| model | thresholds | saturation | state % | ||mean dJ|| x1000 | systematic effect |
|---|---|---|---|---|---|
| fixed | on | on | 101 | - | 11.57% |
| fixed | on | off | 135 | - | 4.88% |
| fixed | off | on | 104 | - | 11.07% |
| fixed | off | off | 141 | - | 0.22% (null 0.19%) |
| plastic | on | on | 108 | 4.20 | 12.96% |
| plastic | on | off | 157 | 12.13 | 11.40% |
| plastic | off | on | 107 | 4.21 | 11.54% |
| plastic | off | off | 154 | 12.29 | 8.08% |

- Prediction 1 supported: the fixed model stores a state difference in every
  cell.
- Prediction 2 partly failed: with both nonlinearities off, the fixed effect
  is 0.22%, technically above its null (0.19%) though 50 times smaller than
  with saturation. The likely source is clipping at 0 and 1, the only
  nonlinearity left (unconfirmed). Saturation cells are larger than
  thresholds-only (11.1-11.6% vs 4.9%), as predicted. Fixed model: saturation
  main effect +8.8 points, thresholds +2.6, interaction -4.2 (the two overlap).
- Prediction 3 supported: plastic learned changes exist in every cell
  (larger without saturation, 12.1-12.3 vs 4.2).
- Prediction 4 supported: plastic both-off effect 8.08% (null 0.95%). A
  changed network responds differently even when fully linear: structural
  memory needs no nonlinearity to be expressed. Plastic main effects +2.4
  (thresholds) and +2.5 (saturation), interaction -1.9.

**Experiment 5 (environment swap):**

| setting | delay | full | environment transplant | system only | environment share |
|---|---|---|---|---|---|
| passive | 15 | 11.56% | exactly 0 | 11.56% | 0 |
| passive | 60 | 1.81% | exactly 0 | 1.81% | 0 |
| active | 15 | 12.71% | 0.26% | 12.45% | 0.02 |
| active | 60 | 4.01% | 0.23% | 3.85% | 0.06 |

- All three predictions supported. A passive environment holds nothing. An
  active environment holds a small trace of the experience that a naive system
  picks up when given that environment (above null at both delays), and its
  share grows with time: the environment's effect barely fades (0.26% to
  0.23%) while the systems' own effect falls (12.45% to 3.85%). The parts add
  up: system only + transplant = 12.71% and 4.08% vs full 12.71% and 4.01%.
- The size depends on a_env (0.02, a placeholder); the environment's share is
  small here but the longest-lasting of the three stores measured.

## Experiment 2f: confirming "state fades, response persists" (pre-registered Oct 24, before running)

Question: is the exploratory 2e observation real? Confirmatory test on new,
independent noise.

Design: exactly the 2e protocol (read-only probe, learning only on existing
links, 2c learning rates, uncoupled, fixed surroundings, experience P1 vs none,
paired noise, probe feature 1) but with a **new seed (6100)** and 400 runs.
Delays 100, 125, 150, 175, 200 after the experience.

Variants:
1. **Random sparse** (eta 0.0138) and **input-gated** (eta 0.0759): the two
   candidates.
2. **Fixed model** (no plasticity): negative control. Its response effect
   should fade with its state.
3. **Dense ungated** (eta 0.011): negative control. Its state should stay
   displaced.

Criterion, stricter than in 2e, both parts required at a delay:
- **State faded:** the upper end of the 95% bootstrap CI of D_state (relative
  to noise distance) is below 5%.
- **Response persists:** the systematic feature-1 effect is above its sign-flip
  null (95%) and at least 1% of the response.

Plus, at delay 150 for every variant: a full activity reset (features and echo
set to the control's values; connections untouched) just before the probe.

Predictions:
1. Random sparse meets the criterion at 3 or more of the 5 delays.
2. Input-gated meets it at all of delays 150, 175 and 200.
3. Fixed model meets it at no delay.
4. Dense ungated fails the state condition at every delay.
5. For each variant that meets the criterion, the activity reset at delay 150
   keeps at least 50% of its systematic effect: the persisting response is
   carried by the connections, not by a leftover state.

**Oct 24, Experiment 2f results (confirm.py): all five predictions supported.**

| Variant | Delays meeting the criterion | State at 150 (upper 95%) | Effect at 150 (null) | Reset at 150 keeps |
|---|---|---|---|---|
| random sparse | 5/5 (100-200) | 3.58% (3.84) | 5.18% (0.66) | 100% |
| input-gated | 4/5 (125-200; fails at 100, state upper 5.76%) | 3.41% (3.73) | 2.25% (0.40) | 100% |
| fixed (control) | 0/5 | 0.23% (0.23) | 0.023% (0.002) | 0% |
| dense ungated (control) | 0/5 (state 20.6-33.2%) | 28.4% (40.3) | 7.86% (1.91) | 215% |

- **Confirmed: "state fades, response persists"** for the random sparse
  network (all of delays 100-200) and for input-gated learning (125-200), on
  new noise and with the stricter criterion. At delay 200, random sparse's state
  is 2.9% of noise distance while its systematic response effect is 4.3%.
- **Mediation confirmed:** resetting all activity (features and echo) just
  before the probe keeps 100% of the effect in both: the persisting response is
  carried entirely by the learned connections.
- **Controls behaved:** in the fixed model the response effect fades with the
  state (about one tenth of it at every delay, 0.002% by delay 200); the dense
  network's state stays displaced (and drifts upward, 20.6% to 33.2%), so it
  never qualifies.
- Scope: shown for these two plastic variants, one network (seed 11),
  placeholder parameters.

## Ideas parked for later
- **Self-first, then network distribution (future research direction).**
  Information first lands in one system (or one cell) and is then distributed
  into its relationships with others over time. Test whether history moves
  from an individual store (state, own connections) into the coupling and the
  shared environment, and whether the relationship ends up holding what the
  individual has lost. Builds on 1c (propagation), 1d (redistribution), Exp 2
  (structural memory) and Exp 5 (environment memory).
- **The in-between as its own state.** Instead of treating a system as being
  in option A, option B or a blend, test whether intermediate states behave as
  a distinct third state with their own response signature (compare a hybrid
  state's response with the weighted average of the two end states). Biological
  parallel: hybrid cell states that are stable in their own right. Classical
  analogy only, kept separate from Track B.

## Change log
- Oct 24: model extended (network, thresholds, saturating input, surrounding
  layer) and Test 5 / Experiment 1 added, before any of them were run.
