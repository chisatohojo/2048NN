# Phase 6.15: paired evidence, power and cost

## Decision

**HOLD** selective three-ply as a research option and keep fast two-ply as the
default. The observed +1.03 percentage-point conditional difference is positive
but uncertain; the extra post-4096 computation and the five-model limitation
make a conclusive, cost-effective confirmation of an effect this small doubtful.
The +2 and +3 point calculations below are hypothetical planning scenarios,
not estimates of the true improvement. No minimum practically worthwhile effect
has been chosen here: it must be fixed independently before a future confirmatory
evaluation, together with its cost threshold. The earlier 2048 +5-point target
does not automatically define an acceptable 8192 improvement.

No new games, training, model selection, policy changes or evaluation-seed
reuse were performed. The 973 paired checkpoints, their immutable records and
five model hashes were verified. The saved 2,000 event sequence and canonical
hash remain as recorded in Phase 6.14.

## Paired outcomes and models

For all 973 4096 arrivals, both A and B reached 8192 in 4 games, A alone in
16, B alone in 26, and neither in 927. Exact two-sided McNemar p = 0.164 is
descriptive: treating all checkpoints as independent ignores the common game
seeds and uncertainty across models. The original model-level t interval for
B−A is −0.93 to +3.09 percentage points; the separately resampled common-seed
interval is −0.20 to +2.27 points. Neither is a joint model-and-seed interval.
McNemar uses the discordant pairs; a detailed discussion of matched binary
sample size and discordance appears in [this research paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC3898531/).

| Model | 4096 arrivals | Both | A only | B only | Neither | B−A, pp | A / B ms per move |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 170 | 2 | 2 | 5 | 161 | +1.76 | 0.0527 / 0.1273 |
| 1 | 202 | 0 | 3 | 4 | 195 | +0.50 | 0.0544 / 0.1433 |
| 2 | 188 | 0 | 1 | 6 | 181 | +2.66 | 0.0540 / 0.1369 |
| 3 | 205 | 2 | 8 | 5 | 190 | −1.46 | 0.0543 / 0.1380 |
| 4 | 208 | 0 | 2 | 6 | 200 | +1.92 | 0.0558 / 0.1418 |

The sample standard deviation of the five conditional differences is 1.62
points. Omitting models 0–4 respectively gives pooled differences of +0.87,
+1.17, +0.64, +1.69 and +0.78 points. The time columns include measured segment
overhead and each policy visits its own state distribution; they are not a
fixed-position speed comparison. The model and seed uncertainties remain
distinct even if the number of games per fixed model grows.

## Power simulation

The planning simulation uses the observed 400 common seed clusters, each
containing up to five paired outcomes, and resamples whole clusters. It keeps
the five observed models fixed. For target pooled differences of +1, +2 and
+3 points it randomly converts matched categories: on average A's marginal
success rate and the aggregate discordance rate remain fixed. Conversion
probabilities are applied independently conditional on the resampled model and
outcome; this can change the original cross-model dependence of outcome
directions. The resulting model-specific true effects are **not all equal**.
For each size, 5,000 simulations apply a positive, two-sided 5% five-model
t-test with 4 degrees of freedom. The Monte Carlo seed is 155000000000000;
it produces no game trajectories. The code and full grid are in
`scripts/analyze_phase615.py` and `artifacts/phase615/analysis.json`.

| Assumed pooled B−A | 80% grid crossing | 90% grid crossing |
|---|---:|---:|
| +1 point | None in tested grid | None in tested grid |
| +2 points | 3,200 seed blocks: ~7,784 checkpoints, 16,000 games | 6,400 blocks: ~15,568 checkpoints, 32,000 games |
| +3 points | 400 blocks: ~973 checkpoints, 2,000 games | 800 blocks: ~1,946 checkpoints, 4,000 games |

These are the **first tested grid points**, not exact minimum sample sizes.
For +2 points the corresponding simulated powers are 81.94% and 92.16%; their
Monte Carlo standard errors are about 0.54 and 0.38 percentage points. The
actual uncertainty in the 973-pair inputs and the assumed effect distribution
is much larger than this simulation error.

For +1 point, even the largest tested grid point of 51,200 seed blocks
(256,000 starting games, expected 124,544 arrivals) did not reach either
target. Under this *particular* assumption the five limiting model effects are
approximately +1.71, +0.49, +2.65, −1.51 and +1.91 points. As game noise
shrinks, the five-model t statistic remains below its critical value; the
estimated power can fall rather than rise. This does **not** prove that a +1
point effect is impossible to detect under a different distribution, more
independently trained models, or another valid prespecified analysis. Five
models are too few to estimate the model-effect distribution reliably.

As an explicitly optimistic sensitivity check, an independent-checkpoint
normal approximation to McNemar, ignoring seed clustering and model variation,
crossed 80% for +1 point at the tested grid of 4,000 checkpoints, and 90% at
8,000. This contrasting result illustrates why a single conventional sample
size is not reliable here. The fixed-model simulation also does not establish
power for new models; it is a conditional planning example rather than a
guarantee. The `preliminary-analysis.json` file preserves an earlier coarse
grid; the final `analysis.json` includes the additional 4,096-block and iid
sensitivity calculations.

## Cost and constraints

Phase 6.14 measured 795.125 seconds including a reserved 120-second preflight,
or 0.3376 seconds of remaining wall time per starting game, on one thread. The
sum of measured segment times was 234.06 s for shared prefixes, 61.29 s for A
and 159.52 s for B; checkpoint I/O and other wall overhead are separate. CPU
time was not recorded, so wall time is not presented as measured CPU time.
The continuation records occupied 209,667,672 bytes, about 104,834 bytes per
starting game under the existing checkpoint retention approach.

| Grid scenario | Starting games / expected arrivals | Projected wall time | Projected saved records |
|---|---:|---:|---:|
| +2 pp, 80% crossing | 16,000 / 7,784 | 92.0 min | 1.56 GiB |
| +2 pp, 90% crossing | 32,000 / 15,568 | 182.0 min | 3.12 GiB |
| +3 pp, 80% crossing | 2,000 / 973 | 13.3 min | 0.20 GiB |
| +3 pp, 90% crossing | 4,000 / 1,946 | 24.5 min | 0.39 GiB |

At 16,000 games, scaling the recorded segment times separately gives about
31.2 minutes for the common prefix, 8.2 minutes for A and 21.3 minutes for B,
plus approximately 29.4 minutes of observed wall overhead and the reserved
2-minute preflight. These are extrapolated wall components, not CPU accounting.
With one active computation thread, roughly 92 minutes is a conservative
single-core CPU-time ceiling for that projection; actual CPU time may be lower
because file I/O and waits consume wall time.

Pure linear extrapolation gives ~20,970 games under two hours, or ~20,480
under a 2 GiB record cap; the latter is about 4,096 common seeds and 9,964
expected arrivals. This uses virtually the full time and storage budgets and
provides no useful margin for hardware variation, fsync, verification or
restart. At that grid point, the assumed +2-point simulation has 85.52% power;
the assumed +1-point scenario has only 0.34%. These are not forecasts of
achievable power under unknown true effects.

In the observed paired run, B's segment time exceeded A's by 98.23 s for 973
checkpoints and yielded 10 net extra observed 8192 successes, or about 9.82 s
of differential measured segment time per net success. This is a descriptive
ratio of a small, uncertain sample, not a guaranteed incremental cost or a
complete CPU/I/O accounting. Resume requires preserving and auditing the
write-once data/commit pairs; a partial record needs manual investigation, so
larger experiments also increase storage and recovery overhead. Phase 6.14
retained 11,484 data files and 11,484 commit files; resuming and auditing a
larger study entails checking these records in addition to simulation time.

## Validation

The old game and search code, existing checkpoints and models were read only.
The Phase 6.14 integrity verifier replayed the saved actions and checked all
973 arrival states, event order and frozen model/source hashes; it generated no
new games. The historical model/log and Phase 6.12 verifiers also passed. Final
validation passed: 522 pytest tests, ruff and the wheel build. No push was made.
