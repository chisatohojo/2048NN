# Phase 6.19: α=0.25 replication power gate

**Decision: HOLD; no new game evaluation was started.** The 5,000-game
candidate is likely feasible in time and storage, but its expected power for
the observed +0.8 percentage-point difference is inadequate under both an
optimistic independent-pair approximation and the fixed-five-model scenario
below. This conclusion is conditional on assumptions estimated from an
exploratory dataset; it is not a claim that the true treatment effect is zero
or that further evidence can never change the decision. There was no new
training, policy selection, model update or game seed.

## Saved matched results

The Phase 6.18 immutable checkpoint store was read and all data/commit hashes,
ordered IDs, source hashes, model hashes and 2,000 completed games were checked.
The 997 paired 4096 arrivals have the following 8192 outcomes; A is α=0 and
B is α=0.25 (named C in Phase 6.18):

| Model | Both | A only | B only | Neither | B−A, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 3 | 2 | 175 | −0.56 |
| 1 | 0 | 3 | 3 | 202 | 0.00 |
| 2 | 0 | 6 | 5 | 206 | −0.46 |
| 3 | 0 | 2 | 7 | 187 | +2.55 |
| 4 | 0 | 4 | 9 | 183 | +2.55 |
| Total | 0 | 18 | 26 | 953 | +0.80 pooled |

The model-level standard deviation of the five paired effects is 1.60 pp.
The exploratory unadjusted five-model 95% t interval is −1.17 to +2.80 pp;
the separate 400-common-seed cluster bootstrap 95% interval is −0.59 to
+2.14 pp. These are different uncertainty components, not a joint interval.
Phase 6.18 reported wider 98.33% intervals for its three comparisons; this
single-comparison planning summary does not replace that original result.

## Planned 5,000-game candidate and power

Extrapolating the observed 49.85% arrival rate gives approximately 2,493
4096 checkpoints and 4,985 paired branch games after 5,000 normal starts.
Using 2.5 times the measured **four-arm** Phase 6.18 cost, less repeated
preflight, as a conservative proxy gives about 2,199 seconds including a
120-second reservation and 1.05 GB of checkpoint records. The proposed two-arm
work may be cheaper. This is an extrapolation, not a guaranteed upper bound:
the actual future A/B runner, tail latency, storage and failure recovery were
not benchmarked. It does not measure CPU time. The prior evaluation's sampled
RSS was 255,680,512 bytes; other analysis-process memory is separate.

The fixed-five-model simulation resamples the 400 historical **common seed
clusters** (keeping their cross-model correlations) and applies independent
binary-cell conversions to represent the specified pooled true difference.
It retains the observed expected discordance (44/997) and largely preserves
the A success marginal. Since the both-success cell was empty, moving the
observed +0.8024 pp to exactly +0.8 pp uses a tiny 01→10 conversion; this
shifts A's marginal by approximately +0.0012 pp. For increases, the 10→11 and
00→01 conversions preserve A's marginal in expectation. The conversion
probabilities are shared but models' effects can shift differently because
their cell distributions differ. Each scenario uses 5,000 draws and a
two-sided 5% paired t test over **five** model rates; reported power counts
only positive significant results.

| Assumed B−A | Power at 1,000 shared seed blocks (5,000 starts) | Median model 95% interval, pp |
| --- | ---: | ---: |
| +0.8 pp | 0.92% | −1.41 to +3.02 |
| +1.0 pp | 2.86% | −1.18 to +3.18 |
| +2.0 pp | 42.44% | −0.12 to +4.14 |

These forecasts condition on the five empirically observed model profiles and
one particular conversion mechanism. They **do not** sample new trained
models, account for all uncertainty in the estimated profiles, or guarantee
the true power. In this scenario, model heterogeneity persists as more game
seeds are added, so estimated power at +0.8 and +1.0 pp actually declines at
larger grid sizes; this is not a universal law. Neither reaches 80% or 90% at
any tested grid point through 64,000 shared seed blocks. For +2.0 pp, 32,000
blocks first exceed 80% and 64,000 first exceed 90% on the tested grid: roughly
160,000 and 320,000 normal starts, respectively. These are coarse scenario
estimates, not minimum guaranteed sample sizes. A simulated 0/5,000 rejection
count means too few to resolve, not proven zero power.

As an optimistic reference, treating every arrival as an independent paired
observation and ignoring both shared-seed and trained-model variation gives:

| Assumed effect | 80% required arrivals | 90% required arrivals | Normal starts for 80% / 90% |
| --- | ---: | ---: | ---: |
| +0.8 pp | 5,410 | 7,242 | 10,853 / 14,528 |
| +1.0 pp | 3,462 | 4,634 | 6,945 / 9,296 |
| +2.0 pp | 864 | 1,156 | 1,734 / 2,319 |

These are large-sample paired normal approximations assuming fixed discordance
and a 49.85% arrival rate. At the candidate's 2,492.5 expected arrivals, the
independent approximation gives power about 47.7%, 66.2%, and 99.7% for the
three effects respectively, with a 95% half-width around 0.82 pp. It is not a
five-model power estimate. Its optimistic treatment of correlations and the
much lower fixed-model estimates show how strongly conclusions depend on the
uncertain data-generating assumptions. A success or failure in the candidate
sample would therefore be difficult to interpret, especially for +0.8 pp.

## Decision, limitations and next work

Do not start the 5,000-game replication under the present gate. α=0.25 stays
an unconfirmed exploratory candidate; retain the existing Stage 1 default and
do not search more α values. Five fixed models cannot establish generalization
to newly trained models regardless of the number of repeated game seeds. The
first power calculation's output is retained as `analysis.json`; its metadata
incorrectly said model effects shift uniformly. `analysis-v2.json` corrects
that description and adds interval forecasts; the numerical simulated counts
were not hidden or modified. Both are planning analyses, not evaluations.

The next research candidate is a diagnostic study of post-4096 board structure,
empty spaces, mergeability and survival risk while retaining the existing fast
two-ply Expectimax. First determine which measurements can be recovered from
saved evidence and which require independently designed future data. Any
subsequent intervention would require a separate, preregistered plan. No new
value function, training or evaluation is implemented in this phase.

## Reproduction and validation

With the Phase 6.18 ignored run records intact, reproduce the planning inputs
with `python -m scripts.analyze_phase619` and the independent reference with
`python -m scripts.forecast_phase619_iid`. These scripts use exclusively
created output paths; use a fresh output workspace to avoid overwriting saved
evidence. `artifacts/phase619/analysis-v2.json` stores the full grid, paired
cells, fixed simulation seed and uncertainty estimates. The simulation seed
is used solely for statistical resampling and is not a game seed.

After the interruption, `scripts.verify_phase619_pairs` independently checked
all 2,000 ordered records and the 997 arrival checkpoint identities, including
source model hashes, seed, board, score, achievement history and saved chance
and tie RNG states. The saved cell counts and the forecast formulas matched.
The preserved Phase 6.16R verifier output matched its original evidence.
Baseline validation passed 549 tests; final validation passed 551 tests, ruff,
and the wheel build. No new game, training or model modification was performed.
