# Phase 6.8: N-Tuple residual distillation

This is an exploratory development comparison, not a final evaluation. All
four residual models underperformed the existing one-step policy on both 2048
and 4096 reach in this experiment. None is promoted to the arena default.

## Registration and quality gates

The [plan](phase68-preregistration.md), sources and seed ranges were committed
at `38799c6`, the [data hashes](../artifacts/phase68/data-manifest.json) at
`18e5641`, and the [20 trained model hashes](../artifacts/phase68/trained-manifest.json)
at `9a93f39`, each before the corresponding following stage and with a clean
worktree. Prior final and Phase 6.5-6.7 evaluation seeds were excluded.

The last neural-network layer starts at zero, so `Q_student = Q_1step +
1024*delta` exactly matches the existing one-step values and randomized tie
handling initially. The [gate](../artifacts/phase68/gate.json) checked 10,000
positions, five games, save/reload, and 128 distinct positions overfitted at
100%. After training, 4,000 fixed validation positions had zero action
mismatches between PyTorch and Numba, with maximum normalized residual
difference 1.79e-7. The base N-Tuple and teacher remain frozen.

Per model, T contains 20,000 sampled teacher-play positions; M contains 10,000
teacher and 10,000 fixed one-step positions. Each dataset received 20,000
two-step teacher labels, with four epochs, batch 512 and 160 updates per
condition. CE and GAP use the same data for the same distribution. GAP divides
the best-vs-second-best teacher Q gap by the training-set median positive gap,
clips the ratio to [0.25, 4], then normalizes to mean one. The legal-action
residual penalty is 0.001. The validation set has 1,000 teacher and 1,000
one-step positions from separate games per model. M is a fixed-policy mixture,
not iterative DAgger.

## Results

All six conditions used the same 200 new game seeds per model, 1,000 games per
condition, with a 4,000-move cap. A: T+CE; B: M+CE; C: T+GAP; D: M+GAP;
E: unchanged one-step; F: two-step teacher. Fixed-state agreement and Q regret
use the same held-out 2,000 positions per model for every condition.

| Condition | 2048 | 4096 | 8192 | Mean score | Fixed-state agreement | Fixed-state Q regret | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 46.3% | 2.5% | 0/1,000 | 22,400 | 64.34% | 73.2 | 0.00558 |
| B | 48.2% | 2.5% | 0/1,000 | 22,715 | 64.59% | 72.1 | 0.00557 |
| C | 39.9% | 1.6% | 0/1,000 | 20,524 | 62.88% | 79.5 | 0.00558 |
| D | 41.2% | 2.0% | 0/1,000 | 20,703 | 62.85% | 79.8 | 0.00558 |
| E | 65.7% | 8.4% | 0/1,000 | 28,216 | 70.56% | 53.2 | 0.00451 |
| F | 95.1% | 48.2% | 8/1,000 | 49,995 | 100% | 0 | 0.07069 |

All four residual conditions had lower 2048 reach than E on every one of the
five matched models. The residuals also had lower teacher agreement and higher
teacher-Q regret than E on the *same* validation positions, so the degradation
is visible without comparing different policy-visited state distributions.
This does not determine whether the cause is optimization, loss scaling,
regularization, architecture, training data, or another interaction.
Per-visited-state metrics and per-model values are retained in the
[analysis](../artifacts/phase68/analysis.json). The 8192 count for F is small;
for each zero-success condition, no success across all five models on 200
shared seeds gives a 1.49% one-sided 95% upper bound on the probability that
any of these fixed five models succeeds on a fresh independently sampled seed.
This is not an interval across new trained models.

The following are paired reach differences in percentage points, with
Bonferroni-adjusted 95% t intervals based on five independent models. Four
contrasts times two primary tile thresholds give eight comparisons.

| Contrast | 2048 difference [model interval] | 4096 difference [model interval] |
| --- | ---: | ---: |
| B-A: mixed vs teacher, CE | +1.9 [-12.0, +15.8] | 0.0 [-4.3, +4.3] |
| D-C: mixed vs teacher, GAP | +1.3 [-6.1, +8.7] | +0.4 [-2.1, +3.0] |
| C-A: GAP vs CE, teacher | -6.4 [-13.0, +0.2] | -0.9 [-4.4, +2.6] |
| D-B: GAP vs CE, mixed | -7.0 [-22.4, +8.4] | -0.5 [-4.7, +3.7] |

These model intervals do not establish a reliable distribution or loss effect.
Game-seed bootstrap intervals are saved separately in the analysis; they
condition on the five models and must not be treated as joint model-and-game
uncertainty. In particular, some game-seed intervals exclude zero even though
the corresponding model intervals do not, so game-level precision alone does
not establish generalization across training models.

F had 10 truncations; A-E had none. Timings measure game inference per move
and exclude subsequent teacher labeling. Residual checkpoints were roughly
15 KB each. All 6,000 game records were checked and no invalid action was
observed. The sampled peak RSS was 335.6 MiB, recorded preparation plus study
time 1,040.4 seconds, and run data approximately 41.1 MiB.

## Analysis portability and preservation

The preregistered analysis imports SciPy, which was absent in the project
venv. No evaluation or statistical condition was changed. The separate
`scripts.analyze_phase68_portable` supplies the exact closed-form df=4 Student-t
CDF and inverts it for the registered quantile; a regression test checks a
known t quantile. The preregistered analysis source remains byte-identical.
Evaluation was not rerun. Full events and trained models remain Git-ignored;
the [verification record](../artifacts/phase68/verification.json) checks data,
model hashes, legal teacher labels, and 6,000 event identities. The previous
Phase 6.7 verifier confirmed 85 historic model hashes, the Phase 6.5 logs and
all 500 Phase 6.6 data files and journal.

Final checks: 478 pytest tests passed; ruff and wheel build passed. The wheel
contains the Phase 6.8 package and original 2048 MIT license, without model or
run-log files.

The next study should first diagnose why the fixed-state teacher loss got
worse, including in-sample versus held-out error and residual magnitude, under
a separately registered design. The present result does not justify promoting
a residual model or changing the arena default. Any hyperparameter exploration
requires fresh development seeds and a separately protected final evaluation.

Recompute the saved analysis and verification without replaying games:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_phase68
.\.venv\Scripts\python.exe -m scripts.analyze_phase68_portable
```
