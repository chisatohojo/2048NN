# Phase 6.7: student failure diagnosis and DAgger study

This is an exploratory development study, not a new independent final evaluation.
The registered design and hashes were committed at `30be658` before the run,
with a clean worktree. See the [plan](phase67-preregistration.md),
[machine-readable plan](../configs/phase67-preregistration.json),
[analysis](../artifacts/phase67/analysis.json), and
[integrity verification](../artifacts/phase67/verification.json).

## Implementation audit and distribution

The saved audit covers 128 distinct teacher positions from the original training
data: move direction, legal mask, afterstate, reward and teacher label agree.
The student fitted these positions to 100% accuracy; on them PyTorch and Numba
selected the same actions, with maximum logit error 9.54e-6. This memorization
check does not establish generalization. Teacher Q values and classification
logits have different units; comparing their absolute scales is inappropriate.
No fatal implementation mismatch was found. Checkpoint restore and interrupted
epoch resume are covered by regression tests.

On 100 previously saved teacher validation games, U and C agreed with the
teacher on 23.11% and 56.85% of 236,263 visited positions respectively. Their
mean teacher-Q regret was 2,015.2 and 130.6. On 25 new self-play diagnostic
games per condition, U and C agreed on 21.61% and 46.82% of positions, with
mean regrets 2,294.7 and 467.5, and mean scores 1,913 and 3,023. In C's final
20 moves before actual game-over, average regret was about 1,541 across 500
positions; the teacher-visited validation set's corresponding figure was about
325 across 2,000 positions. These are different visited-state populations,
not matched causal effects. Analysis records distributions by move number,
maximum rank, empty cells, legal-move count, and final 20 moves. The original
teacher validation data contained no 8192-or-higher positions.

Together the results show that original training learned something relative to
initialization and that performance and state distributions are consistent with
distribution shift and compounding action errors. They do not isolate these
from training budget, architecture or other generalization limitations. A Q gap
of 1,024 is a descriptive threshold, not proof that a decision is fatal.

## Fixed experiment

Starting from each of the five Phase 6.6 students, two rounds each collected
20 games under the student's actual behavior. A fixed two-step teacher labeled
each visited board without intervening. Per round, 20,000 original and 20,000
accumulated student positions were sampled with replacement; continued Adam at
0.001 ran for two epochs, 80 updates. Epoch checkpoints, data hashes and event
IDs are retained in the Git-ignored run directory. Resume is tested for bitwise
weight equality after an interrupted epoch; an unresolved run reservation is
preserved and must be inspected before resuming.

Each condition used all five matched models and the same 200 new development
game seeds (1,000 games per condition), normal starts, 4,000-move cap and no
evaluation-time weight updates. A: one-step N-Tuple; B: two-step teacher;
C: original student; D: DAgger student; U: untrained student. Each recorded
trajectory was checked against the existing inference implementation.

| Condition | 2048 | 4096 | 8192 | Mean score | Teacher agreement | Mean Q regret | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 64.1% | 7.8% | 0/1,000 | 28,401 | 70.12% | 58.3 | 0.00473 |
| B | 95.1% | 45.5% | 12/1,000 | 49,008 | 100% | 0 | 0.07442 |
| C | 0/1,000 | 0/1,000 | 0/1,000 | 2,672 | 46.13% | 494.2 | 0.00417 |
| D | 0/1,000 | 0/1,000 | 0/1,000 | 2,960 | 48.68% | 397.5 | 0.00405 |
| U | 0/1,000 | 0/1,000 | 0/1,000 | 1,695 | 18.45% | 2,511.8 | 0.00412 |

Agreement and regret are pooled per move on each policy's own visited states;
populations and game lengths differ. All saved actions were legal. B had 12
truncations at 4,000 moves; the other conditions had none. Timings are whole
inference-game time divided by moves, including initial runtime overhead and
excluding additional teacher labeling. D's model files were 15,287-15,314 bytes.

The prespecified D-C 2048 difference was 0 points for every model. Both groups
had no successes, so the observed zero variance and the resulting degenerate
model t interval are not evidence of equality; the ordinary bootstrap cannot
estimate an informative difference interval. Across 200 independent game
seeds, no student model succeeded; under independent seed sampling, the
one-sided 95% upper bound for the probability that any of the fixed five models
succeeds on a seed is 1.49%. It does not quantify uncertainty across new models.
B-A was +31.0 points in 2048 reach, with Bonferroni-adjusted 95% model-level
paired t interval [+21.9, +40.1] and separate game-seed bootstrap interval
[+27.2, +35.1] points. The model and game intervals represent distinct sources
of uncertainty and are not a joint interval. The 8192 count is too small for a
strong claim. See the analysis file for all model-level results and intervals.

D-C mean score differences across the five matched models were -27, +208,
+348, +385 and +523. D's higher score, agreement and lower regret are
descriptive and did not yield a 2048 success. DAgger also uses additional data
and updates, so the effect of the collection method is not isolated from the
effect of data quantity. Further work should compare matched additional data
budgets and study state coverage and value-sensitive losses before asserting
that on-policy collection alone causes an improvement; any new tuning needs
fresh development seeds and a separately protected final evaluation.

## Integrity and resource use

All 5,460 unique events were present: 5,000 evaluation, 200 fixed-teacher
validation, 50 self-play diagnosis, 200 DAgger data and 10 training events.
The verifier checked 57,021 saved student moves and teacher labels, 85 prior
models, all 500 Phase 6.6 teacher-data files, the Phase 6.6 journal and all 10
Phase 6.5 evaluation logs. The study took 573.4 seconds on one CPU thread;
peak observed RSS was 445.1 MiB and run artifacts occupied about 22.4 MiB.
These observations remain within the registered bounds. Existing models and
results were not overwritten. pytest: 473 passed; ruff and wheel build passed.
The wheel includes the Phase 6.7 package and MIT license, with no run data.

Reproduce analysis and verify saved data without replaying evaluation games:

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_phase67
.\.venv\Scripts\python.exe -m scripts.analyze_phase67
```
