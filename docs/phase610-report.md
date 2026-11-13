# Phase 6.10: bounded residual policy

This is an exploratory development evaluation, not a new final evaluation.
The bounded residual improved 2048 reach relative to the matched unbounded
student, but remained below the original one-step policy. The default arena
model is unchanged. The recommended next direction is to pause this residual
distillation line and study efficiency or selective depth for the independently
evaluated two-step Expectimax, under a separately registered design.

## Design and integrity

The [plan](phase610-preregistration.md), data hashes, and model hashes were
committed before their following stages at `511afb3`, `9972727`, and `346891b`
respectively; each stage started with a clean worktree. Five frozen Phase 6.3
A teachers generated new, disjoint game-seed ranges. Each training dataset had
10,000 teacher-visited and 10,000 one-step-visited positions; each separate
validation dataset had 1,000 of each. A and B used the same sampled positions,
teacher labels, initial weights, shuffle, learning rate, CE, regularization,
and 160 updates. Only the residual transform differed: A adds `z=1024*network`
and B adds `100*tanh(z/100)`. Both regularize the squared effective correction
on the same normalized scale.

Zero residual exactly reproduced one-step values and game trajectories. Bound,
legal masks and tie handling were tested. The [verification](../artifacts/phase610/verification.json)
rechecked 110,000 train and validation positions: B never exceeded 100 points,
and on all 62,501 positions with at least two legal moves and a unique base
margin greater than 200, it preserved the base action. The initial verification
record counted 88 extra one-legal-move positions in that margin total; it is
preserved as `verification-initial.json` and the corrected count is above.
On 2,000 held-out model/position checks, PyTorch and CPU inference chose the
same actions; maximum correction difference was 0.000184 points. An interrupted
epoch checkpoint test reproduced uninterrupted final weights exactly.

The first synthetic smoke test included a terminal board and correctly stopped
on its missing legal action. The preserved smoke record documents this; a
separate legal-board smoke test then passed. No study data was overwritten.

## Decision diagnosis

On the same 10,000 new validation positions, teacher-Q regret is
`max_legal_teacher_Q - teacher_Q(chosen)`. A/B/E all use the same teacher,
state and saved tie draws. Percentages below are per position, pooled across
the fixed five models; positions in the same game are correlated.

| Condition | CE | Teacher agreement | Mean teacher regret | Changed from E | Regret worsened | Regret improved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E: one-step | 0.8057 | 69.46% | 58.91 | 0 | 0 | 0 |
| A: unbounded | 0.7860 | 63.12% | 77.76 | 26.03% | 16.64% | 9.38% |
| B: bounded | 0.7941 | 67.17% | 64.03 | 16.31% | 9.52% | 6.79% |

Mean absolute effective correction was 273.0 points for A and 97.9 for B;
B's maximum observed absolute correction was below 100. Comparing the trained
A and B policies, 977 positions (9.77% of all positions) changed under A but
were preserved under B. Separately, applying and removing the bound to the
*same B weights* shows that 1,540 positions (15.40% of all, or 48.56% of
3,171 raw-B changes) would change without the transform but retained E's
action with it. This frozen-weight counterfactual is distinct from the
comparison of independently trained A and B. B still made more regret-worsening
than regret-improving changes relative to E. Training-set diagnostics and
per-model records are saved in the analysis and ignored run files.

## Common-seed game evaluation

Each condition used five matched models and 200 common new development game
seeds per model, for 1,000 games per condition. Play continues after 2048 and
uses a 4,000-move cap. Sharing seed draws does not make trajectories identical
when policies choose different actions. E and F trajectories were checked
against the existing one-step and two-step implementations.

| Condition | 2048 | 4096 | 8192 | Mean score | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: unbounded | 43.4% | 2.7% | 0/1,000 | 21,598 | 0.00604 |
| B: bounded | 57.3% | 4.4% | 0/1,000 | 25,534 | 0.00607 |
| E: original one-step | 65.2% | 8.3% | 0/1,000 | 28,559 | 0.00488 |
| F: two-step teacher | 94.8% | 47.7% | 8/1,000 | 49,510 | 0.07618 |

F had nine truncations; A/B/E had none. Times exclude the subsequent separate
teacher labeling pass and include runtime overhead. F is a reference, not a
claim that its policy is a true optimal upper bound. The 8192 count is small.
The ten residual-model files are 14,935-14,999 bytes each.
No success among any of the fixed five models on 200 common seeds gives a
one-sided 95% upper bound of 1.49% for the probability that at least one of
those five succeeds on an independently sampled seed; it is not a confidence
interval over new trained models.

The preregistered four primary comparisons use Bonferroni-adjusted 95% paired
t intervals across five models:

| Contrast | 2048 difference [model interval] | 4096 difference [model interval] |
| --- | ---: | ---: |
| B-A | +13.9 [+0.68, +27.12] points | +1.7 [-1.08, +4.48] points |
| B-E | -7.9 [-15.69, -0.11] points | -3.9 [-8.84, +1.04] points |

The B-A 2048 interval supports improvement in this small model sample; B-E
does not support preservation of the original 2048 rate. Both 4096 model
intervals include zero. Five models leave considerable uncertainty, and the
2048 interval endpoints are close to zero. B exceeded A and fell below E for
2048 reach in each of the five matched models. The separate paired game-seed
bootstrap intervals are in [analysis.json](../artifacts/phase610/analysis.json);
they do not include model-sampling uncertainty and are not joint intervals.
In particular, a game-seed interval excluding zero while its model interval
includes zero is not sufficient to claim generalization to new models.

## Checks and limitations

The collected and trained files, 250 game records, 10 frozen students,
4,000 evaluation IDs and common seed mapping were verified; no duplicate
evaluation event was found. The old Phase 6.9 verifier checked its stored
models and checkpoints, and the Phase 6.7 verifier checked 85 earlier model
hashes and Phase 6.5/6.6 logs. The old Phase 6.8 verifier refuses the current
`pyproject.toml` hash because Phase 6.10 intentionally adds its package;
the Phase 6.10 verifier separately checks all other registered Phase 6.8 source
hashes and verifies that the packaging diff is exactly that addition.

The recorded collection, training and evaluation time was 952.0 seconds;
peak sampled RSS was 369.2 MiB, and run artifacts occupied 26.1 MiB. Sampling
does not guarantee measurement of a transient process peak. Model files and
large logs remain Git-ignored. The initial synthetic terminal-board failure
and initial verification count are retained rather than hidden.

Final validation: 483 pytest tests passed, ruff passed, and the wheel built
successfully. The wheel contains the Phase 6.10 package and original 2048 MIT
license, with no saved models or run logs.

Reproduce aggregate results and verification without replaying games:

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase610
.\.venv\Scripts\python.exe -m scripts.verify_phase610
```
