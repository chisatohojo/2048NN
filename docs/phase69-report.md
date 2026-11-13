# Phase 6.9: frozen residual-distillation diagnosis

This is an offline diagnosis of saved Phase 6.8 data and frozen models. No
new model training, weight updates, game evaluation or evaluation seeds were
used. The observations identify a local decision-quality failure; they do not
prove how much each error caused the earlier game-performance loss.

## Metric and sample audit

For legal actions, teacher Q regret is `max_a Q_teacher(s,a) -
Q_teacher(s,selected)`, with a zero clamp against numerical roundoff. The
teacher's two-move Expectimax maximizes expected return, accounting for uniform
empty-cell spawn locations, 90% 2s and 10% 4s. It includes merge rewards and
the 4096 inference bonus for the first 2048, and propagates the paid flag.
`goal=0` means 2048 does not stop play; a state without legal moves has zero
future value. The lookahead has no input for remaining steps before a 4,000
move evaluation cap. Original tie-breaking uses the saved tie draw to choose
among exactly equal maxima. Agreement therefore refers to the particular
teacher tie choice; an alternative equally good choice can disagree while
having zero regret. CE, GAP-weighted CE, and Q regret are different metrics.
The original fixed-state agreement and regret totals reproduced exactly.

For every model and condition, this analysis covers its actual 20,000 training
positions and 2,000 fixed diagnosis positions. The additional held-out set has
230,637 position rows across five models, drawn from saved Phase 6.6 teacher
validation games after excluding board-plus-achievement states seen in Phase
6.8 training or fixed diagnosis for the corresponding model. Those games were
used in earlier phases and overlap the fixed set by game, so held-out rows are
not an independent new-game sample. A board may recur across trajectories;
position counts are not independent training experiments. Original step
indices were reconstructed from saved source games and sampling RNG, and the
sampled boards and paid flags were checked byte-for-byte.

Detailed per-position boards, legal masks, teacher Q, base Q, residuals,
before/after ranks and alpha-selected actions are in 60 ignored files under
`runs/phase69-analysis/`. [Stratified analysis](../artifacts/phase69/analysis.json)
contains counts for tile, empty cells, legal actions, teacher Q gap, residual
magnitude and game step. [Representative examples](../artifacts/phase69/examples.json)
include boards and values; each example is nearest the median absolute regret
change among improved or worsened positions in that group, not an extreme.

## Judgment changes and regret

On the shared 10,000 fixed positions, the categories are relative to the
saved teacher tie choice. A: base correct, residual wrong; B: base wrong,
residual correct; C: both wrong; D: both correct.

| Phase 6.8 condition | A | B | C | D | Base regret | Residual regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: teacher/CE | 14.76% | 8.54% | 20.90% | 55.80% | 53.18 | 73.19 |
| B: mixed/CE | 14.33% | 8.36% | 21.08% | 56.23% | 53.18 | 72.09 |
| C: teacher/GAP | 16.81% | 9.13% | 20.31% | 53.75% | 53.18 | 79.54 |
| D: mixed/GAP | 16.72% | 9.01% | 20.43% | 53.84% | 53.18 | 79.84 |

For A, regret improved on 9.49% of fixed positions, worsened on 16.59%, and
was unchanged on 73.92%. When improved, mean improvement was 138.7; when
worsened, mean deterioration was 199.9. B/C/D also had more frequent and
larger average deteriorations. Every model in all four conditions had higher
mean regret than its own base on the fixed positions.

This pattern is already present on training positions: A changes mean regret
53.45 to 68.96, and D changes 55.55 to 79.84. On held-out teacher positions,
the common base is 53.30; A/B/C/D are 68.65/67.97/75.98/76.05. Thus the
observed issue is not solely training performance that fails to generalize.
For A, fixed-position deterioration occurred at every reported maximum-tile
level: 904 positions at <=128, 770 at 256, 1,497 at 512, 2,525 at 1024, and
4,304 at >=2048. Small strata, such as the 3 positions with 14 empty cells,
should not be used for claims.

## Loss and residual scales

The training objective uses `(Q_1step + residual)/1024` as masked CE logits.
On A training positions, unweighted CE improved from 0.7851 at zero residual
to 0.7637, while mean teacher regret worsened from 53.45 to 68.96. On the fixed
positions, CE improved from 0.7981 to 0.7754 while regret worsened from 53.18
to 73.19. GAP conditions use a different weighted CE and cannot be directly
compared by their logged loss magnitudes. Their saved epoch losses decreased,
but their teacher regret also worsened on the training positions. The stored
loss includes the 0.001 squared normalized-residual penalty; a full-dataset
recalculation puts the penalty near 0.000044 for A and 0.000122 for D, versus
CE around 0.76-0.78. This is descriptive, not a causal test of a coefficient.

Across the fixed positions, the median base action margin was 249.66 Q units.
Median residual *action spread* (maximum minus minimum among legal actions)
was 479.39, 547.74, 681.48 and 811.36 for A/B/C/D. Comparing spread avoids
mistaking an action-independent common offset for a meaningful correction.
For example, training base-Q medians by model were roughly 14,526-16,465
and teacher-Q medians 15,636-17,961 in A; absolute Q levels are less useful
than action differences. Training teacher action counts for A/C were
28,499/25,213/19,921/26,367 for up/right/down/left. GAP-weight quantiles,
per-condition class counts, Q/logit distributions, and per-epoch L2 parameter
changes are saved in the detailed analysis. Gradient norms were not logged;
checkpoint-to-checkpoint parameter changes are not gradient norms.

## Frozen alpha intervention

On the same fixed positions, only residual output is multiplied by alpha;
weights remain unchanged. Mean teacher-Q regret is:

| Alpha | A | B | C | D |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 53.18 | 53.18 | 53.18 | 53.18 |
| 0.1 | 52.80 | 53.14 | 53.47 | 53.38 |
| 0.25 | 55.76 | 55.49 | 57.76 | 57.88 |
| 0.5 | 62.37 | 61.13 | 66.12 | 66.78 |
| 1 | 73.19 | 72.09 | 79.54 | 79.84 |

For A, action changes increase from 4.46% at 0.1 to 26.08% at 1. At 0.1,
the sign of the regret change varies among the five models. These are
diagnostic counterfactuals on previously used positions, not an alpha
selection or evidence of 2048/4096 game performance at a different alpha.

## Hypotheses and next step

- H1, excessive effective residual scale: supported as a contributor on
  these fixed positions by action spread, reversed decisions, and the alpha
  intervention; no unique numerical threshold or game-level causal effect is established.
- H2, objective not aligned with teacher decision quality: supported in this
  run because CE falls while teacher regret rises even on training data. This
  does not prove that the architecture cannot learn a better policy.
- H3, improvement on training but deterioration only on held-out positions:
  not supported by the observed training results. This does not rule out other
  generalization gaps; held-out boards come from previously used games.
- H4, a few catastrophic mistakes explain the game-performance loss:
  undetermined. For A the worst 1% of all fixed positions account for 28.1%
  of positive regret increase, while regret worsens on 16.59% of positions.
  Fixed-state regret cannot establish game-level causal importance.
- H5, insufficient preservation of good one-step decisions: supported
  descriptively by A-to-wrong exceeding wrong-to-correct, and the absence of a
  hard preservation guarantee. Whether a particular constraint helps remains
  untested.

Recommended next phase: preregister one small, matched-budget comparison that
changes only a residual-preservation constraint or only a regret-sensitive
objective, using newly reserved development data and no automatic promotion.
Keep the independent final evaluation protected. This phase selects neither an
alpha nor a new default policy.

## Integrity and reproduction

The original 20 residual models, 15 datasets, 200 saved one-step game files,
and the Phase 6.8 evaluation journal match their registered hashes. The Phase
6.7 verifier also checked 85 earlier model hashes and prior logs. Eighty
individual epoch checkpoint hashes were recorded now; no pre-Phase-6.9 hash
was available for an independent before/after comparison. A second offline
run reproduced all 60 detailed arrays and the aggregate bit-for-bit. All 480
pytest tests, ruff and wheel build passed.

The original output directories are protected from overwrite. To repeat the
analysis into fresh ignored paths, then regenerate summaries:

```powershell
$env:PHASE69_OUTPUT_DIR='runs/phase69-new'
$env:PHASE69_ANALYSIS_PATH='runs/phase69-new-report.json'
.\.venv\Scripts\python.exe -m scripts.analyze_phase69
Remove-Item Env:PHASE69_OUTPUT_DIR, Env:PHASE69_ANALYSIS_PATH
.\.venv\Scripts\python.exe -m scripts.summarize_phase69
.\.venv\Scripts\python.exe -m scripts.extract_phase69_examples
.\.venv\Scripts\python.exe -m scripts.tail_phase69
.\.venv\Scripts\python.exe -m scripts.verify_phase69
```
