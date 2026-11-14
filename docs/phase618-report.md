# Phase 6.18: frozen Stage 1 / Stage 2 value interpolation

## Design and integrity

This exploratory evaluation uses the five frozen Phase 6.16R model pairs,
400 new common game seeds per model, and no learning or weight updates. Before
actual first 4096 all conditions use Stage 1; after it, they use 0%, 10%,
25%, or 100% Stage 2. Intermediate tables are computed in float64 from the
stored float32 weights. Linearity of the N-Tuple value makes this equivalent,
up to floating-point rounding, to mixing the two afterstate values. The complete
two-ply tree uses the same selected table: hypothetical 4096 states never
switch the value function. Rewards, legal moves, chance probabilities and tie
handling are unchanged. The arena default remains unchanged.

The 10,000-board technical gate verified endpoint action values, legal masks
and node counts, interpolation arithmetic, and actual-board switching,
including 476 virtual-4096 examples. Twenty independent technical games
checked endpoint continuations and immutable source hashes. The technical gate
used separate seeds; its full record is `artifacts/phase618/gate.json`.
The [preregistration](phase618-preregistration.md) and source/model/seed hashes
were committed as `2222293` before evaluation. The fixed plan's SHA-256 was
`854293031bb1fe50fa5492a8482775cc9b94c0add8336120205ed626ed2d8721`.

All 2,000 initial games finished; 1,899 reached 2048 and 997 reached 4096.
Each arrival was saved once and all four continuations used its saved board,
score, action history, achievement flag and RNG streams. All 3,988 branches
ended naturally; none hit the 12,000-move limit. Branching policies can consume
the same uniforms on different boards, so their subsequent spawned locations
need not coincide.

## Results

| Stage 2 α | 8192 after 4096 | 8192 from start | 16384 | Mean post-4096 survival | Mean final score, arrivals |
| --- | ---: | ---: | ---: | ---: | ---: |
| A: 0 | 18/997 (1.81%) | 18/2,000 (0.90%) | 0 | 1,159 | 67,445 |
| B: 0.10 | 20/997 (2.01%) | 20/2,000 (1.00%) | 0 | 1,140 | 67,081 |
| C: 0.25 | 26/997 (2.61%) | 26/2,000 (1.30%) | 0 | 1,197 | 68,395 |
| D: 1 | 10/997 (1.00%) | 10/2,000 (0.50%) | 0 | 974 | 63,605 |

The shared-prefix 2048 and 4096 rates are 94.95% and 49.85% in all four
conditions. Scores in the table are conditioned on reaching 4096; they should
not be mistaken for the average over all normal-start games. The respective
normal-start average scores, including games that never reached 4096, were
50,486, 50,304, 50,960 and 48,572. These were calculated separately from
the completed saved records by `scripts.summarize_phase618_scores`.

| Comparison | Pooled B−A-type difference, pp | Five-model interval, pp | Common-seed interval, pp |
| --- | ---: | ---: | ---: |
| B−A | +0.20 | −1.34 to +1.71 | −1.21 to +1.61 |
| C−A | +0.80 | −2.01 to +3.65 | −0.89 to +2.42 |
| D−A | −0.80 | −3.26 to +1.73 | −2.05 to +0.48 |

Intervals are separate 98.33% intervals after the preregistered Bonferroni
correction for three comparisons: paired Student-t over five trained models
and a 5,000-draw bootstrap over the 400 shared game seeds. The model interval
is centered on the unweighted mean of five model-specific rates; the point
estimate shown is pooled, so their centers need not be identical. These do not
represent a joint uncertainty interval. Every adjusted interval includes zero;
the small 8192 success counts and five models do not justify a confirmed
improvement or a claim about unseen models. Positive C is an exploratory
candidate, not a model selected or independently confirmed by this experiment.

## Values, actions and cost

At the same 997 arrival boards, mean afterstate values over all legal actions
were 13,868, 13,853, 13,831 and 13,720 for A/B/C/D. The corresponding mean
best–second two-ply gaps were 795, 784, 769 and 729. First actions differed
from A on 0/997, 13/997 (1.30%), 40/997 (4.01%) and 240/997 (24.07%).

On the **same 1,155,542 A-visited post-4096 boards**, changes relative to A
were 0%, 1.94%, 5.09% and 23.91%. These are board-level descriptive rates,
not independent game samples or comparisons of B/C/D's own visited-state
distributions. Changed-board empty-cell histograms and per-model paired
effects are retained in `artifacts/phase618/analysis.json`.

| Condition | Branch segment time per move | Arrival decision mean / p95 |
| --- | ---: | ---: |
| A | 0.0528 ms | 0.153 / 0.191 ms |
| B | 0.0532 ms | 0.167 / 0.198 ms |
| C | 0.0531 ms | 0.146 / 0.203 ms |
| D | 0.0503 ms | 0.143 / 0.194 ms |

Segment times include transition overhead and different visited boards. The
arrival measurements include Python dispatch and are on shared arrival boards;
they are not percentiles of all real-game moves. The first call may include
compilation/cache loading. No speed improvement is inferred from these figures.
The technical gate's conservative 2,000-game estimate was 987 seconds. The
evaluation checkpoint clock finished at 951.61 seconds including a 120-second
preflight reservation; it conservatively carries downtime across restarts.
Separate recorded-action analysis took 484.38 seconds. Evaluation's maximum
sampled process RSS was 255,680,512 bytes; an external analysis sample was
approximately 544 MB, not a measured process peak. New evaluation records
occupied approximately 419 MB. Both are below the registered limits.

## Reproduction, verification and limits

The original registered analyzer initially failed because this dedicated venv
does not contain SciPy. No evaluation source or game result was changed.
`scripts.analyze_phase618_portable` supplies the existing independently used
closed-form df=4 Student-t quantile implementation from Phase 6.8 to the
unchanged analyzer; the 98.33% formula and bootstrap are unchanged. This
post-evaluation compatibility wrapper is explicitly separate from the
preregistered source. Summaries are derived from saved events; completed games
were not rerun as evaluation. Original models and Phase 6.16R records passed
their preserved verifier and event-hash comparison. New append-only records
and recorded actions were checked independently by `scripts.verify_phase618`:
2,000 games, 3,988 branches and 8,171,054 recorded moves matched their frozen
policies, scores, final boards and node counts. This separate replay took
475.09 seconds and ended at a sampled RSS of 287,739,904 bytes.

To reproduce, retain the ignored `runs/phase618-main` records and execute
`.venv\Scripts\python.exe -m scripts.analyze_phase618_portable` from a fresh
output workspace. The analyzer creates its result exclusively and will not
overwrite existing evidence. Large game logs remain ignored. This is a
development result, not an independent final evaluation. Keep the existing
Stage 1 policy as default; hold a blend decision pending separately registered
independent evidence. Do not expand the ratio search or training budget on the
basis of these exploratory results.

Baseline validation passed 545 pytest tests, ruff and the wheel build. Final
validation passed 549 pytest tests, ruff and the wheel build. Prior source and
model hashes and the Phase 6.16R canonical evaluation digest matched their
preserved records. No remote push was performed.
