# Phase 6.17: Stage 2 performance diagnosis

This is a read-only analysis of the Phase 6.16R exploratory experiment, not
new training, model selection, or a new game evaluation. The 982 paired
4096-arrival checkpoints and their recorded actions were retained. Replaying
those actions checks observed trajectories; alternative policy choices are
calculated on those same recorded boards but are never executed. Outcome and
extreme-case selection is retrospective. In particular, common seeds do not
ensure identical spawned positions after actions diverge.

## Paired outcomes and survival

| Model | Both 8192 | A only | B only | Neither | B−A |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 3 | 1 | 175 | −1.12 pp |
| 1 | 0 | 5 | 1 | 201 | −1.93 pp |
| 2 | 0 | 4 | 1 | 175 | −1.67 pp |
| 3 | 0 | 1 | 1 | 191 | 0.00 pp |
| 4 | 0 | 6 | 2 | 215 | −1.79 pp |
| Total | 0 | 19 | 6 | 957 | −1.32 pp |

A means the frozen Stage 1 model and B means the learned Stage 2 model. The
previous model-level paired 95% t interval is −2.28 to −0.32 percentage
points; the separately calculated common-game-seed bootstrap interval is
−2.39 to −0.32 points. These are exploratory uncertainty summaries, not
independent confirmations or guarantees for unseen trained models. Five
models and 25 discordant successes limit interpretation.

Across all 982 pairs, mean post-4096 survival was 1,175 moves for A and 970
for B; mean final scores were 67,824 and 63,467. In the 957 both-failure
pairs, both ended with maximum tile 4096 and survived an average of 1,137
and 958 moves. The 25 successes ended at 8192. All 982 A and 982 B branches
ended naturally, with no operation-limit truncations.

In the 19 A-only cases, mean survival after 4096 was 3,065 moves in A and 983
in B; mean final score was 120,614 versus 63,454, and final maximum tile was
8192 versus 4096 in all 19. All first diverged within 12 moves after 4096
(median 3); the divergence boards had 4–9 empty cells. Among the six B-only
cases, mean survival was 1,225 versus 2,844 moves. These outcome-selected
subgroups cannot prove that an individual divergence caused the outcome.
The per-case boards, action values and observed subsequent states are in
`artifacts/phase617/a-only-cases.json`; they are examples, not independent
tests. In total, 978 pairs eventually diverged in recorded action.

## Values and decisions on shared boards

At the 982 common evaluation arrival boards the frozen and learned policies
chose different actions on 222 (22.61%). On all 1,153,372 boards visited by A,
the two models were evaluated on each same board: 277,566 choices differed
(24.07%); on B's 952,301 visited boards, 224,907 differed (23.62%). The latter
is the previously reported B-visited figure, not a balanced measure of game
quality. In the last up to 100 recorded moves per game these rates were
18.02% and 18.30%, respectively. Boards and moves within a game are correlated.

| Same-board measurements | A-visited | B-visited |
| --- | ---: | ---: |
| Mean Stage 1 afterstate value over legal actions | 11,909 | 12,366 |
| Mean Stage 2 afterstate value over legal actions | 11,184 | 11,713 |
| Mean absolute value difference | 1,377 | 1,289 |
| Mean Stage 1 / Stage 2 two-ply best–second gap | 523 / 430 | 619 / 496 |
| Stage 1 Q advantage over Stage 2's chosen action | 39.7 | 43.7 |

The last row uses Stage 1's own search values and necessarily favors its own
choice; it is not independent evidence that the Stage 1 move was better. The
two sets of visited boards have different distributions and their averages
must not be interpreted as a controlled comparison between policies.

At the shared evaluation arrival boards, mean two-ply Q across 3,585 legal
actions was 16,980 for Stage 1 and 15,303 for Stage 2. The mean afterstate
values were 13,942 and 13,765, respectively. The evaluation-arrival best–second
gap medians were 512 and 523. On 738 nonterminal saved training-arrival boards,
the **final frozen** weights disagreed on 176 (23.85%); this retrospective
measurement is not the evolving online training policy and does not establish
that full training and evaluation distributions matched. Mean arrival empty
counts were approximately 6.59 for training sources and 6.54 for evaluation.

The most extreme observed A-trajectory legal afterstate changed from 8,147 to
18,043, an absolute change of 9,896. This is a selected extreme, not a typical
error. Recorded values and stored weights were finite; no NaN/Inf or numerical
divergence was found. V2 distinguishes ranks 12, 13 and 14 (4096, 8192 and
16384); only rank 15 and above share the saturated bucket. We do not infer
numerical saturation from a large value change.

Per model, 23,624–25,688 weight addresses whose maximum tuple rank is 12
changed, and 805–2,083 with maximum rank 13 changed. No rank-14 or rank-15
address changed. Training recorded 5,869,727 rank-12 and 64,967 rank-13
active tuple occurrences, and none at rank 14 or above; these are tuple
occurrences, not independent states. Fourteen training branches reached 8192.
Exact per-index float64 differences of the saved float32 weights are retained
under ignored `runs/phase617-weight-deltas/`, with hashes and the largest
differences in `artifacts/phase617/weight-index-summary.json`.

## TD and asset audit

The actual next legal action is chosen using the two-ply policy before the
current update, cached, and then executed. For the previous afterstate, the
nonterminal target is the selected next action's merge reward plus applicable
first-2048 reward plus its afterstate value, with discount 1. It is not the
two-ply search Q itself. The terminal bootstrap is zero; truncation preserves
the pending bootstrap. The update allocates the TD error at learning rate
0.1/17 across the active 17 tuple features. A first-2048 bonus is conditioned
on the saved achievement flag. Phase 6.16R starts its Stage 2 branches after
4096 with that flag already set; the saved branch records show no repeated
2048 bonus. Game score and learning reward remain separate. Stage 1 is frozen;
the old off-policy implementation is unchanged.

The original verifier checked 1,500 training sources, 1,491,579 updates in
aggregate, 2,000 evaluation sources, 982 arrivals, source/model hashes and
recorded action replay. Its only failure on this rerun was exclusive creation
of its already existing output file. `scripts.verify_phase617_legacy` redirects
only that output to a new Phase 6.17 path and compares the parsed JSON content;
it does not exclude any protected input. The event digest is
`c9a70f895066b7c311f86b3318c4be4c41a1037e82a94dd35d7ade782397a572`.
The original logs do not persist every online TD target and error; this audit
does not claim to have recomputed each online update, nor can it rule out all
undetected defects.

## Hypotheses and limitations

* H1, reward/bootstrap bug: no inconsistency found in source, tests or saved
  records; absence of complete per-update targets prevents an absolute proof.
* H2, value scale changed: supported by same-board value, Q and weight changes;
  that change alone does not establish causation.
* H3, overwriting useful Stage 1 decisions: plausible given action changes and
  paired outcomes, but neither selected examples nor Stage 1's own Q regret
  prove which alternative decision caused failure.
* H4, insufficient/biased experience: plausible because only 14 branches
  reached 8192 and rank-14 features never updated. Correlated branches and
  missing full online state distributions preclude a quantitative attribution.
* H5, TD objective versus 8192 objective: a structural mismatch is possible;
  recorded data do not isolate it from data or value shifts.
* H6, high-tile features/long-horizon survival: untrained 16384 features and
  limited long-term credit are concerns, but V2 represents these tiles
  distinctly and the data cannot isolate representation from training method.

## Recommended next experiment

Prioritize candidate A: compare frozen Stage 1 against a **single prespecified**
conservative interpolation of Stage 1 and trained Stage 2 values after actual
4096, for example a fixed 50:50 weight interpolation. Keep Stage 1 before
4096, two-ply search, bonus, saved models, and all game rules unchanged. A
third unchanged Stage 2 arm may be a reference; the sole manipulated factor
is the post-4096 value mixture, with no tuning of its coefficient. This is a
proposal, not an implementation or a claim that 50% is optimal. A mixture
does not guarantee preservation of individual actions. The prior Phase 6.10
neural-residual constraint did not establish game improvement and is not the
same intervention.

Use fresh disjoint development seeds, paired common 4096 checkpoints, a fixed
small budget and model-level and game-seed uncertainty, with 8192 success as
the main exploratory outcome. Given the rare successes and five models,
expect wide intervals; a promising result needs a separately preregistered
independent evaluation. Candidates B (board/survival features) and C (new
high-tile learning objective) would add assumptions and are deferred. No
default model should change on this diagnostic evidence.

## Reproduction and protection

From the project root, run `python -m scripts.verify_phase617_legacy`,
`python -m scripts.analyze_phase617`, `python -m scripts.summarize_phase617`,
and `python -m scripts.weights_phase617` with the project venv. Outputs are
created exclusively: archive or choose a fresh workspace before repeating;
never overwrite the saved originals. The detailed derived diagnostic and
weight deltas are Git-ignored; compact summaries and cases are tracked. The
replay took about 245 seconds on this machine, excluding compilation and other
verification. No additional game seeds or policy rollouts were used.

Baseline verification: 542 tests, ruff and wheel passed. Final verification:
545 tests passed, ruff passed, and the wheel built successfully. The legacy
asset verification and the canonical evaluation digest matched the preserved
Phase 6.16R evidence. No remote push was performed.
