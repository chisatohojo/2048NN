# Phase 6.16R: on-policy afterstate Stage 2

The preregistered training and development evaluation completed. **The learned
Stage 2 did not improve 8192 performance in this experiment:** its conditional
rate was 6/982 (0.61%), versus 19/982 (1.93%) for the frozen baseline. This
is an exploratory result with rare successes and five models, not a general
claim about every on-policy method or every model.

## Update and integrity

For current afterstate `x`, the actual spawn yields `s_next`. Before updating,
the existing two-ply policy selects `a_next` using the actual state and tie
stream. The new target is `merge(a_next) + first_2048_bonus + V(after(a_next))`;
it is **not** the two-ply search value. The selected action is cached and is
actually executed after the update. Terminal target is zero; an external limit
bootstraps and retains the pending action. The discount is 1, alpha is 0.1,
and each of the 17 active V2 tuple weights receives `alpha * delta / 17`.
The frozen Stage 1 gets zero updates. The original one-ply max TD code is
unchanged. Full details, including the cutoff exception, are in
`docs/phase616r-update-spec.md`.

In an independent synthetic arithmetic example, the two-ply selected action
was 1 and the one-ply greedy action was 0. The old max target was 6,336.02,
the selected-action target was 3,289.03 and the TD error was 70.36. The 17
updated addresses and input are stored in `target-example.json`. Tests cover
action disagreement and agreement, natural terminal, 4096, reward history,
one legal action, ties, actual cached-action execution and save/resume parity.
The original Phase 6.16 10,000-board and five-game untrained equivalence gate
remains valid. A technical pilot's first attempt stopped because the harness
incorrectly treated an early natural ending as an error; that attempt and its
checkpoint were retained. The corrected pilot recorded 3,770 finite updates,
and nine nonterminal save/resume checks matched.

## Training and evaluation

Five fixed source models each used 300 starting games from a new seed domain;
the same 300 source seeds were paired across the five models.
They produced 739 first-4096 states; one was already terminal. The remaining
738 states supplied 1,476 independently seeded branches and 1,491,579 online
TD updates, below the fixed 400,000-per-model and 2,000,000-total caps. Each
model's actual updates were 264,689; 317,838; 305,804; 272,252; and 330,996.
All 1,476 branches naturally ended. There was no extra bonus after 4096: logged
branch game score equals learning reward. The policies evolved online as their
weights changed; this is not fixed-teacher distillation.

The feature counts represent active tuple occurrences, **not independent
states**: 5,869,727 updates included a rank at least 4096; 64,967 included at
least 8192; none included 16384. Fourteen training branches reached 8192 and
none reached 16384; these adaptive training outcomes are not evaluation rates.
The maximum recorded absolute TD error was 18,454.42 and numerical safety
checks reported no nonfinite weights or TD values. Full error histograms and
per-model counts are in `artifacts/phase616r/analysis.json`.

Twenty separate validation seeds per model were used descriptively with no
selection. Evaluation used 400 other new common seeds per model. Every A/Z/B
game shared the same actual prefix, so the 1,891/2,000 (94.55%) 2048 and
982/2,000 (49.10%) 4096 counts are identical. Z used a separate untrained copy;
its full action sequence, score and board matched A in every arrival game.

| Metric | A: frozen original | B: learned Stage 2 |
|---|---:|---:|
| 8192 after 4096 | 19/982 (1.93%) | 6/982 (0.61%) |
| 8192 from normal start | 19/2,000 (0.95%) | 6/2,000 (0.30%) |
| 16384 | 0 | 0 |
| Natural ends / truncations after 4096 | 982 / 0 | 982 / 0 |
| Mean post-4096 survival | 1,174.5 moves | 969.8 moves |
| Mean final score among arrivals | 67,823.5 | 63,467.2 |
| Measured segment ms per post-4096 move | 0.05595 | 0.05185 |

The pooled B−A conditional difference was **−1.32 percentage points**. The
five-model t 95% interval was **−2.28 to −0.32 points**; the separate common
game-seed cluster bootstrap interval was **−2.39 to −0.32 points**. These
intervals represent different uncertainty sources, not a joint interval. The
paired cells were 19 A-only, 6 B-only, 0 both and 957 neither. Five-model
arrival/A/B counts were 179/3/1, 207/5/1, 180/4/1, 193/1/1 and 223/6/2.
All estimates are exploratory; the success counts are too small to make broad
claims about unseen models. Identical random uniforms can yield different tile
positions after policies diverge.

## Diagnostics

On the 952,301 actual B-visited post-4096 boards, the same-board frozen Stage 1
decision differed from the learned Stage 2 decision 224,907 times (23.62%).
The mean change in afterstate value was −1,362.39 and the mean absolute change
was 1,418.70; these are descriptive on the B-visited distribution, not a
causal attribution of the performance loss. Per-model rates were 22.63–24.00%.
The training and evaluation first-4096 empty-cell means were 6.59 and 6.54,
respectively; full histograms are saved. This does not prove the complete state
distributions match. Compared with Phases 6.2/6.3, these data use actual
two-ply behavior and the selected-action SARSA target; fixed earlier high-tile
states were not reused. Poorer normal-start performance is retained rather
than attributed solely to the on-policy target or the experience distribution.

The A/B segment-time figures above use the same two-ply search but differ in
visited boards and include segment overhead; they do not establish a speedup.
The cumulative training, validation and evaluation clock was 981.66 seconds,
including the reserved 180-second preflight. From the recorded phase boundaries,
training took about 292.66 seconds after that reservation, validation 23.14
seconds and evaluation 485.86 seconds, including their checkpoint overhead.
The separate action/value replay
diagnostic took 100.73 seconds; its peak RSS was not separately sampled. The
main experiment's maximum sampled RSS was 192,798,720 bytes (183.9 MiB), and
the experiment directory was 200,480,368 bytes. The one-thread, 2-hour, 1 GiB
and 2 GiB limits were respected by the monitored experiment.

## Protection and validation

Preregistration commit `da067ed` fixes the models, source hashes, seed domains,
update cap, method and statistics. Read-only verification checked all 1,500
training sources, 1,491,579 action updates, the weight-hash chain, the 100
validation and 2,000 evaluation records, source/branch RNG histories, and
saved action replays without rerunning policies. The evaluation event hash is
`c9a70f895066b7c311f86b3318c4be4c41a1037e82a94dd35d7ade782397a572`.
The old Phase 6.14 verifier and historical model/log checks passed. Committed
training batches and evaluation games are restartable; an interrupted in-flight
marker or orphan file requires inspection and is not silently retried.
Final validation passed 542 pytest tests, ruff and the wheel build. Existing
models, gameplay, legacy TD and the arena default remain unchanged. No push.
