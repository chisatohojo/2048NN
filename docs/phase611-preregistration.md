# Phase 6.11 preregistration

Baseline: `0a4066559f2c4a18efa06d4a38394896c5276f94`. No learning or model
updates are permitted. The [machine-readable plan](../configs/phase611-plan.json)
fixes sources, five model hashes, calibration, seeds, scoring and limits before
development evaluation. Commit this registration and verify a clean tree.

Reference A is the existing exact two-ply Expectimax. B uses the same tree,
chance order, reward, bonus, terminal and tie rules, but reuses one scratch
board per chance node and computes tuple addresses without allocating an index
array. The gate requires value `rtol=1e-12, atol=1e-10` and exactly equal
actions on 10,000 saved training positions, synthetic high-tile/terminal
positions and five full games. [Gate and benchmark](../artifacts/phase611/gate.json)
record the first implementation's 10,000-position and game checks, and
[preliminary gate](../artifacts/phase611/gate-preliminary.json) preserves the
earlier copy-only implementation's results. The final evaluator compares A/B
action-stream hashes and scores for every paired game.

C first computes the complete B result. If its best-minus-second-best legal
Q gap is at most the threshold recorded in
[calibration](../artifacts/phase611/calibration.json), it attempts the same
three-player-move Expectimax as the reference. The threshold is the 5th
percentile of gaps from 20 new calibration games on a disjoint seed range; no
evaluation result is used. The per-move budget is 10,000 counted nodes,
including the initial complete two-ply result and the attempted three-ply
tree. On reaching the cap, all incomplete three-ply values are discarded and
the complete two-ply result is used. There is no wall-clock decision rule and
search never consumes game spawn or tie randomness. Goal, bonus and paid flag
are included in all computations; no cache is used.

The [smoke](../artifacts/phase611/smoke.json) used five different new game
seeds, checked disabled-selective equality, cap and fallback, and measured
resource use. Calibration, smoke, warmup, evaluation and bootstrap seeds are
disjoint from one another and from earlier evaluation seed ranges.

The evaluation uses 200 common new game seeds for each of the five fixed
models, 4,000 moves maximum, and conditions A/B/C. The two primary comparisons
are C-B 4096 reach difference and C-B milliseconds per move difference.
Compute paired model-level t intervals (df=4) and separate common-game-seed
cluster bootstrap intervals, each with Bonferroni factor 2 across the two
primary outcomes. Game-seed bootstrap uses 3,000 replicates. These two types
of interval are not joint. Other tile rates and score are exploratory; rare
8192 outcomes do not establish a reliable difference. A/B accuracy is expected
to be identical, and each full-game action hash and outcome must match.

CPU=1 thread, RSS <=1 GiB, recorded total <=6,900 seconds, new run data <=2 GiB.
A conservative 60 seconds is charged for preflight. Events are flushed with
unique IDs; after interruption existing completed games are skipped. Malformed
partial logs and stale locks require inspection. No threshold, model, seed or
budget is changed in response to evaluation. Arena integration is conditional
on successful results and a separate responsiveness assessment; defaults do
not change.
