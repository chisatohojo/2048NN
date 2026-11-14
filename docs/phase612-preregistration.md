# Phase 6.12 preregistration

Baseline `5c055c8039e539af06839d70e5bf350db244a165`. No new learning, weight
updates, condition tuning or default arena changes are permitted. The
[machine-readable plan](../configs/phase612-preregistration.json) fixes the
complete seed list, model and source hashes, all thresholds, limits and the
decision rule before independent evaluation. Commit it and confirm a clean
worktree before running any registered evaluation game.

B is the Phase 6.11 optimized two-ply implementation. C is the exact same
selective three-ply implementation, threshold 10.893623104348627, inclusive
gap test, 10,000 total-node cap and complete-two-ply fallback. The same five
Phase 6.5/6.11 models, model hashes, game rules, 2048 bonus, tie handling,
goal=0 and 4,000-move cap are used. No evaluation outcome may alter them.
One thousand new seeds are shared across all five models and both conditions:
10,000 games. Seed blocks are executed in increasing seed order and contain
all five model pairs, so a safely stopped partial run can be reported without
unequal model coverage. The Phase 6.4 reference implementation is retained.

The arena's optional Fast Expectimax 2 uses its own pre-existing research V2
model, not the five evaluation models; one-ply remains the default. Reference
two-ply remains independently selectable. The [browser smoke](../artifacts/phase612/ui-smoke.json)
records the actual arena model hash and UI/Python board match. New-seed
[fixed-position benchmark](../artifacts/phase612/benchmark.json) and
[technical smoke](../artifacts/phase612/evaluation-smoke.json) are distinct
from evaluation and cannot be used to adjust threshold, budget or models.

The sole confirmatory primary endpoint is the C-B 4096 reach-rate difference.
For 95% uncertainty use a paired t interval across five independent models
(df=4), plus a separate 5,000-resample common-game-seed-cluster percentile
bootstrap interval. They measure distinct sources, not a joint interval.
8192 counts/rates and all other outcomes are secondary/exploratory. Report
successes, per-model rates and game-seed uncertainty; for zero successes use
the fixed-five-model one-sided upper bound based on independent seed clusters.

GO candidate requires: all 1,000 seed blocks complete, no safety/consistency
violation, model-level 95% CI lower bound >0, point estimate >=+3 percentage
points, and pooled per-move C/B inference time ratio <=4. NO-GO candidate is
declared when a complete run has a nonpositive point estimate or upper CI,
time ratio >4, or a consistency/safety violation. Otherwise the result is
HOLD. A GO candidate does not change any default or establish final performance.
Report net additional observed 4096 successes and incremental inference time;
seconds per net success is descriptive and not a causal cost estimate.

CPU=1 thread, RSS <=1 GiB, total recorded time <=6,900 seconds including a
conservative 60 seconds preflight, and new run data <=2 GiB. Each completed
game has a flushed unique event ID. Existing complete events are skipped on
resume; an interrupted game marker, malformed log or stale process lock must
be inspected rather than silently removed. The seed order and conditions are
never adjusted to interim results. No remote push is allowed.
