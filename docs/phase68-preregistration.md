# Phase 6.8 preregistration

Baseline `73ffbe8cb8de5b66dd0b1ab87d220019b7d48c6c`; five previously
registered Phase 6.3 A models are frozen. The quality gate compares 10,000
saved teacher boards and five full games with the existing one-step policy,
including its randomized tie handling, and memorizes 128 unique teacher states.
See [gate results](../artifacts/phase68/gate.json).

Before collection or training, commit this plan, its code hashes and seed
ranges with a clean worktree. After collection commit the data manifest before
training. After training commit the residual-model manifest before evaluation.
The [machine-readable plan](../configs/phase68-plan.json) is authoritative.

Per fixed teacher, use 80 old Phase 6.6 teacher-training games and 30 newly
collected one-step-training games. T samples 20,000 teacher states without
replacement; M samples 10,000 teacher and 10,000 one-step states without
replacement. Both are labeled separately by 20,000 two-step teacher calls.
The validation/diagnostic set samples 1,000 states each from 20 old teacher
validation games and 10 new one-step validation games, disjoint by game.
Existing Phase 6.6 evaluation seeds are excluded. Sampling and collection are
fixed in code; M is fixed-policy mixture, not iterative DAgger.

The student is `Q_one_step + 1024 * delta`; the zero-initialized final layer
makes initial behavior exactly identical to one-step, including ties. The
network inputs are board ranks, achieved-2048 flag and legal mask. The
training logits are `Q_one_step/1024 + delta`. Conditions A/B use CE on T/M,
and C/D use weighted CE on T/M. For GAP, divide the best-vs-second-best teacher
Q gap by the training-set median positive gap, clip to [0.25, 4], and divide by
the resulting training-set mean. One-legal-action positions have gap zero.
Add 0.001 times mean squared normalized residual on legal moves. Four epochs,
batch 512, Adam 0.001: 160 updates per model and condition, identical
initialization and shuffle seed across conditions for each teacher.

Evaluate all five models and six conditions on 200 common new development
game seeds, capped at 4,000 moves, without learning. Compare B-A, D-C, C-A,
and D-B on both 2048 and 4096 reach. Eight comparisons use Bonferroni-adjusted
paired model-level t intervals (df=4) and separate paired game-seed bootstrap
intervals (3,000 resamples). Other findings are exploratory. The same 2,000
held-out states per model measure action agreement and teacher-Q regret across
all conditions; separately record those metrics on actual visited positions.
Do not interpret the two uncertainty sources as a joint interval. Do not select
or promote a model from the evaluation.

One CPU thread, RSS at most 1 GiB, total recorded preparation/training/evaluation
wall time at most 6,900 seconds, and at most 2 GiB run data. Exclusive files,
event IDs and epoch checkpoints protect existing results. Any incomplete or
ambiguous data collection must be inspected rather than overwritten. No final
evaluation seed from Phase 4, 6.5, 6.6 or 6.7 is reused.
