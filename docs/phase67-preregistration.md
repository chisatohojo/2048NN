# Phase 6.7 preregistration

Baseline: `19634dc259a9521b4923756cb636cb7de65d3b4f`. The machine-readable
[preregistered plan](../configs/phase67-preregistration.json) fixes source and
model hashes, all seed domains, settings, ordering and resource limits. Commit
this plan and verify a clean working tree before running the main experiment.

The preliminary audit fits 128 distinct saved teacher positions perfectly and
finds no action mismatch between PyTorch and Numba. The audit is a technical
gate, not evidence of policy generalization. First compare untrained (U) and
Phase 6.6 trained (C) students on saved teacher validation positions and five
new student-play games per model. Phase 6.6 evaluation seeds and the Phase 4
and 6.5 independent evaluation seeds are excluded.

DAgger starts from C for each of the five matched teachers. Each of two rounds
records at most 20 games per model under the student policy. The fixed teacher
labels each visited state, without changing the action actually taken. Each
round samples 20,000 original teacher states and 20,000 accumulated student
states with replacement, trains for two epochs with batch size 1,024 using the
continued Adam state and learning rate 0.001, for 80 updates. Epoch checkpoints
are saved separately; pre-existing models are never overwritten.

Evaluate A (one-step), B (two-step teacher), C (original student), D (DAgger),
and U (untrained) on 200 common new seeds per model: 5,000 games, with 4,000
steps per game. Record teacher agreement and maximum legal teacher Q minus the
chosen-action Q on the policy's visited states. A Q gap of at least 1,024 is
only a descriptive threshold; it does not establish a fatal mistake. End-of-game
state analysis distinguishes actual game-over from truncation.

The primary endpoint is the paired difference D-C in 2048 reach rate. The
prespecified comparisons D-C, C-U and B-A use Bonferroni-adjusted paired
model-level t intervals (five models) and separate common-game-seed cluster
bootstrap intervals (3,000 replicates). Other outcomes are exploratory. The
different amount of training data prevents attributing D-C solely to DAgger.

The fixed limits are one CPU thread, at most 1 GiB RSS, 6,900 seconds and
2 GiB of new run data. The event ledger, exclusive reservations and epoch
checkpoints preserve partial results and prevent accidental duplicate execution;
an unresolved interrupted reservation requires inspection. Do not change the
seed order, conditions or budgets in response to results.
