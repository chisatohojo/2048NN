# Phase 6.10 preregistration

Baseline `de5190ed04a8cbe87ebc0580303dc05f9c2e673e`. The machine-readable
[plan](../configs/phase610-plan.json) fixes code and model hashes, seed domains,
data, learning and evaluation budgets before collection. Commit it with a
clean tree. Commit the resulting dataset hashes before training and the model
hashes before evaluation; make no adaptive change to the conditions.

Five fixed Phase 6.3 A models serve as frozen one-step and two-step teachers.
For each, collect 20 training and 5 validation games from each teacher policy
on separate new game-seed ranges. Uniformly sample without replacement 10,000
positions per policy for 20,000 training positions, and 1,000 per policy for
2,000 validation positions. Label all positions with fixed two-step action
values, and use identical data for A and B. Validation games are disjoint
from training games and serve as the common fixed diagnostic positions.

Both models use the Phase 6.8 network, zero final layer, initialization and
shuffle seeds matched per teacher, Adam 0.001, four epochs, batch 512 and 160
updates. A adds `z = 1024*network_output`; B adds `100*tanh(z/100)`. Both use
the same cross entropy on `(base+correction)/1024` and the same 0.001 squared
effective normalized correction penalty. B's pairwise correction difference
is at most 200, so a unique base margin strictly greater than 200 cannot flip.
The 2048 inference bonus, legal mask and random tie handling remain unchanged.

Evaluate A, B, original one-step E and two-step teacher F using 200 new common
game seeds per model, 4,000 moves maximum, no updates. The primary contrasts
are B-A and B-E on each of 2048 and 4096 reach: four comparisons total. Use
paired model-level t intervals with df=4 and Bonferroni factor 4; separately
report paired game-seed-cluster bootstrap intervals (3,000 samples, same
correction). They are separate uncertainty sources, not a joint interval.
8192 counts, game scores, time, teacher agreement and Q regret are secondary.
On identical held-out validation positions record loss, Q regret, agreement,
action changes, improved/worsened decisions, and clipping-prevented changes.
The B raw-vs-clipped count uses the *same B weights* and is distinct from an
A-vs-B trained-model comparison.

CPU threads=1, process RSS <=1 GiB, aggregate recorded run time <=6,900 seconds,
run data <=2 GiB. Durable game event ledger and epoch checkpoints support
resume; unrecorded partial files or stale locks require inspection, not
overwriting. Existing final and development evaluation seeds are excluded.
This is exploratory development evaluation, without default-model promotion.
