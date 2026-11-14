# Phase 6.13 preregistration

Before evaluation, freeze the five Phase 6.12 models, optimized two-ply search,
and sources in `configs/phase613-preregistration.json`. No training or policy
selection. Run in seed-major, model-minor order, 1,000 new seeds beginning at
146000000000000, for 5,000 games; stop only on natural game over or 12,000 moves.
Save each completed game and a checkpoint after each 1,000-move segment. A crash
between ledger append and checkpoint deletion requires manual audit, not replay.
No old evaluation seeds are used. Technical seeds use 145 and 147 trillion;
bootstrap randomness uses 148 trillion. The original Phase 6.12 4,000-step
implementation, tie and spawn streams, and its five model hashes are retained.

Record first reaches, scores and maxima at 4k/8k/12k or at earlier game over,
and empty cells at each 1,000 moves. Capture 8192/16384 states with the model,
both PCG64 states, stream positions, score and action prefix. These observations
are evaluation data and must not be repurposed for training without permission.

For each tile and horizon, report the number and percentage across all 5,000
games, individual model rates and the 95% t interval over five model rates.
Separately bootstrap the common seed clusters 5,000 times (seed 148 trillion)
and report its percentile interval. These intervals describe distinct sources
of uncertainty, not a joint interval. For zero events report the 95% one-sided
upper bound for the probability of any of the five fixed models succeeding on
an independent seed. Compare horizons within the same trajectory; do not call
extra observed reaches a policy improvement. Survival after 8192 is conditional
on reaching it, and 12,000-step truncation is right-censoring.

Use one thread, RSS <= 1 GiB, outputs <= 2 GiB and total experimental budget
7,200 s including a conservative 120 s preflight allowance. The runner stops
before 6,900 s elapsed including preflight, leaving headroom for safe checkpoint
and shutdown. Resume accumulates the saved elapsed value; interruption does not
reset the allowance. A game may cross the limit within a segment; this is
guarded by a 10 s reserve and evaluated after each 1,000 moves. Hard failures or
integrity mismatches preserve artifacts and stop. Results from incomplete seed
blocks are excluded from model comparisons and explicitly marked partial.

The five-model smoke estimated about 3,599 s for 5,000 games including one JIT
compilation multiplied conservatively across the estimate. It is uncertain for
rare longer games. Technical seed search initially found no 4,000-step survivor
in 100 games; the subsequent technical survivor matched all 4,000 actions and
score across original, uninterrupted and split implementations. Other separate
technical games were replayed stepwise to check actions, scores and boards.
