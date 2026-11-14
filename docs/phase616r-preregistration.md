# Phase 6.16R preregistration

The on-policy update and terminal/time-limit treatment are fixed in
`docs/phase616r-update-spec.md`. No legacy TD code, game rules, search depth,
weights, 17 tuple patterns, alpha 0.1 or 2048 bonus is changed. The old off-policy
target is not used for Stage 2. Actual observed rank 12 first switches Stage 2;
the move creating it remains Stage 1 and is never updated.

For each of the five Phase 6.14 models, collect 300 normally started games
using common seed range 172000000000000–172000000000299. Save every source game,
including non-arrivals, and its actual 4096 checkpoint when reached. Continue
from each nonterminal 4096 checkpoint with up to two independent streams:
`176000000000000 + model*1000 + source_index*2 + branch`. The Stage 2 weights
are initialized from that model and updated online, in source and branch order.
The limit is 400,000 TD updates per model, at most 2,000,000 in total. Once a
model hits its limit, record skipped branches; do not collect additional games.
Each branch also respects the original 12,000-total-move cap. Natural ends and
external cutoffs have different bootstrap handling.

Use independent validation seed range 173000000000000–173000000000019, and
evaluation seed range 174000000000000–174000000000399, common across models.
Validation is descriptive and is not used for selection or adjustment. On each
evaluation source game, A and Z start with identical source and untrained-copy
weights and must have identical actions; B uses the learned Stage 2 only after
the same 4096 checkpoint. A, Z and B use the same saved RNG streams after the
fork; actual tile positions can diverge as boards diverge. Do not rerun completed
games. All conditions, model identities, seeds, caps and analysis are fixed.

Primary exploratory metric: B−A conditional 8192 rate among 4096 arrivals.
Use the paired t interval across the five models and separately a 5,000-draw
common-seed-cluster bootstrap (seed 179000000000000). These uncertainties
are not a joint interval; rare 8192 successes limit conclusions. Secondary
metrics include 2048/4096/8192/16384 counts, paired outcome cells, score,
survival, high-tile tuple feature updates, TD histogram, timing and RSS. A/Z
equality and common A/B pre-4096 prefix are integrity requirements, not results
of a model-selection step. Post-evaluation diagnostics replay recorded B moves
to compare the two policies on the same visited boards; they do not train.

Technical pilot domains were 170, 171 and 178 trillion, separately from the
above seeds and previous evaluations. The 5-model pilot recorded 3,770 updates
without nonfinite values, and nine nonterminal checkpoint continuations matched
exactly; one branch terminated naturally before its checkpoint. A preliminary
pilot initially mishandled that normal early end and its checkpoint and failure
record were retained. The separate actual-runner smoke completed and resumed
five technical batches and five A/Z/B games without duplicate records.

The pilot spent 1.71 s collecting 13 technical sources and 1.38 s for 3,770
updates including duplicate resume checks and checkpoint I/O. A conservative
rough projection, using those rates, the 2-million-update maximum, Phase 6.14
game timing, extra Z and a twofold margin, is under 4,000 seconds. It is not a
guarantee for later trajectories. Estimated dense checkpoint and event sizes
remain below 2 GiB, but actual resources are monitored.

One CPU thread, RSS ≤ 1 GiB and new output < 2 GiB. Reserve 180 seconds for
preflight/pilots and enforce an operational cutoff at 6,900 cumulative seconds,
with batch-boundary safety margin, inside the two-hour limit. On restart, the
saved elapsed time plus time since the last committed record is charged rather
than resetting the budget. Each ten-source training batch has an exclusive,
read-back-verified and fsynced model checkpoint plus a hash-checked commit;
validation and evaluation commit one game at a time. An interrupted in-flight
marker or orphan file stops for inspection; it is not automatically retried or
overwritten. Completed committed games and batches are not rerun.
