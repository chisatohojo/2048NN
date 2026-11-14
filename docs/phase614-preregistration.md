# Phase 6.14 preregistration

Use the five exact Phase 6.11/6.12 models and their frozen hashes. For each
of 400 new common seeds `151000000000000` through `151000000000399`, play all
five models, in seed-major/model-minor order. The first 4096 is reached using
the frozen fast two-ply policy from a normal initial board. Save the full
post-spawn state, score, action prefix, RNG states and model hash. Do not
select states according to apparent quality. Games that never reach 4096 stay
in the unconditional denominator.

At that checkpoint start A (two-ply) and B (selective three-ply) from exactly
the same state and pre-generated chance/tie streams. B uses the Phase 6.11
threshold 10.893623104348627 and 10,000-node cap; incomplete three-ply searches
fall back to the complete two-ply result. Run until natural game over or 12,000
total moves. Identical random uniforms after branching need not produce the
same tile positions on different boards. One frozen common prefix is used by
both branches; the 2048/4096 reach indicators therefore coincide by design.

The main exploratory comparison is B minus A in 8192 rate conditional on
reaching 4096. Report its five per-model differences and the paired t interval
with 4 degrees of freedom. Separately resample the 400 common game-seed
clusters 5,000 times using seed `154000000000000` and report the percentile
interval for the aggregate conditional rate difference (ratio of pooled
success differences to pooled 4096 counts). These are separate model and seed
uncertainties, not a joint interval. Secondary outcomes are unconditional 8192,
16384, post-4096 survival, score, terminal/truncation, search nodes, triggers,
fallbacks, time and RSS. The result is exploratory, not a final assessment.

Use immutable Phase 6.13R checkpoint files and hash-checked commit records;
incomplete records halt instead of being silently adopted. No completed game is
rerun. Enforce a single CPU thread, sampled RSS at most 1 GiB, outputs below
2 GiB, and an operational cutoff of 6,900 seconds including a conservative
120-second preflight reservation within the two-hour limit. On resume, elapsed
wall time since the last committed checkpoint is conservatively added, even
across an interruption. The seed domains and policy are not adjusted to results.

The separate technical seeds were 153000000000000, 153100000000000+ and
153200000000000; the evaluation and bootstrap domains do not occur in earlier
configuration, scripts or documentation. Twenty warmed-up technical games had
mean paired simulation time 0.271 seconds; adding a twofold margin and 120 s
preflight estimates 1,202.5 seconds. This small sample does not guarantee the
full workload fits. Five technical 4096 checkpoints were replayed from their
action histories and restored random streams, and full A trajectories matched
the frozen existing two-ply implementation. The actual checkpoint runner was
tested on five additional technical games and its restart skipped completed IDs.
