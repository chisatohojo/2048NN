# Phase 6.18 preregistration

Before evaluation, `configs/phase618-plan.json` fixes the five paired source
model hashes, source and gate hashes, 400 shared new seeds, and four alphas.
Its SHA-256 is `854293031bb1fe50fa5492a8482775cc9b94c0add8336120205ed626ed2d8721`.
Evaluation seed range 261000000000000–261000000000399 is disjoint from the
technical range 260100000000000–260100000000043, bootstrap RNG, and recorded
prior seed domains. The independent synthetic gate uses seed 260000000000000.

All conditions use the same Stage 1 actual prefix and branch from every first
4096 checkpoint, with indexed chance and tie streams and a 12,000-move cap.
Actual board state, not hypothetical search states, selects the value function.
The branch weights are frozen; B/C are float64 linear combinations of the
saved float32 tables, and A/D use the original float32 endpoints. Search,
rewards, ties, and termination are unchanged. Phase 6.13R's exclusive,
hash-checked data/commit store saves every at-most-1000-move segment. A lock,
strict consecutive IDs and orphan detection stop unsafe resume. All 2048,
4096 and 8192 results refer to common initial games; no 4096 state is selected.

Primary exploratory outcome: conditional 8192 achievement. Compare B−A,
C−A and D−A; report separate five-model paired t and common-seed cluster
bootstrap intervals, with Bonferroni correction across three comparisons
(98.33% two-sided intervals), 5,000 bootstrap draws. Report per-condition
success counts, natural terminations, 16384, survival, game scores, 4096
arrival and A-visited same-board action changes, value and search-gap scales,
and costs. Arrival-state inference percentiles are reported separately from
full-game average segment cost. No independent confirmation or default-policy
change is implied. Model uncertainty and seed uncertainty are distinct.

Run one CPU thread, RSS below 1 GiB and artifacts below 2,000,000,000 bytes.
The cumulative 7,200-second cap reserves 120 seconds for technical preflight;
the resume clock conservatively counts downtime. Stop on hash, storage,
numerical, memory, time, checkpoint or lock inconsistencies. No seed, alpha,
budget, selection, or search change after results are observed.

Pre-evaluation gate: 10,000 boards, including 476 with hypothetical 4096,
passed endpoint/action/legality/node checks and blend-value checks. Twenty
technical games were run; endpoint branches were compared with the original
weights. The elapsed gate time was 18.55 seconds and the conservative
2,000-game extrapolation, including extra endpoint reruns and compilation,
was 987 seconds. Measured RSS was 228,560,896 bytes. These data use only the
technical seed domain and are not evaluation results.
