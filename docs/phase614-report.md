# Phase 6.14: paired search after reaching 4096

The exploratory study finished all 2,000 preregistered initial games: 400 new
common seeds for each of the five frozen models. Of these, 1,888 reached 2048
and 973 reached 4096. Each 4096 checkpoint was continued twice from the same
board, score, action prefix and RNG streams: A used fast two-ply and B used the
unchanged Phase 6.11 selective three-ply rule. This is a shared prefix, so the
pre-4096 actions and reach rates are identical by construction. After branching,
the same random uniforms can map to different empty cells on different boards.

| Metric | A: two-ply | B: selective three-ply |
|---|---:|---:|
| 8192 among 4096 arrivals | 20/973 (2.06%) | 30/973 (3.08%) |
| 8192 among all initial games | 20/2,000 (1.00%) | 30/2,000 (1.50%) |
| 16384 | 0 | 0 |
| Natural ends / truncations | 973 / 0 | 973 / 0 |
| Post-4096 survival, mean / median moves | 1,160 / 1,133 | 1,188 / 1,133 |
| Mean final score | 67,513 | 68,290 |
| Segment time per post-4096 move | 0.0543 ms | 0.1379 ms |
| Search nodes per post-4096 move | 32.81 | 86.71 |

The pooled conditional B−A difference was **+1.03 percentage points**. The
paired five-model t 95% interval for the mean model difference is **−0.93 to
+3.09 points**, and the separately resampled common-seed-cluster percentile
interval is **−0.20 to +2.27 points**. The intervals represent different
sources of uncertainty and are not joint. On the 973 paired checkpoints, both
conditions succeeded 4 times, only A succeeded 16 times, only B succeeded 26
times, and neither succeeded 927 times. Four of five models had a positive
point difference; individual arrivals and counts are in
`artifacts/phase614/paired-details.json`. These sparse exploratory observations
suggest a possible improvement but do not establish one.

B triggered deeper search on 44,579 of 1,156,393 post-4096 moves (3.86%), with
zero node-cap fallbacks. Its measured segment time per move was 2.54 times A's;
the time includes segment invocation overhead and reflects each policy's own
visited states. It is not a fixed-position speed benchmark. No default UI or
model was changed. A separately registered independent comparison, with a
sample size justified for a small 8192 effect and its compute cost, would be
needed before deciding whether the extra search is useful. High-tile value
functions and longer-horizon value estimation remain research alternatives.

## Prior data audit

The Phase 6.13R data are retrospective hypothesis-forming evidence, not this
evaluation or a source of selected checkpoints. In that study 2,404 games
reached 4096, 49 reached 8192, and all 2,404 ended naturally. Median survival
after 4096 was 1,100 moves; among the 49 successes, median time from 4096 to
8192 was 1,883 moves. Exact empty counts at the first 4096 are available for
2,229 of these games and unavailable for 175. The first-arrival counts by
outcome and detailed per-state maximum-tile/empty-cell distributions are saved
in `previous-audit.json` and `previous-distributions.json`. For example, among
recorded post-4096 states with maximum tile 4096, at most two empty cells were
seen in 23.76% of states in 46 eventually successful games and 26.19% in 2,183
unsuccessful games. States in a game are correlated, these groups were defined
after outcomes, and neither percentages nor the 49 successes establish a cause.
The historical best/second-best Q gap was not recorded and cannot be inferred.
The old 8192 snapshots were not used as new evaluation inputs or for selection.

## Integrity, resources and reproduction

The experiment was registered in commit `7baab3e`; the source and five model
hashes, new seed range, threshold and statistical method were fixed before the
evaluation. Technical smoke games were separate. A's technical game trajectories
matched the original two-ply implementation. All 2,000 event IDs and immutable
checkpoint commits were audited, and all 973 arrival checkpoints and both
branches were replayed from saved actions and random streams; no game policy was
rerun. The canonical event hash is
`0f6927d540d408e12375d7952bda183fb0bead7ea95d0b9634e0a82a945cdb6a`.
The fixed analysis was reproduced from saved records. Prior Phase 6.13R model,
checkpoint and ledger verification passed; earlier model and log verifiers
also passed. No weights or game rules were changed.

The recorded cumulative evaluation time was 795.13 seconds, including the
120-second preflight reservation. Maximum sampled RSS was 132,235,264 bytes
(126.1 MiB), output was 209,667,672 bytes, and one CPU thread was used. The
two-hour, 1 GiB and 2 GiB limits were respected. Checkpoint files and game
histories remain under the Git-ignored `runs/phase614-main` directory. Full
verification passed: 517 pytest tests, ruff and wheel build all succeeded.
