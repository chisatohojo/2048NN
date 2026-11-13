# Phase 6.11: exact two-ply optimization and selective three-ply search

The optimized two-ply implementation reproduced the reference on the gate and
all 1,000 paired development games. On the fixed-position benchmark it was
about 15% faster in mean time per move. Selective three-ply reached 4096 more
often in the observed games, but its adjusted model-level interval includes
zero and its inference cost was about 3.4 times the optimized two-ply cost.
No model or arena default was changed, and no new learning was performed.

## Frozen evidence and old verifier

The prior Phase 6.8 verifier stopped after Phase 6.10 added a package to
`pyproject.toml`. It now reads the Phase 6.8 plan and data/model manifests from
their original local commits, checks the original Windows-CRLF pyproject bytes
against the preregistered SHA-256, and requires the current file to equal that
frozen content plus exactly the known Phase 6.10 package in the expected list
position. All other preregistered source and model hashes remain checked.
Tests reject altered manifests, changed settings, removed or extra packages,
and relocating the addition. The restored verifier passes on current files.

The [study registration](phase611-preregistration.md) and source/model hashes
were committed at `53123bc` before evaluation with a clean worktree. Immediately
after evaluation all 20 registered source hashes still matched, as recorded in
[source-audit.json](../artifacts/phase611/source-audit.json). A subsequent
post-evaluation hardening added the exact package-list-position check and its
test. The evaluation-time versions remain in that registration commit and
their Git blob SHA-256 values match the registered hashes; the post-study
change did not alter exploration, calibration, models or saved games.

## Profiling and equivalence gate

At goal=0, structural profiling of the same 1,000 saved training positions
counted 3,573 root legal actions, 35,126 chance children and 123,186 legal leaf
actions. The reference creates a chance-board copy for each child; the new
implementation reuses a scratch board per root action. At source level,
the 123,186 tuple-index-array creation sites are replaced by direct index
calculation; the same 2,094,162 tuple table reads and 8,376,648 rank reads
remain. Only 54 duplicate chance states occurred within the sampled roots;
no cache was used, so a cache hit rate is not applicable. These are structural
counts, not measured native allocator bytes or hardware-counter measurements.

On 10,000 fixed saved training positions, legal masks, node counts and actions
matched, and the maximum Q difference was exactly zero. The gate also included
24 synthetic combinations of 8192-or-higher and terminal/near-terminal boards,
goals and paid flags, plus five complete games across the five models. The
declared tolerance was `rtol=1e-12, atol=1e-10`; actions and tie choices had
to match exactly. During development evaluation, A/B action-stream SHA-256,
score, terminal status and node counts matched for every one of 1,000 pairs.

Warmed per-call timings on the same 1,000 positions:

| Measurement | Reference A | Optimized B |
| --- | ---: | ---: |
| Mean ms/move | 0.07486 | 0.06364 |
| Median ms | 0.07230 | 0.06125 |
| p95 ms | 0.13112 | 0.10851 |
| p99 ms | 0.17234 | 0.14405 |
| Moves/second | 13,357 | 15,714 |

The mean time reduction was 15.0%; the maximum sampled two-ply node count was
117. The compiled batch comparison measured approximately 0.0686 and 0.0640
ms/move. Its difference from individual Python calls reflects both call and
timing effects, so it is not a direct isolated measurement of Python overhead.
The first observed reference and optimized calls took 119 and 24 ms, and the
evaluation warmup took 187 ms; Numba caches existed, so these are not cold
compilation benchmarks. The earlier copy-only candidate improved mean time by
only about 0.8%; its results are retained separately.

## Selective three-ply design

Twenty new-seed calibration games produced 49,208 positions with at least two
legal actions. The fixed 5th-percentile gap threshold was 10.8936231043 Q
points, giving a 5.001% calibration candidate rate. Search counts the complete
two-ply tree and the attempted three-ply tree toward a deterministic 10,000
node per-move cap. On reaching the cap it discards the entire attempted
three-ply result and returns the complete two-ply values. It uses the existing
three-player-move reward, chance and terminal semantics and does not consume
game randomness. Tests cover full three-ply equality, goal and paid flags,
terminal and high-tile positions, input immutability, and incomplete fallback.
Ten completed calibration smoke positions were also compared with reference
three-ply values. Five further smoke games ran 11,316 moves; one of 620
attempts fell back at the cap.

## Development evaluation

All conditions used the same 200 new game seeds for each of five fixed models,
1,000 games per condition, continuing after 2048 with a 4,000-move cap.
Different policies can consume the same indexed randomness along different
trajectories. This is development evaluation, not a new independent final
evaluation.

| Condition | 2048 | 4096 | 8192 | 16384 | Mean score | ms/move |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A: reference two-ply | 94.1% | 45.5% | 4/1,000 | 0 | 48,688 | 0.07438 |
| B: optimized two-ply | 94.1% | 45.5% | 4/1,000 | 0 | 48,688 | 0.06200 |
| C: selective three-ply | 95.4% | 49.2% | 8/1,000 | 0 | 50,191 | 0.21209 |

In full games B reduced mean time per move by 16.6% against A; A/B results
were identical. C attempted three-ply on 126,820 moves (5.239%); 204 attempts
(0.161% of attempts) reached the cap and fell back. C averaged 131.25 nodes
per move, against 37.01 for B, with a maximum of exactly 10,000. The timings
exclude initial warmup and are machine-specific. Five A/B games and nine C
games hit the 4,000-move cap.

C-B 4096 reach was +3.7 percentage points, with Bonferroni-adjusted paired
95% model interval [-1.47, +8.87] and separate game-seed bootstrap interval
[-0.80, +8.10] points. The model differences were +6.5, -2.0, +5.0, +5.0,
and +4.0 points; the result does not establish consistent improvement. C-B
time was +0.1500 ms/move, with adjusted model interval [+0.1400, +0.1600]
and game-seed interval [+0.1480, +0.1521] ms/move. The interval types measure
different uncertainty sources and are not joint. Eight versus four 8192
successes is too few to support a reliable improvement claim. For zero 16384
successes in all five models across 200 common seeds, a one-sided 95% bound
for any of those fixed five models succeeding on a fresh independently sampled
seed is 1.49%; this does not quantify new-model variation.

## Safety, limitations and next step

The event ledger has 3,000 unique IDs and complete paired seed blocks;
[verification](../artifacts/phase611/verification.json) checks seeds, input
hashes, all A/B game hashes, caps and fallbacks. The total recorded time was
914.9 seconds including a conservative 60-second preflight allowance; peak
sampled RSS was 111.3 MiB. Sampling may miss transient peaks. Calibration
traces and run logs remain Git-ignored. The Phase 6.10, 6.9, 6.8 and 6.7
verification paths were run, protecting the earlier checkpoints and logs.
All 496 pytest tests, ruff and wheel build passed. The wheel contains the new
search module and the original 2048 MIT license, without models or run logs.

Because the selective 4096 improvement is uncertain and cost is about 3.4x,
optional 99-board UI integration was deferred; responsiveness under that load
has not been validated. The next step is to decide whether this cost merits a
separately registered efficiency study or independent confirmation. Do not
reuse the present development set to tune threshold or budget, and do not
promote the policy based solely on these results.

Reproduce aggregate analysis and inspect saved records without replaying games:

```powershell
.\.venv\Scripts\python.exe -m scripts.profile_phase611
.\.venv\Scripts\python.exe -m scripts.analyze_phase611
.\.venv\Scripts\python.exe -m scripts.verify_phase611
.\.venv\Scripts\python.exe -m scripts.verify_phase68
```
