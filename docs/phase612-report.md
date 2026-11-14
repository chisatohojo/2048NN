# Phase 6.12: independent selective-search confirmation and fast arena mode

The independent 10,000-game evaluation is complete. C increased observed
4096 reach by 2.06 percentage points over B, but the paired model-level 95%
interval includes zero and the point estimate is below the preregistered
3-point GO threshold. The registered classification is **HOLD**. C cost about
3.44 times as much inference time per move; no default policy was changed and
selective three-ply was not added to the arena.

## Registration, seed protection and interruption audit

The [preregistration](phase612-preregistration.md), complete seed list,
evaluation code and all model/source hashes were committed at `2d0cf2e` with
a clean worktree before evaluation. B and C retain the same five Phase 6.5
and Phase 6.11 model files and the same threshold, rules and 10,000-node cap.
Benchmark, smoke, warmup, bootstrap and evaluation seed domains are disjoint;
the [verifier](../artifacts/phase612/verification.json) also checks no overlap
with prior Phase 4 and 6.5-6.11 evaluation seed ranges. No learning occurred.

When the assistant was resumed after a usage interruption, the existing
evaluation process had already continued to completion. Its ledger contained
1,000 complete seed blocks and 10,000 unique ordered events, with no active
process, lock or unresolved game marker. Nothing was restarted. The recorded
time was 3,407.828 seconds including the preregistered conservative 60-second
preflight allowance, within the fixed 6,900-second cap; the interruption did
not reset that allowance. A resume test also checks that completed IDs are
skipped and an unresolved game marker stops safely. Event logs and trained
models remain Git-ignored.

For the requested runtime audit, the 100th block's saved elapsed time was
411.765 seconds. Extrapolating its post-preflight average to 1,000 blocks gives
3,577.65 seconds total, or 3,165.89 seconds remaining after that block, below
the cap. This is a retrospective estimate: by the time the assistant resumed,
all blocks had already completed, so it did not trigger a restart or extension.

The registered analysis computed the results but initially failed to encode
NumPy boolean values as JSON. The preregistered analysis file was not edited;
`scripts.analyze_phase612_portable` converts NumPy scalar types only at JSON
serialization. It does not change metrics, bootstrap samples or the GO rule.
No game was rerun for analysis.

## Independent game evaluation

Each condition used five matched frozen models and the same 1,000 new game
seeds per model, 5,000 games per condition, with normal starts, continuation
after 2048 and a 4,000-move cap. Policy differences can produce different
trajectories despite common seed draws.

| Metric | B: fast two-ply | C: selective three-ply |
| --- | ---: | ---: |
| 2048 reach | 94.24% | 94.88% |
| 4096 reach | 47.82% | 49.88% |
| 8192 reach | 44/5,000 (0.88%) | 47/5,000 (0.94%) |
| 16384 reach | 0/5,000 | 0/5,000 |
| Mean score | 49,455 | 50,215 |
| Mean moves | 2,390.4 | 2,418.7 |
| Mean inference ms/move | 0.06055 | 0.20804 |
| Mean inference seconds/game | 0.1447 | 0.5032 |
| Mean nodes/move | 36.96 | 131.20 |
| 4,000-move truncations | 52 | 51 |

C-B 4096 reach was **+2.06 points**, with paired 95% model interval
**[-0.81, +4.93] points** and separate common-game-seed bootstrap interval
**[+0.18, +3.96] points**. The model differences were +4.6, -1.7, +2.6,
+2.8 and +2.0 points. The bootstrap conditions on the five fixed models; it
does not include model-sampling uncertainty and is not a joint interval.
The positive game-seed interval alone does not satisfy the GO rule.

The secondary 8192 difference was +0.06 points, with model interval
[-0.46, +0.58] and game-seed interval [-0.32, +0.44] points. Counts remain
small, so no reliable improvement is claimed. Both conditions had zero 16384
successes. Their degenerate zero t/bootstrap intervals are not evidence that
the true rate is zero; with 1,000 independent game-seed clusters, the one-sided
95% upper bound for any of the fixed five models succeeding on a fresh seed is
about 0.299%, conditional on those models.

The Phase 6.11 development comparison observed 45.5% versus 49.2%, a +3.7
point difference with model CI [-1.47, +8.87]. The new independent estimate
is smaller and its model interval still crosses zero. These results are kept
separate rather than combined as a single final-performance claim.

## Computation and preregistered decision

On a separate fixed set of 1,000 positions from one newly seeded teacher game,
alternating order and excluding warmup, timings were:

| Timing | B ms/move | C ms/move |
| --- | ---: | ---: |
| Mean | 0.06217 | 0.19348 |
| Median | 0.05870 | 0.06065 |
| p95 | 0.10812 | 0.25341 |
| p99 | 0.15733 | 3.37483 |

This single-model, single-game position set is a benchmark, not the independent
game evaluation. Its C/B mean ratio was about 3.11, while the actual games'
per-move ratio was **3.44**. Policy-induced changes in visited-state
distribution and measurement noise limit direct comparison of these ratios.
C attempted three-ply on 632,377 moves (5.229%); 1,153 attempts (0.182% of
attempts) fell back at the deterministic 10,000-node cap. The maximum recorded
node count was 10,000; no stability or source-integrity violation was found.

Across the paired sample, C had 103 net additional observed 4096 successes and
used 1,792.3 additional inference seconds, about 17.4 seconds per net additional
success. This is a descriptive ratio for these games, not a causal estimate.
The preregistered GO conditions requiring model-CI lower bound >0 and point
estimate >=3 points were not met; the <=4 time-ratio and stability conditions
were met. The result is **HOLD**, not GO or a claim of no possible benefit.

## Arena and verification

The arena exposes `Fast Expectimax 2` as an optional research V2 choice while
preserving reference two-ply and the original one-ply default. Internally the
selector code `search_depth=3` denotes this fast two-ply mode; decisions
report actual `depth=2` and `search_engine=optimized`. It does not invoke
three-ply. The existing bounded background worker is reused, with no search
cache. Tests cover 99-board manual stepping, play/pause, endless restart,
highlight frame replay and model switching, including pending workers. A
Chromium smoke verified all 99 boards, focused browser/Python board agreement,
and no page errors. Its [record](../artifacts/phase612/ui-smoke.json) identifies
the arena V2 file `runs/phase61-main/model-0/B/checkpoint-003000.npz`, SHA-256
`cd4e5026c52c6da4dfb94cf1ab2dfaaf1e7e6e5a51d03a25f02c6b1856a30514`; it is
distinct from the five Phase 6.5/6.11 evaluation models.

The Phase 6.8 frozen verifier checks the original committed plan, source and
model manifests. Its current-pyproject comparison permits only additions
listed in the committed `configs/phase68-package-compatibility.json`; changing
that registry without committing is rejected, and unrelated pyproject edits
still fail. Future package additions require an explicit reviewed registry
update, rather than a blanket hash exclusion. The verifier passed after the UI
change. Earlier model/checkpoint and major event-log hashes were rechecked.

Final validation: 503 pytest tests passed, ruff passed and the wheel built
successfully. The initial UI smoke screenshot is retained at
`runs/phase612-ui/fast-arena.png`; it is Git-ignored with other run artifacts.

Sampled peak Python RSS was 131.4 MiB; the ledger plus run files occupied
about 4.3 MiB. Sampling may miss transient RSS peaks. The recorded run stayed
within the CPU, memory, time and output limits. The event verifier checks all
10,000 IDs, seeds, ordered blocks, terminal/truncation flags, node caps and
source/model hashes without replaying completed games.

Reproduce saved statistics and verify the ledger without rerunning games:

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_phase612_portable
.\.venv\Scripts\python.exe -m scripts.verify_phase612
.\.venv\Scripts\python.exe -m scripts.verify_phase68
```
