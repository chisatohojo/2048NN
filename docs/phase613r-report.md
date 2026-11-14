# Phase 6.13R: checkpoint recovery and completed long-play evaluation

The 5,000-game preregistered Phase 6.13 evaluation is complete. It uses the
same five frozen models, two-ply search, seeds, 12,000-move limit and analysis
as the original plan; no model was trained or selected. The original 368 games
were retained and the interrupted game 73/3 continued from its verified
2,000-move state. There are 4,632 newly completed games and no duplicate IDs.

## Failure and recovery

The original error was `PermissionError [WinError 5]` in `os.replace`, from
`runs/phase613-independent/checkpoint.tmp` to `checkpoint.json`. The original
trace was available in the execution transcript, but no separate raw error log
was found. Both files could be opened exclusively for reading during recovery;
the account's directory ACL includes full control. Neither establishes the
conditions at failure time. A transient sharing conflict, permissions and
security software are possible explanations, but none was established.

The 368-event journal, both checkpoints, plan, frozen source and related reports
were copied to `runs/phase613r-evidence`, checked against the original SHA-256
before and after copying, and marked read-only. The manifest is also recorded
in `artifacts/phase613r/manifest.json`. The original journal hash remains
`2ff9b677b6824b6755f9c06732386f337b1e9ce17a22a8385f44c146015277a9`.
The 1,000- and 2,000-step states were independently reconstructed with the
frozen game/search kernel and random streams; board, actions, score, paid flag,
tile history, empty cells, scores and node counts matched. The 2,000-step
temporary checkpoint hash is recorded in `artifacts/phase613r/replay-audit.json`.

The original runner is unchanged and was not rerun. The recovery runner writes
new uniquely numbered `.data` files with exclusive creation, flush and fsync,
checks their bytes, and then writes a separate SHA-256 `.commit` record. It
never replaces existing files. The commit records are the continuation ledger;
an orphan, malformed record, hash mismatch, duplicate name or sequence gap
stops execution. An interrupted write can leave an unresolved file requiring
manual inspection; it is not silently promoted. Fault injection covered partial
writes and permission failures before commit, tampering, duplicate creation and
actual game-segment persistence and resume. The tests model a denied/locked
write; they do not establish the original Windows error's cause.

The recovery code and plan were committed at `080934c` before continuation.
The registered Phase 6.13 game, search and analysis sources match their frozen
hashes. The recovery engine calls the same `advance` kernel and reproduces the
original state bookkeeping; a technical game matched the original action
sequence and outcome. The new records are in the Git-ignored
`runs/phase613r-continuation` directory. Recovery is separate from evaluation;
the full preflight test run took 91.74 seconds, while the total recovery-work
wall time was not separately instrumented.

## Results

All horizons below refer to the **same 5,000 trajectories**, not independent
groups. Games that ended naturally earlier retain their cumulative result.

| Moves | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| 4,000 | 4,727 (94.54%) | 2,404 (48.08%) | 47 (0.94%) | 0 |
| 8,000 | 4,727 (94.54%) | 2,404 (48.08%) | 49 (0.98%) | 0 |
| 12,000 | 4,727 (94.54%) | 2,404 (48.08%) | 49 (0.98%) | 0 |

Two games reached 8192 after 4,000 moves; neither additional 8192 nor any
16384 was reached after 8,000. This is an effect of longer observation, not a
change in policy. The five model 8192 rates at 12,000 are 1.0%, 0.6%, 0.5%,
0.9% and 1.9%; the model-level t 95% interval is 0.292–1.668%. The separate
common-seed cluster bootstrap 95% interval is 0.72–1.24%. For 4096, the
corresponding intervals are 43.77–52.39% and 46.64–49.48%. They measure
different uncertainty sources and are not a joint interval. Zero 16384 events
do not imply impossibility; the one-sided 95% upper bound is 0.299% for at
least one of these five fixed models succeeding on a new seed cluster, not a
per-model bound.

The median first-reach moves were 1,053 for 2048, 1,908 for 4096 and 3,793
for 8192. Among the 49 games that reached 8192, all ended naturally and none
reached 16384; subsequent survival had median 1,274 moves, mean 1,174 and range
9–2,241. All 5,000 games ended naturally; no game was truncated at 12,000. A
total of 56 games exceeded 4,000 moves and none exceeded 8,000.

The original three and continuation 46 high-tile snapshots were replayed using
their actions, seeds, model hashes and saved random states, then continued to
their recorded outcome. The committed records and their hashes were checked,
all IDs were ordered and unique, and analysis was reproduced without rerunning
the games. The canonical combined-event hash is
`6e2beb700df547f8c93ff46585fbd9f1693277fd811aa952f8c815fa9250fc17`.

## Resources and validation

The cumulative evaluation budget was 1,199.77 seconds, including the prior
182.235 seconds and its 120-second conservative preflight reservation; no
reset occurred. Peak sampled process RSS was 134,316,032 bytes (128.1 MiB), and
the continuation directory was 322,246,661 bytes. One CPU thread was used.
The saved segment-time sum was 723.51 seconds, but the recovery segment timing
also includes Python bookkeeping and is not a directly comparable pure-search
benchmark. All resource limits were met.

Historical model and log verifiers for Phases 6.7, 6.8, 6.11, 6.12 and 6.13
passed. All 513 pytest tests passed, ruff passed and the wheel built successfully.
The 99-board UI and its defaults were not changed. A future experiment on 16384
would need new, separately planned seeds and a suitable budget; these evaluation
states must not be used for training without permission.
