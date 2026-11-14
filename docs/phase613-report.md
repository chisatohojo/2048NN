# Phase 6.13: long-play evaluation stopped on checkpoint error

**Partial, not a completed independent evaluation.** After 368 of 5,000 games,
Windows returned `PermissionError: [WinError 5]` when replacing
`runs/phase613-independent/checkpoint.json` with `checkpoint.tmp`. The process
stopped and its lock was removed. The reason Windows denied the operation is
unknown. Neither checkpoint, the temporary file nor the ledger was removed or
overwritten after the failure. The registered evaluation source was not changed.
The failed game is `73/3`: the checkpoint contains 1,000 moves and the temporary
file 2,000. Independently replaying their difference reproduced the board,
actions, score and other recorded trajectory arrays. Their hashes are in
`artifacts/phase613/interruption-audit.json`. A future recovery must first
resolve the operating-system failure and audit both files, the ledger, frozen
code and accumulated budget; it must not silently replace the newer state or
rerun completed games. **Do not invoke the registered runner as-is:** its next
checkpoint write would open `checkpoint.tmp` for writing and destroy the newer
candidate state. Recovery needs a separately reviewed procedure that preserves
both files and keeps the original evaluation's source provenance explicit.

The preregistration commit is `66aef0e`. Five models and all 17 registered
source/input hashes still match. All 368 recorded IDs are in the registered
order; 73 complete five-model seed blocks (365 games) enter the statistics
below. Three further completed games are preserved, but excluded from these
matched-block summaries. The full ledger SHA-256 is
`2ff9b677b6824b6755f9c06732386f337b1e9ce17a22a8385f44c146015277a9`.

| Horizon | 2048 | 4096 | 8192 | 16384 |
|---|---:|---:|---:|---:|
| 4,000 | 340/365 | 173/365 | 3/365 | 0/365 |
| 8,000 | 340/365 | 173/365 | 3/365 | 0/365 |
| 12,000 | 340/365 | 173/365 | 3/365 | 0/365 |

All 365 naturally ended before 8,000 moves; four lasted beyond 4,000. The three
8192 games reached it at moves 3,790, 3,755 and 3,752, and then survived 1,029,
1,328 and 789 moves respectively before natural game over. Thus all three of
these conditional cases ended naturally, none was censored and none reached
16384. The three high-tile snapshots were replayed from their action prefixes,
model hashes and random streams, and continued to the recorded terminal score
and tile. These observations do not show that 16384 is impossible.

At 4,000 moves, the 4096 rate is 47.40%; the five-model t interval is
[39.73%, 55.06%] and the separately resampled common-game-seed cluster interval
is [42.19%, 52.88%]. The 8192 rate is 0.82% (3 games); its model interval is
[-0.11%, 1.75%] and seed-cluster interval [0%, 1.92%]. The t interval is not
clipped to a probability range. With zero 16384 successes, the one-sided 95%
upper bound is 4.02% for at least one of the five fixed models succeeding on a
new seed, using 73 independent seed clusters. It is not a per-model bound.
These intervals describe different uncertainty sources and are not joint.
All statistics are exploratory partial results, not claims of an effect or a
completed independent evaluation. Horizon outcomes are from the same games.

The failure occurred at registered elapsed 182.235 s, including the conservative
120 s preflight reservation; sampled peak process RSS was 128,577,536 bytes.
The 365 games used 52.28 s of measured search/segment time and averaged 2,378
moves. All run files total about 0.31 MB. The 2-hour, 1-GiB and 2-GiB limits
were not reached. No reset or extension of the experimental clock was made.

Before evaluation, 503 baseline tests, ruff and wheel succeeded. On independent
technical seeds the old and new trajectories, actions and score matched, and a
4,000-move game matched exactly across old, uninterrupted and resumed paths.
The RNG stream prefix and saved PCG64 cursor/state were also tested. The legacy
Phase 6.8, 6.10, 6.11 and 6.12 verifiers passed, retaining historical model and
ledger checks. The existing arena settings and game/search implementations were
not changed. Final validation: **506 pytest tests passed**, ruff passed, and
the wheel built successfully with the project `uv` tool. The technical
high-tile test uses an artificial board solely to test snapshot continuation;
the three evaluation snapshots above came from actual legal games.
