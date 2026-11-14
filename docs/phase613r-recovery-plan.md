# Phase 6.13R recovery plan

Phase 6.13 evaluation parameters, model files and frozen game/search sources
remain unchanged. The original 368-event ledger and both checkpoint files are
read-only inputs; the original runner is not invoked. A separate directory uses
exclusive-create checkpoint data files and exclusive-create SHA-256 commit
records, read back after fsync. The commit records are the continuation ledger.
Existing files are never replaced or removed. A missing, malformed or orphaned
record stops recovery for inspection. A crash may leave an orphan file; it is
not a committed checkpoint and is never automatically adopted. Each completed
game produces exactly one `_event` inside its last committed checkpoint.

The 2,000-move temporary file for game 73/3 is adopted only after matching its
registered SHA and replaying the 0–1,000 and 1,000–2,000 move segments against
the frozen kernel, including board, moves, score, paid flag, ranks, empty cells,
score history, nodes and terminal state. The old checkpoint is retained. The
original 368 ordered event IDs are checked before starting and are never rerun.
New events begin at 73/3 in the original seed-major, model-minor order. Analysis
uses `scripts.analyze_phase613.analyze`, unchanged from the preregistration.

The resumed budget starts at 182.235 seconds, as recorded in the newer temporary
file. The existing 6,900-second operational cutoff, 1 GiB RSS and 2 GiB output
limits and single thread remain in effect. If a resumed process terminates and
is started again, wall time since its most recent committed checkpoint is
conservatively charged to the cumulative budget. An unresolved process lock,
partial checkpoint or inconsistency causes a safe stop. Recovery tests and
the backup are accounted separately from evaluation.

The WinError 5 occurred on `os.replace(checkpoint.tmp, checkpoint.json)`. No
process was holding the evaluation runner during the audit, and directory ACLs
show the account has full control. Neither fact establishes the cause at the
time of failure: transient sharing, access restrictions, third-party security
software and other operating-system failures remain unproven possibilities.
The raw exception traceback was available in the previous execution transcript;
no independent raw error log was found. A labelled transcript excerpt and
hash-verified copies of all discovered inputs were preserved separately.
