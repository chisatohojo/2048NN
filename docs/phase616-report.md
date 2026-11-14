# Phase 6.16: two-stage inference and TD consistency gate

**The training and evaluation were not started.** The requested pre-training
consistency gate found a material distinction between the existing TD target
and the specified two-ply behavior. The experiment instructions require
stopping before full training when they do not align. No conclusion about
8192 performance, a learned Stage 2, or its uncertainty is available.

## What was implemented

`learning_2048_phase61.two_stage.TwoStagePolicy` holds a private copy of the
Stage 1 V2 weights in an immutable bytes-backed NumPy array and makes an
independent Stage 2 copy. It uses the existing fast two-ply function unchanged.
The actual observed board selects the weights: rank 12 or higher selects
Stage 2, otherwise Stage 1. The selected array is passed to the entire search;
a hypothetical 4096 inside its search tree does not switch weights. The
original array and saved checkpoints are not modified. A separately loaded V2
Stage 2 array can be provided, but this phase produced no trained checkpoint.

On 10,000 newly generated synthetic boards across the five frozen models,
initial Stage 2 and the existing two-ply policy had exactly equal action
values, legal masks, node counts and selected actions. The set included 445
boards on which a virtual search move could reach 4096 while the actual board
had not. On five separate technical games, full action sequences and scores
matched the original policy. Replacing the Stage 2 copy with changed weights
also left all 9,354 tested pre-4096 moves and values unchanged. These are
technical equivalence checks, not a performance evaluation. The first
synthetic gate attempt encountered a terminal board and stopped; the generator
was corrected to ensure legal actions, and the failed attempt is retained in
`artifacts/phase616/gate-attempt.json`.

## TD mismatch

The unchanged V2 TD(0) code in `learning_2048_phase61/kernel.py` computes, after
the stochastic spawn, `max_a [merge(a) + bonus(a) + V(afterstate(a))]` as the
nonterminal bootstrap target. This is a **one-ply greedy** target. The requested
behavior instead chooses the action using `action_values2`, which incorporates
the expectation over a tile spawn and another move. Those actions can differ.

The read-only technical audit found a strict discrepancy after 4096 for each
of the five models. For example, model 0's recorded board has an existing
one-ply maximum of 20,598.39, while the one-ply value of the action chosen by
the two-ply policy is 20,222.83, a difference of 375.56. The audit records the
board, seed, scores, legal actions and both value vectors in
`artifacts/phase616/td-audit.json`. These are deliberately captured examples,
not an estimate of disagreement frequency. The model weights were checked
before and after and no learning was performed.

Using the unchanged maximum target while following a two-ply behavior policy
would be an **off-policy** update. It is not automatically mathematically
invalid, but it is not the on-policy afterstate update for the behavior that
would use the selected next action's one-ply return. The task does not specify
that off-policy interpretation and explicitly forbids changing the update
method while requiring a halt if the two do not align. Therefore this phase
does not silently choose either interpretation. A future design can explicitly
compare an authorized unchanged off-policy target against an authorized
on-policy target, with its own preregistration and tests; the latter changes
the existing update target and cannot be substituted under the present terms.

## Limits and protection

No Stage 2 training, training-state collection, independent A/Z/B evaluation,
or final-performance claim was made. There is consequently no learned 8192 or
16384 success rate, no learned-policy inference-speed comparison, no TD update
budget and no confidence interval to report. The synthetic and five-game
technical gate took 6.24 seconds in the recorded run and sampled peak RSS
127,217,664 bytes; this combines multiple checks and is not a pure inference
benchmark. It does not establish runtime for the unexecuted training design.

The Phase 6.14 verifier confirmed the 2,000-event ledger, 973 saved arrivals,
five model hashes and registered sources. Earlier historical model/log checks
also passed. The existing game, search, update, model and arena code were not
changed. Baseline 522 tests, ruff and wheel passed before changes; final
verification passed 531 tests, ruff and the wheel build. The wheel includes
the new inference module and excludes run artifacts. A separate saved-input
manifest pins 34 source, model and evidence files, and the five recorded TD
discrepancies were recalculated without running games.
