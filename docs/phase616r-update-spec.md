# Phase 6.16R: on-policy afterstate TD(0) specification

Let `x_t` be the board immediately after an actual legal move and merge, before
the random tile spawn. Let `s_{t+1}` be the next observed board after that
spawn. Values `V_w(x)` use the existing 17 V2 tuples. The 2048 bonus is 4096
once, only if the next actual merge first reaches 2048; there is no additional
4096 or 8192 bonus. Merge score and bonus are kept separately. Discount is 1.

For a nonterminal next board, evaluate the existing two-ply Expectimax using
the current weights and the existing tie-break uniform, and select `a_next`.
Let `x_next` be the afterstate of **that selected move** and `r_next` its merge
score plus any first-2048 bonus. Before modifying the weights, compute

`target = r_next + V_w(x_next)` and `delta = target - V_w(x_t)`.

Then add `alpha * delta / 17` to each active V2 tuple weight, using the same
address and duplicate-feature handling as the original learner. The selected
`a_next` is cached and actually executed after the update; it is not selected
again under the modified weights. Its board is an actual future afterstate, not
a hypothetical chance-node board. The two-ply search value is used to choose
the action only, never directly as the TD target. The current move's merge
score was already accounted for before `x_t` and is not counted again here.

At a natural terminal state, no next action exists and target is zero. At an
external time or update limit the state is not treated as terminal: target and
pending next action are computed before stopping. If the episode is resumed,
the cached action, board, paid flag, random-stream position and weights must
all be restored; if the limit ends the episode permanently, the hypothetical
next action is not executed. This is the only exception to execution of a
cached action. No update is made to a Stage 1 afterstate, including the move
that first creates 4096; training begins from the post-spawn observed 4096
state with an independent Stage 2 copy. Only the actually observed board
selects the stage, so hypothetical search nodes never switch stages.

The original one-ply max target remains unchanged. This method updates online:
each cached action is selected under the then-current Stage 2 weights, followed
by a TD update, and later choices use subsequently updated weights. It is not a
fixed-teacher dataset. Numerical errors or weights outside the existing bounds
cause a stop. The counts for ranks 12, 13 and 14 record active tuple features
whose afterstate contains at least the corresponding rank; counts are update
occurrences, not independent observations.
