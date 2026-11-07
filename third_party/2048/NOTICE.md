# Original 2048 reference

- Repository: https://github.com/gabrielecirulli/2048
- Fixed commit: [`478b6ec346e3787f589e4af751378d06ded4cbbc`](https://github.com/gabrielecirulli/2048/tree/478b6ec346e3787f589e4af751378d06ded4cbbc)
- Commit date: 2024-10-24 UTC. Reference inspected: 2026-11-07 JST.
- Copyright (c) 2014 Gabriele Cirulli
- License: MIT; the complete original notice is preserved in `LICENSE.txt`.

`js/game_manager.js`, `js/grid.js`, `js/tile.js`, and `LICENSE.txt` are unmodified
upstream files. `manifest.json` pins their upstream Git blob SHA-1 identifiers;
pytest verifies the exact bytes, including line endings. Keep this notice and
the upstream license when redistributing these files or the Python adaptation.

The Python mechanics in `src/learning_2048/rules.py` and the spawning and win
semantics in `env.py` are adapted from this reference. This directory is a test
oracle, not an execution dependency of the Python game. `tests/original_runner.cjs`
stubs browser input, rendering, and persistence while executing the original
mechanics unchanged. Movement-only tests replace spawning with a no-op; full-step
and full-game tests preserve spawning and supply identical random draws.

Compatibility scope and intentional API differences are documented in the root README.
