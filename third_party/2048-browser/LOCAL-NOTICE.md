# Unmodified original browser assets

Repository: https://github.com/gabrielecirulli/2048

Fixed commit: `478b6ec346e3787f589e4af751378d06ded4cbbc` (same as Phase 0).
All 33 upstream files are byte-for-byte originals; hashes and archive SHA-256 are in
`UPSTREAM-MANIFEST.json`. Copyright (c) 2014 Gabriele Cirulli; MIT license in `LICENSE.txt`.
The original artwork, styling, keyboard handling, random generator, storage and game rules remain intact.
The earlier `third_party/2048/` test oracle is untouched.

The local HTTP response for index.html inserts a separate read-only observer script
immediately before application.js. Files on disk are never patched. The constructor
proxy forwards construction and retains a private reference for snapshot reads only.
The spectator is a separate parent page. Optional fast-render mode changes CSS animation
durations only; normal viewing retains the original animations.
