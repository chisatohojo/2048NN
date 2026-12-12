# CINEMA MODE final presentation release

Video: `runs/cinema/2048-final-release.mp4` — 1920×1080, 60fps CFR,
H.264/yuv420p, AAC, faststart. Duration 425.266667 seconds; 25,516 frames.

Title 2.5 seconds, untrained display 1.5 seconds, learning cards 0.75 seconds.
The actual-play frames retain their original order. The existing 4096 merge,
goal celebration, internal values and learning curves are unchanged.
Editing uses integer source-frame ranges followed by `N/60` timestamps, with no
real-time capture. Audio effects are remapped using the same ranges (800 samples
per frame at 48kHz). The old embedded source-time counter is hidden so editorial
cuts do not appear as jumps in the playback clock. The player shows release time.

The BGM is [original procedural electronic music, CC0](cinema-release-music.md).
Its level ducks around effects and has an additional -6dB gain, smooth fades,
and no pasted loop boundaries. Music/effect balance is checked numerically;
an uninterrupted human listening session is not claimed.

The previous `2048-final.mp4` and `2048-final-fixed.mp4` remain untouched.
The release generation initially selected the old audio stream automatically;
validation caught the mismatch. The saved video was reused and remuxed with the
new mix explicitly mapped. No completed frame generation was repeated.
Intermediate mixes and failed validation records remain under `runs/cinema-release`.

Validation evidence: `artifacts/cinema-release/verification.json`, `player.json`,
`audio-review.json`, and the completion audit. Full decode, presentation timestamps,
audio/video durations, clipping, intended holds and Chrome playback/seeking are checked.
Windows Media Player and YouTube upload playback are not separately tested.

Production is a new presentation-only request, with the same 30-minute processing,
two-hour phase, two-logical-CPU, 1GiB RSS and 2GiB new-output ceilings. Completed
research and repair costs remain sealed and referenced in the cumulative ledger.
The usage-limit pause is recorded separately; the current session was not reset.
No new training, evaluation, AI changes, push, or YouTube posting took place.

Reproduction source: `scripts/cinema_release.py` (refuses to overwrite its output).
The completed MP4 can be played directly without running Python or editing tools.
