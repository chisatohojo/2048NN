# CINEMA release — original electronic score

Source: `scripts/cinema_release.py`, `music()` and the mixing envelope in `main()`.
No external recordings, samples, vocals, or third-party music are used.
The score is synthesized from sine waves and deterministic noise (seed 20484096),
at 120 BPM. Bass, arpeggios, and percussion gradually intensify during the final
attack; the goal resolves to a C-major chord. Notes have smooth amplitude
envelopes. The music is continuous synthesis, not pasted audio loops.

The PCM mix is `runs/cinema-release/release.wav`; the original synthesized effects
are retained separately in `effects.wav`. BGM ducks around the existing effects,
with smooth attack/release, a one-second opening fade and a three-second end fade.
The measured source PCM peak is stored in `artifacts/cinema-release/edit-plan.json`.

The original generated BGM is dedicated under **CC0 1.0 Universal**:
<https://creativecommons.org/publicdomain/zero/1.0/>.
To the extent possible under law, rights in this newly generated score are waived.
YouTube use, editing, and commercial reuse are permitted without attribution.
This dedication applies to the generated music, not to unrelated project assets.
The generation source SHA-256 and the PCM SHA-256 are recorded with the release audit.
