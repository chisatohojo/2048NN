"""Export timing and audio must use the same integer-frame timeline."""

import wave

import numpy as np
import pytest

from learning_2048.cinema.offline import export, soundtrack


def test_audio_has_exactly_800_samples_per_video_frame(tmp_path):
    path = tmp_path / "tones.wav"
    soundtrack(path, 60, [[2, "goal"]])
    with wave.open(str(path)) as audio:
        assert audio.getframerate() == 48000
        assert audio.getnframes() == 48000
        data = np.frombuffer(audio.readframes(48000), dtype="<i2")
    assert not data[:1600].any()
    assert data[1601:3000].any()


def test_no_events_produces_silence_not_invented_sound(tmp_path):
    path = tmp_path / "silent.wav"
    soundtrack(path, 12, [])
    with wave.open(str(path)) as audio:
        assert audio.getnframes() == 9600
        assert not np.frombuffer(audio.readframes(9600), dtype="<i2").any()


def test_completed_film_is_never_overwritten(tmp_path):
    path = tmp_path / "final.mp4"
    path.write_bytes(b"frozen")
    with pytest.raises(FileExistsError):
        export("not-read.json", path)
    assert path.read_bytes() == b"frozen"
