import subprocess
import wave
from unittest.mock import patch

import numpy as np
import pytest

from foley_forge.audio.onsets import _onsets_numpy, detect_onsets, read_wav_mono
from foley_forge.backends import get_backend, list_backends
from foley_forge.enhance.loudness import render_sfx_stem, run_duck, run_enhance, run_loudnorm
from foley_forge.ingest import FFmpegTimeout, extract_audio, probe
from foley_forge.models import Frame, Timeline, TimelineClip
from foley_forge.repurpose.highlights import HighlightClip, run_highlight_extract


def _write_click_wav(path, clicks=(0.5, 1.0, 1.5), sr=22050, dur=2.0):
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sr
    for c in clicks:
        s = int(c * sr)
        seg = np.exp(-(np.arange(n - s)) / (0.01 * sr)) * np.sin(2 * np.pi * 900 * t[: n - s])
        y[s:] += seg
    data = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def test_onsets_numpy_finds_clicks():
    sr = 22050
    y = np.zeros(int(2.0 * sr), dtype=np.float32)
    for c in (0.5, 1.0, 1.5):
        s = int(c * sr)
        y[s:s + 200] += np.hanning(200).astype(np.float32)
    onsets = _onsets_numpy(y, sr)
    assert len(onsets) >= 2
    assert min(abs(o - 0.5) for o in onsets) < 0.06


def test_detect_onsets_end_to_end(tmp_path):
    wav = tmp_path / "clicks.wav"
    _write_click_wav(wav)
    onsets = detect_onsets(str(wav))
    assert len(onsets) >= 2
    assert min(onsets) < 0.7


def test_mock_backend_detects_motion_and_cuts():
    black = np.zeros((120, 160, 3), dtype=np.uint8)
    white = np.full((120, 160, 3), 255, dtype=np.uint8)
    frames = [
        Frame(index=0, t=0.0, image=black),
        Frame(index=1, t=0.5, image=black.copy()),
        Frame(index=2, t=1.0, image=white, is_cut=True),   # big change + cut
        Frame(index=3, t=1.5, image=white.copy()),
    ]
    backend = get_backend("mock")
    obs = backend.caption_frames(frames)
    assert len(obs) == 4
    labels = {i.label for o in obs for i in o.interactions}
    assert "whoosh" in labels          # from the cut
    assert labels & {"impact", "movement"}   # from the motion


def test_mock_backend_empty_frames_returns_empty():
    # Guards the max([]) crash on videos where no frame decodes.
    assert get_backend("mock").caption_frames([]) == []


def test_list_backends_reports_mock_available():
    names = {n: avail for n, avail, _ in list_backends()}
    assert names["mock"] is True


def test_read_wav_mono_24bit_pcm(tmp_path):
    # Encode known signed 24-bit little-endian samples: [-8388608, 0, +4194304, +8388607, -1]
    ints = [-8388608, 0, 4194304, 8388607, -1]
    raw = b"".join(val.to_bytes(3, byteorder="little", signed=True) for val in ints)
    wav_mono = tmp_path / "pcm24_mono.wav"
    with wave.open(str(wav_mono), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(48000)
        w.writeframes(raw)

    y, sr = read_wav_mono(str(wav_mono))
    assert sr == 48000
    assert y.dtype == np.float32
    assert len(y) == 5
    assert y[0] == pytest.approx(-1.0, abs=1e-6)
    assert y[1] == pytest.approx(0.0, abs=1e-6)
    assert y[2] == pytest.approx(0.5, abs=1e-6)
    assert y[3] == pytest.approx(8388607.0 / 8388608.0, abs=1e-6)
    assert y[4] == pytest.approx(-1.0 / 8388608.0, abs=1e-7)

    # Stereo 24-bit WAV averages channels cleanly.
    stereo_ints = [8388607, -8388608, 4194304, 4194304]  # frame0 avg ~0, frame1 avg 0.5
    stereo_raw = b"".join(val.to_bytes(3, byteorder="little", signed=True) for val in stereo_ints)
    wav_stereo = tmp_path / "pcm24_stereo.wav"
    with wave.open(str(wav_stereo), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(3)
        w.setframerate(44100)
        w.writeframes(stereo_raw)

    ys, srs = read_wav_mono(str(wav_stereo))
    assert srs == 44100
    assert ys.dtype == np.float32
    assert len(ys) == 2
    assert ys[0] == pytest.approx(0.0, abs=1e-5)
    assert ys[1] == pytest.approx(0.5, abs=1e-6)

    # Unsupported sample width raises ValueError cleanly.
    wav_bad = tmp_path / "bad_sw.wav"
    with wave.open(str(wav_bad), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(16000)
        w.writeframes(b"\x80" * 16)
    with patch.object(wave.Wave_read, "getsampwidth", return_value=5):
        with pytest.raises(ValueError, match="Unsupported WAV sample width"):
            read_wav_mono(str(wav_bad))


def test_ffmpeg_and_ffprobe_timeout_handling(tmp_path):
    dummy = tmp_path / "dummy.mp4"
    dummy.write_bytes(b"0000")

    with (
        patch("shutil.which", return_value="ffmpeg"),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired("ffprobe", 1.5)) as mock_run,
    ):
        with pytest.raises(FFmpegTimeout):
            probe(str(dummy), timeout=1.5)
        assert mock_run.call_args.kwargs["timeout"] == 1.5

        assert extract_audio(str(dummy), str(tmp_path / "out.wav"), timeout=2.5) is None
        assert mock_run.call_args.kwargs["timeout"] == 2.5

        assert run_highlight_extract(dummy, tmp_path / "hl.mp4", HighlightClip(0.0, 2.0, 1.0), timeout=3.5) is False
        assert mock_run.call_args.kwargs["timeout"] == 3.5

        assert run_loudnorm(str(dummy), str(tmp_path / "norm.wav"), timeout=4.5) is False
        assert mock_run.call_args.kwargs["timeout"] == 4.5

        assert run_duck(str(dummy), str(dummy), str(tmp_path / "duck.wav"), timeout=5.5) is False
        assert mock_run.call_args.kwargs["timeout"] == 5.5

        tl = Timeline(fps=30.0)
        tl.add(TimelineClip(name="s", media_path="s.wav", start=0.0, duration=0.5))
        assert render_sfx_stem(tl, str(tmp_path / "stem.wav"), timeout=6.5) is None
        assert mock_run.call_args.kwargs["timeout"] == 6.5

        enh = run_enhance(str(dummy), str(tmp_path / "enh.wav"), timeout=7.5)
        assert enh.executed is True
        assert enh.success is False
        assert "timed out" in enh.error.lower()
        assert mock_run.call_args.kwargs["timeout"] == 7.5
