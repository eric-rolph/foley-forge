"""Unit, real-WAV, and Typer CLI tests for v0.3 Talking-Head Toolkit:
- captions: dataclasses, pluggable backends, SRT/WebVTT export, ffmpeg burn-in
- silence: pure-NumPy RMS/VAD speech-activity detection, keep-spans, jump-cuts, EDL/Timeline export
- fillers: word-timestamp single & multi-word filler detection, margin clamping, cut plans, ffmpeg removal
- CLI subcommands: captions, trim-silence, cut-fillers (--dry-run, --json, and real ffmpeg)
"""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from foley_forge.cli import app
from foley_forge.talking_head import (
    CaptionSegment,
    FillerMatch,
    TimeSpan,
    TranscriptResult,
    WordTiming,
    build_burn_in_cmd,
    build_filler_cut_plan,
    build_jump_cut_cmd,
    build_remove_fillers_cmd,
    build_silence_trim_plan,
    compute_cut_spans,
    compute_keep_spans,
    detect_filler_spans,
    detect_speech_spans,
    detect_speech_spans_from_samples,
    escape_ffmpeg_subtitles_path,
    export_spans_edl,
    format_srt,
    format_srt_timestamp,
    format_vtt,
    format_vtt_timestamp,
    get_wav_duration,
    is_faster_whisper_available,
    load_transcript,
    resolve_transcription_backend,
    run_burn_in,
    run_jump_cut,
    run_remove_fillers,
    save_transcript,
    spans_to_timeline,
    transcribe,
    write_captions,
    write_spans_edl,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")

runner = CliRunner()


def _write_wav(path: Path, y: np.ndarray, sr: int = 16000) -> None:
    data = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def _make_speech_wav(
    path: Path,
    active_spans: list[tuple[float, float]],
    duration: float = 5.0,
    sr: int = 16000,
    amplitude: float = 0.5,
) -> Path:
    """Synthesize a mono PCM WAV with 440 Hz tone bursts at ``active_spans`` and silence elsewhere."""
    n = int(round(duration * sr))
    y = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / sr
    for s0, s1 in active_spans:
        i0 = max(0, int(round(s0 * sr)))
        i1 = min(n, int(round(s1 * sr)))
        if i1 > i0:
            y[i0:i1] = amplitude * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])
    _write_wav(path, y, sr=sr)
    return path


def _sample_filler_transcript() -> TranscriptResult:
    words = [
        WordTiming("Hello", 0.10, 0.45),
        WordTiming("um,", 0.55, 0.80),
        WordTiming("welcome", 0.82, 1.25),
        WordTiming("to", 1.28, 1.40),
        WordTiming("you", 1.50, 1.65),
        WordTiming("know", 1.68, 1.95),
        WordTiming("foley", 2.10, 2.50),
        WordTiming("uhh!", 2.60, 2.95),
        WordTiming("forge.", 3.05, 3.60),
    ]
    seg = CaptionSegment(
        start=0.10,
        end=3.60,
        text=" ".join(w.word for w in words),
        words=words,
    )
    return TranscriptResult(
        segments=[seg],
        language="en",
        backend="mock",
        duration=4.0,
        source_path="talk.wav",
    )


# ---------------------------------------------------------------------------
# Captions: timestamps, SRT/WebVTT export, serialization, backends, burn-in
# ---------------------------------------------------------------------------

def test_caption_timestamp_formatting_and_rounding():
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_vtt_timestamp(0.0) == "00:00:00.000"
    assert format_srt_timestamp(-2.5) == "00:00:00,000"
    assert format_srt_timestamp(3661.505) == "01:01:01,505"
    assert format_vtt_timestamp(3661.505) == "01:01:01.505"
    # Critical rounding check: 0.9999s must roll over to 00:00:01,000, never 00:00:00,1000.
    assert format_srt_timestamp(0.9999) == "00:00:01,000"
    assert format_vtt_timestamp(59.9999) == "00:01:00.000"


def test_format_srt_and_vtt_and_write_captions(tmp_path):
    tr = TranscriptResult(
        segments=[
            CaptionSegment(start=0.0, end=1.5, text="First line."),
            CaptionSegment(start=1.6, end=2.0, text="   "),  # blank skipped
            CaptionSegment(start=2.25, end=4.125, text="Second line!"),
        ],
        duration=4.2,
    )

    srt = format_srt(tr)
    assert srt == (
        "1\n"
        "00:00:00,000 --> 00:00:01,500\n"
        "First line.\n\n"
        "2\n"
        "00:00:02,250 --> 00:00:04,125\n"
        "Second line!\n"
    )

    vtt = format_vtt(tr)
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.500\nFirst line." in vtt
    assert "00:00:02.250 --> 00:00:04.125\nSecond line!" in vtt

    # Empty transcript.
    assert format_srt([]) == ""
    assert format_vtt([]) == "WEBVTT\n"

    srt_path = write_captions(tr, tmp_path / "sub.srt", fmt="srt")
    vtt_path = write_captions(tr, tmp_path / "sub.vtt", fmt="vtt")
    assert srt_path.read_text(encoding="utf-8") == srt
    assert vtt_path.read_text(encoding="utf-8") == vtt

    with pytest.raises(ValueError, match="Unsupported caption format"):
        write_captions(tr, tmp_path / "sub.ass", fmt="ass")


def test_transcript_roundtrip_and_loader_formats(tmp_path):
    tr = _sample_filler_transcript()
    json_path = save_transcript(tr, tmp_path / "transcript.json")
    loaded = load_transcript(json_path)
    assert loaded.duration == pytest.approx(4.0)
    assert len(loaded.segments) == 1
    assert len(loaded.words) == 9
    assert loaded.words[1].word == "um,"

    # Flat WhisperX-style {"words": [...]} JSON.
    wx_path = tmp_path / "wx.json"
    wx_path.write_text(
        json.dumps({"words": [{"word": "uh", "start": 0.2, "end": 0.4, "score": 0.9}]}),
        encoding="utf-8",
    )
    loaded_wx = load_transcript(wx_path)
    assert len(loaded_wx.words) == 1
    assert loaded_wx.words[0].word == "uh"
    assert loaded_wx.words[0].confidence == pytest.approx(0.9)

    # SRT & VTT loading into TranscriptResult.
    srt_p = write_captions(tr, tmp_path / "tr.srt", fmt="srt")
    loaded_srt = load_transcript(srt_p)
    assert len(loaded_srt.segments) == 1
    assert "welcome" in loaded_srt.text
    # iter_words(estimate_missing=True) creates proportional words from segment text.
    est = loaded_srt.iter_words(estimate_missing=True)
    assert len(est) == 9

    vtt_p = write_captions(tr, tmp_path / "tr.vtt", fmt="vtt")
    loaded_vtt = load_transcript(vtt_p)
    assert len(loaded_vtt.segments) == 1

    with pytest.raises(FileNotFoundError):
        load_transcript(tmp_path / "missing.json")


def test_transcription_backends_and_mock_wav_alignment(tmp_path):
    # Unknown backend raises ValueError.
    with pytest.raises(ValueError, match="Unknown transcription backend"):
        resolve_transcription_backend("bogus")

    # Mock backend on non-existent path works offline (dry-run friendly).
    tr_dry = transcribe("nonexistent_demo.mp4", backend="mock")
    assert tr_dry.backend == "mock"
    assert len(tr_dry.segments) == 2
    assert len(tr_dry.words) > 0

    # Mock backend on real WAV aligns segments to actual speech bursts.
    wav = _make_speech_wav(tmp_path / "speech.wav", [(0.5, 1.5), (3.0, 4.0)], duration=5.0)
    tr_wav = transcribe(str(wav), backend="mock")
    assert len(tr_wav.segments) == 2
    assert tr_wav.segments[0].start == pytest.approx(0.5, abs=0.05)
    assert tr_wav.segments[0].end == pytest.approx(1.5, abs=0.05)
    assert tr_wav.segments[1].start == pytest.approx(3.0, abs=0.05)
    assert tr_wav.segments[1].end == pytest.approx(4.0, abs=0.05)
    assert len(tr_wav.words) == 8

    # Silent WAV produces 0 segments with real duration.
    silent = _make_speech_wav(tmp_path / "silent.wav", [], duration=2.0)
    tr_silent = transcribe(str(silent), backend="mock")
    assert tr_silent.segments == []
    assert tr_silent.duration == pytest.approx(2.0, abs=0.02)

    # Custom pluggable runner.
    custom = transcribe(
        "clip.mp4",
        custom_runner=lambda path, **kw: TranscriptResult(
            segments=[CaptionSegment(0.0, 1.0, "Custom caption")],
            backend="custom",
            duration=1.0,
            source_path=path,
        ),
    )
    assert custom.backend == "custom"
    assert custom.text == "Custom caption"

    # Auto resolves cleanly without crashing whether faster-whisper is installed or not.
    expected = "faster-whisper" if is_faster_whisper_available() else "mock"
    assert resolve_transcription_backend("auto") == expected
    if not is_faster_whisper_available():
        with pytest.raises(RuntimeError, match="faster-whisper is not installed"):
            resolve_transcription_backend("faster-whisper")


def test_burn_in_command_builder_and_path_escaping():
    esc = escape_ffmpeg_subtitles_path(r"C:\Users\bob's\clips\sub.srt")
    assert esc == r"C\:/Users/bob\'s/clips/sub.srt"

    cmd = build_burn_in_cmd("in.mp4", "subs/out.srt", "burned.mp4")
    assert cmd[0] == "ffmpeg"
    vf = cmd[cmd.index("-vf") + 1]
    assert vf == "subtitles='subs/out.srt'"
    assert "-c:a" in cmd and cmd[cmd.index("-c:a") + 1] == "copy"

    styled = build_burn_in_cmd(
        "in.mp4", "out.srt", "burned.mp4", force_style="FontSize=24,PrimaryColour=&HFFFFFF&"
    )
    vf_styled = styled[styled.index("-vf") + 1]
    assert "force_style='FontSize=24,PrimaryColour=&HFFFFFF&'" in vf_styled

    # Escapes FFmpeg filtergraph delimiters [ ] , ; in subtitle path.
    esc_special = escape_ffmpeg_subtitles_path(r"C:\clips\[1],a;b\sub.srt")
    assert esc_special == r"C\:/clips/\[1\]\,a\;b/sub.srt"
    with pytest.raises(ValueError):
        escape_ffmpeg_subtitles_path("bad\npath.srt")

    # Allows valid ASS style pairs with spaces / single-char values.
    styled_space = build_burn_in_cmd(
        "in.mp4", "out.srt", "burned.mp4", force_style="FontName=Segoe UI,Bold=1"
    )
    assert "force_style='FontName=Segoe UI,Bold=1'" in styled_space[styled_space.index("-vf") + 1]

    # Rejects filtergraph injection characters/syntax in force_style.
    for bad_style in (
        "FontSize=24;drawtext=text=pwn",
        "FontSize=24\ndrawtext=text=pwn",
        "FontSize=24\rdrawtext=text=pwn",
        "FontSize=24[out]",
        "FontSize=24',drawtext=text=pwn",
        "FontSize=24\\',drawtext=text=pwn",
        "FontSize=24,drawtext=text=pwn",
        "FontSize=24,null",
        "FontSize=24,FontName=a:b",
        "FontSize=24,",
        "FontSize=",
    ):
        with pytest.raises(ValueError):
            build_burn_in_cmd("in.mp4", "out.srt", "burned.mp4", force_style=bad_style)


def test_ffmpeg_timeout_handling_talking_head(tmp_path, monkeypatch):
    import subprocess
    from unittest.mock import patch

    with (
        patch("shutil.which", return_value="ffmpeg"),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 1.0)) as mock_run,
    ):
        assert run_burn_in("in.mp4", "sub.srt", str(tmp_path / "burn.mp4"), timeout=1.0) is False
        assert mock_run.call_args.kwargs["timeout"] == 1.0

        assert run_jump_cut("in.wav", str(tmp_path / "jump.wav"), [TimeSpan(0.0, 1.0)], timeout=2.0) is False
        assert mock_run.call_args.kwargs["timeout"] == 2.0

        assert run_remove_fillers(
            "in.wav",
            str(tmp_path / "clean.wav"),
            [FillerMatch("um", 0.2, 0.4, 0.2, 0.4)],
            duration=2.0,
            timeout=3.0,
        ) is False
        assert mock_run.call_args.kwargs["timeout"] == 3.0


@requires_ffmpeg
def test_burn_in_real_ffmpeg(sample_video, tmp_path):
    import subprocess

    filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    if "subtitles" not in filters.stdout:
        pytest.skip("ffmpeg built without libass subtitles filter")
    srt = write_captions(
        [CaptionSegment(0.2, 2.5, "Talking head subtitle test")],
        tmp_path / "cap.srt",
        fmt="srt",
    )
    out_mp4 = tmp_path / "burned.mp4"
    ok = run_burn_in(str(sample_video), str(srt), str(out_mp4))
    assert ok is True
    assert out_mp4.exists() and out_mp4.stat().st_size > 0

    # Subtitle path containing filtergraph delimiters [, ], ,, ; works end-to-end.
    tricky_srt = write_captions(
        [CaptionSegment(0.2, 2.0, "Special path test")],
        tmp_path / "sub[1],a;b.srt",
        fmt="srt",
    )
    out_tricky = tmp_path / "burned_tricky.mp4"
    ok_tricky = run_burn_in(
        str(sample_video),
        str(tricky_srt),
        str(out_tricky),
        force_style="FontSize=20,PrimaryColour=&HFFFFFF&",
    )
    assert ok_tricky is True
    assert out_tricky.exists() and out_tricky.stat().st_size > 0


# ---------------------------------------------------------------------------
# Silence / dead-air detection, keep spans, jump-cuts, EDL/Timeline export
# ---------------------------------------------------------------------------

def test_detect_speech_spans_real_wav_and_parameters(tmp_path):
    # Two clear speech bursts separated by 1.2s silence, plus a tiny 0.15s pause inside burst 2.
    wav = _make_speech_wav(
        tmp_path / "talk.wav",
        [(0.6, 1.6), (2.8, 3.4), (3.55, 4.2)],
        duration=5.0,
    )
    assert get_wav_duration(wav) == pytest.approx(5.0, abs=0.01)

    # With min_silence=0.4, the 0.15s internal gap is bridged -> 2 speech spans.
    spans = detect_speech_spans(wav, threshold_db=-35.0, min_silence=0.4)
    assert len(spans) == 2
    assert spans[0].start == pytest.approx(0.6, abs=0.04)
    assert spans[0].end == pytest.approx(1.6, abs=0.04)
    assert spans[1].start == pytest.approx(2.8, abs=0.04)
    assert spans[1].end == pytest.approx(4.2, abs=0.04)

    # With tighter min_silence=0.1, all 3 bursts stay distinct.
    split_spans = detect_speech_spans(wav, threshold_db=-35.0, min_silence=0.1)
    assert len(split_spans) == 3

    # Margin expands spans and clamps cleanly to [0, duration].
    padded = detect_speech_spans(wav, threshold_db=-35.0, min_silence=0.4, margin=0.2)
    assert padded[0].start == pytest.approx(0.4, abs=0.04)
    assert padded[0].end == pytest.approx(1.8, abs=0.04)

    # Pure silence -> no spans.
    assert detect_speech_spans_from_samples(np.zeros(16000, dtype=np.float32), 16000) == []
    assert detect_speech_spans_from_samples(np.zeros(0, dtype=np.float32), 16000) == []

    # Invalid parameters raise ValueError.
    with pytest.raises(ValueError, match="sample rate"):
        detect_speech_spans_from_samples(np.zeros(100), 0)
    with pytest.raises(ValueError, match="min_silence"):
        detect_speech_spans_from_samples(np.zeros(100), 16000, min_silence=-0.1)
    with pytest.raises(ValueError, match="margin"):
        detect_speech_spans_from_samples(np.zeros(100), 16000, margin=-0.1)


def test_compute_keep_and_cut_spans_and_jump_cut_cmd():
    speech = [TimeSpan(0.05, 1.0), TimeSpan(1.2, 2.0), TimeSpan(4.0, 4.95)]
    keep = compute_keep_spans(speech, duration=5.0, margin=0.1, min_silence=0.4)
    # 0.05..1.0 and 1.2..2.0 are bridged (gap 0.2 < 0.4), expanded by 0.1 -> [0.0, 2.1] and [3.9, 5.0].
    assert len(keep) == 2
    assert (keep[0].start, keep[0].end) == (0.0, 2.1)
    assert (keep[1].start, keep[1].end) == (3.9, 5.0)

    cuts = compute_cut_spans(keep, duration=5.0)
    assert len(cuts) == 1
    assert (cuts[0].start, cuts[0].end) == (2.1, 3.9)

    # Empty keep spans -> [].
    assert build_jump_cut_cmd("a.wav", "b.wav", []) == []

    # Audio-only multi-span WAV command includes pcm_s16le & concat=n=2:v=0:a=1.
    cmd_a = build_jump_cut_cmd("in.wav", "out.wav", keep)
    fc_a = cmd_a[cmd_a.index("-filter_complex") + 1]
    assert "atrim=start=0.0000:end=2.1000" in fc_a
    assert "concat=n=2:v=0:a=1[outa]" in fc_a
    assert "pcm_s16le" in cmd_a

    # Video+audio multi-span MP4 command includes trim + atrim + concat=n=2:v=1:a=1.
    cmd_v = build_jump_cut_cmd("in.mp4", "out.mp4", keep)
    fc_v = cmd_v[cmd_v.index("-filter_complex") + 1]
    assert "[0:v]trim=start=0.0000:end=2.1000" in fc_v
    assert "concat=n=2:v=1:a=1[outv][outa]" in fc_v
    assert "-c:v" in cmd_v

    # Single span skips concat.
    cmd_single = build_jump_cut_cmd("in.wav", "out.wav", [keep[0]])
    fc_s = cmd_single[cmd_single.index("-filter_complex") + 1]
    assert "concat=" not in fc_s

    # SilenceTrimPlan summary & dict.
    plan = build_silence_trim_plan("in.wav", "out.wav", speech, duration=5.0, margin=0.1, min_silence=0.4)
    assert plan.kept_duration == pytest.approx(3.2)
    assert plan.removed_duration == pytest.approx(1.8)
    assert "2 keep span(s)" in plan.summary()
    assert plan.to_dict()["removed_duration"] == pytest.approx(1.8)


def test_edl_and_timeline_span_export(tmp_path):
    keep = [TimeSpan(1.0, 3.0, label="keep"), TimeSpan(5.0, 7.5, label="keep")]
    edl = export_spans_edl(keep, "interview.mp4", fps=30.0)
    assert "TITLE: FOLEY_FORGE_TRIM" in edl
    assert "FCM: NON-DROP FRAME" in edl
    assert "00:00:01:00 00:00:03:00 00:00:00:00 00:00:02:00" in edl
    assert "00:00:05:00 00:00:07:15 00:00:02:00 00:00:04:15" in edl
    assert "* FROM CLIP NAME: interview.mp4" in edl

    # Drop-frame EDL at 29.97fps.
    edl_df = export_spans_edl(keep, "interview.mp4", fps=29.97)
    assert "FCM: DROP FRAME" in edl_df
    assert ";" in edl_df

    edl_path = write_spans_edl(keep, "interview.mp4", tmp_path / "trim.edl", fps=30.0)
    assert edl_path.exists() and "interview.mp4" in edl_path.read_text(encoding="utf-8")

    tl = spans_to_timeline(keep, "interview.mp4", fps=30.0)
    assert len(tl.video_clips) == 2
    assert tl.video_clips[0].start == 0.0
    assert tl.video_clips[0].duration == pytest.approx(2.0)
    assert tl.video_clips[1].start == pytest.approx(2.0)
    assert tl.video_clips[1].duration == pytest.approx(2.5)
    assert tl.duration == pytest.approx(4.5)


@requires_ffmpeg
def test_run_jump_cut_real_ffmpeg(tmp_path):
    src = _make_speech_wav(tmp_path / "deadair.wav", [(0.5, 1.5), (3.5, 4.5)], duration=5.0)
    speech = detect_speech_spans(src, threshold_db=-35.0, min_silence=0.4)
    keep = compute_keep_spans(speech, duration=5.0, margin=0.05, min_silence=0.4)
    dst = tmp_path / "trimmed.wav"

    assert run_jump_cut(str(src), str(dst), keep) is True
    assert dst.exists()
    out_dur = get_wav_duration(dst)
    expected_dur = sum(s.duration for s in keep)
    assert out_dur == pytest.approx(expected_dur, abs=0.1)
    assert out_dur < 3.0


# ---------------------------------------------------------------------------
# Fillers: single/multi-word detection, margin clamping, cut plans, removal
# ---------------------------------------------------------------------------

def test_detect_filler_spans_lexicon_and_margin_clamping():
    tr = _sample_filler_transcript()
    # With margin=0.05:
    # - "um," is 0.55..0.80, preceded by "Hello" ending at 0.45 (gap 0.10 -> cut_start=0.50),
    #   followed by "welcome" starting at 0.82 (gap 0.02 -> clamped at 0.82, NOT 0.85!).
    # - "you know" is 1.50..1.95 (multi-word), preceded by "to" ending 1.40 (cut_start=1.45),
    #   followed by "foley" starting 2.10 (cut_end=2.00).
    # - "uhh!" is 2.60..2.95, preceded by "foley" ending 2.50 (cut_start=2.55),
    #   followed by "forge." starting 3.05 (cut_end=3.00).
    fillers = detect_filler_spans(tr, margin=0.05)
    assert [f.text for f in fillers] == ["um", "you know", "uhh"]

    f_um = fillers[0]
    assert f_um.cut_start == pytest.approx(0.50)
    assert f_um.cut_end == pytest.approx(0.82)  # clamped against "welcome" at 0.82!
    assert f_um.word_indices == [1]

    f_yk = fillers[1]
    assert f_yk.cut_start == pytest.approx(1.45)
    assert f_yk.cut_end == pytest.approx(2.00)
    assert f_yk.word_indices == [4, 5]

    f_uhh = fillers[2]
    assert f_uhh.cut_start == pytest.approx(2.55)
    assert f_uhh.cut_end == pytest.approx(3.00)
    assert f_uhh.word_indices == [7]


def test_detect_filler_spans_phrase_gap_and_custom_lexicon():
    words = [
        WordTiming("you", 0.0, 0.2),
        WordTiming("know", 1.5, 1.8),   # 1.3s gap -> NOT a contiguous "you know" filler
        WordTiming("I", 2.0, 2.1),
        WordTiming("mean,", 2.15, 2.4),  # contiguous multi-word filler
        WordTiming("literally", 2.5, 2.9),
        WordTiming("er", 3.0, 3.2),
        WordTiming("ah", 3.22, 3.4),     # adjacent filler
    ]
    default_matches = detect_filler_spans(words, margin=0.05, duration=4.0)
    assert [f.text for f in default_matches] == ["i mean", "er", "ah"]

    # Custom lexicon replaces default.
    custom_matches = detect_filler_spans(words, lexicon=["literally"], margin=0.02, duration=4.0)
    assert [f.text for f in custom_matches] == ["literally"]

    with pytest.raises(ValueError, match="margin"):
        detect_filler_spans(words, margin=-0.01)


def test_filler_cut_plan_and_remove_cmd():
    tr = _sample_filler_transcript()
    plan = build_filler_cut_plan("talk.wav", "talk_clean.wav", tr, margin=0.05)
    assert len(plan.fillers) == 3
    assert plan.counts_by_filler == {"um": 1, "you know": 1, "uhh": 1}
    assert len(plan.cut_spans) == 3
    assert len(plan.keep_spans) == 4
    assert plan.total_removed == pytest.approx(1.32, abs=1e-3)
    assert plan.kept_duration == pytest.approx(2.68, abs=1e-3)
    assert "3 filler(s) detected" in plan.summary()
    assert "concat=n=4:v=0:a=1[outa]" in plan.filtergraph
    assert "pcm_s16le" in plan.command

    # Clean transcript -> 0 fillers, empty command.
    clean = [WordTiming("Hello", 0.1, 0.5), WordTiming("world", 0.6, 1.0)]
    clean_plan = build_filler_cut_plan("talk.wav", "clean.wav", clean, duration=1.5)
    assert clean_plan.fillers == []
    assert clean_plan.command == []
    assert "0 fillers detected" in clean_plan.summary()

    assert build_remove_fillers_cmd("in.wav", "out.wav", [], duration=2.0) == []
    with pytest.raises(ValueError, match="duration"):
        build_remove_fillers_cmd(
            "in.wav",
            "out.wav",
            [FillerMatch("um", 0.5, 0.8, 0.48, 0.82)],
            duration=0.0,
        )


@requires_ffmpeg
def test_run_remove_fillers_real_ffmpeg(tmp_path):
    src = _make_speech_wav(tmp_path / "talk.wav", [(0.0, 4.0)], duration=4.0)
    tr = _sample_filler_transcript()
    plan = build_filler_cut_plan(str(src), str(tmp_path / "clean.wav"), tr, margin=0.05, duration=4.0)

    dst = tmp_path / "clean.wav"
    assert run_remove_fillers(str(src), str(dst), plan.fillers, duration=4.0) is True
    assert dst.exists()
    out_dur = get_wav_duration(dst)
    assert out_dur == pytest.approx(plan.kept_duration, abs=0.1)
    assert out_dur < 3.0


# ---------------------------------------------------------------------------
# Typer CLI tests: captions, trim-silence, cut-fillers
# ---------------------------------------------------------------------------

def test_cli_captions_dry_run_json_and_real_wav(tmp_path):
    # Dry-run with --burn-in and --json requires no files on disk.
    r1 = runner.invoke(
        app,
        [
            "captions", "demo.mp4",
            "--format", "vtt",
            "--burn-in",
            "--backend", "mock",
            "--dry-run", "--json",
        ],
    )
    assert r1.exit_code == 0, r1.output
    data = json.loads(r1.output)
    assert data["executed"] is False
    assert data["success"] is True
    assert data["format"] == "vtt"
    assert data["backend"] == "mock"
    assert data["burn_in"] is True
    assert any("subtitles=" in arg for arg in data["burn_in_command"])

    # Real WAV -> writes SRT + transcript JSON offline.
    wav = _make_speech_wav(tmp_path / "voice.wav", [(0.4, 1.4), (2.2, 3.2)], duration=4.0)
    srt_out = tmp_path / "voice.srt"
    tr_out = tmp_path / "voice_transcript.json"
    r2 = runner.invoke(
        app,
        [
            "captions", str(wav),
            "-o", str(srt_out),
            "--transcript-out", str(tr_out),
            "--format", "srt",
            "--backend", "mock",
        ],
    )
    assert r2.exit_code == 0, r2.output
    assert srt_out.exists()
    assert "-->" in srt_out.read_text(encoding="utf-8")
    assert tr_out.exists()
    tr_data = json.loads(tr_out.read_text(encoding="utf-8"))
    assert len(tr_data["segments"]) == 2

    # Validation errors.
    r_bad_fmt = runner.invoke(app, ["captions", "demo.mp4", "--format", "ass", "--dry-run"])
    assert r_bad_fmt.exit_code == 2
    r_bad_be = runner.invoke(app, ["captions", "demo.mp4", "--backend", "nope", "--dry-run"])
    assert r_bad_be.exit_code == 2
    r_missing = runner.invoke(app, ["captions", "definitely_missing_xyz.mp4", "--backend", "mock"])
    assert r_missing.exit_code == 2


def test_cli_trim_silence_dry_run_and_real_wav(tmp_path):
    # Dry-run without files emits placeholder plan.
    r_dry = runner.invoke(
        app,
        ["trim-silence", "talk.mp4", "--margin", "0.15", "--dry-run", "--json"],
    )
    assert r_dry.exit_code == 0, r_dry.output
    d_dry = json.loads(r_dry.output)
    assert d_dry["executed"] is False
    assert d_dry["placeholder"] is True
    assert len(d_dry["plan"]["keep_spans"]) == 2
    assert "concat=n=2:v=1:a=1" in d_dry["plan"]["filtergraph"]

    # Dry-run on real WAV detects real speech spans without running ffmpeg.
    wav = _make_speech_wav(tmp_path / "talk.wav", [(0.5, 1.5), (3.0, 4.0)], duration=5.0)
    r_wav = runner.invoke(
        app,
        [
            "trim-silence", str(wav),
            "--threshold-db", "-35",
            "--min-silence", "0.4",
            "--margin", "0.1",
            "--dry-run", "--json",
        ],
    )
    assert r_wav.exit_code == 0, r_wav.output
    d_wav = json.loads(r_wav.output)
    assert d_wav["executed"] is False
    assert d_wav["placeholder"] is False
    assert len(d_wav["plan"]["keep_spans"]) == 2
    assert d_wav["plan"]["removed_duration"] > 2.0

    # Validation errors.
    assert runner.invoke(app, ["trim-silence", "a.wav", "--margin", "-1", "--dry-run"]).exit_code == 2
    assert runner.invoke(app, ["trim-silence", "missing_file_xyz.wav"]).exit_code == 2


@requires_ffmpeg
def test_cli_trim_silence_real_ffmpeg_and_edl(tmp_path):
    wav = _make_speech_wav(tmp_path / "talk.wav", [(0.5, 1.5), (3.5, 4.5)], duration=5.0)
    out_wav = tmp_path / "trimmed.wav"
    out_edl = tmp_path / "trim.edl"

    r = runner.invoke(
        app,
        [
            "trim-silence", str(wav),
            "-o", str(out_wav),
            "--edl", str(out_edl),
            "--margin", "0.05",
            "--json",
        ],
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["executed"] is True
    assert out_wav.exists() and get_wav_duration(out_wav) < 3.0
    assert out_edl.exists() and "FOLEY_FORGE_TRIM" in out_edl.read_text(encoding="utf-8")


def test_cli_cut_fillers_dry_run_and_validation(tmp_path):
    tr_path = save_transcript(_sample_filler_transcript(), tmp_path / "tr.json")

    r = runner.invoke(
        app,
        [
            "cut-fillers", "talk.wav",
            "--transcript", str(tr_path),
            "--margin", "0.05",
            "--dry-run", "--json",
        ],
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["executed"] is False
    assert data["plan"]["filler_count"] == 3
    assert [f["text"] for f in data["plan"]["fillers"]] == ["um", "you know", "uhh"]
    assert "concat=n=4:v=0:a=1[outa]" in data["plan"]["filtergraph"]

    # Plain dry-run output (human readable).
    r_plain = runner.invoke(
        app,
        ["cut-fillers", "talk.wav", "--transcript", str(tr_path), "--dry-run"],
    )
    assert r_plain.exit_code == 0, r_plain.output
    assert "3 filler(s) detected" in r_plain.output

    # Auto-transcribe path when --transcript is omitted (--backend mock).
    r_auto = runner.invoke(
        app,
        ["cut-fillers", "talk.wav", "--backend", "mock", "--dry-run", "--json"],
    )
    assert r_auto.exit_code == 0, r_auto.output
    d_auto = json.loads(r_auto.output)
    assert d_auto["transcript_source"] == "mock"
    assert d_auto["plan"]["filler_count"] == 0

    # Validation errors.
    assert runner.invoke(app, ["cut-fillers", "talk.wav", "--margin", "-0.1", "--dry-run"]).exit_code == 2
    assert runner.invoke(
        app, ["cut-fillers", "talk.wav", "--transcript", "missing_tr_xyz.json", "--dry-run"]
    ).exit_code == 2
    assert runner.invoke(app, ["cut-fillers", "missing_media_xyz.wav"]).exit_code == 2


@requires_ffmpeg
def test_cli_trim_silence_real_video_dry_run(sample_video):
    r = runner.invoke(
        app,
        ["trim-silence", str(sample_video), "--threshold-db", "-40", "--min-silence", "0.2", "--dry-run", "--json"],
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["executed"] is False
    assert data["placeholder"] is False
    assert data["plan"]["duration"] > 2.5


@requires_ffmpeg
def test_cli_cut_fillers_real_ffmpeg(tmp_path):
    wav = _make_speech_wav(tmp_path / "talk.wav", [(0.0, 4.0)], duration=4.0)
    tr_path = save_transcript(_sample_filler_transcript(), tmp_path / "tr.json")
    out_wav = tmp_path / "talk_clean.wav"

    r = runner.invoke(
        app,
        [
            "cut-fillers", str(wav),
            "--transcript", str(tr_path),
            "-o", str(out_wav),
            "--margin", "0.05",
            "--json",
        ],
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert data["executed"] is True
    assert data["plan"]["filler_count"] == 3
    assert out_wav.exists() and get_wav_duration(out_wav) < 3.0
