"""Unit and CLI integration tests for v0.2 mix-finishing features:
- two-pass ffmpeg loudnorm + sidechaincompress auto-ducking (+ --dry-run)
- beat detection (numpy fallback) + beat snapping
- beat-snapped scene-cue transitions (whoosh / riser / alternate)
- pipeline & CLI wiring
"""

from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from foley_forge.audio.onsets import read_wav_mono
from foley_forge.cli import app
from foley_forge.config import Config
from foley_forge.enhance import (
    DEFAULT_RISER_LEAD_IN,
    TARGET_I,
    TARGET_LRA,
    TARGET_TP,
    build_duck_cmd,
    build_enhance_plan,
    build_loudnorm_apply_cmd,
    build_loudnorm_measure_cmd,
    build_scene_transition_cues,
    build_sfx_stem_cmd,
    detect_beats,
    estimate_tempo,
    render_sfx_stem,
    run_duck,
    run_enhance,
    run_loudnorm,
    snap_time_to_beat,
    snap_to_beats,
)
from foley_forge.enhance.beats import _beats_numpy
from foley_forge.enhance.loudness import _parse_loudnorm_json
from foley_forge.models import Interaction, SceneObservation, Timeline, TimelineClip
from foley_forge.pipeline import fuse, run
from foley_forge.sfx import SFXLibrary, match_event

HAS_FFMPEG = shutil.which("ffmpeg") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")

runner = CliRunner()


def _write_wav(path: Path, y: np.ndarray, sr: int = 22050) -> None:
    data = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def _write_click_track(path: Path, bpm: float = 120.0, dur: float = 4.0, sr: int = 22050) -> None:
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    t = np.arange(n) / sr
    step = 60.0 / bpm
    beat = step
    while beat < dur - 0.05:
        s = int(beat * sr)
        seg_len = min(int(0.05 * sr), n - s)
        seg = np.exp(-np.arange(seg_len) / (0.008 * sr)) * np.sin(2 * np.pi * 1000 * t[:seg_len])
        y[s:s + seg_len] += seg.astype(np.float32)
        beat += step
    _write_wav(path, y, sr=sr)


# ---------------------------------------------------------------------------
# Loudness + auto-ducking pure builders & plans
# ---------------------------------------------------------------------------

def test_loudnorm_command_builders():
    m_cmd = build_loudnorm_measure_cmd("in.wav")
    assert m_cmd[0] == "ffmpeg"
    assert f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json" in m_cmd
    assert m_cmd[-2:] == ["null", "-"]

    measured = {
        "input_i": "-22.5",
        "input_tp": "-4.2",
        "input_lra": "6.1",
        "input_thresh": "-33.0",
        "target_offset": "0.4",
    }
    a_cmd = build_loudnorm_apply_cmd("in.wav", "out.wav", measured)
    af = a_cmd[a_cmd.index("-af") + 1]
    assert "measured_I=-22.5" in af
    assert "measured_TP=-4.2" in af
    assert "offset=0.4:linear=true" in af
    assert "-c:v" not in a_cmd

    v_cmd = build_loudnorm_apply_cmd("in.mp4", "out.mp4", measured)
    assert "-c:v" in v_cmd and v_cmd[v_cmd.index("-c:v") + 1] == "copy"


def test_loudnorm_apply_handles_non_finite_silence():
    silent_stats = {
        "input_i": "-inf",
        "input_tp": "-inf",
        "input_lra": "0.00",
        "input_thresh": "-inf",
        "target_offset": "inf",
    }
    cmd = build_loudnorm_apply_cmd("silent.wav", "out.wav", silent_stats)
    af = cmd[cmd.index("-af") + 1]
    assert af == f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}"
    assert "linear=true" not in af


def test_build_duck_cmd_stem_and_mix():
    stem_cmd = build_duck_cmd("music.wav", "voice.wav", "ducked.wav", threshold=0.05, ratio=6.0)
    fc = stem_cmd[stem_cmd.index("-filter_complex") + 1]
    assert fc.startswith("[0:a][1:a]sidechaincompress=threshold=0.05:ratio=6.0:")
    assert "asplit" not in fc

    mix_cmd = build_duck_cmd("music.wav", "voice.wav", "mix.wav", mix_voice=True)
    fc_mix = mix_cmd[mix_cmd.index("-filter_complex") + 1]
    assert "[1:a]asplit=2[sc][voice]" in fc_mix
    assert "[0:a][sc]sidechaincompress=" in fc_mix
    assert "[ducked][voice]amix=inputs=2:duration=longest:normalize=0[out]" in fc_mix


def test_build_sfx_stem_cmd():
    empty_tl = Timeline(fps=30.0)
    assert build_sfx_stem_cmd(empty_tl, "stem.wav") == []

    one_tl = Timeline(fps=30.0)
    one_tl.add(TimelineClip(name="whoosh", media_path="w.wav", start=1.25, duration=0.5, gain_db=-6.0))
    cmd1 = build_sfx_stem_cmd(one_tl, "stem.wav")
    fc1 = cmd1[cmd1.index("-filter_complex") + 1]
    assert "adelay=1250:all=1" in fc1
    assert "volume=-6.0dB" in fc1
    assert "amix" not in fc1

    two_tl = Timeline(fps=30.0)
    two_tl.add(TimelineClip(name="a", media_path="a.wav", start=0.5, duration=0.5, gain_db=-6.0))
    two_tl.add(TimelineClip(name="b", media_path="b.wav", start=2.0, duration=0.5, gain_db=-3.0))
    cmd2 = build_sfx_stem_cmd(two_tl, "stem.wav")
    fc2 = cmd2[cmd2.index("-filter_complex") + 1]
    assert "adelay=500:all=1" in fc2
    assert "adelay=2000:all=1" in fc2
    assert "amix=inputs=2:duration=longest:normalize=0[out]" in fc2


def test_build_enhance_plan_modes_and_validation():
    # 1. Loudnorm-only -> 2 steps.
    p_norm = build_enhance_plan("in.wav", "out.wav")
    assert [s.name for s in p_norm.steps] == ["loudnorm_measure", "loudnorm_apply"]
    assert "loudnorm=I=-14.0:TP=-1.0" in p_norm.steps[0].filtergraph

    # 2. Duck-only -> 1 step.
    p_duck = build_enhance_plan("music.wav", "out.wav", voice_path="voice.wav", normalize=False)
    assert [s.name for s in p_duck.steps] == ["duck"]
    assert "sidechaincompress" in p_duck.steps[0].filtergraph

    # 3. Duck + loudnorm -> 3 steps.
    p_both = build_enhance_plan("music.wav", "out.wav", voice_path="voice.wav", mix_voice=True)
    assert [s.name for s in p_both.steps] == ["duck", "loudnorm_measure", "loudnorm_apply"]
    assert "amix" in p_both.steps[0].filtergraph

    # 4. Validation errors.
    with pytest.raises(ValueError, match="Nothing to do"):
        build_enhance_plan("in.wav", "out.wav", normalize=False)
    with pytest.raises(ValueError, match="duck_ratio"):
        build_enhance_plan("in.wav", "out.wav", duck_ratio=0.5)
    with pytest.raises(ValueError, match="duck_threshold"):
        build_enhance_plan("in.wav", "out.wav", duck_threshold=0.0)


def test_parse_loudnorm_json():
    stderr = (
        "[Parsed_loudnorm_0 @ 0x123]\n"
        "{\n"
        '  "input_i" : "-18.42",\n'
        '  "input_tp" : "-2.10",\n'
        '  "input_lra" : "4.30",\n'
        '  "input_thresh" : "-29.00",\n'
        '  "target_offset" : "0.12"\n'
        "}\n"
    )
    parsed = _parse_loudnorm_json(stderr)
    assert parsed["input_i"] == "-18.42"
    assert parsed["target_offset"] == "0.12"
    assert _parse_loudnorm_json("no json here") == {}
    assert _parse_loudnorm_json("{broken json}") == {}


def test_run_enhance_dry_run_requires_no_files():
    res = run_enhance(
        "nonexistent_music.wav",
        "nonexistent_out.wav",
        voice_path="nonexistent_voice.wav",
        dry_run=True,
    )
    assert res.success is True
    assert res.executed is False
    assert len(res.plan.steps) == 3
    payload = res.to_dict()
    assert payload["executed"] is False
    assert payload["plan"]["steps"][0]["name"] == "duck"


# ---------------------------------------------------------------------------
# Real FFmpeg audio enhancement tests
# ---------------------------------------------------------------------------

@requires_ffmpeg
def test_run_loudnorm_real_ffmpeg(tmp_path):
    sr = 22050
    t = np.arange(int(2.0 * sr)) / sr
    # Quiet -26 dBFS-ish 440 Hz tone.
    y = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    src = tmp_path / "quiet.wav"
    dst = tmp_path / "norm.wav"
    _write_wav(src, y, sr=sr)

    assert run_loudnorm(str(src), str(dst)) is True
    assert dst.exists() and dst.stat().st_size > 0
    out_y, _ = read_wav_mono(str(dst))
    # Normalized tone must be noticeably louder than the quiet input.
    assert float(np.sqrt(np.mean(out_y ** 2))) > float(np.sqrt(np.mean(y ** 2))) * 2.0


@requires_ffmpeg
def test_run_duck_and_run_enhance_real_ffmpeg(tmp_path):
    sr = 22050
    dur = 3.0
    n = int(dur * sr)
    t = np.arange(n) / sr

    # Constant music bed (220 Hz) across the entire 3s clip.
    music = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    # Voice burst only in [1.0s, 2.0s].
    voice = np.zeros(n, dtype=np.float32)
    s0, s1 = int(1.0 * sr), int(2.0 * sr)
    voice[s0:s1] = (0.6 * np.sin(2 * np.pi * 600 * t[s0:s1])).astype(np.float32)

    music_p = tmp_path / "music.wav"
    voice_p = tmp_path / "voice.wav"
    ducked_p = tmp_path / "ducked.wav"
    enhanced_p = tmp_path / "enhanced.wav"
    _write_wav(music_p, music, sr=sr)
    _write_wav(voice_p, voice, sr=sr)

    assert run_duck(str(music_p), str(voice_p), str(ducked_p)) is True
    duck_y, _ = read_wav_mono(str(ducked_p))
    # During the voice window (1.2s..1.8s), ducked music should be quieter than before (0.2s..0.8s).
    rms_open = float(np.sqrt(np.mean(duck_y[int(0.2 * sr):int(0.8 * sr)] ** 2)))
    rms_ducked = float(np.sqrt(np.mean(duck_y[int(1.2 * sr):int(1.8 * sr)] ** 2)))
    assert rms_ducked < rms_open * 0.5

    # Full run_enhance: duck + mix_voice + two-pass loudnorm.
    res = run_enhance(
        str(music_p),
        str(enhanced_p),
        voice_path=str(voice_p),
        mix_voice=True,
        normalize=True,
    )
    assert res.executed is True
    assert res.success is True
    assert enhanced_p.exists() and enhanced_p.stat().st_size > 0
    assert "input_i" in res.measured
    assert [s.name for s in res.plan.steps] == ["duck", "loudnorm_measure", "loudnorm_apply"]


@requires_ffmpeg
def test_render_sfx_stem_real_ffmpeg(tmp_path):
    lib = SFXLibrary.bundled()
    whoosh = match_event("whoosh", lib)
    riser = match_event("riser", lib)
    assert whoosh is not None and riser is not None
    assert riser.asset_id == "riser"

    tl = Timeline(fps=30.0)
    tl.add(TimelineClip(name=riser.name, media_path=riser.path, start=0.2, duration=riser.duration))
    tl.add(TimelineClip(name=whoosh.name, media_path=whoosh.path, start=1.0, duration=whoosh.duration))

    out = render_sfx_stem(tl, str(tmp_path / "stem.wav"))
    assert out is not None
    assert Path(out).exists() and Path(out).stat().st_size > 0


# ---------------------------------------------------------------------------
# Beat detection + snapping
# ---------------------------------------------------------------------------

def test_beats_numpy_tracks_120bpm_click_track(tmp_path):
    wav = tmp_path / "clicks_120bpm.wav"
    _write_click_track(wav, bpm=120.0, dur=4.0)
    beats = detect_beats(str(wav))
    assert len(beats) >= 5
    bpm = estimate_tempo(beats)
    assert bpm is not None
    assert 112.0 <= bpm <= 128.0
    # At least one beat should land close to 1.0s (within 60ms).
    assert min(abs(b - 1.0) for b in beats) < 0.06


def test_beats_numpy_handles_silence_and_short_audio():
    assert _beats_numpy(np.zeros(22050, dtype=np.float32), 22050) == []
    assert _beats_numpy(np.zeros(100, dtype=np.float32), 22050) == []
    assert estimate_tempo([]) is None
    assert estimate_tempo([1.0]) is None


def test_snap_to_beats():
    beats = [0.5, 1.0, 1.5, 2.0]
    assert snap_time_to_beat(1.06, beats, window=0.12) == (1.0, True)
    assert snap_time_to_beat(1.25, beats, window=0.12) == (1.25, False)
    assert snap_to_beats([0.45, 1.25, 1.95], beats, window=0.12) == [0.5, 1.25, 2.0]
    assert snap_to_beats([0.45, 1.25], [], window=0.12) == [0.45, 1.25]


# ---------------------------------------------------------------------------
# Beat-snapped scene-cue transitions & fusion
# ---------------------------------------------------------------------------

def test_build_scene_transition_cues_styles_and_beat_snap():
    cuts = [0.005, 1.05, 1.20, 2.48, 4.10]   # 0.005 skipped, 1.20 deduped against 1.05
    beats = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

    # Whoosh with beat snapping: 1.05->1.0, 2.48->2.5, 4.10->4.0.
    whooshes = build_scene_transition_cues(cuts, beats, style="whoosh", beat_window=0.12)
    assert len(whooshes) == 3
    assert [c.event for c in whooshes] == ["whoosh", "whoosh", "whoosh"]
    assert [c.t for c in whooshes] == [1.0, 2.5, 4.0]
    assert all(c.source == "cut+beat" for c in whooshes)

    # Riser applies default pre-roll so it builds into the beat-snapped cut.
    risers = build_scene_transition_cues([1.05, 2.48], beats, style="riser", beat_window=0.12)
    assert [c.event for c in risers] == ["riser", "riser"]
    assert risers[0].t == pytest.approx(1.0 - DEFAULT_RISER_LEAD_IN, abs=1e-3)
    assert risers[1].t == pytest.approx(2.5 - DEFAULT_RISER_LEAD_IN, abs=1e-3)

    # Alternate style alternates whoosh / riser.
    alt = build_scene_transition_cues([1.0, 2.5, 4.0], style="alternate")
    assert [c.event for c in alt] == ["whoosh", "riser", "whoosh"]
    assert all(c.source == "cut" for c in alt)

    # snap_beats=False leaves cut times unsnapped.
    unsnapped = build_scene_transition_cues([1.05], beats, snap_beats=False)
    assert unsnapped[0].t == 1.05
    assert unsnapped[0].source == "cut"

    # Invalid style raises ValueError.
    with pytest.raises(ValueError, match="Unknown transition style"):
        build_scene_transition_cues([1.0], style="laser")


def test_fuse_with_beat_snap_and_scene_transitions():
    cfg = Config(scene_transitions=True, transition_style="whoosh", beat_snap=True, beat_window=0.12)
    obs = [
        SceneObservation(t=0.55, description="slam", interactions=[Interaction("door_slam", 0.9)]),
        SceneObservation(t=2.04, description="cut", interactions=[Interaction("whoosh", 0.6)]),
    ]
    beats = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    cuts = [2.04, 3.06]

    cues = fuse(obs, onsets=[], config=cfg, beats=beats, cuts=cuts)
    by_t = {c.t: c for c in cues}
    # door_slam snapped to 0.5 beat.
    assert 0.5 in by_t and by_t[0.5].event == "door_slam" and by_t[0.5].source == "vlm+beat"
    # Cut at 2.04 deduplicated against mock's 0.6 whoosh -> higher-conf cut+beat wins at 2.0.
    assert 2.0 in by_t and by_t[2.0].event == "whoosh" and by_t[2.0].source == "cut+beat"
    # Cut at 3.06 with no VLM interaction auto-placed and snapped to 3.0.
    assert 3.0 in by_t and by_t[3.0].event == "whoosh" and by_t[3.0].source == "cut+beat"


def test_config_loads_v02_sections(tmp_path):
    toml = tmp_path / "cfg.toml"
    toml.write_text(
        """
[transitions]
enabled = true
style = "alternate"
min_gap = 0.8
lead_in = 0.1

[beats]
snap = true
window = 0.15

[enhance]
enabled = true
target_lufs = -16.0
target_tp = -1.5
target_lra = 9.0
duck_threshold = 0.05
duck_ratio = 6.0
duck_attack = 15.0
duck_release = 250.0
""",
        encoding="utf-8",
    )
    cfg = Config.load(toml)
    assert cfg.scene_transitions is True
    assert cfg.transition_style == "alternate"
    assert cfg.transition_min_gap == 0.8
    assert cfg.transition_lead_in == 0.1
    assert cfg.beat_snap is True
    assert cfg.beat_window == 0.15
    assert cfg.enhance_audio is True
    assert cfg.target_lufs == -16.0
    assert cfg.target_tp == -1.5
    assert cfg.target_lra == 9.0
    assert cfg.duck_threshold == 0.05
    assert cfg.duck_ratio == 6.0
    assert cfg.duck_attack == 15.0
    assert cfg.duck_release == 250.0


# ---------------------------------------------------------------------------
# End-to-end pipeline + CLI integration tests
# ---------------------------------------------------------------------------

def test_cli_enhance_dry_run_and_json():
    # Plain dry-run table (no files needed on disk).
    r1 = runner.invoke(
        app,
        ["enhance", "music.wav", "-o", "out.wav", "--voice", "speech.wav", "--dry-run"],
    )
    assert r1.exit_code == 0, r1.output
    assert "sidechaincompress" in r1.output
    assert "loudnorm" in r1.output

    # JSON dry-run output must parse cleanly and contain exact filtergraphs.
    r2 = runner.invoke(
        app,
        [
            "enhance", "music.wav", "-o", "out.wav",
            "--voice", "speech.wav", "--mix-voice",
            "--lufs", "-14.0", "--true-peak", "-1.0",
            "--dry-run", "--json",
        ],
    )
    assert r2.exit_code == 0, r2.output
    data = json.loads(r2.output)
    assert data["executed"] is False
    assert data["success"] is True
    steps = data["plan"]["steps"]
    assert [s["name"] for s in steps] == ["duck", "loudnorm_measure", "loudnorm_apply"]
    assert "asplit=2[sc][voice]" in steps[0]["filtergraph"]
    assert "loudnorm=I=-14.0:TP=-1.0" in steps[1]["filtergraph"]


def test_cli_enhance_validation_and_missing_files():
    r_noop = runner.invoke(app, ["enhance", "in.wav", "--no-normalize", "--dry-run"])
    assert r_noop.exit_code == 2

    r_missing = runner.invoke(app, ["enhance", "definitely_missing_file_xyz.wav", "-o", "out.wav"])
    assert r_missing.exit_code == 2


@requires_ffmpeg
def test_cli_enhance_real_ffmpeg(tmp_path):
    sr = 22050
    t = np.arange(int(1.5 * sr)) / sr
    music = tmp_path / "m.wav"
    voice = tmp_path / "v.wav"
    out = tmp_path / "master.wav"
    _write_wav(music, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr=sr)
    _write_wav(voice, (0.4 * np.sin(2 * np.pi * 500 * t)).astype(np.float32), sr=sr)

    res = runner.invoke(
        app,
        ["enhance", str(music), "-o", str(out), "--voice", str(voice), "--mix-voice", "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["executed"] is True
    assert data["success"] is True
    assert out.exists() and out.stat().st_size > 0


@requires_ffmpeg
def test_pipeline_and_cli_analyze_v02_flags(sample_video, tmp_path):
    # Pipeline run with transitions + beat_snap + enhance_audio.
    cfg = Config(scene_transitions=True, transition_style="alternate", beat_snap=True, enhance_audio=True)
    out = tmp_path / "pipe_out"
    summary = run(str(sample_video), cfg, out)
    assert summary["beats"] >= 1
    assert "enhance" in summary
    assert summary["enhance"]["success"] is True
    assert (out / "enhanced_mix.wav").exists()

    narrative_data = json.loads((out / "scene_narrative.json").read_text(encoding="utf-8"))
    assert "beats" in narrative_data and len(narrative_data["beats"]) >= 1
    assert "cuts" in narrative_data

    # CLI analyze with v0.2 flags.
    cli_out = tmp_path / "cli_out"
    r = runner.invoke(
        app,
        [
            "analyze", str(sample_video), "-o", str(cli_out),
            "--transitions", "--transition-style", "riser",
            "--beat-snap", "--enhance",
        ],
    )
    assert r.exit_code == 0, r.output
    assert (cli_out / "drop.xml").exists()
    assert (cli_out / "enhanced_mix.wav").exists()

    # Invalid transition style fails cleanly.
    r_bad = runner.invoke(
        app,
        ["analyze", str(sample_video), "--transition-style", "bogus"],
    )
    assert r_bad.exit_code == 2


def test_cli_version():
    r = runner.invoke(app, ["version"])
    assert r.exit_code == 0
    assert "0.2.0" in r.output
