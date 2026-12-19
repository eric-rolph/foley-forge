"""Silence / dead-air detection, jump-cut planning, and EDL export (v0.3).

Uses a pure-NumPy RMS speech-activity detector over mono WAV audio so silence
trimming and jump-cut planning work completely offline with zero extra runtime
dependencies. All ffmpeg command builders are pure functions that return argument
lists without requiring ffmpeg or media files on disk.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..audio.onsets import read_wav_mono
from ..ingest import DEFAULT_FFMPEG_TIMEOUT
from ..models import Timeline, TimelineClip
from ..timecode import edl_rate, edl_timecode

DEFAULT_THRESHOLD_DB = -35.0
DEFAULT_MIN_SILENCE = 0.4
DEFAULT_MARGIN = 0.1
DEFAULT_FRAME_MS = 20.0
DEFAULT_HOP_MS = 10.0
DEFAULT_MIN_SPEECH = 0.05

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


@dataclass
class TimeSpan:
    """A half-open time interval ``[start, end)`` in seconds."""

    start: float
    end: float
    label: str = "speech"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "duration": round(float(self.duration), 4),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TimeSpan:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            label=str(data.get("label", "speech")),
        )


@dataclass
class SilenceTrimPlan:
    """Inspectable plan for trimming silence / dead air via ffmpeg jump-cuts."""

    input_path: str
    output_path: str
    duration: float
    threshold_db: float = DEFAULT_THRESHOLD_DB
    min_silence: float = DEFAULT_MIN_SILENCE
    margin: float = DEFAULT_MARGIN
    speech_spans: list[TimeSpan] = field(default_factory=list)
    keep_spans: list[TimeSpan] = field(default_factory=list)
    cut_spans: list[TimeSpan] = field(default_factory=list)
    command: list[str] = field(default_factory=list)
    filtergraph: str = ""

    @property
    def kept_duration(self) -> float:
        return round(sum(s.duration for s in self.keep_spans), 4)

    @property
    def removed_duration(self) -> float:
        return round(max(0.0, self.duration - self.kept_duration), 4)

    def summary(self) -> str:
        pct = (100.0 * self.removed_duration / self.duration) if self.duration > 0 else 0.0
        return (
            f"{len(self.keep_spans)} keep span(s), {len(self.cut_spans)} silence cut(s), "
            f"removing {self.removed_duration:.2f}s of {self.duration:.2f}s ({pct:.1f}%)"
        )

    def to_dict(self) -> dict:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "duration": round(float(self.duration), 4),
            "threshold_db": self.threshold_db,
            "min_silence": self.min_silence,
            "margin": self.margin,
            "kept_duration": self.kept_duration,
            "removed_duration": self.removed_duration,
            "summary": self.summary(),
            "speech_spans": [s.to_dict() for s in self.speech_spans],
            "keep_spans": [s.to_dict() for s in self.keep_spans],
            "cut_spans": [s.to_dict() for s in self.cut_spans],
            "filtergraph": self.filtergraph,
            "command": self.command,
        }


def _extract_filtergraph(cmd: list[str]) -> str:
    for flag in ("-filter_complex", "-af", "-vf"):
        if flag in cmd:
            idx = cmd.index(flag)
            if idx + 1 < len(cmd):
                return cmd[idx + 1]
    return ""


def _is_video_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in _VIDEO_EXTS


def get_wav_duration(wav_path: str | Path) -> float:
    """Return duration of a PCM WAV file in seconds."""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
    return (n / sr) if sr > 0 else 0.0


def _merge_spans(
    spans: Sequence[TimeSpan],
    *,
    max_gap: float = 0.0,
    label: str | None = None,
) -> list[TimeSpan]:
    """Sort and merge spans separated by at most ``max_gap`` seconds."""
    valid = [s for s in spans if s.end > s.start]
    if not valid:
        return []
    ordered = sorted(valid, key=lambda s: (s.start, s.end))
    merged: list[TimeSpan] = [
        TimeSpan(
            start=float(ordered[0].start),
            end=float(ordered[0].end),
            label=label if label is not None else ordered[0].label,
        )
    ]
    eps = 1e-6
    for sp in ordered[1:]:
        prev = merged[-1]
        if sp.start - prev.end <= max_gap + eps:
            prev.end = max(prev.end, float(sp.end))
        else:
            merged.append(
                TimeSpan(
                    start=float(sp.start),
                    end=float(sp.end),
                    label=label if label is not None else sp.label,
                )
            )
    return merged


def detect_speech_spans_from_samples(
    y: np.ndarray,
    sr: int,
    *,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    min_silence: float = DEFAULT_MIN_SILENCE,
    margin: float = 0.0,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    min_speech: float = DEFAULT_MIN_SPEECH,
) -> list[TimeSpan]:
    """Detect active speech spans from mono float32 samples in ``[-1, 1]``.

    Computes short-time RMS energy in dBFS per overlapping frame, flags frames
    at or above ``threshold_db``, drops isolated micro-blips shorter than
    ``min_speech``, bridges gaps shorter than ``min_silence``, and optionally
    pads each span by ``margin`` seconds (clamped to ``[0, duration]``).
    """
    if sr <= 0:
        raise ValueError(f"sample rate must be > 0, got {sr}")
    if min_silence < 0:
        raise ValueError(f"min_silence must be >= 0, got {min_silence}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if frame_ms <= 0 or hop_ms <= 0:
        raise ValueError("frame_ms and hop_ms must be > 0")
    if min_speech < 0:
        raise ValueError(f"min_speech must be >= 0, got {min_speech}")

    samples = np.asarray(y, dtype=np.float32).reshape(-1)
    n_samples = len(samples)
    if n_samples == 0:
        return []

    duration = n_samples / sr
    win = max(1, int(round(sr * frame_ms / 1000.0)))
    hop = max(1, int(round(sr * hop_ms / 1000.0)))

    if n_samples <= win:
        rms = float(np.sqrt(np.mean(samples * samples)))
        db = 20.0 * np.log10(max(rms, 1e-12))
        if db >= threshold_db and duration >= min_speech:
            return [TimeSpan(start=0.0, end=round(duration, 4), label="speech")]
        return []

    # Pad tail slightly so the last samples are always covered.
    n_frames = 1 + (n_samples - win + hop - 1) // hop
    total_len = (n_frames - 1) * hop + win
    if total_len > n_samples:
        padded = np.pad(samples, (0, total_len - n_samples), mode="constant")
    else:
        padded = samples

    # Vectorized frame RMS via strided window view.
    sq = padded * padded
    stride = sq.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        sq,
        shape=(n_frames, win),
        strides=(hop * stride, stride),
    )
    rms = np.sqrt(np.mean(frames, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    active = db >= threshold_db

    if not np.any(active):
        return []

    # Extract contiguous runs of active frames.
    raw_spans: list[TimeSpan] = []
    in_run = False
    run_start = 0
    for idx, flag in enumerate(active):
        if flag and not in_run:
            run_start = idx
            in_run = True
        elif not flag and in_run:
            t0 = run_start * hop / sr
            t1 = min(duration, ((idx - 1) * hop + win) / sr)
            if t1 - t0 >= min_speech:
                raw_spans.append(TimeSpan(start=t0, end=t1, label="speech"))
            in_run = False
    if in_run:
        t0 = run_start * hop / sr
        t1 = duration
        if t1 - t0 >= min_speech:
            raw_spans.append(TimeSpan(start=t0, end=t1, label="speech"))

    if not raw_spans:
        return []

    # Bridge gaps shorter than min_silence.
    bridged = _merge_spans(raw_spans, max_gap=min_silence, label="speech")

    if margin > 0:
        padded_spans = [
            TimeSpan(
                start=max(0.0, s.start - margin),
                end=min(duration, s.end + margin),
                label="speech",
            )
            for s in bridged
        ]
        bridged = _merge_spans(padded_spans, max_gap=0.0, label="speech")

    return [
        TimeSpan(start=round(s.start, 4), end=round(s.end, 4), label="speech")
        for s in bridged
    ]


def detect_speech_spans(
    wav_path: str | Path,
    *,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    min_silence: float = DEFAULT_MIN_SILENCE,
    margin: float = 0.0,
    frame_ms: float = DEFAULT_FRAME_MS,
    hop_ms: float = DEFAULT_HOP_MS,
    min_speech: float = DEFAULT_MIN_SPEECH,
) -> list[TimeSpan]:
    """Detect active speech spans in a mono/stereo PCM WAV file."""
    y, sr = read_wav_mono(str(wav_path))
    return detect_speech_spans_from_samples(
        y,
        sr,
        threshold_db=threshold_db,
        min_silence=min_silence,
        margin=margin,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        min_speech=min_speech,
    )


def compute_keep_spans(
    speech_spans: Sequence[TimeSpan],
    duration: float,
    *,
    margin: float = DEFAULT_MARGIN,
    min_silence: float = DEFAULT_MIN_SILENCE,
) -> list[TimeSpan]:
    """Expand speech spans by ``margin``, bridge short silences, and clamp to ``[0, duration]``."""
    if duration < 0:
        raise ValueError(f"duration must be >= 0, got {duration}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if min_silence < 0:
        raise ValueError(f"min_silence must be >= 0, got {min_silence}")
    if not speech_spans or duration == 0:
        return []

    clamped = [
        TimeSpan(
            start=max(0.0, min(duration, float(s.start))),
            end=max(0.0, min(duration, float(s.end))),
            label="keep",
        )
        for s in speech_spans
    ]
    bridged = _merge_spans(clamped, max_gap=min_silence, label="keep")
    expanded = [
        TimeSpan(
            start=max(0.0, s.start - margin),
            end=min(duration, s.end + margin),
            label="keep",
        )
        for s in bridged
    ]
    merged = _merge_spans(expanded, max_gap=0.0, label="keep")
    return [
        TimeSpan(start=round(s.start, 4), end=round(s.end, 4), label="keep")
        for s in merged
        if s.end - s.start > 1e-4
    ]


def compute_cut_spans(
    keep_spans: Sequence[TimeSpan],
    duration: float,
    *,
    label: str = "silence",
) -> list[TimeSpan]:
    """Return the complement intervals of ``keep_spans`` within ``[0, duration]``."""
    if duration <= 0:
        return []
    merged = _merge_spans(
        [
            TimeSpan(
                start=max(0.0, min(duration, s.start)),
                end=max(0.0, min(duration, s.end)),
                label=s.label,
            )
            for s in keep_spans
        ],
        max_gap=0.0,
    )
    if not merged:
        return [TimeSpan(start=0.0, end=round(duration, 4), label=label)]

    cuts: list[TimeSpan] = []
    cursor = 0.0
    for sp in merged:
        if sp.start - cursor > 1e-4:
            cuts.append(TimeSpan(start=round(cursor, 4), end=round(sp.start, 4), label=label))
        cursor = max(cursor, sp.end)
    if duration - cursor > 1e-4:
        cuts.append(TimeSpan(start=round(cursor, 4), end=round(duration, 4), label=label))
    return cuts


def build_jump_cut_cmd(
    input_path: str,
    output_path: str,
    keep_spans: Sequence[TimeSpan],
    *,
    ffmpeg: str = "ffmpeg",
    has_video: bool | None = None,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str | None = None,
) -> list[str]:
    """Build an ffmpeg ``trim``/``atrim`` + ``concat`` command for ``keep_spans``.

    Returns ``[]`` if ``keep_spans`` is empty.
    """
    spans = [s for s in keep_spans if s.end > s.start]
    if not spans:
        return []

    if has_video is None:
        has_video = _is_video_path(output_path) or _is_video_path(input_path)

    chains: list[str] = []
    if has_video:
        concat_inputs: list[str] = []
        for idx, sp in enumerate(spans):
            chains.append(
                f"[0:v]trim=start={sp.start:.4f}:end={sp.end:.4f},setpts=PTS-STARTPTS[v{idx}]"
            )
            chains.append(
                f"[0:a]atrim=start={sp.start:.4f}:end={sp.end:.4f},asetpts=PTS-STARTPTS[a{idx}]"
            )
            concat_inputs.append(f"[v{idx}][a{idx}]")

        if len(spans) == 1:
            fc = ";".join(chains)
            map_args = ["-map", "[v0]", "-map", "[a0]"]
        else:
            fc = ";".join(chains) + (
                f";{''.join(concat_inputs)}concat=n={len(spans)}:v=1:a=1[outv][outa]"
            )
            map_args = ["-map", "[outv]", "-map", "[outa]"]

        acodec = audio_codec or "aac"
        return [
            ffmpeg, "-y", "-i", str(input_path),
            "-filter_complex", fc,
            *map_args,
            "-c:v", video_codec, "-crf", str(crf),
            "-c:a", acodec,
            str(output_path),
        ]

    # Audio-only jump-cut.
    a_labels: list[str] = []
    for idx, sp in enumerate(spans):
        chains.append(
            f"[0:a]atrim=start={sp.start:.4f}:end={sp.end:.4f},asetpts=PTS-STARTPTS[a{idx}]"
        )
        a_labels.append(f"[a{idx}]")

    if len(spans) == 1:
        fc = chains[0]
        out_label = "[a0]"
    else:
        fc = ";".join(chains) + f";{''.join(a_labels)}concat=n={len(spans)}:v=0:a=1[outa]"
        out_label = "[outa]"

    cmd = [
        ffmpeg, "-y", "-i", str(input_path),
        "-filter_complex", fc,
        "-map", out_label,
    ]
    if audio_codec:
        cmd.extend(["-c:a", audio_codec])
    elif Path(output_path).suffix.lower() == ".wav":
        cmd.extend(["-c:a", "pcm_s16le"])
    cmd.append(str(output_path))
    return cmd


def build_silence_trim_plan(
    input_path: str,
    output_path: str,
    speech_spans: Sequence[TimeSpan],
    duration: float,
    *,
    threshold_db: float = DEFAULT_THRESHOLD_DB,
    min_silence: float = DEFAULT_MIN_SILENCE,
    margin: float = DEFAULT_MARGIN,
    has_video: bool | None = None,
    ffmpeg: str = "ffmpeg",
) -> SilenceTrimPlan:
    """Build a complete, inspectable :class:`SilenceTrimPlan`."""
    keep_spans = compute_keep_spans(
        speech_spans,
        duration,
        margin=margin,
        min_silence=min_silence,
    )
    cut_spans = compute_cut_spans(keep_spans, duration, label="silence")
    cmd = build_jump_cut_cmd(
        input_path,
        output_path,
        keep_spans,
        ffmpeg=ffmpeg,
        has_video=has_video,
    )
    return SilenceTrimPlan(
        input_path=str(input_path),
        output_path=str(output_path),
        duration=float(duration),
        threshold_db=threshold_db,
        min_silence=min_silence,
        margin=margin,
        speech_spans=list(speech_spans),
        keep_spans=keep_spans,
        cut_spans=cut_spans,
        command=cmd,
        filtergraph=_extract_filtergraph(cmd),
    )


def run_jump_cut(
    input_path: str,
    output_path: str,
    keep_spans: Sequence[TimeSpan],
    *,
    has_video: bool | None = None,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str | None = None,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> bool:
    """Execute the ffmpeg jump-cut command. Returns True on success."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = build_jump_cut_cmd(
        input_path,
        output_path,
        keep_spans,
        ffmpeg=ffmpeg,
        has_video=has_video,
        video_codec=video_codec,
        crf=crf,
        audio_codec=audio_codec,
    )
    if not cmd:
        return False
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            out.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return proc.returncode == 0 and out.exists() and out.stat().st_size > 0


def export_spans_edl(
    keep_spans: Sequence[TimeSpan],
    source_path: str | Path,
    *,
    fps: float = 30.0,
    title: str = "FOLEY_FORGE_TRIM",
    track: str | None = None,
) -> str:
    """Export ``keep_spans`` as a CMX3600 EDL jump-cut sequence."""
    _, drop = edl_rate(fps)
    if track is None:
        track = "B" if _is_video_path(source_path) else "AA"
    source_name = Path(source_path).name
    lines = [
        f"TITLE: {title}",
        f"FCM: {'DROP FRAME' if drop else 'NON-DROP FRAME'}",
        "",
    ]
    rec_cursor = 0.0
    for idx, sp in enumerate(keep_spans, start=1):
        if sp.duration <= 0:
            continue
        src_in = edl_timecode(sp.start, fps)
        src_out = edl_timecode(sp.end, fps)
        rec_in = edl_timecode(rec_cursor, fps)
        rec_out = edl_timecode(rec_cursor + sp.duration, fps)
        lines.append(
            f"{idx:03d}  AX       {track:<4s}  C        {src_in} {src_out} {rec_in} {rec_out}"
        )
        lines.append(f"* FROM CLIP NAME: {source_name}")
        lines.append(f"* COMMENT: {sp.label} ({sp.start:.3f}s - {sp.end:.3f}s)")
        rec_cursor += sp.duration
    return "\n".join(lines) + "\n"


def write_spans_edl(
    keep_spans: Sequence[TimeSpan],
    source_path: str | Path,
    out_path: str | Path,
    *,
    fps: float = 30.0,
    title: str = "FOLEY_FORGE_TRIM",
    track: str | None = None,
) -> Path:
    """Write ``keep_spans`` as a CMX3600 EDL file and return its path."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        export_spans_edl(keep_spans, source_path, fps=fps, title=title, track=track),
        encoding="utf-8",
    )
    return dest


def spans_to_timeline(
    keep_spans: Sequence[TimeSpan],
    source_path: str | Path,
    *,
    fps: float = 30.0,
    name: str = "foley-forge-trim",
    kind: str | None = None,
) -> Timeline:
    """Convert consecutive ``keep_spans`` into a :class:`Timeline` of edited clips."""
    clip_kind = kind or ("video" if _is_video_path(source_path) else "audio")
    tl = Timeline(fps=fps, name=name)
    cursor = 0.0
    src_name = Path(source_path).stem
    for idx, sp in enumerate(keep_spans, start=1):
        if sp.duration <= 0:
            continue
        tl.add(
            TimelineClip(
                name=f"{src_name}_seg{idx:03d}",
                media_path=str(source_path),
                start=round(cursor, 4),
                duration=round(sp.duration, 4),
                kind=clip_kind,
                lane=0 if clip_kind == "video" else -1,
                role="dialogue" if clip_kind == "audio" else "video",
            )
        )
        cursor += sp.duration
    return tl
