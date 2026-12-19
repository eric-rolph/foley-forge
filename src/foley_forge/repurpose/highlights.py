"""Highlight / Shorts extraction (v0.4).

Scores candidate highlight windows from three complementary signals:
1. **Scene cuts** (``SceneCut`` or raw cut timestamps) — pacing and clean edit boundaries.
2. **Audio energy & onset density** (via :func:`read_wav_mono` and :func:`detect_onsets`) —
   energetic moments, laughter, impacts, and musical peaks.
3. **Optional transcript / narrative text** (:class:`TranscriptResult`, caption segments,
   or scene observations) — hook keywords, punchlines, and active speech coverage.

Produces ranked, non-overlapping :class:`HighlightClip` candidates respecting
``min_dur``, ``max_dur``, and ``max_clips``, plus pure ``ffmpeg`` extraction commands
(including 9:16 vertical center-crop) and CMX3600 EDL export.
"""

from __future__ import annotations

import bisect
import json
import math
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..audio.onsets import detect_onsets, read_wav_mono
from ..ingest import DEFAULT_FFMPEG_TIMEOUT
from ..models import SceneObservation
from ..talking_head.captions import CaptionSegment, TranscriptResult, load_transcript
from ..timecode import edl_rate, edl_timecode

DEFAULT_MIN_DUR = 15.0
DEFAULT_MAX_DUR = 60.0
DEFAULT_MAX_CLIPS = 5
DEFAULT_VERTICAL_WIDTH = 1080
DEFAULT_VERTICAL_HEIGHT = 1920

DEFAULT_HIGHLIGHT_KEYWORDS: tuple[str, ...] = (
    "secret",
    "insane",
    "amazing",
    "crazy",
    "unbelievable",
    "best",
    "worst",
    "never",
    "actually",
    "here's",
    "watch",
    "wait",
    "boom",
    "wow",
    "finally",
    "mistake",
    "tip",
    "trick",
    "hack",
    "truth",
    "important",
    "remember",
    "breaking",
    "epic",
    "huge",
    "game changer",
    "pro tip",
    "plot twist",
    "spoiler",
    "listen",
    "stop",
    "how to",
    "why",
    "reveal",
    "clutch",
    "crash",
    "explosion",
    "slam",
)

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}


@dataclass
class SceneCut:
    """A detected scene-cut boundary in seconds."""

    t: float
    strength: float = 1.0
    label: str = "cut"

    def to_dict(self) -> dict:
        return {
            "t": round(float(self.t), 4),
            "strength": round(float(self.strength), 4),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SceneCut:
        return cls(
            t=float(data["t"]),
            strength=float(data.get("strength", 1.0)),
            label=str(data.get("label", "cut")),
        )


@dataclass
class HighlightClip:
    """A scored, ranked candidate highlight / Short clip."""

    start: float
    end: float
    score: float
    reasons: list[str] = field(default_factory=list)
    excerpt: str = ""
    cut_count: int = 0
    onset_density: float = 0.0
    audio_energy: float = 0.0
    keyword_hits: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return round(max(0.0, float(self.end) - float(self.start)), 4)

    def to_dict(self) -> dict:
        return {
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "duration": self.duration,
            "score": round(float(self.score), 4),
            "reasons": list(self.reasons),
            "excerpt": self.excerpt,
            "cut_count": int(self.cut_count),
            "onset_density": round(float(self.onset_density), 4),
            "audio_energy": round(float(self.audio_energy), 4),
            "keyword_hits": list(self.keyword_hits),
        }

    @classmethod
    def from_dict(cls, data: dict) -> HighlightClip:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            score=float(data.get("score", 0.0)),
            reasons=[str(r) for r in data.get("reasons", [])],
            excerpt=str(data.get("excerpt", "")),
            cut_count=int(data.get("cut_count", 0)),
            onset_density=float(data.get("onset_density", 0.0)),
            audio_energy=float(data.get("audio_energy", 0.0)),
            keyword_hits=[str(k) for k in data.get("keyword_hits", [])],
        )


@dataclass
class HighlightPlan:
    """Inspectable plan for highlight extraction and optional EDL export."""

    input_path: str
    output_dir: str
    duration: float
    min_dur: float = DEFAULT_MIN_DUR
    max_dur: float = DEFAULT_MAX_DUR
    max_clips: int = DEFAULT_MAX_CLIPS
    vertical: bool = False
    clips: list[HighlightClip] = field(default_factory=list)
    output_files: list[str] = field(default_factory=list)
    commands: list[list[str]] = field(default_factory=list)
    edl_path: str | None = None

    def summary(self) -> str:
        mode = "9:16 vertical" if self.vertical else "landscape"
        return (
            f"{len(self.clips)} highlight clip(s) ({mode}) "
            f"from {self.duration:.2f}s [{self.min_dur:.1f}s-{self.max_dur:.1f}s]"
        )

    def to_dict(self) -> dict:
        return {
            "input_path": self.input_path,
            "output_dir": self.output_dir,
            "duration": round(float(self.duration), 4),
            "min_dur": self.min_dur,
            "max_dur": self.max_dur,
            "max_clips": self.max_clips,
            "vertical": self.vertical,
            "summary": self.summary(),
            "edl_path": self.edl_path,
            "clips": [c.to_dict() for c in self.clips],
            "output_files": list(self.output_files),
            "commands": [list(cmd) for cmd in self.commands],
        }


@dataclass
class _TextSpan:
    start: float
    end: float
    text: str


def _is_video_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in _VIDEO_EXTS


def _normalize_cuts(cuts: Sequence[SceneCut | float] | None) -> list[SceneCut]:
    if not cuts:
        return []
    out: list[SceneCut] = []
    for item in cuts:
        if isinstance(item, SceneCut):
            if item.t >= 0.0:
                out.append(item)
        elif isinstance(item, dict) and "t" in item:
            sc = SceneCut.from_dict(item)
            if sc.t >= 0.0:
                out.append(sc)
        else:
            t = float(item)
            if t >= 0.0:
                out.append(SceneCut(t=t))
    out.sort(key=lambda c: c.t)
    return out


def _normalize_text_spans(
    transcript: TranscriptResult | Sequence[CaptionSegment] | Sequence[dict] | None,
    observations: Sequence[SceneObservation | dict] | None,
) -> list[_TextSpan]:
    spans: list[_TextSpan] = []
    if isinstance(transcript, TranscriptResult):
        for seg in transcript.segments:
            if seg.text.strip():
                spans.append(_TextSpan(start=float(seg.start), end=max(float(seg.end), float(seg.start) + 0.1), text=seg.text.strip()))
    elif transcript is not None:
        for item in transcript:
            if isinstance(item, CaptionSegment):
                if item.text.strip():
                    spans.append(_TextSpan(start=float(item.start), end=max(float(item.end), float(item.start) + 0.1), text=item.text.strip()))
            elif isinstance(item, dict):
                txt = str(item.get("text") or item.get("description") or "").strip()
                if not txt:
                    continue
                s0 = float(item.get("start", item.get("t", 0.0)))
                s1 = float(item.get("end", s0 + 1.0))
                spans.append(_TextSpan(start=s0, end=max(s1, s0 + 0.1), text=txt))

    if observations:
        for obs in observations:
            if isinstance(obs, SceneObservation):
                txt = obs.description.strip()
                if obs.interactions:
                    labels = ", ".join(i.label for i in obs.interactions if i.label)
                    if labels:
                        txt = f"{txt} [{labels}]".strip()
                if txt:
                    spans.append(_TextSpan(start=float(obs.t), end=float(obs.t) + 1.0, text=txt))
            elif isinstance(obs, dict):
                txt = str(obs.get("description") or obs.get("text") or "").strip()
                t = float(obs.get("t", obs.get("start", 0.0)))
                if txt:
                    spans.append(_TextSpan(start=t, end=float(obs.get("end", t + 1.0)), text=txt))

    spans.sort(key=lambda s: (s.start, s.end))
    return spans


def _compile_keywords(keywords: Sequence[str] | None) -> list[tuple[str, re.Pattern[str]]]:
    raw = DEFAULT_HIGHLIGHT_KEYWORDS if keywords is None else keywords
    compiled: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    for kw in raw:
        clean = str(kw).strip().lower()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        escaped = re.escape(clean)
        if " " in clean:
            pat = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        else:
            pat = re.compile(rf"\b{escaped}\b", re.IGNORECASE)
        compiled.append((clean, pat))
    return compiled


def _compute_rms_envelope(
    y: np.ndarray,
    sr: int,
    bin_sec: float = 0.1,
) -> tuple[np.ndarray, float]:
    """Compute per-bin RMS envelope in float32 for fast window energy lookup."""
    samples = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(samples) == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float32), bin_sec
    hop = max(1, int(round(sr * bin_sec)))
    n_bins = max(1, int(math.ceil(len(samples) / hop)))
    pad = n_bins * hop - len(samples)
    if pad > 0:
        samples = np.pad(samples, (0, pad), mode="constant")
    frames = samples.reshape(n_bins, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)
    return rms, hop / float(sr)


def _generate_candidate_windows(
    duration: float,
    cuts: list[SceneCut],
    text_spans: list[_TextSpan],
    *,
    min_dur: float,
    max_dur: float,
    step: float | None = None,
) -> list[tuple[float, float]]:
    if duration < min_dur - 1e-6:
        return []

    eff_max = min(max_dur, duration)
    if eff_max < min_dur - 1e-6:
        return []

    if step is None:
        step = max(0.5, min(min_dur / 3.0, max(1.0, duration / 40.0)))
    step = max(0.25, float(step))

    # Collect candidate anchor starts.
    anchors: list[float] = [0.0]
    t = 0.0
    while t <= duration - min_dur + 1e-6:
        anchors.append(t)
        t += step
    anchors.append(max(0.0, duration - min_dur))
    anchors.append(max(0.0, duration - eff_max))

    for c in cuts:
        if 0.0 <= c.t <= duration - min_dur + 1e-6:
            anchors.append(c.t)
    for sp in text_spans:
        if 0.0 <= sp.start <= duration - min_dur + 1e-6:
            anchors.append(sp.start)

    # Deduplicate anchors on a 0.1s grid, capping total anchors to stay snappy on long videos.
    unique_anchors: list[float] = []
    for a in sorted(anchors):
        a = max(0.0, min(duration - min_dur, a))
        if not unique_anchors or a - unique_anchors[-1] >= 0.15:
            unique_anchors.append(a)
    if len(unique_anchors) > 120:
        stride = len(unique_anchors) / 120.0
        unique_anchors = [unique_anchors[int(i * stride)] for i in range(120)]

    # Natural end boundaries (cuts + text ends).
    natural_ends = sorted(
        {round(c.t, 3) for c in cuts if 0.0 < c.t <= duration}
        | {round(min(duration, sp.end), 3) for sp in text_spans if 0.0 < sp.end <= duration}
        | {round(duration, 3)}
    )

    mid_dur = 0.5 * (min_dur + eff_max)
    target_durs = sorted({round(min_dur, 4), round(mid_dur, 4), round(eff_max, 4)})

    seen: set[tuple[int, int]] = set()
    windows: list[tuple[float, float]] = []

    def _add(s: float, e: float) -> None:
        s = max(0.0, float(s))
        e = min(duration, float(e))
        d = e - s
        if d < min_dur - 1e-4 or d > max_dur + 1e-4:
            return
        key = (int(round(s * 10)), int(round(e * 10)))
        if key not in seen:
            seen.add(key)
            windows.append((round(s, 4), round(e, 4)))

    if min_dur - 1e-4 <= duration <= max_dur + 1e-4:
        _add(0.0, duration)

    for s in unique_anchors:
        for td in target_durs:
            if s + td <= duration + 1e-4:
                _add(s, s + td)
        # Snap up to 4 natural boundaries within [s + min_dur, s + eff_max].
        lo = bisect.bisect_left(natural_ends, s + min_dur - 1e-4)
        hi = bisect.bisect_right(natural_ends, s + eff_max + 1e-4)
        matched = natural_ends[lo:hi]
        if len(matched) > 4:
            idxs = [0, len(matched) // 3, (2 * len(matched)) // 3, len(matched) - 1]
            matched = [matched[i] for i in idxs]
        for e in matched:
            _add(s, e)

    return windows


def score_highlights(
    *,
    duration: float | None = None,
    cuts: Sequence[SceneCut | float] | None = None,
    wav_path: str | Path | None = None,
    audio_samples: tuple[np.ndarray, int] | None = None,
    onsets: Sequence[float] | None = None,
    transcript: TranscriptResult | Sequence[CaptionSegment] | Sequence[dict] | None = None,
    observations: Sequence[SceneObservation | dict] | None = None,
    keywords: Sequence[str] | None = None,
    min_dur: float = DEFAULT_MIN_DUR,
    max_dur: float = DEFAULT_MAX_DUR,
    max_clips: int = DEFAULT_MAX_CLIPS,
    min_gap: float = 0.0,
    step: float | None = None,
) -> list[HighlightClip]:
    """Score candidate highlight windows and return ranked non-overlapping clips.

    Parameters
    ----------
    duration:
        Total media duration in seconds. Inferred automatically from audio,
        transcript, cuts, or onsets when omitted.
    cuts:
        Scene cut boundaries as :class:`SceneCut` instances or float timestamps.
    wav_path:
        Optional PCM WAV path for RMS energy and onset density analysis.
    audio_samples:
        Optional preloaded ``(samples, sample_rate)`` mono float32 tuple.
    onsets:
        Optional precomputed onset timestamps in seconds. Computed from
        ``wav_path`` via :func:`detect_onsets` when ``wav_path`` is provided
        and ``onsets`` is ``None``.
    transcript:
        Optional :class:`TranscriptResult` or sequence of caption segments.
    observations:
        Optional scene narrative observations (e.g. from ``scene_narrative.json``).
    keywords:
        Optional custom hook/highlight keywords (defaults to
        :data:`DEFAULT_HIGHLIGHT_KEYWORDS`).
    min_dur / max_dur:
        Inclusive clip length bounds in seconds.
    max_clips:
        Maximum number of non-overlapping clips to return.
    min_gap:
        Optional minimum separation in seconds between selected clips.
    """
    if min_dur <= 0:
        raise ValueError(f"min_dur must be > 0, got {min_dur}")
    if max_dur < min_dur:
        raise ValueError(f"max_dur ({max_dur}) must be >= min_dur ({min_dur})")
    if max_clips < 1:
        raise ValueError(f"max_clips must be >= 1, got {max_clips}")
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")

    norm_cuts = _normalize_cuts(cuts)
    text_spans = _normalize_text_spans(transcript, observations)
    compiled_kw = _compile_keywords(keywords)

    # Load audio & onsets if provided.
    rms_env = np.zeros(0, dtype=np.float32)
    bin_sec = 0.1
    audio_dur = 0.0
    if audio_samples is not None:
        y, sr = audio_samples
        if sr > 0 and len(y) > 0:
            audio_dur = len(y) / float(sr)
            rms_env, bin_sec = _compute_rms_envelope(y, sr)
    elif wav_path is not None and Path(wav_path).exists():
        y, sr = read_wav_mono(str(wav_path))
        if sr > 0 and len(y) > 0:
            audio_dur = len(y) / float(sr)
            rms_env, bin_sec = _compute_rms_envelope(y, sr)
        if onsets is None:
            onsets = detect_onsets(str(wav_path))

    onset_times = sorted(float(t) for t in (onsets or []) if float(t) >= 0.0)

    # Infer total duration if not explicitly passed.
    inferred_dur = float(duration) if duration is not None else 0.0
    if inferred_dur <= 0.0:
        candidates_dur = [audio_dur]
        if isinstance(transcript, TranscriptResult) and transcript.duration > 0:
            candidates_dur.append(float(transcript.duration))
        if text_spans:
            candidates_dur.append(max(s.end for s in text_spans))
        if norm_cuts:
            candidates_dur.append(max(c.t for c in norm_cuts) + 1.0)
        if onset_times:
            candidates_dur.append(max(onset_times) + 1.0)
        inferred_dur = max(candidates_dur, default=0.0)

    if inferred_dur <= 0.0 or inferred_dur < min_dur - 1e-6:
        return []

    windows = _generate_candidate_windows(
        inferred_dur,
        norm_cuts,
        text_spans,
        min_dur=min_dur,
        max_dur=max_dur,
        step=step,
    )
    if not windows:
        return []

    has_audio = len(rms_env) > 0 and float(np.max(rms_env)) > 1e-7
    has_onsets = len(onset_times) > 0 or wav_path is not None
    has_cuts = len(norm_cuts) > 0
    has_text = len(text_spans) > 0

    # Prefix sum for fast RMS averages.
    rms_cumsum = np.concatenate(([0.0], np.cumsum(rms_env, dtype=np.float64))) if has_audio else None
    global_mean_rms = float(np.mean(rms_env)) if has_audio else 0.0
    global_p95_rms = float(np.percentile(rms_env, 95)) if has_audio else 0.0

    cut_times = [c.t for c in norm_cuts]
    cut_strengths = [c.strength for c in norm_cuts]

    scored: list[HighlightClip] = []
    for s, e in windows:
        dur = max(1e-6, e - s)
        reasons: list[str] = []

        # 1. Audio energy score [0, 1]
        energy_score = 0.0
        win_rms = 0.0
        if has_audio and rms_cumsum is not None:
            i0 = max(0, min(len(rms_env) - 1, int(math.floor(s / bin_sec))))
            i1 = max(i0 + 1, min(len(rms_env), int(math.ceil(e / bin_sec))))
            win_rms = float((rms_cumsum[i1] - rms_cumsum[i0]) / max(1, i1 - i0))
            win_slice = rms_env[i0:i1]
            win_p90 = float(np.percentile(win_slice, 90)) if len(win_slice) else win_rms
            # Absolute loudness in dBFS mapped smoothly from -45 dB .. -6 dB.
            win_db = 20.0 * math.log10(max(win_rms, 1e-7))
            abs_energy = max(0.0, min(1.0, (win_db + 45.0) / 39.0))
            rel_ratio = win_rms / max(global_mean_rms, 1e-7)
            peak_ratio = win_p90 / max(global_p95_rms, 1e-7)
            rel_energy = max(0.0, min(1.0, 0.55 * (rel_ratio / 1.8) + 0.45 * min(1.0, peak_ratio)))
            energy_score = 0.40 * abs_energy + 0.60 * rel_energy
            if energy_score >= 0.65:
                reasons.append(f"high audio energy ({win_db:.1f} dBFS)")
            elif energy_score >= 0.45:
                reasons.append(f"solid audio presence ({win_db:.1f} dBFS)")

        # 2. Onset density score [0, 1]
        onset_score = 0.0
        onset_density = 0.0
        if has_onsets:
            o0 = bisect.bisect_left(onset_times, s)
            o1 = bisect.bisect_right(onset_times, e)
            onset_count = max(0, o1 - o0)
            onset_density = onset_count / dur
            onset_score = 1.0 - math.exp(-onset_density / 1.5)
            if onset_density >= 1.0:
                reasons.append(f"high onset density ({onset_density:.2f}/s)")
            elif onset_count > 0:
                reasons.append(f"{onset_count} audio transient(s)")

        # 3. Scene pacing & cut-alignment score [0, 1]
        scene_score = 0.0
        cut_count = 0
        if has_cuts:
            c0 = bisect.bisect_right(cut_times, s + 0.15)
            c1 = bisect.bisect_left(cut_times, e - 0.15)
            if c1 > c0:
                cut_count = c1 - c0
                weighted_cuts = sum(cut_strengths[c0:c1])
            else:
                weighted_cuts = 0.0
            cut_rate = weighted_cuts / dur
            pacing_score = 1.0 - math.exp(-cut_rate / 0.25)
            # Small bonus when clip starts/ends cleanly near a scene cut.
            start_aligned = any(abs(ct - s) <= 0.25 for ct in cut_times) or s <= 0.05
            end_aligned = any(abs(ct - e) <= 0.25 for ct in cut_times) or abs(e - inferred_dur) <= 0.05
            align_bonus = (0.08 if start_aligned else 0.0) + (0.07 if end_aligned else 0.0)
            scene_score = min(1.0, pacing_score * 0.85 + align_bonus)
            if cut_count >= 2:
                reasons.append(f"fast pacing ({cut_count} scene cuts)")
            elif cut_count == 1:
                reasons.append("1 scene cut inside clip")
            if start_aligned and end_aligned and (s > 0.05 or abs(e - inferred_dur) > 0.05):
                reasons.append("cut-aligned boundaries")

        # 4. Transcript / narrative keyword & engagement score [0, 1]
        text_score = 0.0
        kw_hits: list[str] = []
        excerpt = ""
        if has_text:
            overlapping = [sp for sp in text_spans if sp.end > s and sp.start < e]
            if overlapping:
                joined = " ".join(sp.text for sp in overlapping)
                excerpt = joined[:200].rstrip()
                if len(joined) > 200:
                    excerpt = excerpt.rstrip(" ,;:-") + "..."
                for kw, pat in compiled_kw:
                    if pat.search(joined):
                        kw_hits.append(kw)
                kw_part = min(1.0, len(kw_hits) / 3.0)
                punct_count = joined.count("!") + joined.count("?")
                punct_part = min(0.25, 0.125 * punct_count)
                covered = sum(
                    max(0.0, min(e, sp.end) - max(s, sp.start))
                    for sp in overlapping
                )
                coverage = min(1.0, covered / dur)
                text_score = min(1.0, 0.60 * kw_part + punct_part + 0.25 * coverage)
                if kw_hits:
                    reasons.append(f"hook keywords: {', '.join(kw_hits[:4])}")
                if coverage >= 0.5:
                    reasons.append(f"active speech ({int(round(coverage * 100))}% coverage)")

        # Weighted combination across active modalities.
        active_weight = 0.0
        weighted_sum = 0.0
        if has_audio:
            weighted_sum += 0.30 * energy_score
            active_weight += 0.30
        if has_onsets:
            weighted_sum += 0.20 * onset_score
            active_weight += 0.20
        if has_cuts:
            weighted_sum += 0.25 * scene_score
            active_weight += 0.25
        if has_text:
            weighted_sum += 0.25 * text_score
            active_weight += 0.25

        if active_weight > 0:
            total_score = weighted_sum / active_weight
        else:
            total_score = 0.1
            reasons.append("baseline window")

        if not reasons:
            reasons.append("balanced highlight candidate")

        scored.append(
            HighlightClip(
                start=round(s, 4),
                end=round(e, 4),
                score=round(max(0.0, min(1.0, total_score)), 4),
                reasons=reasons,
                excerpt=excerpt,
                cut_count=cut_count,
                onset_density=round(onset_density, 4),
                audio_energy=round(win_rms, 6),
                keyword_hits=kw_hits,
            )
        )

    # Greedy non-overlapping selection in descending score order.
    scored.sort(key=lambda c: (-c.score, c.start, -c.duration))
    selected: list[HighlightClip] = []
    eps = 1e-6
    for cand in scored:
        overlaps = any(
            not (cand.end <= sel.start - min_gap + eps or cand.start >= sel.end + min_gap - eps)
            for sel in selected
        )
        if not overlaps:
            selected.append(cand)
            if len(selected) >= max_clips:
                break

    selected.sort(key=lambda c: (-c.score, c.start))
    return selected


# --------------------------------------------------------------------------- #
# FFmpeg extraction & 9:16 vertical center-crop command builders
# --------------------------------------------------------------------------- #

def build_vertical_crop_filter(
    target_width: int = DEFAULT_VERTICAL_WIDTH,
    target_height: int = DEFAULT_VERTICAL_HEIGHT,
) -> str:
    """Build a resolution-agnostic ffmpeg filter for 9:16 vertical center-crop."""
    if target_width <= 0 or target_height <= 0:
        raise ValueError(f"target dimensions must be > 0, got {target_width}x{target_height}")
    return (
        f"crop=trunc(min(iw\\,ih*9/16)/2)*2:trunc(min(ih\\,iw*16/9)/2)*2:"
        f"(iw-ow)/2:(ih-oh)/2,"
        f"scale={target_width}:{target_height}:flags=lanczos,setsar=1"
    )


def build_highlight_extract_cmd(
    input_path: str | Path,
    output_path: str | Path,
    clip: HighlightClip | tuple[float, float],
    *,
    vertical: bool = False,
    target_width: int = DEFAULT_VERTICAL_WIDTH,
    target_height: int = DEFAULT_VERTICAL_HEIGHT,
    ffmpeg: str = "ffmpeg",
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str | None = None,
    has_video: bool | None = None,
) -> list[str]:
    """Build an ffmpeg command to extract one highlight clip (optionally 9:16 center-cropped)."""
    if isinstance(clip, HighlightClip):
        start, end = float(clip.start), float(clip.end)
    else:
        start, end = float(clip[0]), float(clip[1])

    duration = end - start
    if start < 0 or duration <= 0:
        raise ValueError(f"Invalid clip span [{start}, {end}]")

    if has_video is None:
        has_video = _is_video_path(output_path) or _is_video_path(input_path)

    cmd = [
        ffmpeg, "-y",
        "-ss", f"{start:.4f}",
        "-i", str(input_path),
        "-t", f"{duration:.4f}",
    ]

    if has_video:
        if vertical:
            cmd.extend(["-vf", build_vertical_crop_filter(target_width, target_height)])
        cmd.extend([
            "-c:v", video_codec,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-c:a", audio_codec or "aac",
            "-movflags", "+faststart",
            str(output_path),
        ])
    else:
        acodec = audio_codec or ("pcm_s16le" if Path(output_path).suffix.lower() == ".wav" else "aac")
        cmd.extend(["-vn", "-c:a", acodec, str(output_path)])

    return cmd


def run_highlight_extract(
    input_path: str | Path,
    output_path: str | Path,
    clip: HighlightClip | tuple[float, float],
    *,
    vertical: bool = False,
    target_width: int = DEFAULT_VERTICAL_WIDTH,
    target_height: int = DEFAULT_VERTICAL_HEIGHT,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str | None = None,
    has_video: bool | None = None,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> bool:
    """Execute ffmpeg highlight extraction. Returns True on success."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_highlight_extract_cmd(
        input_path,
        out,
        clip,
        vertical=vertical,
        target_width=target_width,
        target_height=target_height,
        ffmpeg=ffmpeg,
        video_codec=video_codec,
        crf=crf,
        audio_codec=audio_codec,
        has_video=has_video,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            out.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return proc.returncode == 0 and out.exists() and out.stat().st_size > 0


# --------------------------------------------------------------------------- #
# EDL export & plan builder
# --------------------------------------------------------------------------- #

def export_highlights_edl(
    clips: Sequence[HighlightClip],
    source_path: str | Path,
    *,
    fps: float = 30.0,
    title: str = "FOLEY_FORGE_HIGHLIGHTS",
    track: str | None = None,
) -> str:
    """Export ranked :class:`HighlightClip` candidates as a CMX3600 EDL reel."""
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
    for idx, clip in enumerate(clips, start=1):
        if clip.duration <= 0:
            continue
        src_in = edl_timecode(clip.start, fps)
        src_out = edl_timecode(clip.end, fps)
        rec_in = edl_timecode(rec_cursor, fps)
        rec_out = edl_timecode(rec_cursor + clip.duration, fps)
        lines.append(
            f"{idx:03d}  AX       {track:<4s}  C        {src_in} {src_out} {rec_in} {rec_out}"
        )
        lines.append(f"* FROM CLIP NAME: {source_name}")
        reason_str = "; ".join(clip.reasons[:3]) if clip.reasons else "highlight"
        lines.append(
            f"* COMMENT: rank #{idx} score={clip.score:.2f} | {reason_str}"
        )
        if clip.excerpt:
            safe_excerpt = clip.excerpt.replace("\n", " ")[:120]
            lines.append(f"* EXCERPT: {safe_excerpt}")
        rec_cursor += clip.duration
    return "\n".join(lines) + "\n"


def write_highlights_edl(
    clips: Sequence[HighlightClip],
    source_path: str | Path,
    out_path: str | Path,
    *,
    fps: float = 30.0,
    title: str = "FOLEY_FORGE_HIGHLIGHTS",
    track: str | None = None,
) -> Path:
    """Write ranked highlight clips to a CMX3600 EDL file and return its path."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        export_highlights_edl(clips, source_path, fps=fps, title=title, track=track),
        encoding="utf-8",
    )
    return dest


def build_highlight_plan(
    input_path: str | Path,
    output_dir: str | Path,
    clips: Sequence[HighlightClip],
    duration: float,
    *,
    min_dur: float = DEFAULT_MIN_DUR,
    max_dur: float = DEFAULT_MAX_DUR,
    max_clips: int = DEFAULT_MAX_CLIPS,
    vertical: bool = False,
    edl_path: str | Path | None = None,
    ffmpeg: str = "ffmpeg",
    has_video: bool | None = None,
) -> HighlightPlan:
    """Build a complete, inspectable :class:`HighlightPlan` with per-clip commands."""
    in_p = Path(input_path)
    out_d = Path(output_dir)
    ext = in_p.suffix if in_p.suffix else ".mp4"
    suffix_tag = "_vertical" if vertical else ""

    output_files: list[str] = []
    commands: list[list[str]] = []
    for idx, clip in enumerate(clips, start=1):
        out_file = out_d / f"{in_p.stem}_highlight_{idx:02d}{suffix_tag}{ext}"
        cmd = build_highlight_extract_cmd(
            in_p,
            out_file,
            clip,
            vertical=vertical,
            ffmpeg=ffmpeg,
            has_video=has_video,
        )
        output_files.append(str(out_file))
        commands.append(cmd)

    return HighlightPlan(
        input_path=str(in_p),
        output_dir=str(out_d),
        duration=float(duration),
        min_dur=min_dur,
        max_dur=max_dur,
        max_clips=max_clips,
        vertical=vertical,
        clips=list(clips),
        output_files=output_files,
        commands=commands,
        edl_path=str(edl_path) if edl_path is not None else None,
    )


def load_highlights_context(
    path: str | Path,
) -> tuple[TranscriptResult | None, list[SceneCut], list[dict]]:
    """Load optional transcript (JSON/SRT/VTT) or ``scene_narrative.json`` context.

    Returns ``(transcript_result_or_none, cuts, observations)``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Transcript or narrative file not found: {p}")

    if p.suffix.lower() in (".srt", ".vtt"):
        return load_transcript(p), [], []

    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {p}")

    # Detect foley-forge scene_narrative.json vs transcript JSON.
    if "observations" in data or ("cues" in data and "segments" not in data):
        cuts = _normalize_cuts(data.get("cuts", []))
        obs = [o for o in data.get("observations", []) if isinstance(o, dict)]
        tr = TranscriptResult.from_dict(data) if data.get("segments") else None
        return tr, cuts, obs

    return TranscriptResult.from_dict(data), [], []
