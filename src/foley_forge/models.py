"""Shared data models passed between pipeline stages.

These are deliberately plain dataclasses (JSON-serializable via :func:`to_dict`)
so the scene narrative and any future GUI can round-trip them without importing
heavy dependencies.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_REVIEW_MODES: tuple[str, ...] = ("auto", "review")
VALID_CUE_REVIEW_STATUSES: tuple[str, ...] = ("auto", "needs_review")
DEFAULT_AUTO_THRESHOLD: float = 0.75


@dataclass
class Frame:
    """A single sampled frame handed to a caption backend."""

    index: int
    t: float                       # seconds into the video
    image: object = None           # np.ndarray (BGR) or None; not serialized
    is_cut: bool = False           # sampled because a scene cut was detected here


@dataclass
class Interaction:
    """A physical interaction the backend reports in one frame."""

    label: str                     # canonical taxonomy key (e.g. "door_slam") or raw text
    confidence: float = 0.5
    subject: str = ""              # optional actor ("person")
    obj: str = ""                  # optional object ("door")
    raw: str = ""                  # backend's original phrase, for debugging

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SceneObservation:
    """A backend's read of one sampled frame."""

    t: float
    description: str
    interactions: list[Interaction] = field(default_factory=list)
    source: str = ""               # backend name

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


@dataclass
class SFXMatch:
    """The sound chosen for a cue."""

    asset_id: str
    name: str
    path: str
    license: str = "CC0-1.0"
    attribution: str = ""          # empty for CC0; "Author (source, url)" for CC-BY
    score: float = 0.0
    match_type: str = "lexical"    # lexical | clap | fallback
    duration: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Cue:
    """A placed sound-effect event on the timeline."""

    t: float                       # precise onset-snapped time, seconds
    event: str                     # canonical event label
    confidence: float
    source: str                    # "vlm+onset", "vlm", "cut", "onset"
    description: str = ""
    sfx: SFXMatch | None = None
    gain_db: float = -6.0
    review_status: str = "auto"    # "auto" | "needs_review"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sfx"] = self.sfx.to_dict() if self.sfx else None
        return d


def cue_routing_confidence(
    confidence: float,
    sfx_score: float | None,
    *,
    has_sfx: bool = True,
) -> float:
    """Compute effective routing confidence in ``[0.0, 1.0]`` for a cue.

    Uses the conservative minimum of detection confidence and SFX match score
    so either a weak detection OR a weak/fallback SFX match routes the cue to
    human review. Unmatched cues (``has_sfx=False``) or non-finite scores
    always return ``0.0``.
    """
    if not has_sfx:
        return 0.0
    try:
        det = float(confidence)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(det):
        return 0.0
    det = max(0.0, min(1.0, det))
    if sfx_score is None:
        return round(det, 4)
    try:
        match = float(sfx_score)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(match):
        return 0.0
    match = max(0.0, min(1.0, match))
    return round(min(det, match), 4)


def classify_cue_review_status(
    cue: Cue,
    auto_threshold: float = DEFAULT_AUTO_THRESHOLD,
) -> str:
    """Return ``"auto"`` or ``"needs_review"`` for a :class:`Cue`."""
    if not (math.isfinite(auto_threshold) and 0.0 <= auto_threshold <= 1.0):
        raise ValueError(f"auto_threshold must be within [0.0, 1.0], got {auto_threshold}")
    if cue.sfx is None:
        return "needs_review"
    score = cue_routing_confidence(cue.confidence, cue.sfx.score, has_sfx=True)
    return "auto" if score >= auto_threshold else "needs_review"


def classify_cue_dict_review_status(
    cue: dict,
    auto_threshold: float = DEFAULT_AUTO_THRESHOLD,
) -> tuple[str, float]:
    """Return ``(review_status, routing_score)`` for a serialized cue dict."""
    if not (math.isfinite(auto_threshold) and 0.0 <= auto_threshold <= 1.0):
        raise ValueError(f"auto_threshold must be within [0.0, 1.0], got {auto_threshold}")
    sfx = cue.get("sfx")
    has_sfx = isinstance(sfx, dict)
    sfx_score = sfx.get("score") if has_sfx else None
    raw_conf = cue.get("confidence", 1.0)
    routing_score = cue_routing_confidence(
        1.0 if raw_conf is None else raw_conf,
        sfx_score,
        has_sfx=has_sfx,
    )
    if not has_sfx:
        return "needs_review", 0.0
    status = "auto" if routing_score >= auto_threshold else "needs_review"
    return status, routing_score


@dataclass
class TimelineClip:
    """One clip placed on the exported timeline."""

    name: str
    media_path: str
    start: float                   # timeline position, seconds
    duration: float                # seconds
    kind: str = "audio"            # "audio" | "video"
    gain_db: float = 0.0
    lane: int = -1                 # FCPXML lane (negative = below primary)
    role: str = "effects"          # FCPXML audioRole
    channels: int = 1
    has_audio: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass
class Timeline:
    """The editor timeline foley-forge exports."""

    fps: float
    name: str = "foley-forge"
    width: int = 1920
    height: int = 1080
    duration: float = 0.0          # total sequence length, seconds
    clips: list[TimelineClip] = field(default_factory=list)
    cuts: list[float] = field(default_factory=list)

    def add(self, clip: TimelineClip) -> None:
        self.clips.append(clip)
        self.duration = max(self.duration, clip.end)

    @property
    def audio_clips(self) -> list[TimelineClip]:
        return [c for c in self.clips if c.kind == "audio"]

    @property
    def video_clips(self) -> list[TimelineClip]:
        return [c for c in self.clips if c.kind == "video"]


@dataclass
class AnalysisResult:
    """Everything a run produced; drives narrative + exports."""

    video_path: str
    fps: float
    duration: float
    width: int
    height: int
    backend: str
    observations: list[SceneObservation] = field(default_factory=list)
    onsets: list[float] = field(default_factory=list)
    cuts: list[float] = field(default_factory=list)
    beats: list[float] = field(default_factory=list)
    cues: list[Cue] = field(default_factory=list)
    timeline: Timeline | None = None
    auto_threshold: float = DEFAULT_AUTO_THRESHOLD
    review_mode: str = "auto"
    has_audio: bool | None = None

    def to_dict(self) -> dict:
        d = {
            "video_path": self.video_path,
            "fps": self.fps,
            "duration": self.duration,
            "resolution": [self.width, self.height],
            "backend": self.backend,
            "review_mode": self.review_mode,
            "auto_threshold": self.auto_threshold,
            "observations": [o.to_dict() for o in self.observations],
            "onsets": self.onsets,
            "cuts": self.cuts,
            "beats": self.beats,
            "cues": [c.to_dict() for c in self.cues],
        }
        if self.has_audio is not None:
            d["has_audio"] = self.has_audio
        return d


def media_uri_stem(path: str | Path) -> str:
    """Absolute POSIX-ish path used to build ``file://`` URIs for media."""
    return Path(path).resolve().as_posix()
