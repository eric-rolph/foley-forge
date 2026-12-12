"""OpenTimelineIO (``.otio``) exporter with zero-dependency stdlib JSON fallback.

Uses ``opentimelineio`` natively when the optional ``[otio]`` extra is installed,
or serializes spec-compliant OTIO JSON (``Timeline.1`` / ``Stack.1`` /
``Track.1`` / ``Clip.1`` / ``Gap.1`` / ``ExternalReference.1`` /
``MissingReference.1`` / ``RationalTime.1`` / ``TimeRange.1`` / ``Marker.1``)
directly using Python's standard library so ``.otio`` export works 100% offline
on every platform.

Overlapping SFX clips are packed onto non-overlapping Audio tracks using integer
frame coordinates so every clip lands at its exact frame index with zero drift.
Scene cuts (when present on :attr:`Timeline.cuts`) are emitted as timeline-level
markers.
"""

from __future__ import annotations

import importlib.util
import json
import math
import numbers
from pathlib import Path
from typing import Any

from ..models import Timeline, TimelineClip
from ..timecode import seconds_to_frames
from .base import Exporter, fcpxml_src


def otio_available() -> bool:
    """Return True if the optional ``opentimelineio`` package is importable."""
    return importlib.util.find_spec("opentimelineio") is not None


def _safe_fps(fps: float) -> float:
    if isinstance(fps, bool):
        return 30.0
    try:
        val = float(fps)
    except (TypeError, ValueError):
        return 30.0
    return val if (math.isfinite(val) and val > 0.0) else 30.0


def _safe_finite_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def _safe_nonneg_float(value: Any, default: float = 0.0) -> float:
    val = _safe_finite_float(value, default)
    return val if val >= 0.0 else default


def _sanitize_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, numbers.Real):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    return value


def _media_target_url(path: str) -> str:
    clean = (path or "").strip()
    if not clean:
        return ""
    if clean.lower().startswith(("file://", "http://", "https://")):
        return clean
    return fcpxml_src(clean)


def _clip_metadata(clip: TimelineClip) -> dict[str, Any]:
    ff: dict[str, Any] = {}
    if clip.kind == "audio":
        ff["gain_db"] = round(_safe_finite_float(clip.gain_db, 0.0), 2)
        ff["role"] = clip.role
        ff["channels"] = int(clip.channels)
    for key, value in (clip.metadata or {}).items():
        clean = _sanitize_json_value(value)
        if clean is not None:
            ff[str(key)] = clean
    return {"foley_forge": ff} if ff else {}


def _clip_frame_span(clip: TimelineClip, fps: float) -> tuple[int, int]:
    """Return sanitized ``(start_frame, duration_frames)`` for a clip."""
    safe_start = _safe_nonneg_float(clip.start, 0.0)
    safe_dur = _safe_nonneg_float(clip.duration, 0.0)
    safe_end = safe_start + safe_dur
    if not math.isfinite(safe_end):
        safe_end = safe_start
    start_f = seconds_to_frames(safe_start, fps)
    end_f = seconds_to_frames(safe_end, fps)
    dur_f = max(1, end_f - start_f)
    return start_f, dur_f


def _pack_frame_lanes(
    clips: list[TimelineClip],
    fps: float,
) -> list[list[tuple[int, int, TimelineClip]]]:
    """Pack clips into non-overlapping lanes using exact integer frame intervals."""
    spans = [(*_clip_frame_span(clip, fps), clip) for clip in clips]
    spans.sort(key=lambda item: (item[0], item[1]))
    lanes: list[list[tuple[int, int, TimelineClip]]] = []
    lane_end: list[int] = []
    for start_f, dur_f, clip in spans:
        end_f = start_f + dur_f
        placed = False
        for idx, cursor in enumerate(lane_end):
            if start_f >= cursor:
                lanes[idx].append((start_f, dur_f, clip))
                lane_end[idx] = end_f
                placed = True
                break
        if not placed:
            lanes.append([(start_f, dur_f, clip)])
            lane_end.append(end_f)
    return lanes


def _available_frame_durations(clips: list[TimelineClip], fps: float) -> dict[str, int]:
    """Longest placed frame duration per unique non-empty media path."""
    out: dict[str, int] = {}
    for clip in clips:
        clean_path = (clip.media_path or "").strip()
        if not clean_path:
            continue
        _, dur_f = _clip_frame_span(clip, fps)
        out[clean_path] = max(out.get(clean_path, 0), dur_f)
    return out


def _valid_cuts(cuts: list[float]) -> list[float]:
    clean: list[float] = []
    for raw in cuts or []:
        if isinstance(raw, bool):
            continue
        try:
            t = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and t >= 0.0:
            clean.append(t)
    clean.sort()
    deduped: list[float] = []
    for t in clean:
        if not deduped or abs(t - deduped[-1]) > 1e-6:
            deduped.append(t)
    return deduped


# ---------------------------------------------------------------------------
# Pure-Python spec-compliant OTIO JSON builder (zero C++ deps)
# ---------------------------------------------------------------------------

def _rational_time(value: float, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(rate),
        "value": float(value),
    }


def _time_range(start_frames: float, duration_frames: float, rate: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "duration": _rational_time(duration_frames, rate),
        "start_time": _rational_time(start_frames, rate),
    }


def _missing_reference(
    clip: TimelineClip,
    dur_frames: int,
    fps: float,
) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "MissingReference.1",
        "metadata": {},
        "name": clip.name,
        "available_range": _time_range(0.0, float(dur_frames), fps),
        "available_image_bounds": None,
    }


def _external_reference(
    clip: TimelineClip,
    avail_frames: int,
    fps: float,
) -> dict[str, Any]:
    clean_path = (clip.media_path or "").strip()
    if not clean_path:
        return _missing_reference(clip, avail_frames, fps)
    return {
        "OTIO_SCHEMA": "ExternalReference.1",
        "metadata": {},
        "name": Path(clean_path).name or clip.name,
        "available_range": _time_range(0.0, float(avail_frames), fps),
        "available_image_bounds": None,
        "target_url": _media_target_url(clean_path),
    }


def _gap_dict(duration_frames: int, fps: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Gap.1",
        "metadata": {},
        "name": "",
        "source_range": _time_range(0.0, float(duration_frames), fps),
        "effects": [],
        "markers": [],
        "enabled": True,
    }


def _clip_dict(
    clip: TimelineClip,
    dur_frames: int,
    avail_frames: int,
    fps: float,
) -> dict[str, Any]:
    clean_path = (clip.media_path or "").strip()
    media_ref = (
        _external_reference(clip, avail_frames, fps)
        if clean_path
        else _missing_reference(clip, dur_frames, fps)
    )
    return {
        "OTIO_SCHEMA": "Clip.1",
        "metadata": _clip_metadata(clip),
        "name": clip.name,
        "source_range": _time_range(0.0, float(dur_frames), fps),
        "effects": [],
        "markers": [],
        "enabled": True,
        "media_reference": media_ref,
    }


def _marker_dict(name: str, frame: int, fps: float, time_sec: float) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "Marker.1",
        "metadata": {
            "foley_forge": {
                "kind": "scene_cut",
                "time_seconds": round(float(time_sec), 4),
            }
        },
        "name": name,
        "color": "CYAN",
        "marked_range": _time_range(float(frame), 0.0, fps),
    }


def _track_dict(
    name: str,
    kind: str,
    lane_items: list[tuple[int, int, TimelineClip]],
    avail_by_path: dict[str, int],
    fps: float,
) -> dict[str, Any]:
    children: list[dict[str, Any]] = []
    cursor_frames = 0
    for start_f, dur_f, clip in lane_items:
        gap_frames = start_f - cursor_frames
        if gap_frames > 0:
            children.append(_gap_dict(gap_frames, fps))
        clean_path = (clip.media_path or "").strip()
        avail_f = max(dur_f, avail_by_path.get(clean_path, dur_f)) if clean_path else dur_f
        children.append(_clip_dict(clip, dur_f, avail_f, fps))
        cursor_frames = start_f + dur_f
    return {
        "OTIO_SCHEMA": "Track.1",
        "metadata": {},
        "name": name,
        "source_range": None,
        "effects": [],
        "markers": [],
        "enabled": True,
        "children": children,
        "kind": kind,
    }


def build_otio_dict(
    timeline: Timeline,
    *,
    include_source_video: bool = True,
) -> dict[str, Any]:
    """Build a spec-compliant OTIO JSON dictionary using only Python stdlib."""
    fps = _safe_fps(timeline.fps)
    safe_duration = round(_safe_nonneg_float(timeline.duration, 0.0), 4)
    avail_by_path = _available_frame_durations(timeline.clips, fps)

    tracks: list[dict[str, Any]] = []
    if include_source_video and timeline.video_clips:
        for idx, lane_items in enumerate(_pack_frame_lanes(timeline.video_clips, fps), start=1):
            tracks.append(_track_dict(f"Video {idx}", "Video", lane_items, avail_by_path, fps))

    for idx, lane_items in enumerate(_pack_frame_lanes(timeline.audio_clips, fps), start=1):
        tracks.append(_track_dict(f"SFX {idx}", "Audio", lane_items, avail_by_path, fps))

    markers = [
        _marker_dict(f"Scene Cut {idx}", seconds_to_frames(cut_t, fps), fps, cut_t)
        for idx, cut_t in enumerate(_valid_cuts(timeline.cuts), start=1)
    ]

    return {
        "OTIO_SCHEMA": "Timeline.1",
        "metadata": {
            "foley_forge": {
                "fps": fps,
                "width": int(timeline.width),
                "height": int(timeline.height),
                "duration": safe_duration,
            }
        },
        "name": timeline.name,
        "global_start_time": _rational_time(0.0, fps),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "metadata": {},
            "name": "tracks",
            "source_range": None,
            "effects": [],
            "markers": markers,
            "enabled": True,
            "children": tracks,
        },
    }


# ---------------------------------------------------------------------------
# Native opentimelineio path (when .[otio] is installed)
# ---------------------------------------------------------------------------

def _export_native_otio(
    timeline: Timeline,
    *,
    include_source_video: bool = True,
) -> str:
    import opentimelineio as otio  # type: ignore[import-not-found]

    fps = _safe_fps(timeline.fps)
    safe_duration = round(_safe_nonneg_float(timeline.duration, 0.0), 4)
    tl = otio.schema.Timeline(
        name=timeline.name,
        global_start_time=otio.opentime.RationalTime(0.0, fps),
        metadata={
            "foley_forge": {
                "fps": fps,
                "width": int(timeline.width),
                "height": int(timeline.height),
                "duration": safe_duration,
            }
        },
    )

    avail_by_path = _available_frame_durations(timeline.clips, fps)

    def _populate_track(
        name: str,
        kind: str,
        lane_items: list[tuple[int, int, TimelineClip]],
    ) -> Any:
        track = otio.schema.Track(name=name, kind=kind)
        cursor_frames = 0
        for start_f, dur_f, clip in lane_items:
            gap_frames = start_f - cursor_frames
            if gap_frames > 0:
                track.append(
                    otio.schema.Gap(
                        source_range=otio.opentime.TimeRange(
                            otio.opentime.RationalTime(0.0, fps),
                            otio.opentime.RationalTime(float(gap_frames), fps),
                        )
                    )
                )
            clean_path = (clip.media_path or "").strip()
            avail_f = max(dur_f, avail_by_path.get(clean_path, dur_f)) if clean_path else dur_f
            if clean_path:
                ref = otio.schema.ExternalReference(
                    target_url=_media_target_url(clean_path),
                    available_range=otio.opentime.TimeRange(
                        otio.opentime.RationalTime(0.0, fps),
                        otio.opentime.RationalTime(float(avail_f), fps),
                    ),
                )
                ref.name = Path(clean_path).name or clip.name
            else:
                ref = otio.schema.MissingReference(
                    name=clip.name,
                    available_range=otio.opentime.TimeRange(
                        otio.opentime.RationalTime(0.0, fps),
                        otio.opentime.RationalTime(float(dur_f), fps),
                    ),
                )
            track.append(
                otio.schema.Clip(
                    name=clip.name,
                    media_reference=ref,
                    source_range=otio.opentime.TimeRange(
                        otio.opentime.RationalTime(0.0, fps),
                        otio.opentime.RationalTime(float(dur_f), fps),
                    ),
                    metadata=_clip_metadata(clip),
                )
            )
            cursor_frames = start_f + dur_f
        return track

    if include_source_video and timeline.video_clips:
        for idx, lane_items in enumerate(_pack_frame_lanes(timeline.video_clips, fps), start=1):
            tl.tracks.append(
                _populate_track(f"Video {idx}", otio.schema.TrackKind.Video, lane_items)
            )

    for idx, lane_items in enumerate(_pack_frame_lanes(timeline.audio_clips, fps), start=1):
        tl.tracks.append(
            _populate_track(f"SFX {idx}", otio.schema.TrackKind.Audio, lane_items)
        )

    for idx, cut_t in enumerate(_valid_cuts(timeline.cuts), start=1):
        cut_f = seconds_to_frames(cut_t, fps)
        tl.tracks.markers.append(
            otio.schema.Marker(
                name=f"Scene Cut {idx}",
                marked_range=otio.opentime.TimeRange(
                    otio.opentime.RationalTime(float(cut_f), fps),
                    otio.opentime.RationalTime(0.0, fps),
                ),
                color=otio.schema.MarkerColor.CYAN,
                metadata={
                    "foley_forge": {
                        "kind": "scene_cut",
                        "time_seconds": round(float(cut_t), 4),
                    }
                },
            )
        )

    return str(otio.adapters.write_to_string(tl, adapter_name="otio_json"))


class OTIOExporter(Exporter):
    """OpenTimelineIO (``.otio``) timeline exporter."""

    ext = ".otio"

    def __init__(
        self,
        include_source_video: bool = True,
        *,
        use_native: bool | None = None,
    ):
        self.include_source_video = include_source_video
        self.use_native = use_native

    def export(self, timeline: Timeline) -> str:
        want_native = otio_available() if self.use_native is None else self.use_native
        if want_native:
            if not otio_available():
                raise RuntimeError(
                    "Native OTIO export requires the optional dependency: "
                    "pip install 'foley-forge[otio]'"
                )
            return _export_native_otio(
                timeline, include_source_video=self.include_source_video
            )
        doc = build_otio_dict(
            timeline, include_source_video=self.include_source_video
        )
        return json.dumps(doc, indent=2, allow_nan=False) + "\n"


def export_otio(
    timeline: Timeline,
    out_path: str | Path | None = None,
    *,
    include_source_video: bool = True,
    use_native: bool | None = None,
) -> str:
    """Export ``timeline`` as an OpenTimelineIO (``.otio``) JSON string.

    When ``out_path`` is provided, also writes the serialized OTIO JSON to
    ``out_path`` (creating parent directories as needed).
    """
    exporter = OTIOExporter(
        include_source_video=include_source_video,
        use_native=use_native,
    )
    content = exporter.export(timeline)
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    return content
