"""Zero-dependency stdlib HTTP server for interactive SFX cue review (v0.4)."""

from __future__ import annotations

import copy
import json
import math
import mimetypes
import threading
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..exporters import (
    FORMAT_FILENAMES,
    export_edl,
    export_fcp7xml,
    export_fcpxml,
    export_otio,
)
from ..models import (
    DEFAULT_AUTO_THRESHOLD,
    VALID_CUE_REVIEW_STATUSES,
    Timeline,
    TimelineClip,
    classify_cue_dict_review_status,
)
from ..sfx.library import SFXAsset, SFXLibrary, _wav_duration

STATIC_DIR = Path(__file__).resolve().parent / "static"

VALID_REVIEW_STATUSES = ("accepted", "rejected", "pending")
VALID_REVIEW_EXPORT_FORMATS = ("fcpxml", "fcp7xml", "edl", "otio")

_FORMAT_ALIASES = {
    "fcpxml": "fcpxml",
    "fcp7xml": "fcp7xml",
    "xmeml": "fcp7xml",
    "xml": "fcp7xml",
    "edl": "edl",
    "otio": "otio",
}

_FORMAT_MIMES = {
    "fcpxml": "application/xml; charset=utf-8",
    "fcp7xml": "application/xml; charset=utf-8",
    "edl": "text/plain; charset=utf-8",
    "otio": "application/json; charset=utf-8",
}

_ACTION_TO_STATUS = {
    "accept": "accepted",
    "accepted": "accepted",
    "reject": "rejected",
    "rejected": "rejected",
    "pending": "pending",
    "reset": "pending",
}

_AUDIO_MIME_FALLBACKS = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
}

_LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_DEFAULT_SFX_DURATION = 0.5


def _load_sfx_catalog(
    sfx_dir: str | Path | None = None,
    cues: list[dict[str, Any]] | None = None,
) -> SFXLibrary:
    """Load bundled CC0 starter SFX plus optional user folder and cue-referenced files."""
    lib = SFXLibrary.bundled()

    if sfx_dir is not None:
        folder = Path(sfx_dir)
        if not folder.exists():
            raise FileNotFoundError(f"SFX directory not found: {folder}")
        manifest = folder / "manifest.json"
        if manifest.is_file():
            lib.extend(SFXLibrary.load_manifest(manifest))
        else:
            lib.extend(SFXLibrary.from_folder(folder))

    # Also register any existing audio files referenced directly in timeline cues.
    if cues:
        seen_ids = {a.id for a in lib.assets}
        seen_paths = {str(Path(a.path).resolve()) for a in lib.assets if a.path}
        for cue in cues:
            sfx = cue.get("sfx")
            if not isinstance(sfx, dict):
                continue
            raw_path = str(sfx.get("path") or "").strip()
            if not raw_path:
                continue
            p = Path(raw_path)
            if not p.is_file():
                continue
            resolved = str(p.resolve())
            if resolved in seen_paths:
                continue
            asset_id = str(sfx.get("asset_id") or p.stem)
            base_id = asset_id
            suffix_n = 2
            while asset_id in seen_ids:
                asset_id = f"{base_id}_{suffix_n}"
                suffix_n += 1
            try:
                raw_dur = float(sfx.get("duration") or 0.0)
            except (TypeError, ValueError):
                raw_dur = 0.0
            if not math.isfinite(raw_dur) or raw_dur <= 0.0:
                raw_dur = _wav_duration(p) if p.suffix.lower() == ".wav" else 0.0
            lib.assets.append(
                SFXAsset(
                    id=asset_id,
                    name=str(sfx.get("name") or p.stem.replace("_", " ")),
                    path=resolved,
                    tags=[t for t in p.stem.replace("-", "_").lower().split("_") if t],
                    license=str(sfx.get("license") or "CC0-1.0"),
                    category="project",
                    duration=raw_dur,
                )
            )
            seen_ids.add(asset_id)
            seen_paths.add(resolved)

    return lib


class ReviewSession:
    """Thread-safe in-memory state for reviewing and exporting timeline SFX cues."""

    def __init__(
        self,
        timeline_data: dict[str, Any],
        *,
        timeline_path: str | Path | None = None,
        sfx_dir: str | Path | None = None,
        export_dir: str | Path | None = None,
        auto_threshold: float | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.timeline_path = Path(timeline_path).resolve() if timeline_path else None
        self.export_dir = (
            Path(export_dir).resolve()
            if export_dir
            else (self.timeline_path.parent if self.timeline_path else Path.cwd()).resolve()
        )

        if auto_threshold is not None:
            if isinstance(auto_threshold, bool):
                raise ValueError(
                    f"auto_threshold must be within [0.0, 1.0], got {auto_threshold!r}"
                )
            try:
                val = float(auto_threshold)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"auto_threshold must be within [0.0, 1.0], got {auto_threshold!r}"
                ) from exc
            if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                raise ValueError(
                    f"auto_threshold must be within [0.0, 1.0], got {auto_threshold}"
                )
            self.auto_threshold = val
            explicit_threshold = True
        else:
            raw_thresh = timeline_data.get("auto_threshold")
            if raw_thresh is None:
                self.auto_threshold = DEFAULT_AUTO_THRESHOLD
            else:
                if isinstance(raw_thresh, bool):
                    raise ValueError(
                        f"auto_threshold must be within [0.0, 1.0], got {raw_thresh!r}"
                    )
                try:
                    val = float(raw_thresh)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"auto_threshold must be within [0.0, 1.0], got {raw_thresh!r}"
                    ) from exc
                if not (math.isfinite(val) and 0.0 <= val <= 1.0):
                    raise ValueError(
                        f"auto_threshold must be within [0.0, 1.0], got {raw_thresh}"
                    )
                self.auto_threshold = val
            explicit_threshold = False
        self.review_mode = str(timeline_data.get("review_mode") or "auto")
        raw_has_audio = timeline_data.get("has_audio")
        self.has_audio: bool | None = raw_has_audio if isinstance(raw_has_audio, bool) else None

        self.video_path = str(timeline_data.get("video_path") or "")
        self.project_name = str(
            timeline_data.get("project_name")
            or timeline_data.get("name")
            or (Path(self.video_path).stem if self.video_path else "")
            or (self.timeline_path.stem if self.timeline_path else "foley-forge")
        )
        self.fps = float(timeline_data.get("fps") or 30.0)
        if self.fps <= 0:
            self.fps = 30.0
        self.duration = float(timeline_data.get("duration") or 0.0)
        res = timeline_data.get("resolution") or [
            timeline_data.get("width", 1920),
            timeline_data.get("height", 1080),
        ]
        self.width = int(res[0]) if len(res) >= 1 and res[0] else 1920
        self.height = int(res[1]) if len(res) >= 2 and res[1] else 1080
        self.backend = str(timeline_data.get("backend") or "unknown")

        self.cuts = [float(c) for c in timeline_data.get("cuts", [])]
        self.beats = [float(b) for b in timeline_data.get("beats", [])]
        self.onsets = [float(o) for o in timeline_data.get("onsets", [])]
        raw_scenes = timeline_data.get("observations") or timeline_data.get("scenes") or []
        self.scenes: list[dict[str, Any]] = [
            copy.deepcopy(s) for s in raw_scenes if isinstance(s, dict)
        ]

        raw_cues = timeline_data.get("cues") or []
        self.cues: list[dict[str, Any]] = []
        for raw in raw_cues:
            if not isinstance(raw, dict):
                continue
            cue = copy.deepcopy(raw)
            cue["t"] = round(max(0.0, float(cue.get("t", 0.0))), 4)
            cue["event"] = str(cue.get("event") or "sfx")
            cue["confidence"] = round(float(cue.get("confidence", 1.0)), 4)
            cue["source"] = str(cue.get("source") or "timeline")
            cue["description"] = str(cue.get("description") or "")
            cue["gain_db"] = round(float(cue.get("gain_db", -6.0)), 2)
            sfx = cue.get("sfx")
            cue["sfx"] = copy.deepcopy(sfx) if isinstance(sfx, dict) else None

            raw_review_status = str(cue.get("review_status") or "").strip().lower()
            has_explicit_review_status = raw_review_status in VALID_CUE_REVIEW_STATUSES
            derived_review_status, routing_score = classify_cue_dict_review_status(
                cue,
                self.auto_threshold,
            )
            cue["routing_score"] = routing_score
            if explicit_threshold:
                cue["review_status"] = derived_review_status
            elif has_explicit_review_status:
                cue["review_status"] = raw_review_status
            else:
                cue["review_status"] = derived_review_status

            status = str(cue.get("status") or "").strip().lower()
            if status not in VALID_REVIEW_STATUSES:
                if cue["sfx"] is None:
                    status = "pending"
                elif explicit_threshold or has_explicit_review_status:
                    status = "accepted" if cue["review_status"] == "auto" else "pending"
                else:
                    # Backward-compatible default for legacy timeline JSONs lacking review_status.
                    status = "accepted"
            cue["status"] = status
            self.cues.append(cue)

        if self.duration <= 0.0:
            max_t = max(
                [c["t"] + float((c["sfx"] or {}).get("duration") or _DEFAULT_SFX_DURATION) for c in self.cues]
                + [float(s.get("t", 0.0)) for s in self.scenes]
                + self.cuts
                + self.onsets,
                default=10.0,
            )
            self.duration = round(max_t, 4)

        self.library = _load_sfx_catalog(sfx_dir=sfx_dir, cues=self.cues)
        self._asset_by_key: dict[str, SFXAsset] = {}
        self._rebuild_asset_index()

    @classmethod
    def from_file(
        cls,
        timeline_json: str | Path,
        *,
        sfx_dir: str | Path | None = None,
        export_dir: str | Path | None = None,
        auto_threshold: float | None = None,
    ) -> ReviewSession:
        p = Path(timeline_json)
        if not p.exists():
            raise FileNotFoundError(f"Timeline JSON not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {p}")
        return cls(
            data,
            timeline_path=p,
            sfx_dir=sfx_dir,
            export_dir=export_dir,
            auto_threshold=auto_threshold,
        )

    def _rebuild_asset_index(self) -> None:
        idx: dict[str, SFXAsset] = {}
        for asset in self.library.assets:
            keys = [
                asset.id,
                asset.id.lower(),
                Path(asset.path).name,
                Path(asset.path).name.lower(),
                Path(asset.path).stem,
                Path(asset.path).stem.lower(),
                asset.name,
                asset.name.lower(),
            ]
            for k in keys:
                if k and k not in idx:
                    idx[k] = asset
        self._asset_by_key = idx

    def _stats_unlocked(self) -> dict[str, int]:
        accepted = sum(1 for c in self.cues if c["status"] == "accepted")
        rejected = sum(1 for c in self.cues if c["status"] == "rejected")
        pending = sum(1 for c in self.cues if c["status"] == "pending")
        auto_count = sum(1 for c in self.cues if c.get("review_status") == "auto")
        needs_review_count = sum(1 for c in self.cues if c.get("review_status") == "needs_review")
        return {
            "total": len(self.cues),
            "accepted": accepted,
            "rejected": rejected,
            "pending": pending,
            "auto": auto_count,
            "needs_review": needs_review_count,
        }

    def _serialize_cue_unlocked(self, index: int) -> dict[str, Any]:
        cue = copy.deepcopy(self.cues[index])
        cue["index"] = index
        if isinstance(cue.get("sfx"), dict):
            asset = self._lookup_asset_for_sfx(cue["sfx"])
            if asset is not None:
                cue["sfx"]["audio_url"] = f"/api/sfx/{urllib.parse.quote(asset.id)}"
        return cue

    def _lookup_asset_for_sfx(self, sfx: dict[str, Any]) -> SFXAsset | None:
        for candidate in (
            sfx.get("asset_id"),
            Path(str(sfx.get("path") or "")).name if sfx.get("path") else "",
            sfx.get("name"),
        ):
            if candidate:
                found = self._asset_by_key.get(str(candidate)) or self._asset_by_key.get(str(candidate).lower())
                if found is not None:
                    return found
        return None

    def get_timeline_payload(self) -> dict[str, Any]:
        with self._lock:
            catalog = [
                {
                    "id": a.id,
                    "name": a.name,
                    "filename": Path(a.path).name,
                    "url": f"/api/sfx/{urllib.parse.quote(a.id)}",
                    "tags": list(a.tags),
                    "category": a.category,
                    "license": a.license,
                    "attribution": a.attribution,
                    "duration": round(float(a.duration), 4),
                }
                for a in self.library.assets
            ]
            return {
                "project_name": self.project_name,
                "video_path": self.video_path,
                "fps": self.fps,
                "duration": self.duration,
                "resolution": [self.width, self.height],
                "backend": self.backend,
                "review_mode": self.review_mode,
                "auto_threshold": self.auto_threshold,
                "cues": [self._serialize_cue_unlocked(i) for i in range(len(self.cues))],
                "scenes": copy.deepcopy(self.scenes),
                "cuts": list(self.cuts),
                "beats": list(self.beats),
                "onsets": list(self.onsets),
                "sfx_catalog": catalog,
                "stats": self._stats_unlocked(),
            }

    def resolve_sfx_path(self, name: str) -> Path | None:
        """Resolve an SFX id/filename strictly against the loaded catalog."""
        clean = urllib.parse.unquote(name).strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean or "\x00" in clean:
            return None
        with self._lock:
            asset = self._asset_by_key.get(clean) or self._asset_by_key.get(clean.lower())
            if asset is None or not asset.path:
                return None
            p = Path(asset.path).resolve()
            return p if p.is_file() else None

    def update_cue(self, index: int, patch: dict[str, Any]) -> dict[str, Any]:
        """Apply partial review edits to cue ``index`` (status, SFX swap, time, gain_db)."""
        if not isinstance(patch, dict):
            raise ValueError("Cue update payload must be a JSON object.")

        with self._lock:
            if index < 0 or index >= len(self.cues):
                raise IndexError(f"Cue index out of range: {index}")

            cue = self.cues[index]

            if "status" in patch or "action" in patch:
                raw_val = patch.get("status", patch.get("action"))
                norm = _ACTION_TO_STATUS.get(str(raw_val).strip().lower())
                if norm is None:
                    raise ValueError(
                        f"Invalid cue status {raw_val!r}. "
                        f"Expected one of {', '.join(VALID_REVIEW_STATUSES)}."
                    )
                cue["status"] = norm

            if "t" in patch or "time" in patch:
                raw_t = patch.get("t", patch.get("time"))
                if isinstance(raw_t, bool):
                    raise ValueError(f"Invalid cue time: {raw_t!r}")
                try:
                    new_t = float(raw_t)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid cue time: {raw_t!r}") from exc
                if not math.isfinite(new_t) or new_t < 0.0:
                    raise ValueError(f"Cue time must be finite and >= 0.0, got {new_t}")
                cue["t"] = round(new_t, 4)

            if "gain_db" in patch:
                raw_gain = patch["gain_db"]
                if isinstance(raw_gain, bool):
                    raise ValueError(f"Invalid gain_db: {raw_gain!r}")
                try:
                    new_gain = float(raw_gain)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid gain_db: {raw_gain!r}") from exc
                if not math.isfinite(new_gain) or new_gain < -60.0 or new_gain > 24.0:
                    raise ValueError(
                        f"gain_db must be finite and within [-60.0, 24.0], got {new_gain}"
                    )
                cue["gain_db"] = round(new_gain, 2)

            if "event" in patch and patch["event"] is not None:
                cue["event"] = str(patch["event"]).strip() or cue["event"]

            if "description" in patch and patch["description"] is not None:
                cue["description"] = str(patch["description"])

            if "sfx_id" in patch or "sfx_name" in patch or "sfx" in patch:
                raw_sfx = (
                    patch["sfx_id"]
                    if "sfx_id" in patch
                    else (patch["sfx_name"] if "sfx_name" in patch else patch["sfx"])
                )
                if raw_sfx is None or raw_sfx == "":
                    cue["sfx"] = None
                elif isinstance(raw_sfx, str):
                    asset = self._asset_by_key.get(raw_sfx) or self._asset_by_key.get(raw_sfx.lower())
                    if asset is None:
                        raise ValueError(f"Unknown SFX asset: {raw_sfx!r}")
                    cue["sfx"] = {
                        "asset_id": asset.id,
                        "name": asset.name,
                        "path": asset.path,
                        "license": asset.license,
                        "attribution": asset.attribution,
                        "score": 1.0,
                        "match_type": "manual",
                        "duration": round(float(asset.duration or _DEFAULT_SFX_DURATION), 4),
                    }
                else:
                    raise ValueError("sfx_id / sfx must be a catalog asset id string or null.")
                cue["review_status"], cue["routing_score"] = classify_cue_dict_review_status(
                    cue, self.auto_threshold
                )

            return {
                "cue": self._serialize_cue_unlocked(index),
                "stats": self._stats_unlocked(),
            }

    def accept_all_auto(self) -> dict[str, Any]:
        """Mark every pending ``auto``-routed cue with a matched SFX as ``accepted``."""
        with self._lock:
            updated = 0
            for cue in self.cues:
                if cue.get("review_status") == "auto" and cue.get("sfx") is not None:
                    if cue["status"] == "pending":
                        cue["status"] = "accepted"
                        updated += 1
            return {
                "updated_count": updated,
                "cues": [self._serialize_cue_unlocked(i) for i in range(len(self.cues))],
                "stats": self._stats_unlocked(),
            }

    def build_accepted_timeline(self, *, include_source_video: bool = True) -> tuple[Timeline, int]:
        """Build a :class:`Timeline` containing only accepted cues with matched SFX."""
        with self._lock:
            tl = Timeline(
                fps=self.fps,
                name=f"{self.project_name} — foley-forge (reviewed)",
                width=self.width,
                height=self.height,
                duration=self.duration,
                cuts=list(self.cuts),
            )
            if include_source_video and self.video_path:
                tl.add(
                    TimelineClip(
                        name=Path(self.video_path).name,
                        media_path=self.video_path,
                        start=0.0,
                        duration=self.duration,
                        kind="video",
                        channels=0 if self.has_audio is False else 1,
                        has_audio=self.has_audio,
                    )
                )
            accepted_count = 0
            for cue in sorted(self.cues, key=lambda c: c["t"]):
                if cue["status"] != "accepted":
                    continue
                sfx = cue.get("sfx")
                if not isinstance(sfx, dict) or not sfx.get("path"):
                    continue
                dur = float(sfx.get("duration") or _DEFAULT_SFX_DURATION)
                if dur <= 0.0:
                    dur = _DEFAULT_SFX_DURATION
                clip_meta: dict[str, Any] = {
                    "event": cue["event"],
                    "confidence": float(cue.get("confidence", 1.0)),
                    "review_status": str(cue.get("review_status") or "auto"),
                    "status": str(cue["status"]),
                    "source": str(cue.get("source") or "timeline"),
                    "license": str(sfx.get("license") or "CC0-1.0"),
                    "match_type": str(sfx.get("match_type") or "lexical"),
                    "match_score": float(sfx.get("score", 0.0)),
                }
                if sfx.get("attribution"):
                    clip_meta["attribution"] = str(sfx["attribution"])
                tl.add(
                    TimelineClip(
                        name=str(sfx.get("name") or cue["event"]),
                        media_path=str(sfx["path"]),
                        start=float(cue["t"]),
                        duration=dur,
                        kind="audio",
                        gain_db=float(cue.get("gain_db", -6.0)),
                        role="effects",
                        metadata=clip_meta,
                    )
                )
                accepted_count += 1
            return tl, accepted_count

    def _resolve_export_path(
        self,
        out_path: str | Path | None,
        default_name: str,
    ) -> Path:
        export_root = self.export_dir.resolve()
        if out_path is None:
            return export_root / default_name
        if isinstance(out_path, bool) or not isinstance(out_path, str | Path):
            raise ValueError("out_path must be a relative or export_dir-contained path.")
        raw_str = str(out_path)
        if not raw_str.strip() or "\x00" in raw_str:
            raise ValueError("out_path must be a non-empty file path without NUL bytes.")
        candidate = Path(raw_str)
        if ".." in candidate.parts:
            raise ValueError(f"out_path must not contain '..' traversal: {out_path!r}")
        if candidate.is_absolute():
            resolved = candidate.resolve()
        elif candidate.drive or candidate.root or candidate.anchor:
            raise ValueError(
                f"out_path must be a relative path inside export_dir, got {out_path!r}"
            )
        else:
            resolved = (export_root / candidate).resolve()
        if not resolved.is_relative_to(export_root):
            raise ValueError(
                f"out_path must stay within export_dir ({export_root}): {out_path!r}"
            )
        if resolved == export_root or resolved.is_dir():
            raise ValueError(f"out_path must resolve to a file inside export_dir: {out_path!r}")
        return resolved

    def export_timeline(
        self,
        fmt: str = "fcpxml",
        *,
        out_path: str | Path | None = None,
        write: bool = True,
        include_source_video: bool = True,
    ) -> dict[str, Any]:
        """Export accepted cues to FCPXML, FCP7 XML, EDL, or OTIO and optionally write to disk."""
        norm = _FORMAT_ALIASES.get(str(fmt).strip().lower())
        if norm is None:
            raise ValueError(
                f"Unsupported export format {fmt!r}. "
                f"Choose from {', '.join(VALID_REVIEW_EXPORT_FORMATS)}."
            )

        default_name = f"reviewed_{FORMAT_FILENAMES[norm]}"
        validated_dest = (
            self._resolve_export_path(out_path, default_name)
            if out_path is not None
            else None
        )

        timeline, cue_count = self.build_accepted_timeline(
            include_source_video=include_source_video
        )

        if norm == "fcpxml":
            content = export_fcpxml(timeline, include_source_video=include_source_video)
        elif norm == "fcp7xml":
            content = export_fcp7xml(timeline, include_source_video=include_source_video)
        elif norm == "otio":
            content = export_otio(timeline, include_source_video=include_source_video)
        else:
            content = export_edl(timeline)

        written_path: str | None = None
        if write or validated_dest is not None:
            dest = validated_dest if validated_dest is not None else (self.export_dir.resolve() / default_name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            written_path = str(dest)
            filename = dest.name
        else:
            filename = default_name

        return {
            "success": True,
            "format": norm,
            "filename": filename,
            "written_path": written_path,
            "cue_count": cue_count,
            "mime_type": _FORMAT_MIMES[norm],
            "content": content,
        }


class ReviewServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server holding a :class:`ReviewSession`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        session: ReviewSession,
        *,
        quiet: bool = True,
    ) -> None:
        self.session = session
        self.quiet = quiet
        super().__init__(server_address, _ReviewRequestHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class _ReviewRequestHandler(BaseHTTPRequestHandler):
    server: ReviewServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        *,
        status: int = HTTPStatus.OK,
        head_only: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length < 0 or length > 5 * 1024 * 1024:
            raise ValueError("Request body size out of bounds")
        body = self.rfile.read(length)
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object body")
        return data

    def _serve_static(self, rel_path: str, *, head_only: bool = False) -> None:
        clean = urllib.parse.unquote(rel_path).lstrip("/")
        if not clean or ".." in Path(clean).parts:
            self._send_json({"error": "Invalid static path"}, status=HTTPStatus.BAD_REQUEST)
            return
        static_root = STATIC_DIR.resolve()
        target = (static_root / clean).resolve()
        try:
            target.relative_to(static_root)
        except ValueError:
            self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
            return
        if not target.is_file():
            self._send_json({"error": f"Static asset not found: {clean}"}, status=HTTPStatus.NOT_FOUND)
            return
        mime, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            mime = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            mime = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            mime = "text/html; charset=utf-8"
        else:
            mime = mime or "application/octet-stream"
        self._send_bytes(target.read_bytes(), mime, head_only=head_only)

    def _serve_sfx(self, name: str, *, head_only: bool = False) -> None:
        path = self.server.session.resolve_sfx_path(name)
        if path is None:
            self._send_json({"error": f"SFX asset not found: {name}"}, status=HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        total = len(data)
        mime, _ = mimetypes.guess_type(str(path))
        ext = path.suffix.lower()
        if ext == ".wav":
            mime = "audio/wav"
        elif not mime:
            mime = _AUDIO_MIME_FALLBACKS.get(ext, "application/octet-stream")

        range_hdr = self.headers.get("Range")
        if range_hdr and range_hdr.startswith("bytes="):
            spec = range_hdr[6:].split(",")[0].strip()
            parts = spec.split("-", 1)
            try:
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if len(parts) > 1 and parts[1] else total - 1
            except ValueError:
                self._send_json({"error": "Invalid Range header"}, status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            start = max(0, start)
            end = min(total - 1, end)
            if start > end or start >= total:
                self._send_json({"error": "Range out of bounds"}, status=HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            chunk = data[start : end + 1]
            self._send_bytes(
                chunk,
                mime,
                status=HTTPStatus.PARTIAL_CONTENT,
                head_only=head_only,
                extra_headers={
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{total}",
                },
            )
            return

        self._send_bytes(
            data,
            mime,
            status=HTTPStatus.OK,
            head_only=head_only,
            extra_headers={"Accept-Ranges": "bytes"},
        )

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle_get(head_only=True)

    def do_GET(self) -> None:  # noqa: N802
        self._handle_get(head_only=False)

    def _handle_get(self, *, head_only: bool) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._serve_static("index.html", head_only=head_only)
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/") :], head_only=head_only)
            return
        if path == "/api/timeline":
            if head_only:
                self._send_bytes(b"", "application/json; charset=utf-8", head_only=True)
            else:
                self._send_json(self.server.session.get_timeline_payload())
            return
        if path.startswith("/api/sfx/"):
            name = path[len("/api/sfx/") :]
            self._serve_sfx(name, head_only=head_only)
            return

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)

    def _validate_post_origin_and_host(self) -> bool:
        """Enforce localhost Host and same-origin Origin/Referer checks on POST requests."""
        server_host, server_port = self.server.server_address[:2]
        allowed_hosts = set(_LOCALHOST_HOSTS)
        if server_host and server_host not in ("0.0.0.0", "::", "*"):
            allowed_hosts.add(server_host.lower().strip("[]"))

        host_headers = self.headers.get_all("Host") or []
        if len(host_headers) != 1:
            self._send_json({"error": "Invalid or missing Host header"}, status=HTTPStatus.FORBIDDEN)
            return False
        raw_host = host_headers[0].strip()
        if (
            not raw_host
            or any(c.isspace() for c in raw_host)
            or any(ch in raw_host for ch in (",", "@", "/", "\\", "?", "#"))
        ):
            self._send_json({"error": "Forbidden Host header"}, status=HTTPStatus.FORBIDDEN)
            return False
        try:
            parsed_host = urllib.parse.urlsplit(f"//{raw_host}")
            host_port = parsed_host.port
        except ValueError:
            self._send_json({"error": "Forbidden Host header"}, status=HTTPStatus.FORBIDDEN)
            return False
        if parsed_host.username is not None or parsed_host.password is not None:
            self._send_json({"error": "Forbidden Host header"}, status=HTTPStatus.FORBIDDEN)
            return False
        host_name = (parsed_host.hostname or "").lower()
        if host_name not in allowed_hosts:
            self._send_json({"error": "Forbidden Host"}, status=HTTPStatus.FORBIDDEN)
            return False
        if host_port is not None and host_port != server_port:
            self._send_json({"error": "Forbidden Host port"}, status=HTTPStatus.FORBIDDEN)
            return False

        sec_fetch = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sec_fetch and sec_fetch not in ("same-origin", "none"):
            self._send_json({"error": "Cross-site POST forbidden"}, status=HTTPStatus.FORBIDDEN)
            return False

        origin_headers = self.headers.get_all("Origin") or []
        if len(origin_headers) > 1:
            self._send_json({"error": "Multiple Origin headers forbidden"}, status=HTTPStatus.FORBIDDEN)
            return False
        if len(origin_headers) == 1:
            raw_origin = origin_headers[0].strip()
            if (
                not raw_origin
                or raw_origin.lower() == "null"
                or any(c.isspace() for c in raw_origin)
            ):
                self._send_json({"error": "Forbidden Origin"}, status=HTTPStatus.FORBIDDEN)
                return False
            try:
                parsed_origin = urllib.parse.urlsplit(raw_origin)
                origin_port = parsed_origin.port if parsed_origin.port is not None else 80
            except ValueError:
                self._send_json({"error": "Forbidden Origin"}, status=HTTPStatus.FORBIDDEN)
                return False
            origin_host = (parsed_origin.hostname or "").lower()
            if (
                parsed_origin.scheme.lower() != "http"
                or parsed_origin.username is not None
                or parsed_origin.password is not None
                or parsed_origin.path not in ("", "/")
                or parsed_origin.query
                or parsed_origin.fragment
                or origin_host not in allowed_hosts
                or origin_host != host_name
                or origin_port != server_port
            ):
                self._send_json({"error": "Cross-origin POST forbidden"}, status=HTTPStatus.FORBIDDEN)
                return False
        else:
            ref_headers = self.headers.get_all("Referer") or []
            if len(ref_headers) > 1:
                self._send_json({"error": "Multiple Referer headers forbidden"}, status=HTTPStatus.FORBIDDEN)
                return False
            if len(ref_headers) == 1:
                raw_ref = ref_headers[0].strip()
                try:
                    parsed_ref = urllib.parse.urlsplit(raw_ref)
                    ref_port = parsed_ref.port if parsed_ref.port is not None else 80
                except ValueError:
                    self._send_json({"error": "Forbidden Referer"}, status=HTTPStatus.FORBIDDEN)
                    return False
                ref_host = (parsed_ref.hostname or "").lower()
                if (
                    parsed_ref.scheme.lower() != "http"
                    or ref_host not in allowed_hosts
                    or ref_host != host_name
                    or ref_port != server_port
                ):
                    self._send_json({"error": "Cross-origin Referer forbidden"}, status=HTTPStatus.FORBIDDEN)
                    return False

        return True

    def do_POST(self) -> None:  # noqa: N802
        if not self._validate_post_origin_and_host():
            return

        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/cues/accept-auto":
            result = self.server.session.accept_all_auto()
            self._send_json(result)
            return

        if path.startswith("/api/cues/"):
            idx_str = path[len("/api/cues/") :].strip("/")
            try:
                index = int(idx_str)
            except ValueError:
                self._send_json({"error": f"Invalid cue index: {idx_str!r}"}, status=HTTPStatus.BAD_REQUEST)
                return
            try:
                body = self._read_json_body()
                updated = self.server.session.update_cue(index, body)
            except IndexError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                return
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(updated)
            return

        if path == "/api/export":
            try:
                body = self._read_json_body()
                fmt = str(body.get("format") or "fcpxml")
                out_path = body.get("out_path")
                if out_path is not None and not isinstance(out_path, str):
                    raise ValueError("out_path must be a string or null.")
                write = bool(body.get("write", True))
                include_source_video = bool(body.get("include_source_video", True))
                result = self.server.session.export_timeline(
                    fmt,
                    out_path=out_path,
                    write=write,
                    include_source_video=include_source_video,
                )
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(result)
            return

        self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)


def create_review_server(
    timeline_json: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    sfx_dir: str | Path | None = None,
    export_dir: str | Path | None = None,
    auto_threshold: float | None = None,
    quiet: bool = True,
) -> ReviewServer:
    """Create a ready-to-serve :class:`ReviewServer` bound to ``(host, port)``."""
    session = ReviewSession.from_file(
        timeline_json,
        sfx_dir=sfx_dir,
        export_dir=export_dir,
        auto_threshold=auto_threshold,
    )
    return ReviewServer((host, port), session, quiet=quiet)


def serve_review(
    timeline_json: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    sfx_dir: str | Path | None = None,
    export_dir: str | Path | None = None,
    auto_threshold: float | None = None,
    open_browser: bool = True,
    quiet: bool = True,
) -> None:
    """Start the local Cue Review server and block until interrupted."""
    server = create_review_server(
        timeline_json,
        host=host,
        port=port,
        sfx_dir=sfx_dir,
        export_dir=export_dir,
        auto_threshold=auto_threshold,
        quiet=quiet,
    )
    if open_browser:
        threading.Timer(0.25, webbrowser.open, args=(server.url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
