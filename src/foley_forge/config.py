"""Configuration: dataclass defaults merged from an optional TOML file + CLI flags."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import tomllib

from .models import VALID_REVIEW_MODES


@dataclass
class Config:
    # sampling
    sample_fps: float = 1.5
    max_frames: int = 400
    include_cuts: bool = True
    # scenes
    scene_threshold: float = 27.0
    # backend
    backend: str = "mock"
    backend_config: dict = field(default_factory=dict)
    # fusion
    snap_window: float = 0.35
    min_gap: float = 0.20
    min_confidence: float = 0.35
    # match
    use_clap: bool | None = None           # None = auto (.[clap] + matching embeddings), True = on, False = off
    clap_model: str = "laion/clap-htsat-unfused"
    min_score: float = 0.20
    gain_db: float = -6.0
    commercial: bool = True
    # confidence-thresholded auto vs. review cue routing
    review_mode: str = "auto"              # auto | review
    auto_threshold: float = 0.75           # cues >= threshold -> "auto", else "needs_review"
    # export
    formats: list[str] = field(default_factory=lambda: ["fcp7xml", "fcpxml", "edl"])
    include_source_video: bool = True
    audio_role: str = "effects"
    # sfx
    sfx_libraries: list[str] = field(default_factory=list)
    # transitions & beats (v0.2)
    scene_transitions: bool = False
    transition_style: str = "whoosh"       # whoosh | riser | alternate
    transition_min_gap: float = 0.5
    transition_lead_in: float = 0.0
    beat_snap: bool = False
    beat_window: float = 0.12
    # enhance / mix finishing (v0.2)
    enhance_audio: bool = False
    target_lufs: float = -14.0
    target_tp: float = -1.0
    target_lra: float = 11.0
    duck_threshold: float = 0.03
    duck_ratio: float = 8.0
    duck_attack: float = 20.0
    duck_release: float = 300.0

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        cfg = cls()
        if not path:
            return cfg
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))

        s = data.get("sampling", {})
        cfg.sample_fps = float(s.get("fps", cfg.sample_fps))
        cfg.max_frames = max(1, int(s.get("max_frames", cfg.max_frames)))
        cfg.include_cuts = bool(s.get("include_cuts", cfg.include_cuts))

        sc = data.get("scenes", {})
        cfg.scene_threshold = float(sc.get("threshold", cfg.scene_threshold))

        b = data.get("backend", {})
        cfg.backend = str(b.get("name", cfg.backend))
        cfg.backend_config = {k: v for k, v in b.items() if k != "name"}

        f = data.get("fusion", {})
        cfg.snap_window = float(f.get("snap_window", cfg.snap_window))
        cfg.min_gap = float(f.get("min_gap", cfg.min_gap))
        cfg.min_confidence = float(f.get("min_confidence", cfg.min_confidence))

        m = data.get("match", {})
        if "use_clap" in m:
            raw_use_clap = m["use_clap"]
            if isinstance(raw_use_clap, bool):
                cfg.use_clap = raw_use_clap
            elif isinstance(raw_use_clap, str) and raw_use_clap.strip().lower() == "auto":
                cfg.use_clap = None
            else:
                raise ValueError(
                    f"Invalid [match].use_clap {raw_use_clap!r} "
                    '(must be true, false, or "auto")'
                )
        cfg.clap_model = str(m.get("clap_model", cfg.clap_model))
        cfg.min_score = float(m.get("min_score", cfg.min_score))
        cfg.gain_db = float(m.get("gain_db", cfg.gain_db))
        cfg.commercial = bool(m.get("commercial", cfg.commercial))

        rv = data.get("review", {})
        raw_mode = rv.get("mode", cfg.review_mode)
        norm_mode = str(raw_mode).strip().lower()
        if norm_mode not in VALID_REVIEW_MODES:
            raise ValueError(
                f"Invalid [review].mode {raw_mode!r} "
                f"(choose from {', '.join(VALID_REVIEW_MODES)})"
            )
        cfg.review_mode = norm_mode

        raw_thresh = rv.get("auto_threshold", cfg.auto_threshold)
        if isinstance(raw_thresh, bool):
            raise ValueError(
                f"Invalid [review].auto_threshold {raw_thresh!r} "
                "(must be a finite number within [0.0, 1.0])"
            )
        try:
            thresh = float(raw_thresh)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid [review].auto_threshold {raw_thresh!r} "
                "(must be a finite number within [0.0, 1.0])"
            ) from exc
        if not (math.isfinite(thresh) and 0.0 <= thresh <= 1.0):
            raise ValueError(
                f"Invalid [review].auto_threshold {raw_thresh!r} "
                "(must be a finite number within [0.0, 1.0])"
            )
        cfg.auto_threshold = thresh

        e = data.get("export", {})
        cfg.formats = list(e.get("formats", cfg.formats))
        cfg.include_source_video = bool(e.get("include_source_video", cfg.include_source_video))
        cfg.audio_role = str(e.get("audio_role", cfg.audio_role))

        sfx = data.get("sfx", {})
        cfg.sfx_libraries = list(sfx.get("libraries", cfg.sfx_libraries))

        tr = data.get("transitions", {})
        cfg.scene_transitions = bool(tr.get("enabled", cfg.scene_transitions))
        cfg.transition_style = str(tr.get("style", cfg.transition_style))
        cfg.transition_min_gap = float(tr.get("min_gap", cfg.transition_min_gap))
        cfg.transition_lead_in = float(tr.get("lead_in", cfg.transition_lead_in))

        bt = data.get("beats", {})
        cfg.beat_snap = bool(bt.get("snap", cfg.beat_snap))
        cfg.beat_window = float(bt.get("window", cfg.beat_window))

        en = data.get("enhance", {})
        cfg.enhance_audio = bool(en.get("enabled", cfg.enhance_audio))
        cfg.target_lufs = float(en.get("target_lufs", cfg.target_lufs))
        cfg.target_tp = float(en.get("target_tp", cfg.target_tp))
        cfg.target_lra = float(en.get("target_lra", cfg.target_lra))
        cfg.duck_threshold = float(en.get("duck_threshold", cfg.duck_threshold))
        cfg.duck_ratio = float(en.get("duck_ratio", cfg.duck_ratio))
        cfg.duck_attack = float(en.get("duck_attack", cfg.duck_attack))
        cfg.duck_release = float(en.get("duck_release", cfg.duck_release))
        return cfg
