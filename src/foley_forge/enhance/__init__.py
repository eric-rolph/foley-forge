"""Automated mix-finishing helpers that complement the SFX core (v0.2).

Includes:
* two-pass EBU R128 loudness normalization + sidechain auto-ducking (:mod:`.loudness`)
* musical beat detection + snapping (:mod:`.beats`)
* beat-snapped scene-cue transitions (:mod:`.transitions`)
"""

from .beats import detect_beats, estimate_tempo, snap_time_to_beat, snap_to_beats
from .loudness import (
    DEFAULT_DUCK_ATTACK,
    DEFAULT_DUCK_RATIO,
    DEFAULT_DUCK_RELEASE,
    DEFAULT_DUCK_THRESHOLD,
    TARGET_I,
    TARGET_LRA,
    TARGET_TP,
    EnhancePlan,
    EnhanceResult,
    EnhanceStep,
    build_duck_cmd,
    build_enhance_plan,
    build_loudnorm_apply_cmd,
    build_loudnorm_measure_cmd,
    build_sfx_stem_cmd,
    render_sfx_stem,
    run_duck,
    run_enhance,
    run_loudnorm,
)
from .transitions import (
    DEFAULT_RISER_LEAD_IN,
    VALID_TRANSITION_STYLES,
    build_scene_transition_cues,
)

__all__ = [
    "DEFAULT_DUCK_ATTACK",
    "DEFAULT_DUCK_RATIO",
    "DEFAULT_DUCK_RELEASE",
    "DEFAULT_DUCK_THRESHOLD",
    "DEFAULT_RISER_LEAD_IN",
    "TARGET_I",
    "TARGET_LRA",
    "TARGET_TP",
    "VALID_TRANSITION_STYLES",
    "EnhancePlan",
    "EnhanceResult",
    "EnhanceStep",
    "build_duck_cmd",
    "build_enhance_plan",
    "build_loudnorm_apply_cmd",
    "build_loudnorm_measure_cmd",
    "build_scene_transition_cues",
    "build_sfx_stem_cmd",
    "detect_beats",
    "estimate_tempo",
    "render_sfx_stem",
    "run_duck",
    "run_enhance",
    "run_loudnorm",
    "snap_time_to_beat",
    "snap_to_beats",
]
