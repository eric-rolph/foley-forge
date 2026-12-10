"""Repurposing toolkit (v0.4): highlight / Shorts scoring, extraction, and EDL export."""

from __future__ import annotations

from .highlights import (
    DEFAULT_HIGHLIGHT_KEYWORDS,
    DEFAULT_MAX_CLIPS,
    DEFAULT_MAX_DUR,
    DEFAULT_MIN_DUR,
    HighlightClip,
    HighlightPlan,
    SceneCut,
    build_highlight_extract_cmd,
    build_highlight_plan,
    export_highlights_edl,
    load_highlights_context,
    run_highlight_extract,
    score_highlights,
    write_highlights_edl,
)

__all__ = [
    "DEFAULT_HIGHLIGHT_KEYWORDS",
    "DEFAULT_MAX_CLIPS",
    "DEFAULT_MAX_DUR",
    "DEFAULT_MIN_DUR",
    "HighlightClip",
    "HighlightPlan",
    "SceneCut",
    "build_highlight_extract_cmd",
    "build_highlight_plan",
    "export_highlights_edl",
    "load_highlights_context",
    "run_highlight_extract",
    "score_highlights",
    "write_highlights_edl",
]
