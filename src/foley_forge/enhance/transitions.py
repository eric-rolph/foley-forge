"""Beat-snapped scene-cue transitions (auto-place whooshes / risers on scene cuts).

Reuses the scene-cut timestamps already detected during sampling and optionally
snaps each transition to the nearest musical beat from :mod:`.beats`.
"""

from __future__ import annotations

from ..models import Cue
from .beats import snap_time_to_beat

VALID_TRANSITION_STYLES: tuple[str, ...] = ("whoosh", "riser", "alternate")
DEFAULT_RISER_LEAD_IN = 0.45   # risers swell *into* the cut


def build_scene_transition_cues(
    cuts: list[float],
    beats: list[float] | None = None,
    *,
    style: str = "whoosh",
    beat_window: float = 0.12,
    snap_beats: bool = True,
    min_cut_gap: float = 0.5,
    lead_in: float = 0.0,
    confidence: float = 0.75,
) -> list[Cue]:
    """Generate transition :class:`Cue` objects (whoosh / riser) for detected scene cuts.

    Parameters
    ----------
    cuts:
        Detected scene-cut times in seconds (cuts <= 0.01s are ignored).
    beats:
        Optional detected musical beat timestamps in seconds.
    style:
        ``"whoosh"`` (default), ``"riser"``, or ``"alternate"`` (whoosh/riser).
    beat_window:
        Maximum distance (seconds) to snap a cut timestamp to a musical beat.
    snap_beats:
        If True and ``beats`` is non-empty, snap each cut to the nearest beat
        within ``beat_window``.
    min_cut_gap:
        Minimum spacing (seconds) between consecutive transition cues so rapid
        flash-cuts do not spam transitions.
    lead_in:
        Optional pre-roll (seconds) before the cut. For ``"riser"`` cues,
        defaults to :data:`DEFAULT_RISER_LEAD_IN` when ``lead_in <= 0`` so the
        swell peaks at the cut.
    confidence:
        Confidence assigned to generated transition cues.
    """
    if style not in VALID_TRANSITION_STYLES:
        raise ValueError(
            f"Unknown transition style {style!r} "
            f"(expected one of {', '.join(VALID_TRANSITION_STYLES)})"
        )

    beats_list = list(beats) if beats else []
    filtered_cuts: list[float] = []
    for raw_t in sorted(cuts):
        if raw_t <= 0.01:
            continue
        if filtered_cuts and raw_t - filtered_cuts[-1] < min_cut_gap:
            continue
        filtered_cuts.append(float(raw_t))

    cues: list[Cue] = []
    for idx, cut_t in enumerate(filtered_cuts):
        if snap_beats and beats_list:
            target_t, beat_snapped = snap_time_to_beat(cut_t, beats_list, beat_window)
        else:
            target_t, beat_snapped = cut_t, False

        if style == "alternate":
            event = "whoosh" if idx % 2 == 0 else "riser"
        else:
            event = style

        if event == "riser":
            pre_roll = lead_in if lead_in > 0 else DEFAULT_RISER_LEAD_IN
        else:
            pre_roll = max(0.0, lead_in)

        cue_t = max(0.0, round(target_t - pre_roll, 4))
        source = "cut+beat" if beat_snapped else "cut"
        desc = f"Scene transition ({event}) at {target_t:.2f}s"
        if beat_snapped:
            desc += " [beat-snapped]"
        cues.append(Cue(
            t=cue_t,
            event=event,
            confidence=confidence,
            source=source,
            description=desc,
        ))
    return cues
