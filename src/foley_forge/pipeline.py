"""The orchestrator: video in, scene narrative + SFX timeline out."""

from __future__ import annotations

import math
from pathlib import Path

from . import sfx as _sfx
from .backends import get_backend
from .config import Config
from .exporters import write_exports
from .ingest import VideoInfo, extract_audio, probe
from .models import (
    VALID_REVIEW_MODES,
    AnalysisResult,
    Cue,
    SceneObservation,
    Timeline,
    TimelineClip,
    classify_cue_review_status,
)
from .sampling import detect_scenes, sample_frames
from .sfx import (
    ClapEmbedder,
    ClapUnavailableError,
    SFXLibrary,
    match_event,
)
from .sfx import clap as _clap

# Interactions with these labels shouldn't win a cue over a more specific one nearby.
_GENERIC = {"movement", "impact"}
_DEFAULT_SFX_DURATION = 0.5


def load_library(config: Config) -> SFXLibrary:
    lib = SFXLibrary.bundled()
    for entry in config.sfx_libraries:
        p = Path(entry)
        if not p.exists():
            continue
        if p.is_file() and p.suffix.lower() == ".json":
            lib.extend(SFXLibrary.load_manifest(p))
        elif p.is_dir():
            manifest = p / "sfx_manifest.json"
            alt_manifest = p / "manifest.json"
            if manifest.is_file():
                lib.extend(SFXLibrary.load_manifest(manifest))
            elif alt_manifest.is_file():
                lib.extend(SFXLibrary.load_manifest(alt_manifest))
            else:
                lib.extend(SFXLibrary.from_folder(p))
    return lib


def fuse(
    observations: list[SceneObservation],
    onsets: list[float],
    config: Config,
    beats: list[float] | None = None,
    cuts: list[float] | None = None,
) -> list[Cue]:
    """Turn per-frame interactions into deduplicated, onset/beat-snapped cues.

    When ``config.scene_transitions`` is enabled and ``cuts`` are supplied,
    automatically adds whoosh/riser transitions on detected scene cuts
    (optionally snapped to musical ``beats`` when ``config.beat_snap`` is True).
    """
    from .enhance.beats import snap_time_to_beat
    from .enhance.transitions import build_scene_transition_cues

    beats_list = list(beats) if beats else []
    raw: list[Cue] = []
    for obs in observations:
        for inter in obs.interactions:
            if inter.confidence < config.min_confidence:
                continue
            t_snap, snapped = _snap(obs.t, onsets, config.snap_window)
            source = "vlm+onset" if snapped else "vlm"
            if config.beat_snap and beats_list:
                t_beat, beat_snapped = snap_time_to_beat(t_snap, beats_list, config.beat_window)
                if beat_snapped:
                    t_snap = t_beat
                    source = f"{source}+beat"
            raw.append(Cue(
                t=t_snap,
                event=inter.label,
                confidence=inter.confidence,
                source=source,
                description=(inter.raw or obs.description)[:160],
            ))

    if config.scene_transitions and cuts:
        raw.extend(build_scene_transition_cues(
            cuts,
            beats=beats_list if config.beat_snap else None,
            style=config.transition_style,
            beat_window=config.beat_window,
            snap_beats=config.beat_snap,
            min_cut_gap=config.transition_min_gap,
            lead_in=config.transition_lead_in,
        ))

    # Non-max suppression: accept cues in priority order (specific before generic,
    # then higher confidence), keeping a cue only if it is >= min_gap from every
    # already-accepted cue. This preserves the min_gap invariant without the greedy
    # anchor-chaining that could drop cues separable from all survivors.
    raw.sort(key=lambda c: (c.event in _GENERIC, -c.confidence, c.t))
    kept: list[Cue] = []
    for cue in raw:
        if all(abs(cue.t - k.t) >= config.min_gap for k in kept):
            kept.append(cue)
    kept.sort(key=lambda c: c.t)
    return kept


def _snap(t: float, onsets: list[float], window: float) -> tuple[float, bool]:
    if not onsets:
        return t, False
    nearest = min(onsets, key=lambda o: abs(o - t))
    if abs(nearest - t) <= window:
        return float(nearest), True
    return t, False


def route_cues(cues: list[Cue], config: Config) -> None:
    """Annotate every cue's ``review_status`` (``"auto"`` vs ``"needs_review"``)."""
    if config.review_mode not in VALID_REVIEW_MODES:
        raise ValueError(
            f"Invalid review_mode {config.review_mode!r} "
            f"(choose from {', '.join(VALID_REVIEW_MODES)})"
        )
    if not (math.isfinite(config.auto_threshold) and 0.0 <= config.auto_threshold <= 1.0):
        raise ValueError(
            f"auto_threshold must be within [0.0, 1.0], got {config.auto_threshold}"
        )
    for cue in cues:
        cue.review_status = classify_cue_review_status(cue, config.auto_threshold)


def should_enable_clap(config: Config, library: SFXLibrary) -> bool:
    """Resolve tri-state ``config.use_clap`` (True=on, False=off, None=auto).

    In ``auto`` (``None``) mode, enables CLAP semantic SFX ranking only when
    optional ``.[clap]`` dependencies are installed AND ``library`` holds
    precomputed embeddings matching ``config.clap_model``.
    """
    if config.use_clap is False:
        return False
    if config.use_clap is True:
        return True
    return (
        _clap.clap_available()
        and library.has_clap_embeddings(
            model_id=config.clap_model,
            commercial=config.commercial,
        )
    )


def build_timeline(
    info: VideoInfo,
    cues: list[Cue],
    config: Config,
    *,
    cuts: list[float] | None = None,
) -> Timeline:
    timeline = Timeline(
        fps=info.fps or 30.0,
        name=Path(info.path).stem + " — foley-forge",
        width=info.width or 1920,
        height=info.height or 1080,
        duration=info.duration or 0.0,
        cuts=list(cuts) if cuts else [],
    )
    if config.include_source_video:
        timeline.add(TimelineClip(
            name=Path(info.path).name,
            media_path=info.path,
            start=0.0,
            duration=info.duration or 0.0,
            kind="video",
            channels=1 if info.has_audio else 0,
            has_audio=info.has_audio,
        ))
    auto_only = config.review_mode == "review"
    for cue in cues:
        if not cue.sfx:
            continue
        if auto_only and cue.review_status != "auto":
            continue
        dur = cue.sfx.duration or _DEFAULT_SFX_DURATION
        clip_meta: dict[str, object] = {
            "event": cue.event,
            "confidence": cue.confidence,
            "review_status": cue.review_status,
            "source": cue.source,
            "license": cue.sfx.license,
            "match_type": cue.sfx.match_type,
            "match_score": cue.sfx.score,
        }
        if cue.sfx.attribution:
            clip_meta["attribution"] = cue.sfx.attribution
        timeline.add(TimelineClip(
            name=cue.sfx.name,
            media_path=cue.sfx.path,
            start=cue.t,
            duration=dur,
            kind="audio",
            gain_db=cue.gain_db,
            role=config.audio_role,
            metadata=clip_meta,
        ))
    return timeline


def analyze(
    video_path: str,
    config: Config,
    outdir: str | Path,
    *,
    clap_embedder: ClapEmbedder | None = None,
) -> AnalysisResult:
    """Run ingest -> scenes -> sample -> caption -> fuse -> match -> route -> timeline."""
    if config.review_mode not in VALID_REVIEW_MODES:
        raise ValueError(
            f"Invalid review_mode {config.review_mode!r} "
            f"(choose from {', '.join(VALID_REVIEW_MODES)})"
        )
    if not (math.isfinite(config.auto_threshold) and 0.0 <= config.auto_threshold <= 1.0):
        raise ValueError(
            f"auto_threshold must be within [0.0, 1.0], got {config.auto_threshold}"
        )

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    info = probe(video_path)

    onsets: list[float] = []
    beats: list[float] = []
    if info.has_audio:
        wav = extract_audio(video_path, str(outdir / "_audio.wav"))
        if wav:
            from .audio import detect_onsets
            onsets = detect_onsets(wav)
            if config.beat_snap:
                from .enhance.beats import detect_beats
                beats = detect_beats(wav)

    need_cuts = config.include_cuts or config.scene_transitions
    cuts = detect_scenes(video_path, config.scene_threshold) if need_cuts else []
    frames = sample_frames(
        info, config.sample_fps, config.max_frames, config.include_cuts, cuts)

    backend = get_backend(config.backend, config.backend_config)
    observations = backend.caption_frames(frames)

    cues = fuse(observations, onsets, config, beats=beats, cuts=cuts)

    _clap_errors = (
        ClapUnavailableError,
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
    )
    library = load_library(config)
    want_clap = should_enable_clap(config, library)
    active_embedder: ClapEmbedder | None = None
    if want_clap:
        if clap_embedder is not None:
            active_embedder = clap_embedder
        else:
            try:
                active_embedder = _sfx.get_clap_embedder(model_id=config.clap_model)
            except _clap_errors:
                active_embedder = None

    allow_on_the_fly = config.use_clap is True
    for cue in cues:
        if active_embedder is not None:
            try:
                cue.sfx = match_event(
                    cue.event,
                    library,
                    config.min_score,
                    config.commercial,
                    use_clap=True,
                    clap_embedder=active_embedder,
                    clap_model=config.clap_model,
                    query_text=cue.description,
                    allow_on_the_fly_embed=allow_on_the_fly,
                    raise_on_clap_error=True,
                )
            except _clap_errors:
                active_embedder = None
                cue.sfx = match_event(
                    cue.event,
                    library,
                    config.min_score,
                    config.commercial,
                    use_clap=False,
                    clap_model=config.clap_model,
                    query_text=cue.description,
                )
        else:
            cue.sfx = match_event(
                cue.event,
                library,
                config.min_score,
                config.commercial,
                use_clap=False,
                clap_model=config.clap_model,
                query_text=cue.description,
            )
        cue.gain_db = config.gain_db

    route_cues(cues, config)

    timeline = build_timeline(info, cues, config, cuts=cuts)
    result = AnalysisResult(
        video_path=info.path,
        fps=info.fps,
        duration=info.duration,
        width=info.width,
        height=info.height,
        backend=config.backend,
        observations=observations,
        onsets=onsets,
        cuts=cuts,
        beats=beats,
        cues=cues,
        timeline=timeline,
        auto_threshold=config.auto_threshold,
        review_mode=config.review_mode,
        has_audio=info.has_audio,
    )
    return result


def run(
    video_path: str,
    config: Config,
    outdir: str | Path,
    *,
    clap_embedder: ClapEmbedder | None = None,
) -> dict:
    """Full run: analyze, write narrative/credits/exports, and optionally enhance audio."""
    from .narrative import write_credits, write_narrative

    outdir = Path(outdir)
    result = analyze(video_path, config, outdir, clap_embedder=clap_embedder)
    narrative_paths = write_narrative(result, outdir)
    credits_path = write_credits(result, outdir)
    export_paths = write_exports(
        result.timeline, outdir, config.formats,
        include_source_video=config.include_source_video,
        audio_role=config.audio_role,
    )
    placed = len(result.timeline.audio_clips) if result.timeline else sum(1 for c in result.cues if c.sfx)
    auto_cues = sum(1 for c in result.cues if c.review_status == "auto")
    needs_review_cues = sum(1 for c in result.cues if c.review_status == "needs_review")
    summary: dict = {
        "result": result,
        "narrative": narrative_paths,
        "credits": credits_path,
        "exports": export_paths,
        "cues": len(result.cues),
        "placed": placed,
        "auto_cues": auto_cues,
        "needs_review_cues": needs_review_cues,
        "review_mode": config.review_mode,
        "auto_threshold": config.auto_threshold,
        "onsets": len(result.onsets),
        "cuts": len(result.cuts),
        "beats": len(result.beats),
    }

    if config.enhance_audio:
        from .enhance.loudness import render_sfx_stem, run_enhance

        wav_path = outdir / "_audio.wav"
        mix_out = outdir / "enhanced_mix.wav"
        if wav_path.exists():
            stem_path = (
                render_sfx_stem(result.timeline, str(outdir / "_sfx_stem.wav"))
                if result.timeline and result.timeline.audio_clips
                else None
            )
            if stem_path:
                enh = run_enhance(
                    stem_path,
                    str(mix_out),
                    voice_path=str(wav_path),
                    normalize=True,
                    target_i=config.target_lufs,
                    target_tp=config.target_tp,
                    target_lra=config.target_lra,
                    duck_threshold=config.duck_threshold,
                    duck_ratio=config.duck_ratio,
                    duck_attack=config.duck_attack,
                    duck_release=config.duck_release,
                    mix_voice=True,
                )
            else:
                enh = run_enhance(
                    str(wav_path),
                    str(mix_out),
                    normalize=True,
                    target_i=config.target_lufs,
                    target_tp=config.target_tp,
                    target_lra=config.target_lra,
                )
            summary["enhance"] = enh.to_dict()

    return summary
