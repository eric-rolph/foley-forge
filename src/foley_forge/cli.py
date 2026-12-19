"""foley-forge command-line interface."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import __version__
from .backends import list_backends
from .config import Config

app = typer.Typer(
    add_completion=False,
    help="Auto-foley for editors: detect on-screen interactions and drop SFX onto a timeline.",
)
console = Console()


@app.command()
def analyze(
    video: Path = typer.Argument(..., exists=True, dir_okay=False, help="Input video (any container)."),
    out: Path = typer.Option(Path("out"), "--out", "-o", help="Output directory."),
    backend: str | None = typer.Option(None, "--backend", "-b", help="mock | openai | anthropic | opencv5"),
    config: Path | None = typer.Option(None, "--config", "-c", help="TOML config file."),
    base_url: str | None = typer.Option(None, "--base-url", help="OpenAI-compatible server URL."),
    model: str | None = typer.Option(None, "--model", help="Model name for openai/anthropic backend."),
    api_key: str | None = typer.Option(None, "--api-key", help="API key (or use env vars)."),
    sample_fps: float | None = typer.Option(None, "--sample-fps", help="Frames/sec to caption."),
    formats: str | None = typer.Option(None, "--formats", help="Comma list: fcp7xml,fcpxml,edl,otio"),
    commercial: bool = typer.Option(True, "--commercial/--non-commercial",
                                    help="Exclude CC-BY-NC sounds (commercial default)."),
    source_video: bool = typer.Option(True, "--source-video/--no-source-video",
                                      help="Place the source clip on the timeline."),
    transitions: bool | None = typer.Option(None, "--transitions/--no-transitions",
                                            help="Auto-place whooshes/risers on detected scene cuts."),
    transition_style: str | None = typer.Option(None, "--transition-style",
                                                help="Scene transition style: whoosh | riser | alternate."),
    beat_snap: bool | None = typer.Option(None, "--beat-snap/--no-beat-snap",
                                          help="Detect musical beats and snap cues/cuts to the beat grid."),
    beat_window: float | None = typer.Option(None, "--beat-window",
                                             help="Beat snap tolerance in seconds (default: 0.12)."),
    enhance_mix: bool | None = typer.Option(None, "--enhance/--no-enhance",
                                            help="Render an auto-ducked, loudnorm-normalized mix WAV."),
    review_mode: str | None = typer.Option(None, "--review-mode",
                                           help="Cue routing mode: auto (place all matched cues) | review (export auto cues only, hold needs_review for review UI)."),
    auto_threshold: float | None = typer.Option(None, "--auto-threshold",
                                                help="Confidence threshold in [0.0, 1.0] for auto vs. needs_review routing (default: 0.75; LAION-CLAP cosine scores typically sit around 0.25-0.55 vs. higher lexical scores)."),
    use_clap: bool | None = typer.Option(None, "--use-clap/--no-use-clap",
                                         help="Enable or disable CLAP semantic SFX matching (default: auto — enables when .[clap] and matching precomputed index-sfx embeddings are present)."),
    clap_model: str | None = typer.Option(None, "--clap-model",
                                          help="CLAP model id for semantic matching (default: laion/clap-htsat-unfused)."),
    sfx_dir: Path | None = typer.Option(None, "--sfx-dir",
                                        help="Optional extra SFX library folder or manifest JSON to include."),
):
    """Analyze VIDEO and write a scene narrative + SFX timeline into OUT."""
    from .enhance.transitions import VALID_TRANSITION_STYLES
    from .ingest import FFmpegNotFound, FFmpegTimeout
    from .models import VALID_REVIEW_MODES
    from .pipeline import run

    try:
        cfg = Config.load(config)
    except ValueError as e:
        console.print(f"[red]config error:[/] {escape(str(e))}")
        raise typer.Exit(code=2) from e
    if backend:
        cfg.backend = backend
    if sample_fps is not None:
        cfg.sample_fps = sample_fps
    if formats:
        cfg.formats = [f.strip() for f in formats.split(",") if f.strip()]
    cfg.commercial = commercial
    cfg.include_source_video = source_video

    if transitions is not None:
        cfg.scene_transitions = transitions
    if transition_style is not None:
        if transition_style not in VALID_TRANSITION_STYLES:
            console.print(
                f"[red]invalid transition style:[/] {escape(transition_style)} "
                f"(choose from {', '.join(VALID_TRANSITION_STYLES)})"
            )
            raise typer.Exit(code=2)
        cfg.transition_style = transition_style
    if beat_snap is not None:
        cfg.beat_snap = beat_snap
    if beat_window is not None:
        cfg.beat_window = beat_window
    if enhance_mix is not None:
        cfg.enhance_audio = enhance_mix
    if review_mode is not None:
        norm_mode = review_mode.strip().lower()
        if norm_mode not in VALID_REVIEW_MODES:
            console.print(
                f"[red]invalid review mode:[/] {escape(review_mode)} "
                f"(choose from {', '.join(VALID_REVIEW_MODES)})"
            )
            raise typer.Exit(code=2)
        cfg.review_mode = norm_mode
    if auto_threshold is not None:
        if not (math.isfinite(auto_threshold) and 0.0 <= auto_threshold <= 1.0):
            console.print(
                f"[red]invalid auto-threshold:[/] {auto_threshold} (must be within [0.0, 1.0])"
            )
            raise typer.Exit(code=2)
        cfg.auto_threshold = auto_threshold
    if use_clap is not None:
        cfg.use_clap = use_clap
    if clap_model is not None:
        cfg.clap_model = clap_model
    if sfx_dir is not None:
        if not sfx_dir.exists():
            console.print(f"[red]sfx-dir not found:[/] {escape(str(sfx_dir))}")
            raise typer.Exit(code=2)
        cfg.sfx_libraries.append(str(sfx_dir))

    # Backend connection overrides.
    if base_url:
        cfg.backend_config["base_url"] = base_url
    if model:
        cfg.backend_config["model"] = model
    if api_key:
        cfg.backend_config["api_key"] = api_key

    console.print(f"[bold]foley-forge[/] · backend=[cyan]{cfg.backend}[/] · {video.name}")
    try:
        summary = run(str(video), cfg, out)
    except (FFmpegNotFound, FFmpegTimeout) as e:
        console.print(f"[red]ffmpeg error:[/] {e}")
        raise typer.Exit(code=2) from e
    except ValueError as e:
        console.print(f"[red]analyze error:[/] {escape(str(e))}")
        raise typer.Exit(code=2) from e

    _print_summary(summary, out)


def _print_summary(summary: dict, out: Path) -> None:
    result = summary["result"]
    extras = []
    if summary.get("cuts"):
        extras.append(f"{summary['cuts']} cuts")
    if summary.get("beats"):
        extras.append(f"{summary['beats']} beats")
    if "auto_cues" in summary and "needs_review_cues" in summary:
        extras.append(
            f"auto={summary['auto_cues']}, needs_review={summary['needs_review_cues']}"
        )
    extra_str = (" - " + " - ".join(extras)) if extras else ""
    console.print(
        f"\n[green]done[/] {summary['placed']}/{summary['cues']} cues placed "
        f"- {summary['onsets']} onsets{extra_str} - {result.duration:.1f}s @ {result.fps:.2f}fps"
    )
    table = Table(title="Timeline exports", show_header=True, header_style="bold")
    table.add_column("Format")
    table.add_column("File")
    for fmt, path in summary["exports"].items():
        table.add_row(fmt, str(path))
    table.add_row("narrative", str(summary["narrative"]["markdown"]))
    table.add_row("credits", str(summary["credits"]))
    if "enhance" in summary and summary["enhance"].get("success"):
        table.add_row("enhanced mix", str(summary["enhance"]["output_path"]))
    console.print(table)
    if summary.get("needs_review_cues", 0) > 0:
        console.print(
            f"\n[yellow]{summary['needs_review_cues']} cue(s) flagged for review[/] "
            f"— run [bold]foley-forge review {summary['narrative']['json']}[/]"
        )
    if "otio" in summary["exports"] and "fcp7xml" not in summary["exports"] and "fcpxml" not in summary["exports"]:
        console.print(f"\nOpen [bold]{summary['exports']['otio']}[/] in any OpenTimelineIO-compatible NLE.")
    else:
        console.print(f"\nOpen [bold]{out / 'drop.xml'}[/] in DaVinci Resolve / Premiere, "
                      f"or [bold]{out / 'drop.fcpxml'}[/] in Final Cut.")


@app.command()
def enhance(
    input: Path = typer.Argument(
        ...,
        help="Input audio or video file (or SFX/music bed when --voice is provided).",
    ),
    out: Path | None = typer.Option(
        None, "--out", "-o",
        help="Output file path (default: INPUT_enhanced.EXT).",
    ),
    voice: Path | None = typer.Option(
        None, "--voice", "--duck-under",
        help="Speech/voice track to duck INPUT under via sidechaincompress.",
    ),
    mix_voice: bool = typer.Option(
        False, "--mix-voice/--stem-only",
        help="Mix the voice track back together with the ducked bed.",
    ),
    normalize: bool = typer.Option(
        True, "--normalize/--no-normalize",
        help="Apply two-pass EBU R128 loudness normalization.",
    ),
    lufs: float | None = typer.Option(
        None, "--lufs",
        help="Target integrated loudness in LUFS (default: -14.0).",
    ),
    true_peak: float | None = typer.Option(
        None, "--true-peak",
        help="Target true peak ceiling in dBTP (default: -1.0).",
    ),
    lra: float | None = typer.Option(
        None, "--lra",
        help="Target loudness range in LU (default: 11.0).",
    ),
    threshold: float | None = typer.Option(
        None, "--threshold",
        help="Sidechain compressor threshold in (0, 1] (default: 0.03).",
    ),
    ratio: float | None = typer.Option(
        None, "--ratio",
        help="Sidechain compressor ratio >= 1.0 (default: 8.0).",
    ),
    attack: float | None = typer.Option(
        None, "--attack",
        help="Sidechain attack time in ms (default: 20.0).",
    ),
    release: float | None = typer.Option(
        None, "--release",
        help="Sidechain release time in ms (default: 300.0).",
    ),
    config: Path | None = typer.Option(
        None, "--config", "-c",
        help="Optional TOML config file for enhance defaults.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Inspect ffmpeg commands and filtergraphs without executing or requiring media files.",
    ),
    json_output: bool = typer.Option(
        False, "--json",
        help="Print the enhancement plan / result as JSON.",
    ),
):
    """Finish the mix: two-pass ffmpeg loudnorm (-14 LUFS, -1 dBTP) + sidechain auto-ducking."""
    from .enhance.loudness import run_enhance
    from .ingest import FFmpegNotFound

    cfg = Config.load(config)
    target_i = cfg.target_lufs if lufs is None else lufs
    target_tp = cfg.target_tp if true_peak is None else true_peak
    target_lra = cfg.target_lra if lra is None else lra
    duck_threshold = cfg.duck_threshold if threshold is None else threshold
    duck_ratio = cfg.duck_ratio if ratio is None else ratio
    duck_attack = cfg.duck_attack if attack is None else attack
    duck_release = cfg.duck_release if release is None else release

    out_path = out or input.with_name(f"{input.stem}_enhanced{input.suffix or '.wav'}")

    if not dry_run:
        if not input.exists():
            console.print(f"[red]input not found:[/] {escape(str(input))}")
            raise typer.Exit(code=2)
        if voice is not None and not voice.exists():
            console.print(f"[red]voice track not found:[/] {escape(str(voice))}")
            raise typer.Exit(code=2)

    try:
        res = run_enhance(
            str(input),
            str(out_path),
            voice_path=str(voice) if voice is not None else None,
            normalize=normalize,
            target_i=target_i,
            target_tp=target_tp,
            target_lra=target_lra,
            duck_threshold=duck_threshold,
            duck_ratio=duck_ratio,
            duck_attack=duck_attack,
            duck_release=duck_release,
            mix_voice=mix_voice,
            dry_run=dry_run,
        )
    except ValueError as e:
        console.print(f"[red]enhance error:[/] {escape(str(e))}")
        raise typer.Exit(code=2) from e
    except FFmpegNotFound as e:
        console.print(f"[red]ffmpeg error:[/] {e}")
        raise typer.Exit(code=2) from e

    if json_output:
        typer.echo(json.dumps(res.to_dict(), indent=2))
        if not res.success:
            raise typer.Exit(code=1)
        return

    if dry_run:
        console.print(f"[bold]Enhance plan (dry-run)[/] · {len(res.plan.steps)} step(s)")
        for idx, step in enumerate(res.plan.steps, start=1):
            typer.echo(f"\n[{idx}] {step.name}: {step.description}")
            typer.echo(f"  filtergraph: {step.filtergraph}")
            typer.echo(f"  command:     {' '.join(step.command)}")
        return

    if not res.success:
        console.print(f"[red]enhance failed:[/] {escape(res.error)}")
        raise typer.Exit(code=1)

    parts = []
    if voice is not None:
        parts.append("ducked+mixed" if mix_voice else "ducked")
    if normalize:
        in_i = res.measured.get("input_i", "?")
        parts.append(f"loudnorm ({in_i} -> {target_i} LUFS, {target_tp} dBTP)")
    console.print(f"[green]done[/] {' · '.join(parts)} -> {res.output_path}")


@app.command()
def captions(
    input: Path = typer.Argument(
        ...,
        help="Input video or audio file to caption.",
    ),
    out: Path | None = typer.Option(
        None, "--out", "-o",
        help="Subtitle output path (default: INPUT.<format>).",
    ),
    fmt: str = typer.Option(
        "srt", "--format", "-f",
        help="Subtitle format: srt | vtt.",
    ),
    burn_in: bool = typer.Option(
        False, "--burn-in/--no-burn-in",
        help="Hardcode (burn in) generated subtitles onto video via ffmpeg.",
    ),
    burn_in_out: Path | None = typer.Option(
        None, "--burn-in-out",
        help="Output video path when --burn-in is enabled (default: INPUT_captioned.EXT).",
    ),
    transcript_out: Path | None = typer.Option(
        None, "--transcript-out",
        help="Optional JSON path to save word-level timestamps (for cut-fillers --transcript).",
    ),
    backend: str = typer.Option(
        "auto", "--backend", "-b",
        help="Transcription backend: auto | faster-whisper | mock.",
    ),
    language: str | None = typer.Option(
        "en", "--language",
        help="Language hint for transcription (e.g. 'en').",
    ),
    model: str = typer.Option(
        "base", "--model",
        help="Whisper model size for faster-whisper (e.g. tiny, base, small, medium).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Inspect transcription plan, subtitle output, and burn-in command without writing files or running ffmpeg.",
    ),
    json_output: bool = typer.Option(
        False, "--json",
        help="Print the caption plan / result as JSON.",
    ),
):
    """Generate SRT/WebVTT captions from VIDEO/AUDIO (and optionally burn them in)."""
    from .talking_head.captions import (
        VALID_CAPTION_FORMATS,
        build_burn_in_cmd,
        format_srt,
        format_vtt,
        resolve_transcription_backend,
        run_burn_in,
        save_transcript,
        transcribe,
        write_captions,
    )

    norm_fmt = fmt.strip().lower().lstrip(".")
    if norm_fmt not in VALID_CAPTION_FORMATS:
        console.print(
            f"[red]invalid caption format:[/] {escape(fmt)} "
            f"(choose from {', '.join(VALID_CAPTION_FORMATS)})"
        )
        raise typer.Exit(code=2)

    try:
        chosen_backend = resolve_transcription_backend(backend)
    except (ValueError, RuntimeError) as e:
        console.print(f"[red]captions error:[/] {escape(str(e))}")
        raise typer.Exit(code=2) from e

    if not dry_run and not input.exists():
        console.print(f"[red]input not found:[/] {escape(str(input))}")
        raise typer.Exit(code=2)

    sub_path = out or input.with_suffix(f".{norm_fmt}")
    burn_path = (
        (burn_in_out or input.with_name(f"{input.stem}_captioned{input.suffix or '.mp4'}"))
        if burn_in
        else None
    )
    burn_cmd = (
        build_burn_in_cmd(str(input), str(sub_path), str(burn_path))
        if burn_path is not None
        else []
    )

    run_backend = "mock" if (dry_run and not input.exists() and backend.strip().lower() == "auto") else chosen_backend
    try:
        result = transcribe(
            str(input),
            backend=run_backend,
            language=language,
            model_size=model,
        )
    except (ValueError, RuntimeError) as e:
        console.print(f"[red]captions error:[/] {escape(str(e))}")
        raise typer.Exit(code=2) from e

    rendered = format_srt(result) if norm_fmt == "srt" else format_vtt(result)

    executed = False
    burned_in = False
    if not dry_run:
        write_captions(result, sub_path, fmt=norm_fmt)
        if transcript_out is not None:
            save_transcript(result, transcript_out)
        executed = True
        if burn_path is not None:
            if not shutil.which("ffmpeg"):
                console.print(
                    "[red]ffmpeg error:[/] ffmpeg not found on PATH. "
                    "Install ffmpeg (https://ffmpeg.org) and retry."
                )
                raise typer.Exit(code=2)
            burned_in = run_burn_in(str(input), str(sub_path), str(burn_path))
            if not burned_in:
                console.print(f"[red]captions burn-in failed[/] -> {escape(str(burn_path))}")
                raise typer.Exit(code=1)

    payload = {
        "executed": executed,
        "success": True,
        "backend": result.backend,
        "format": norm_fmt,
        "subtitle_path": str(sub_path),
        "transcript_path": str(transcript_out) if transcript_out is not None else None,
        "segment_count": len(result.segments),
        "word_count": len(result.words),
        "burn_in": burn_in,
        "burned_in": burned_in,
        "burn_in_output": str(burn_path) if burn_path is not None else None,
        "burn_in_command": burn_cmd,
        "transcript": result.to_dict(),
    }

    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return

    if dry_run:
        console.print(
            f"[bold]Captions plan (dry-run)[/] · backend=[cyan]{result.backend}[/] "
            f"· format=[cyan]{norm_fmt}[/] · {len(result.segments)} segment(s) -> {sub_path}"
        )
        if rendered:
            preview = "\n".join(rendered.splitlines()[:10])
            typer.echo(f"\n{preview}")
        if burn_cmd:
            typer.echo(f"\nburn-in command: {' '.join(burn_cmd)}")
        return

    msg = f"[green]done[/] {len(result.segments)} caption(s) ({result.backend}) -> {sub_path}"
    if burn_path is not None:
        msg += f" · burned-in -> {burn_path}"
    console.print(msg)


@app.command("trim-silence")
def trim_silence(
    input: Path = typer.Argument(
        ...,
        help="Input WAV audio or video file to trim dead air from.",
    ),
    out: Path | None = typer.Option(
        None, "--out", "-o",
        help="Output trimmed media path (default: INPUT_trimmed.EXT).",
    ),
    threshold_db: float = typer.Option(
        -35.0, "--threshold-db",
        help="RMS speech-activity threshold in dBFS (default: -35.0).",
    ),
    min_silence: float = typer.Option(
        0.4, "--min-silence",
        help="Minimum silence gap in seconds required to split speech (default: 0.4).",
    ),
    margin: float = typer.Option(
        0.1, "--margin",
        help="Padding kept around each speech span in seconds (default: 0.1).",
    ),
    edl: Path | None = typer.Option(
        None, "--edl",
        help="Optional CMX3600 EDL path to export the keep-span cut list.",
    ),
    fps: float = typer.Option(
        30.0, "--fps",
        help="Frame rate used for optional EDL export (default: 30.0).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Detect/plan jump-cuts and inspect the ffmpeg command without writing media.",
    ),
    json_output: bool = typer.Option(
        False, "--json",
        help="Print the silence-trim plan / result as JSON.",
    ),
):
    """Detect silence / dead air and trim via ffmpeg jump-cuts (or export an EDL)."""
    from .ingest import FFmpegNotFound, extract_audio
    from .talking_head.silence import (
        TimeSpan,
        build_silence_trim_plan,
        detect_speech_spans,
        get_wav_duration,
        run_jump_cut,
        write_spans_edl,
    )

    if min_silence < 0:
        console.print(f"[red]trim-silence error:[/] min-silence must be >= 0, got {min_silence}")
        raise typer.Exit(code=2)
    if margin < 0:
        console.print(f"[red]trim-silence error:[/] margin must be >= 0, got {margin}")
        raise typer.Exit(code=2)
    if fps <= 0:
        console.print(f"[red]trim-silence error:[/] fps must be > 0, got {fps}")
        raise typer.Exit(code=2)

    out_path = out or input.with_name(f"{input.stem}_trimmed{input.suffix or '.wav'}")

    if not dry_run and not input.exists():
        console.print(f"[red]input not found:[/] {escape(str(input))}")
        raise typer.Exit(code=2)

    placeholder = False
    if input.exists():
        if input.suffix.lower() == ".wav":
            duration = get_wav_duration(input)
            speech_spans = detect_speech_spans(
                input,
                threshold_db=threshold_db,
                min_silence=min_silence,
            )
        else:
            try:
                with tempfile.TemporaryDirectory(prefix="foley_silence_") as tmpdir:
                    tmp_wav = Path(tmpdir) / "audio.wav"
                    extracted = extract_audio(str(input), str(tmp_wav), sample_rate=16000)
                    if not extracted:
                        console.print(f"[red]trim-silence error:[/] no audio stream in {escape(str(input))}")
                        raise typer.Exit(code=2)
                    duration = get_wav_duration(extracted)
                    speech_spans = detect_speech_spans(
                        extracted,
                        threshold_db=threshold_db,
                        min_silence=min_silence,
                    )
            except FFmpegNotFound as e:
                console.print(f"[red]ffmpeg error:[/] {e}")
                raise typer.Exit(code=2) from e
    else:
        # Offline dry-run without media on disk: produce a deterministic example plan.
        placeholder = True
        duration = 10.0
        speech_spans = [
            TimeSpan(start=0.5, end=4.0, label="speech"),
            TimeSpan(start=6.0, end=9.5, label="speech"),
        ]

    plan = build_silence_trim_plan(
        str(input),
        str(out_path),
        speech_spans,
        duration,
        threshold_db=threshold_db,
        min_silence=min_silence,
        margin=margin,
    )

    executed = False
    edl_written: str | None = None
    if not dry_run:
        if edl is not None:
            write_spans_edl(plan.keep_spans, input, edl, fps=fps)
            edl_written = str(edl)
        if plan.keep_spans:
            if not shutil.which("ffmpeg"):
                console.print(
                    "[red]ffmpeg error:[/] ffmpeg not found on PATH. "
                    "Install ffmpeg (https://ffmpeg.org) and retry."
                )
                raise typer.Exit(code=2)
            ok = run_jump_cut(str(input), str(out_path), plan.keep_spans)
            if not ok:
                console.print(f"[red]trim-silence failed[/] -> {escape(str(out_path))}")
                raise typer.Exit(code=1)
            executed = True

    payload = {
        "executed": executed,
        "success": True,
        "placeholder": placeholder,
        "edl_path": edl_written or (str(edl) if edl is not None else None),
        "plan": plan.to_dict(),
    }

    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return

    if dry_run:
        console.print(f"[bold]Trim-silence plan (dry-run)[/] · {plan.summary()}")
        for idx, sp in enumerate(plan.keep_spans, start=1):
            typer.echo(f"  keep[{idx}]: {sp.start:.3f}s -> {sp.end:.3f}s ({sp.duration:.3f}s)")
        if plan.filtergraph:
            typer.echo(f"  filtergraph: {plan.filtergraph}")
        if plan.command:
            typer.echo(f"  command:     {' '.join(plan.command)}")
        return

    if not plan.keep_spans:
        console.print("[yellow]no active speech detected[/] · nothing to trim")
        return

    msg = f"[green]done[/] {plan.summary()} -> {out_path}"
    if edl_written:
        msg += f" · EDL -> {edl_written}"
    console.print(msg)


@app.command("cut-fillers")
def cut_fillers(
    input: Path = typer.Argument(
        ...,
        help="Input audio or video file to remove filler words from.",
    ),
    transcript: Path | None = typer.Option(
        None, "--transcript", "-t",
        help="Path to word-timestamp transcript JSON (or SRT/VTT). If omitted, transcribes automatically.",
    ),
    out: Path | None = typer.Option(
        None, "--out", "-o",
        help="Output cleaned media path (default: INPUT_clean.EXT).",
    ),
    margin: float = typer.Option(
        0.03, "--margin",
        help="Cut margin around each filler word in seconds, clamped against neighboring words (default: 0.03).",
    ),
    lexicon: str | None = typer.Option(
        None, "--lexicon",
        help="Optional comma-separated custom filler words/phrases (replaces default lexicon).",
    ),
    backend: str = typer.Option(
        "auto", "--backend", "-b",
        help="Transcription backend when --transcript is omitted: auto | faster-whisper | mock.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Detect fillers and inspect the cut plan & ffmpeg command without executing.",
    ),
    json_output: bool = typer.Option(
        False, "--json",
        help="Print the filler cut plan / result as JSON.",
    ),
):
    """Detect and cut verbal fillers (um, uh, you know, i mean, ...) using word timestamps."""
    from .talking_head.captions import (
        load_transcript,
        resolve_transcription_backend,
        transcribe,
    )
    from .talking_head.fillers import build_filler_cut_plan, run_remove_fillers
    from .talking_head.silence import get_wav_duration

    if margin < 0:
        console.print(f"[red]cut-fillers error:[/] margin must be >= 0, got {margin}")
        raise typer.Exit(code=2)

    out_path = out or input.with_name(f"{input.stem}_clean{input.suffix or '.wav'}")

    if not dry_run and not input.exists():
        console.print(f"[red]input not found:[/] {escape(str(input))}")
        raise typer.Exit(code=2)

    if transcript is not None:
        try:
            tr = load_transcript(transcript)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
            console.print(f"[red]transcript error:[/] {escape(str(e))}")
            raise typer.Exit(code=2) from e
    else:
        try:
            chosen_backend = resolve_transcription_backend(backend)
            run_backend = (
                "mock"
                if (dry_run and not input.exists() and backend.strip().lower() == "auto")
                else chosen_backend
            )
            tr = transcribe(str(input), backend=run_backend)
        except (ValueError, RuntimeError) as e:
            console.print(f"[red]cut-fillers error:[/] {escape(str(e))}")
            raise typer.Exit(code=2) from e

    custom_lexicon = (
        [item.strip() for item in lexicon.split(",") if item.strip()]
        if lexicon is not None
        else None
    )

    duration = tr.duration
    if input.exists() and input.suffix.lower() == ".wav":
        duration = max(duration, get_wav_duration(input))
    if duration <= 0.0 and tr.words:
        duration = max(w.end for w in tr.words)

    plan = build_filler_cut_plan(
        str(input),
        str(out_path),
        tr,
        lexicon=custom_lexicon,
        margin=margin,
        duration=duration if duration > 0 else None,
    )

    executed = False
    if not dry_run and plan.fillers and plan.keep_spans:
        if not shutil.which("ffmpeg"):
            console.print(
                "[red]ffmpeg error:[/] ffmpeg not found on PATH. "
                "Install ffmpeg (https://ffmpeg.org) and retry."
            )
            raise typer.Exit(code=2)
        ok = run_remove_fillers(
            str(input),
            str(out_path),
            plan.fillers,
            duration=plan.duration,
        )
        if not ok:
            console.print(f"[red]cut-fillers failed[/] -> {escape(str(out_path))}")
            raise typer.Exit(code=1)
        executed = True

    payload = {
        "executed": executed,
        "success": True,
        "transcript_source": str(transcript) if transcript is not None else tr.backend,
        "plan": plan.to_dict(),
    }

    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return

    if dry_run:
        console.print(f"[bold]Cut-fillers plan (dry-run)[/] · {plan.summary()}")
        for idx, fl in enumerate(plan.fillers, start=1):
            typer.echo(
                f"  filler[{idx}]: '{fl.text}' {fl.start:.3f}s-{fl.end:.3f}s "
                f"(cut {fl.cut_start:.3f}s-{fl.cut_end:.3f}s)"
            )
        if plan.filtergraph:
            typer.echo(f"  filtergraph: {plan.filtergraph}")
        if plan.command:
            typer.echo(f"  command:     {' '.join(plan.command)}")
        return

    if not plan.fillers:
        console.print(f"[green]done[/] {plan.summary()}")
        return

    console.print(f"[green]done[/] {plan.summary()} -> {out_path}")


@app.command()
def highlights(
    input: Path = typer.Argument(
        ...,
        help="Input video or audio file to score and extract highlight clips from.",
    ),
    out: Path = typer.Option(
        Path("highlights"), "--out", "-o",
        help="Output directory for extracted highlight clips and optional EDL.",
    ),
    min_dur: float = typer.Option(
        15.0, "--min-dur",
        help="Minimum highlight clip duration in seconds (default: 15.0).",
    ),
    max_dur: float = typer.Option(
        60.0, "--max-dur",
        help="Maximum highlight clip duration in seconds (default: 60.0).",
    ),
    max_clips: int = typer.Option(
        5, "--max-clips",
        help="Maximum number of non-overlapping highlight clips (default: 5).",
    ),
    vertical: bool = typer.Option(
        False, "--vertical/--landscape",
        help="Center-crop extracted video clips to 9:16 vertical (1080x1920).",
    ),
    transcript: Path | None = typer.Option(
        None, "--transcript", "-t",
        help="Optional transcript JSON/SRT/VTT or scene_narrative.json for narrative scoring.",
    ),
    edl: Path | None = typer.Option(
        None, "--edl",
        help="Optional CMX3600 EDL path to export the ranked highlight reel.",
    ),
    fps: float = typer.Option(
        30.0, "--fps",
        help="Frame rate used for EDL export when not probed from video (default: 30.0).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run",
        help="Score highlights and inspect ffmpeg commands without writing media.",
    ),
    json_output: bool = typer.Option(
        False, "--json",
        help="Print ranked highlights and extraction plan as JSON.",
    ),
):
    """Score and extract ranked Highlight / Shorts clips (with optional 9:16 crop & EDL)."""
    from .ingest import FFmpegNotFound, FFmpegTimeout, extract_audio, probe
    from .repurpose.highlights import (
        SceneCut,
        build_highlight_plan,
        load_highlights_context,
        run_highlight_extract,
        score_highlights,
        write_highlights_edl,
    )
    from .sampling import detect_scenes
    from .talking_head.captions import CaptionSegment, TranscriptResult
    from .talking_head.silence import get_wav_duration

    if min_dur <= 0:
        console.print(f"[red]highlights error:[/] min-dur must be > 0, got {min_dur}")
        raise typer.Exit(code=2)
    if max_dur < min_dur:
        console.print(
            f"[red]highlights error:[/] max-dur ({max_dur}) must be >= min-dur ({min_dur})"
        )
        raise typer.Exit(code=2)
    if max_clips < 1:
        console.print(f"[red]highlights error:[/] max-clips must be >= 1, got {max_clips}")
        raise typer.Exit(code=2)
    if fps <= 0:
        console.print(f"[red]highlights error:[/] fps must be > 0, got {fps}")
        raise typer.Exit(code=2)

    if not dry_run and not input.exists():
        console.print(f"[red]input not found:[/] {escape(str(input))}")
        raise typer.Exit(code=2)

    tr_result: TranscriptResult | None = None
    ctx_cuts: list[SceneCut] = []
    ctx_obs: list[dict] = []
    if transcript is not None:
        try:
            tr_result, ctx_cuts, ctx_obs = load_highlights_context(transcript)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
            console.print(f"[red]transcript error:[/] {escape(str(e))}")
            raise typer.Exit(code=2) from e

    placeholder = False
    detected_cuts: list[SceneCut | float] = list(ctx_cuts)
    onsets: list[float] | None = None
    duration = 0.0
    eff_fps = fps

    if input.exists():
        if input.suffix.lower() == ".wav":
            duration = get_wav_duration(input)
            clips = score_highlights(
                duration=duration,
                cuts=detected_cuts or None,
                wav_path=input,
                transcript=tr_result,
                observations=ctx_obs or None,
                min_dur=min_dur,
                max_dur=max_dur,
                max_clips=max_clips,
            )
        else:
            try:
                info = probe(str(input))
                duration = info.duration
                if info.fps and info.fps > 0:
                    eff_fps = info.fps
                if not detected_cuts:
                    detected_cuts = detect_scenes(str(input))
                if info.has_audio:
                    with tempfile.TemporaryDirectory(prefix="foley_highlights_") as tmpdir:
                        tmp_wav = Path(tmpdir) / "audio.wav"
                        extracted = extract_audio(str(input), str(tmp_wav), sample_rate=16000)
                        clips = score_highlights(
                            duration=duration,
                            cuts=detected_cuts or None,
                            wav_path=extracted if extracted else None,
                            transcript=tr_result,
                            observations=ctx_obs or None,
                            min_dur=min_dur,
                            max_dur=max_dur,
                            max_clips=max_clips,
                        )
                else:
                    clips = score_highlights(
                        duration=duration,
                        cuts=detected_cuts or None,
                        transcript=tr_result,
                        observations=ctx_obs or None,
                        min_dur=min_dur,
                        max_dur=max_dur,
                        max_clips=max_clips,
                    )
            except (FFmpegNotFound, FFmpegTimeout) as e:
                console.print(f"[red]ffmpeg error:[/] {e}")
                raise typer.Exit(code=2) from e
    else:
        # Offline dry-run without media on disk: deterministic placeholder scoring.
        placeholder = True
        duration = max(180.0, max_dur * 2.5)
        if not detected_cuts:
            detected_cuts = [
                SceneCut(t=12.0), SceneCut(t=18.0), SceneCut(t=24.0), SceneCut(t=32.0),
                SceneCut(t=74.0), SceneCut(t=82.0), SceneCut(t=91.0),
                SceneCut(t=130.0), SceneCut(t=142.0),
            ]
        onsets = [
            14.2, 15.0, 16.4, 18.1, 19.3, 21.0, 23.2, 25.5,
            76.0, 78.2, 81.5, 84.0, 87.3,
            132.5, 136.0,
        ]
        if tr_result is None and not ctx_obs:
            tr_result = TranscriptResult(
                segments=[
                    CaptionSegment(
                        start=12.0,
                        end=34.0,
                        text="Wait, here's the secret hack that makes this insane!",
                    ),
                    CaptionSegment(
                        start=74.0,
                        end=96.0,
                        text="This pro tip is a huge game changer — watch closely!",
                    ),
                    CaptionSegment(
                        start=130.0,
                        end=150.0,
                        text="Remember this important mistake before you export.",
                    ),
                ],
                duration=duration,
                backend="mock",
            )
        clips = score_highlights(
            duration=duration,
            cuts=detected_cuts,
            onsets=onsets,
            transcript=tr_result,
            observations=ctx_obs or None,
            min_dur=min_dur,
            max_dur=max_dur,
            max_clips=max_clips,
        )

    plan = build_highlight_plan(
        input,
        out,
        clips,
        duration,
        min_dur=min_dur,
        max_dur=max_dur,
        max_clips=max_clips,
        vertical=vertical,
        edl_path=edl,
    )

    executed = False
    edl_written: str | None = None
    if not dry_run:
        if edl is not None:
            write_highlights_edl(plan.clips, input, edl, fps=eff_fps)
            edl_written = str(edl)
        if plan.clips:
            if not shutil.which("ffmpeg"):
                console.print(
                    "[red]ffmpeg error:[/] ffmpeg not found on PATH. "
                    "Install ffmpeg (https://ffmpeg.org) and retry."
                )
                raise typer.Exit(code=2)
            for clip, out_file in zip(plan.clips, plan.output_files, strict=True):
                ok = run_highlight_extract(input, out_file, clip, vertical=vertical)
                if not ok:
                    console.print(f"[red]highlights extract failed[/] -> {escape(out_file)}")
                    raise typer.Exit(code=1)
            executed = True

    payload = {
        "executed": executed,
        "success": True,
        "placeholder": placeholder,
        "edl_path": edl_written or (str(edl) if edl is not None else None),
        "plan": plan.to_dict(),
    }

    if json_output:
        typer.echo(json.dumps(payload, indent=2))
        return

    if dry_run:
        console.print(f"[bold]Highlights plan (dry-run)[/] · {plan.summary()}")
        for idx, (clip, cmd) in enumerate(zip(plan.clips, plan.commands, strict=True), start=1):
            reason_str = "; ".join(clip.reasons[:3])
            typer.echo(
                f"  #{idx} [{clip.start:.2f}s -> {clip.end:.2f}s] ({clip.duration:.2f}s) "
                f"score={clip.score:.3f} · {reason_str}"
            )
            typer.echo(f"     cmd: {' '.join(cmd)}")
        return

    if not plan.clips:
        console.print("[yellow]no highlight clips found[/] matching duration constraints")
        return

    msg = f"[green]done[/] {plan.summary()} -> {out}"
    if edl_written:
        msg += f" · EDL -> {edl_written}"
    console.print(msg)


@app.command()
def review(
    timeline_json: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Path to scene_narrative.json or timeline JSON to review.",
    ),
    port: int = typer.Option(
        8765, "--port", "-p",
        help="Local HTTP port for the Cue Review UI (default: 8765).",
    ),
    host: str = typer.Option(
        "127.0.0.1", "--host",
        help="Local interface to bind (default: 127.0.0.1).",
    ),
    sfx_dir: Path | None = typer.Option(
        None, "--sfx-dir",
        help="Optional extra SFX library folder to serve alongside built-in starter SFX.",
    ),
    auto_threshold: float | None = typer.Option(
        None, "--auto-threshold",
        help="Optional confidence threshold override in [0.0, 1.0] for auto vs. needs_review routing.",
    ),
    no_browser: bool = typer.Option(
        False, "--no-browser",
        help="Start the local server without opening a web browser.",
    ),
):
    """Launch the local Interactive Cue Review Web UI for TIMELINE_JSON."""
    from .review.server import serve_review

    if sfx_dir is not None and not sfx_dir.exists():
        console.print(f"[red]sfx-dir not found:[/] {escape(str(sfx_dir))}")
        raise typer.Exit(code=2)
    if auto_threshold is not None and not (math.isfinite(auto_threshold) and 0.0 <= auto_threshold <= 1.0):
        console.print(
            f"[red]invalid auto-threshold:[/] {auto_threshold} (must be within [0.0, 1.0])"
        )
        raise typer.Exit(code=2)

    url = f"http://{host}:{port}"
    console.print(
        f"[bold]foley-forge review[/] · serving [cyan]{escape(timeline_json.name)}[/] at [bold]{url}[/] "
        "(Ctrl+C to stop)"
    )
    try:
        serve_review(
            timeline_json,
            host=host,
            port=port,
            sfx_dir=sfx_dir,
            auto_threshold=auto_threshold,
            open_browser=not no_browser,
            quiet=True,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError, OSError) as e:
        console.print(f"[red]review error:[/] {escape(str(e))}")
        raise typer.Exit(code=2) from e


@app.command()
def backends():
    """List caption backends and whether each can run right now."""
    table = Table(title="Caption backends", header_style="bold")
    table.add_column("Name")
    table.add_column("Available")
    table.add_column("Description")
    for name, available, desc in list_backends():
        mark = "[green]yes[/]" if available else "[yellow]no[/]"
        table.add_row(name, mark, escape(desc))
    console.print(table)


@app.command("index-sfx")
def index_sfx(
    folder: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder of audio files."),
    out: Path = typer.Option(Path("sfx_manifest.json"), "--out", "-o", help="Manifest output path."),
    license: str = typer.Option("CC0-1.0", "--license", help="License to record for these files."),
    embed_clap: bool = typer.Option(
        False, "--embed-clap/--no-embed-clap",
        help="Precompute normalized CLAP audio embeddings alongside the manifest (requires .[clap]).",
    ),
    clap_model: str = typer.Option(
        "laion/clap-htsat-unfused", "--clap-model",
        help="CLAP model identifier used when --embed-clap is enabled.",
    ),
    embeddings_format: str = typer.Option(
        "npz", "--embeddings-format",
        help="Embedding storage format when --embed-clap is enabled: npz (sidecar) | json (inline).",
    ),
):
    """Build an SFX manifest from a folder (optionally precomputing CLAP embeddings)."""
    from .sfx import (
        VALID_EMBEDDINGS_FORMATS,
        ClapUnavailableError,
        SFXLibrary,
        get_clap_embedder,
    )

    norm_fmt = embeddings_format.strip().lower()
    if norm_fmt not in VALID_EMBEDDINGS_FORMATS:
        console.print(
            f"[red]invalid embeddings-format:[/] {escape(embeddings_format)} "
            f"(choose from {', '.join(VALID_EMBEDDINGS_FORMATS)})"
        )
        raise typer.Exit(code=2)

    lib = SFXLibrary.from_folder(folder, license=license)
    embedded_count = 0
    if embed_clap:
        try:
            embedder = get_clap_embedder(model_id=clap_model)
        except ClapUnavailableError as e:
            console.print(f"[red]CLAP unavailable:[/] {escape(str(e))}")
            raise typer.Exit(code=2) from e
        embedded_count = lib.compute_clap_embeddings(embedder)

    manifest_path, sidecar_path = lib.save_manifest(out, embeddings_format=norm_fmt)
    if embed_clap:
        extra = f" + {sidecar_path}" if sidecar_path else " (inline JSON)"
        console.print(
            f"[green]done[/] indexed {len(lib)} sounds ({embedded_count} CLAP embeddings, "
            f"model={escape(clap_model)}) -> {manifest_path}{extra}"
        )
    else:
        console.print(f"[green]done[/] indexed {len(lib)} sounds -> {manifest_path}")


@app.command()
def version():
    """Print the foley-forge version."""
    console.print(f"foley-forge {__version__}")


if __name__ == "__main__":  # pragma: no cover
    app()
