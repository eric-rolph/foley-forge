"""foley-forge command-line interface."""

from __future__ import annotations

import json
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
):
    """Analyze VIDEO and write a scene narrative + SFX timeline into OUT."""
    from .enhance.transitions import VALID_TRANSITION_STYLES
    from .ingest import FFmpegNotFound
    from .pipeline import run

    cfg = Config.load(config)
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
    except FFmpegNotFound as e:
        console.print(f"[red]ffmpeg error:[/] {e}")
        raise typer.Exit(code=2) from e

    _print_summary(summary, out)


def _print_summary(summary: dict, out: Path) -> None:
    result = summary["result"]
    extras = []
    if summary.get("cuts"):
        extras.append(f"{summary['cuts']} cuts")
    if summary.get("beats"):
        extras.append(f"{summary['beats']} beats")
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
):
    """Build an SFX manifest from a folder (tags derived from filenames)."""
    from .sfx import SFXLibrary

    lib = SFXLibrary.from_folder(folder, license=license)
    out.write_text(json.dumps(lib.to_manifest(), indent=2), encoding="utf-8")
    console.print(f"[green]done[/] indexed {len(lib)} sounds -> {out}")


@app.command()
def version():
    """Print the foley-forge version."""
    console.print(f"foley-forge {__version__}")


if __name__ == "__main__":  # pragma: no cover
    app()
