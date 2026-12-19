"""Loudness normalization + auto-ducking command builders and runner (ffmpeg).

After foley-forge places SFX, normalize the mix to a YouTube-friendly target
(EBU R128, -14 LUFS integrated, -1 dBTP) using a two-pass ``loudnorm`` (so
dynamics survive), and duck SFX/music under the speech track with
``sidechaincompress`` — the OSS equivalent of Resolve's IntelliTrack.

All command / plan builders are pure (return ffmpeg argument lists or inspectable
:class:`EnhancePlan` objects) so ``--dry-run`` and unit tests never require media
files or ffmpeg. Thin runners execute them when ffmpeg is available.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..ingest import DEFAULT_FFMPEG_TIMEOUT, FFmpegNotFound

if TYPE_CHECKING:
    from ..models import Timeline

TARGET_I = -14.0    # integrated loudness (LUFS), YouTube-ish
TARGET_TP = -1.0    # true peak (dBTP)
TARGET_LRA = 11.0   # loudness range (LU)

DEFAULT_DUCK_THRESHOLD = 0.03
DEFAULT_DUCK_RATIO = 8.0
DEFAULT_DUCK_ATTACK = 20.0
DEFAULT_DUCK_RELEASE = 300.0

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
_NON_FINITE = {"-inf", "inf", "+inf", "nan", "-nan"}

_DRY_RUN_MEASURED = {
    "input_i": "<measured_I>",
    "input_tp": "<measured_TP>",
    "input_lra": "<measured_LRA>",
    "input_thresh": "<measured_thresh>",
    "target_offset": "<target_offset>",
}


@dataclass
class EnhanceStep:
    """One ffmpeg invocation inside an enhancement plan."""

    name: str
    command: list[str]
    filtergraph: str
    description: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EnhancePlan:
    """Inspectable plan of ffmpeg commands and filtergraphs for mix finishing."""

    input_path: str
    output_path: str
    voice_path: str | None = None
    normalize: bool = True
    target_i: float = TARGET_I
    target_tp: float = TARGET_TP
    target_lra: float = TARGET_LRA
    duck_threshold: float = DEFAULT_DUCK_THRESHOLD
    duck_ratio: float = DEFAULT_DUCK_RATIO
    duck_attack: float = DEFAULT_DUCK_ATTACK
    duck_release: float = DEFAULT_DUCK_RELEASE
    mix_voice: bool = False
    steps: list[EnhanceStep] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "voice_path": self.voice_path,
            "normalize": self.normalize,
            "target_i": self.target_i,
            "target_tp": self.target_tp,
            "target_lra": self.target_lra,
            "duck_threshold": self.duck_threshold,
            "duck_ratio": self.duck_ratio,
            "duck_attack": self.duck_attack,
            "duck_release": self.duck_release,
            "mix_voice": self.mix_voice,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class EnhanceResult:
    """Outcome of :func:`run_enhance` (dry-run or executed)."""

    plan: EnhancePlan
    executed: bool
    success: bool
    output_path: str
    measured: dict = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "executed": self.executed,
            "success": self.success,
            "output_path": self.output_path,
            "measured": self.measured,
            "error": self.error,
            "plan": self.plan.to_dict(),
        }


def _extract_filtergraph(cmd: list[str]) -> str:
    for flag in ("-filter_complex", "-af"):
        if flag in cmd:
            idx = cmd.index(flag)
            if idx + 1 < len(cmd):
                return cmd[idx + 1]
    return ""


def _is_non_finite(val: object) -> bool:
    return str(val).strip().lower() in _NON_FINITE


def build_loudnorm_measure_cmd(
    input_path: str,
    ffmpeg: str = "ffmpeg",
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
) -> list[str]:
    """Pass 1: measure loudness, printing JSON stats to stderr."""
    return [
        ffmpeg, "-hide_banner", "-i", str(input_path),
        "-af",
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
        "-f", "null", "-",
    ]


def build_loudnorm_apply_cmd(
    input_path: str,
    output_path: str,
    measured: dict,
    ffmpeg: str = "ffmpeg",
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
    copy_video: bool = True,
) -> list[str]:
    """Pass 2: apply linear normalization using the measured values from pass 1.

    If ``measured`` contains non-finite values (e.g. digital silence where
    ffmpeg reports ``-inf``), falls back cleanly to single-pass dynamic
    ``loudnorm`` so ffmpeg does not reject ``measured_I=-inf``.
    """
    keys = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    has_non_finite = any(_is_non_finite(measured.get(k, 0)) for k in keys)
    if has_non_finite:
        af = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
    else:
        af = (
            f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
            f":measured_I={measured.get('input_i', 0)}"
            f":measured_TP={measured.get('input_tp', 0)}"
            f":measured_LRA={measured.get('input_lra', 0)}"
            f":measured_thresh={measured.get('input_thresh', 0)}"
            f":offset={measured.get('target_offset', 0)}:linear=true"
        )
    cmd = [ffmpeg, "-y", "-i", str(input_path), "-af", af]
    if copy_video and Path(output_path).suffix.lower() in _VIDEO_EXTS:
        cmd.extend(["-c:v", "copy"])
    if Path(output_path).suffix.lower() == ".wav":
        # loudnorm upsamples internally to 192 kHz, causing ffmpeg to write
        # WAVE_FORMAT_EXTENSIBLE (0xFFFE) which Python < 3.13 wave rejects.
        cmd.extend(["-ar", "48000", "-c:a", "pcm_s16le"])
    cmd.append(str(output_path))
    return cmd


def build_duck_cmd(
    music_path: str,
    voice_path: str,
    output_path: str,
    threshold: float = DEFAULT_DUCK_THRESHOLD,
    ratio: float = DEFAULT_DUCK_RATIO,
    attack: float = DEFAULT_DUCK_ATTACK,
    release: float = DEFAULT_DUCK_RELEASE,
    ffmpeg: str = "ffmpeg",
    mix_voice: bool = False,
) -> list[str]:
    """Duck ``music_path`` under ``voice_path`` (voice as sidechain trigger).

    When ``mix_voice=False`` (default), outputs the ducked SFX/music stem only.
    When ``mix_voice=True``, splits the voice input and mixes it back together
    with the ducked bed into a combined master.
    """
    sc_opts = (
        f"sidechaincompress="
        f"threshold={threshold}:ratio={ratio}:attack={attack}:release={release}"
    )
    if mix_voice:
        fc = (
            f"[1:a]asplit=2[sc][voice];"
            f"[0:a][sc]{sc_opts}[ducked];"
            f"[ducked][voice]amix=inputs=2:duration=longest:normalize=0[out]"
        )
    else:
        fc = f"[0:a][1:a]{sc_opts}[out]"
    cmd = [
        ffmpeg, "-y", "-i", str(music_path), "-i", str(voice_path),
        "-filter_complex", fc, "-map", "[out]",
    ]
    if Path(output_path).suffix.lower() == ".wav":
        cmd.extend(["-c:a", "pcm_s16le"])
    cmd.append(str(output_path))
    return cmd


def build_sfx_stem_cmd(
    timeline: Timeline,
    output_path: str,
    ffmpeg: str = "ffmpeg",
    sample_rate: int = 44100,
) -> list[str]:
    """Build an ffmpeg command that renders all timeline SFX clips into one WAV stem.

    Returns ``[]`` if the timeline has no audio clips with media paths.
    """
    clips = [c for c in timeline.audio_clips if c.media_path]
    if not clips:
        return []

    cmd: list[str] = [ffmpeg, "-y"]
    chains: list[str] = []
    labels: list[str] = []
    for idx, clip in enumerate(clips):
        cmd.extend(["-i", str(clip.media_path)])
        delay_ms = max(0, round(clip.start * 1000))
        label = f"[s{idx}]"
        chains.append(
            f"[{idx}:a]aformat=sample_rates={sample_rate}:channel_layouts=mono,"
            f"volume={clip.gain_db}dB,adelay={delay_ms}:all=1{label}"
        )
        labels.append(label)

    if len(clips) == 1:
        fc = chains[0]
        out_label = labels[0]
    else:
        fc = ";".join(chains) + (
            f";{''.join(labels)}amix=inputs={len(clips)}:duration=longest:normalize=0[out]"
        )
        out_label = "[out]"

    cmd.extend([
        "-filter_complex", fc,
        "-map", out_label,
        "-ar", str(sample_rate),
        "-ac", "1",
        "-acodec", "pcm_s16le",
        str(output_path),
    ])
    return cmd


def _validate_enhance_params(
    *,
    normalize: bool,
    voice_path: str | None,
    duck_threshold: float,
    duck_ratio: float,
    duck_attack: float,
    duck_release: float,
) -> None:
    if not normalize and not voice_path:
        raise ValueError(
            "Nothing to do: enable loudness normalization or provide a voice/sidechain track."
        )
    if not (0.0 < duck_threshold <= 1.0):
        raise ValueError(f"duck_threshold must be in (0, 1], got {duck_threshold}")
    if duck_ratio < 1.0:
        raise ValueError(f"duck_ratio must be >= 1.0, got {duck_ratio}")
    if duck_attack <= 0.0:
        raise ValueError(f"duck_attack must be > 0, got {duck_attack}")
    if duck_release <= 0.0:
        raise ValueError(f"duck_release must be > 0, got {duck_release}")


def build_enhance_plan(
    input_path: str,
    output_path: str,
    voice_path: str | None = None,
    *,
    normalize: bool = True,
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
    duck_threshold: float = DEFAULT_DUCK_THRESHOLD,
    duck_ratio: float = DEFAULT_DUCK_RATIO,
    duck_attack: float = DEFAULT_DUCK_ATTACK,
    duck_release: float = DEFAULT_DUCK_RELEASE,
    mix_voice: bool = False,
    ffmpeg: str = "ffmpeg",
    measured: dict | None = None,
    intermediate_path: str | None = None,
) -> EnhancePlan:
    """Build a pure, inspectable :class:`EnhancePlan` of ffmpeg commands & filtergraphs."""
    _validate_enhance_params(
        normalize=normalize,
        voice_path=voice_path,
        duck_threshold=duck_threshold,
        duck_ratio=duck_ratio,
        duck_attack=duck_attack,
        duck_release=duck_release,
    )

    steps: list[EnhanceStep] = []
    loudnorm_input = str(input_path)

    if voice_path is not None:
        if normalize:
            out_p = Path(output_path)
            duck_out = intermediate_path or str(out_p.with_name(f"{out_p.stem}._ducked.wav"))
            loudnorm_input = duck_out
        else:
            duck_out = str(output_path)

        duck_cmd = build_duck_cmd(
            str(input_path),
            str(voice_path),
            duck_out,
            threshold=duck_threshold,
            ratio=duck_ratio,
            attack=duck_attack,
            release=duck_release,
            ffmpeg=ffmpeg,
            mix_voice=mix_voice,
        )
        desc = (
            "Duck SFX/music under voice and mix together"
            if mix_voice
            else "Duck SFX/music stem under voice via sidechaincompress"
        )
        steps.append(EnhanceStep(
            name="duck",
            command=duck_cmd,
            filtergraph=_extract_filtergraph(duck_cmd),
            description=desc,
        ))

    if normalize:
        measure_cmd = build_loudnorm_measure_cmd(
            loudnorm_input,
            ffmpeg=ffmpeg,
            target_i=target_i,
            target_tp=target_tp,
            target_lra=target_lra,
        )
        steps.append(EnhanceStep(
            name="loudnorm_measure",
            command=measure_cmd,
            filtergraph=_extract_filtergraph(measure_cmd),
            description=f"Pass 1: measure loudness (target {target_i} LUFS, {target_tp} dBTP)",
        ))

        apply_stats = measured if measured is not None else _DRY_RUN_MEASURED
        apply_cmd = build_loudnorm_apply_cmd(
            loudnorm_input,
            str(output_path),
            apply_stats,
            ffmpeg=ffmpeg,
            target_i=target_i,
            target_tp=target_tp,
            target_lra=target_lra,
        )
        steps.append(EnhanceStep(
            name="loudnorm_apply",
            command=apply_cmd,
            filtergraph=_extract_filtergraph(apply_cmd),
            description=f"Pass 2: apply linear loudnorm -> {output_path}",
        ))

    return EnhancePlan(
        input_path=str(input_path),
        output_path=str(output_path),
        voice_path=str(voice_path) if voice_path is not None else None,
        normalize=normalize,
        target_i=target_i,
        target_tp=target_tp,
        target_lra=target_lra,
        duck_threshold=duck_threshold,
        duck_ratio=duck_ratio,
        duck_attack=duck_attack,
        duck_release=duck_release,
        mix_voice=mix_voice,
        steps=steps,
    )


def run_loudnorm(
    input_path: str,
    output_path: str,
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
    *,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> bool:
    """Execute the two-pass normalization. Returns True on success."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        p1 = subprocess.run(
            build_loudnorm_measure_cmd(input_path, ffmpeg, target_i, target_tp, target_lra),
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False
    measured = _parse_loudnorm_json(p1.stderr)
    if not measured:
        return False
    try:
        p2 = subprocess.run(
            build_loudnorm_apply_cmd(
                input_path, output_path, measured, ffmpeg, target_i, target_tp, target_lra
            ),
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            Path(output_path).unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return p2.returncode == 0


def run_duck(
    music_path: str,
    voice_path: str,
    output_path: str,
    threshold: float = DEFAULT_DUCK_THRESHOLD,
    ratio: float = DEFAULT_DUCK_RATIO,
    attack: float = DEFAULT_DUCK_ATTACK,
    release: float = DEFAULT_DUCK_RELEASE,
    mix_voice: bool = False,
    *,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> bool:
    """Execute sidechain auto-ducking. Returns True on success."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = build_duck_cmd(
        music_path, voice_path, output_path,
        threshold=threshold, ratio=ratio, attack=attack, release=release,
        ffmpeg=ffmpeg, mix_voice=mix_voice,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            Path(output_path).unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return proc.returncode == 0


def render_sfx_stem(
    timeline: Timeline,
    output_path: str,
    sample_rate: int = 44100,
    *,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> str | None:
    """Render all timeline SFX clips into one WAV stem. Returns path or None."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_sfx_stem_cmd(timeline, str(out), ffmpeg=ffmpeg, sample_rate=sample_rate)
    if not cmd:
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            out.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    if proc.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        return None
    return str(out)


def run_enhance(
    input_path: str,
    output_path: str,
    voice_path: str | None = None,
    *,
    normalize: bool = True,
    target_i: float = TARGET_I,
    target_tp: float = TARGET_TP,
    target_lra: float = TARGET_LRA,
    duck_threshold: float = DEFAULT_DUCK_THRESHOLD,
    duck_ratio: float = DEFAULT_DUCK_RATIO,
    duck_attack: float = DEFAULT_DUCK_ATTACK,
    duck_release: float = DEFAULT_DUCK_RELEASE,
    mix_voice: bool = False,
    dry_run: bool = False,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> EnhanceResult:
    """Run (or dry-run) the full audio enhancement chain (ducking + two-pass loudnorm)."""
    if dry_run:
        plan = build_enhance_plan(
            input_path,
            output_path,
            voice_path,
            normalize=normalize,
            target_i=target_i,
            target_tp=target_tp,
            target_lra=target_lra,
            duck_threshold=duck_threshold,
            duck_ratio=duck_ratio,
            duck_attack=duck_attack,
            duck_release=duck_release,
            mix_voice=mix_voice,
        )
        return EnhanceResult(
            plan=plan,
            executed=False,
            success=True,
            output_path=str(output_path),
        )

    _validate_enhance_params(
        normalize=normalize,
        voice_path=voice_path,
        duck_threshold=duck_threshold,
        duck_ratio=duck_ratio,
        duck_attack=duck_attack,
        duck_release=duck_release,
    )

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FFmpegNotFound(
            "ffmpeg not found on PATH. Install ffmpeg (https://ffmpeg.org) and retry."
        )

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    measured: dict = {}
    with tempfile.TemporaryDirectory(prefix="foley_enhance_") as tmpdir:
        intermediate = str(Path(tmpdir) / "ducked.wav") if (voice_path and normalize) else None
        plan = build_enhance_plan(
            input_path,
            str(out_p),
            voice_path,
            normalize=normalize,
            target_i=target_i,
            target_tp=target_tp,
            target_lra=target_lra,
            duck_threshold=duck_threshold,
            duck_ratio=duck_ratio,
            duck_attack=duck_attack,
            duck_release=duck_release,
            mix_voice=mix_voice,
            ffmpeg=ffmpeg,
            intermediate_path=intermediate,
        )

        executed_steps: list[EnhanceStep] = []
        loudnorm_in = intermediate or str(input_path)

        # Step 1 (optional): sidechain auto-ducking.
        if voice_path is not None:
            duck_step = plan.steps[0]
            executed_steps.append(duck_step)
            try:
                proc = subprocess.run(
                    duck_step.command, capture_output=True, text=True, timeout=timeout
                )
            except subprocess.TimeoutExpired:
                plan.steps = executed_steps
                return EnhanceResult(
                    plan=plan,
                    executed=True,
                    success=False,
                    output_path=str(out_p),
                    error=f"ffmpeg sidechaincompress timed out after {timeout}s",
                )
            if proc.returncode != 0:
                plan.steps = executed_steps
                return EnhanceResult(
                    plan=plan,
                    executed=True,
                    success=False,
                    output_path=str(out_p),
                    error=proc.stderr.strip()[-400:] or "ffmpeg sidechaincompress failed",
                )

        # Step 2 (optional): two-pass EBU R128 loudnorm.
        if normalize:
            measure_cmd = build_loudnorm_measure_cmd(
                loudnorm_in, ffmpeg, target_i, target_tp, target_lra
            )
            executed_steps.append(EnhanceStep(
                name="loudnorm_measure",
                command=measure_cmd,
                filtergraph=_extract_filtergraph(measure_cmd),
                description=f"Pass 1: measure loudness (target {target_i} LUFS, {target_tp} dBTP)",
            ))
            try:
                p1 = subprocess.run(
                    measure_cmd, capture_output=True, text=True, timeout=timeout
                )
            except subprocess.TimeoutExpired:
                plan.steps = executed_steps
                return EnhanceResult(
                    plan=plan,
                    executed=True,
                    success=False,
                    output_path=str(out_p),
                    error=f"ffmpeg loudnorm pass-1 timed out after {timeout}s",
                )
            measured = _parse_loudnorm_json(p1.stderr)
            if not measured:
                plan.steps = executed_steps
                return EnhanceResult(
                    plan=plan,
                    executed=True,
                    success=False,
                    output_path=str(out_p),
                    error=p1.stderr.strip()[-400:] or "failed to parse loudnorm pass-1 stats",
                )

            apply_cmd = build_loudnorm_apply_cmd(
                loudnorm_in, str(out_p), measured, ffmpeg, target_i, target_tp, target_lra
            )
            executed_steps.append(EnhanceStep(
                name="loudnorm_apply",
                command=apply_cmd,
                filtergraph=_extract_filtergraph(apply_cmd),
                description=f"Pass 2: apply linear loudnorm -> {out_p}",
            ))
            try:
                p2 = subprocess.run(
                    apply_cmd, capture_output=True, text=True, timeout=timeout
                )
            except subprocess.TimeoutExpired:
                try:
                    out_p.unlink(missing_ok=True)
                except OSError:
                    pass
                plan.steps = executed_steps
                return EnhanceResult(
                    plan=plan,
                    executed=True,
                    success=False,
                    output_path=str(out_p),
                    measured=measured,
                    error=f"ffmpeg loudnorm pass-2 timed out after {timeout}s",
                )
            if p2.returncode != 0:
                plan.steps = executed_steps
                return EnhanceResult(
                    plan=plan,
                    executed=True,
                    success=False,
                    output_path=str(out_p),
                    measured=measured,
                    error=p2.stderr.strip()[-400:] or "ffmpeg loudnorm pass-2 failed",
                )

        plan.steps = executed_steps
        return EnhanceResult(
            plan=plan,
            executed=True,
            success=True,
            output_path=str(out_p),
            measured=measured,
        )


def _parse_loudnorm_json(stderr: str) -> dict:
    start = stderr.rfind("{")
    end = stderr.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(stderr[start:end + 1])
        except json.JSONDecodeError:
            return {}
    return {}
