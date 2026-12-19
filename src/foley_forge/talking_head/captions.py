"""Captions & subtitle generation, SRT/WebVTT export, and ffmpeg burn-in (v0.3).

Supports pluggable speech-to-text backends:
* ``faster-whisper`` (optional dependency: ``pip install "foley-forge[captions]"``)
* ``mock`` (zero-dependency offline backend that aligns deterministic captions to
  real speech activity when given a WAV/video file, or emits sample captions for
  dry-runs and offline tests)
* ``auto`` (selects ``faster-whisper`` if installed, otherwise falls back to ``mock``)
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..ingest import DEFAULT_FFMPEG_TIMEOUT
from .silence import detect_speech_spans, get_wav_duration

VALID_CAPTION_FORMATS = ("srt", "vtt")
VALID_TRANSCRIPTION_BACKENDS = ("auto", "faster-whisper", "mock")

_TS_RE = re.compile(
    r"(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{1,3})"
    r"\s*-->\s*"
    r"(?P<eh>\d{1,2}):(?P<em>\d{2}):(?P<es>\d{2})[,.](?P<ems>\d{1,3})"
)
_TS_SHORT_VTT_RE = re.compile(
    r"(?P<m>\d{2}):(?P<s>\d{2})\.(?P<ms>\d{1,3})"
    r"\s*-->\s*"
    r"(?P<em>\d{2}):(?P<es>\d{2})\.(?P<ems>\d{1,3})"
)


@dataclass
class WordTiming:
    """Word-level timestamp emitted by STT or alignment."""

    word: str
    start: float
    end: float
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "confidence": round(float(self.confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: dict) -> WordTiming:
        word = str(data.get("word") if "word" in data else data.get("text", "")).strip()
        conf = data.get("confidence", data.get("score", data.get("probability", 1.0)))
        return cls(
            word=word,
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            confidence=float(conf if conf is not None else 1.0),
        )


@dataclass
class CaptionSegment:
    """One timed caption cue with optional word-level timestamps."""

    start: float
    end: float
    text: str
    words: list[WordTiming] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return {
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }

    @classmethod
    def from_dict(cls, data: dict) -> CaptionSegment:
        raw_words = data.get("words") or []
        words = [
            w if isinstance(w, WordTiming) else WordTiming.from_dict(w)
            for w in raw_words
            if isinstance(w, (WordTiming, dict))
        ]
        return cls(
            start=float(data.get("start", 0.0)),
            end=float(data.get("end", 0.0)),
            text=str(data.get("text", "")).strip(),
            words=words,
        )


@dataclass
class TranscriptResult:
    """Complete transcript produced by a transcription backend."""

    segments: list[CaptionSegment] = field(default_factory=list)
    language: str = "en"
    backend: str = "mock"
    duration: float = 0.0
    source_path: str = ""

    @property
    def words(self) -> list[WordTiming]:
        """Flattened word timings across all segments."""
        out: list[WordTiming] = []
        for seg in self.segments:
            out.extend(seg.words)
        return out

    @property
    def text(self) -> str:
        """Full joined transcript text."""
        return " ".join(s.text.strip() for s in self.segments if s.text.strip())

    def iter_words(self, *, estimate_missing: bool = False) -> list[WordTiming]:
        """Return all words; optionally estimate proportional timings for segments lacking words."""
        out: list[WordTiming] = []
        for seg in self.segments:
            if seg.words:
                out.extend(seg.words)
            elif estimate_missing and seg.text.strip():
                tokens = seg.text.strip().split()
                if tokens:
                    seg_dur = max(0.001, seg.end - seg.start)
                    step = seg_dur / len(tokens)
                    for idx, tok in enumerate(tokens):
                        w0 = seg.start + idx * step
                        w1 = seg.start + (idx + 1) * step
                        out.append(
                            WordTiming(
                                word=tok,
                                start=round(w0, 4),
                                end=round(w1, 4),
                                confidence=1.0,
                            )
                        )
        return out

    def to_dict(self) -> dict:
        return {
            "source_path": self.source_path,
            "backend": self.backend,
            "language": self.language,
            "duration": round(float(self.duration), 4),
            "text": self.text,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict) -> TranscriptResult:
        raw_segments = data.get("segments") or []
        segments = [
            s if isinstance(s, CaptionSegment) else CaptionSegment.from_dict(s)
            for s in raw_segments
            if isinstance(s, (CaptionSegment, dict))
        ]
        # Support flat {"words": [...]} WhisperX-like payloads without segments.
        if not segments and isinstance(data.get("words"), list) and data["words"]:
            words = [WordTiming.from_dict(w) for w in data["words"] if isinstance(w, dict)]
            if words:
                segments = [
                    CaptionSegment(
                        start=words[0].start,
                        end=words[-1].end,
                        text=" ".join(w.word for w in words),
                        words=words,
                    )
                ]

        duration = float(data.get("duration", 0.0) or 0.0)
        if duration <= 0.0 and segments:
            duration = max(s.end for s in segments)

        return cls(
            segments=segments,
            language=str(data.get("language", "en") or "en"),
            backend=str(data.get("backend", "loaded") or "loaded"),
            duration=duration,
            source_path=str(data.get("source_path", "")),
        )


def _segments_from(
    source: TranscriptResult | Sequence[CaptionSegment],
) -> list[CaptionSegment]:
    if isinstance(source, TranscriptResult):
        return list(source.segments)
    return list(source)


def _split_ms(seconds: float) -> tuple[int, int, int, int]:
    """Split seconds into ``(hours, minutes, seconds, milliseconds)`` without 1000ms overflow."""
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    total_s, ms = divmod(total_ms, 1000)
    total_m, sec = divmod(total_s, 60)
    hrs, mins = divmod(total_m, 60)
    return hrs, mins, sec, ms


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    hrs, mins, sec, ms = _split_ms(seconds)
    return f"{hrs:02d}:{mins:02d}:{sec:02d},{ms:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Format seconds as a WebVTT timestamp ``HH:MM:SS.mmm``."""
    hrs, mins, sec, ms = _split_ms(seconds)
    return f"{hrs:02d}:{mins:02d}:{sec:02d}.{ms:03d}"


def format_srt(source: TranscriptResult | Sequence[CaptionSegment]) -> str:
    """Format caption segments as a standards-compliant SubRip (SRT) string."""
    blocks: list[str] = []
    cue_idx = 1
    for seg in _segments_from(source):
        text = seg.text.strip()
        if not text:
            continue
        start = max(0.0, float(seg.start))
        end = max(start, float(seg.end))
        if end <= start:
            end = start + 0.001
        blocks.append(
            f"{cue_idx}\n"
            f"{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n"
            f"{text}"
        )
        cue_idx += 1
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def format_vtt(source: TranscriptResult | Sequence[CaptionSegment]) -> str:
    """Format caption segments as a standards-compliant WebVTT string."""
    blocks: list[str] = []
    for seg in _segments_from(source):
        text = seg.text.strip()
        if not text:
            continue
        start = max(0.0, float(seg.start))
        end = max(start, float(seg.end))
        if end <= start:
            end = start + 0.001
        blocks.append(
            f"{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}\n"
            f"{text}"
        )
    if not blocks:
        return "WEBVTT\n"
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"


def write_captions(
    source: TranscriptResult | Sequence[CaptionSegment],
    out_path: str | Path,
    fmt: str = "srt",
) -> Path:
    """Write SRT or WebVTT captions to ``out_path`` and return the path."""
    norm_fmt = fmt.strip().lower().lstrip(".")
    if norm_fmt not in VALID_CAPTION_FORMATS:
        raise ValueError(
            f"Unsupported caption format {fmt!r}. Choose from {', '.join(VALID_CAPTION_FORMATS)}."
        )
    content = format_srt(source) if norm_fmt == "srt" else format_vtt(source)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest


def save_transcript(result: TranscriptResult, out_path: str | Path) -> Path:
    """Serialize a :class:`TranscriptResult` to UTF-8 JSON."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return dest


def _parse_subtitle_text(text: str, source_path: str = "") -> TranscriptResult:
    """Parse SRT or WebVTT text into a :class:`TranscriptResult`."""
    segments: list[CaptionSegment] = []
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines or lines[0].upper().startswith("WEBVTT"):
            continue
        ts_idx = -1
        start = 0.0
        end = 0.0
        for i, ln in enumerate(lines):
            m = _TS_RE.search(ln)
            if m:
                start = (
                    int(m.group("h")) * 3600
                    + int(m.group("m")) * 60
                    + int(m.group("s"))
                    + int(m.group("ms").ljust(3, "0")) / 1000.0
                )
                end = (
                    int(m.group("eh")) * 3600
                    + int(m.group("em")) * 60
                    + int(m.group("es"))
                    + int(m.group("ems").ljust(3, "0")) / 1000.0
                )
                ts_idx = i
                break
            m2 = _TS_SHORT_VTT_RE.search(ln)
            if m2:
                start = (
                    int(m2.group("m")) * 60
                    + int(m2.group("s"))
                    + int(m2.group("ms").ljust(3, "0")) / 1000.0
                )
                end = (
                    int(m2.group("em")) * 60
                    + int(m2.group("es"))
                    + int(m2.group("ems").ljust(3, "0")) / 1000.0
                )
                ts_idx = i
                break
        if ts_idx < 0:
            continue
        cue_text = " ".join(lines[ts_idx + 1 :]).strip()
        if cue_text:
            segments.append(CaptionSegment(start=round(start, 4), end=round(end, 4), text=cue_text))

    duration = max((s.end for s in segments), default=0.0)
    return TranscriptResult(
        segments=segments,
        language="en",
        backend="subtitle",
        duration=duration,
        source_path=source_path,
    )


def load_transcript(path: str | Path) -> TranscriptResult:
    """Load a transcript from JSON (foley-forge / WhisperX style), SRT, or WebVTT."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Transcript not found: {p}")
    raw = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix in (".srt", ".vtt"):
        return _parse_subtitle_text(raw, source_path=str(p))
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in transcript file: {p}")
    return TranscriptResult.from_dict(data)


# --------------------------------------------------------------------------- #
# Pluggable transcription backends
# --------------------------------------------------------------------------- #

TranscriberFn = Callable[..., TranscriptResult]


def is_faster_whisper_available() -> bool:
    """Return True when ``faster_whisper`` can be imported."""
    return importlib.util.find_spec("faster_whisper") is not None


def resolve_transcription_backend(backend: str = "auto") -> str:
    """Validate and resolve ``auto | faster-whisper | mock``."""
    norm = backend.strip().lower()
    if norm not in VALID_TRANSCRIPTION_BACKENDS:
        raise ValueError(
            f"Unknown transcription backend {backend!r}. "
            f"Choose from {', '.join(VALID_TRANSCRIPTION_BACKENDS)}."
        )
    if norm == "auto":
        return "faster-whisper" if is_faster_whisper_available() else "mock"
    if norm == "faster-whisper" and not is_faster_whisper_available():
        raise RuntimeError(
            "faster-whisper is not installed. "
            "Install it with `pip install \"foley-forge[captions]\"` or pass `--backend mock`."
        )
    return norm


def _words_for_span(tokens: list[str], start: float, end: float) -> list[WordTiming]:
    dur = max(0.01, end - start)
    step = dur / len(tokens)
    words: list[WordTiming] = []
    for idx, tok in enumerate(tokens):
        w0 = start + idx * step
        w1 = start + (idx + 1) * step
        words.append(
            WordTiming(word=tok, start=round(w0, 4), end=round(w1, 4), confidence=0.95)
        )
    return words


def _transcribe_mock(
    media_path: str,
    *,
    language: str | None = "en",
    threshold_db: float = -35.0,
    min_silence: float = 0.35,
    **_: object,
) -> TranscriptResult:
    """Zero-dependency offline transcriber.

    * On an existing PCM WAV file: runs pure-NumPy speech-activity detection and
      generates deterministic word-timed segments aligned to the detected speech.
    * On an existing video/other media file: extracts a temporary 16 kHz mono WAV
      when ffmpeg is available and aligns captions to speech activity; otherwise
      returns a deterministic sample transcript.
    * On a non-existent path (e.g. ``--dry-run``): returns a deterministic sample
      transcript without touching disk.
    """
    lang = language or "en"
    p = Path(media_path)

    def _from_wav(wav_file: Path) -> TranscriptResult:
        duration = get_wav_duration(wav_file)
        spans = detect_speech_spans(
            wav_file,
            threshold_db=threshold_db,
            min_silence=min_silence,
        )
        segments: list[CaptionSegment] = []
        for idx, sp in enumerate(spans, start=1):
            tokens = ["Segment", str(idx), "spoken", "audio."]
            segments.append(
                CaptionSegment(
                    start=sp.start,
                    end=sp.end,
                    text=" ".join(tokens),
                    words=_words_for_span(tokens, sp.start, sp.end),
                )
            )
        return TranscriptResult(
            segments=segments,
            language=lang,
            backend="mock",
            duration=round(duration, 4),
            source_path=str(media_path),
        )

    if p.exists() and p.is_file():
        if p.suffix.lower() == ".wav":
            return _from_wav(p)
        if shutil.which("ffmpeg"):
            from ..ingest import extract_audio

            with tempfile.TemporaryDirectory(prefix="foley_captions_") as tmpdir:
                tmp_wav = Path(tmpdir) / "audio.wav"
                extracted = extract_audio(str(p), str(tmp_wav), sample_rate=16000)
                if extracted:
                    return _from_wav(Path(extracted))

    # Deterministic offline fallback (dry-run or media without decodable audio).
    sample_specs = [
        (0.0, 2.0, ["Welcome", "to", "the", "video."]),
        (2.4, 4.6, ["Today", "we", "walk", "through", "the", "demo."]),
    ]
    segments = [
        CaptionSegment(
            start=s0,
            end=s1,
            text=" ".join(toks),
            words=_words_for_span(toks, s0, s1),
        )
        for s0, s1, toks in sample_specs
    ]
    return TranscriptResult(
        segments=segments,
        language=lang,
        backend="mock",
        duration=4.6,
        source_path=str(media_path),
    )


def _transcribe_faster_whisper(
    media_path: str,
    *,
    language: str | None = None,
    model_size: str = "base",
    device: str = "auto",
    compute_type: str = "default",
    **_: object,
) -> TranscriptResult:
    """Transcribe with ``faster-whisper`` (optional dependency)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. "
            "Install it with `pip install \"foley-forge[captions]\"` or pass `--backend mock`."
        ) from exc

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    raw_segments, info = model.transcribe(
        str(media_path),
        word_timestamps=True,
        language=language,
    )
    segments: list[CaptionSegment] = []
    for seg in raw_segments:
        words: list[WordTiming] = []
        for w in getattr(seg, "words", None) or []:
            words.append(
                WordTiming(
                    word=str(getattr(w, "word", "")).strip(),
                    start=float(getattr(w, "start", seg.start)),
                    end=float(getattr(w, "end", seg.end)),
                    confidence=float(getattr(w, "probability", 1.0)),
                )
            )
        segments.append(
            CaptionSegment(
                start=round(float(seg.start), 4),
                end=round(float(seg.end), 4),
                text=str(seg.text).strip(),
                words=words,
            )
        )

    duration = float(getattr(info, "duration", 0.0) or 0.0)
    if duration <= 0.0 and segments:
        duration = max(s.end for s in segments)
    detected_lang = str(getattr(info, "language", None) or language or "en")

    return TranscriptResult(
        segments=segments,
        language=detected_lang,
        backend="faster-whisper",
        duration=round(duration, 4),
        source_path=str(media_path),
    )


TRANSCRIPTION_BACKENDS: dict[str, TranscriberFn] = {
    "mock": _transcribe_mock,
    "faster-whisper": _transcribe_faster_whisper,
}


def transcribe(
    media_path: str,
    *,
    backend: str = "auto",
    language: str | None = "en",
    model_size: str = "base",
    device: str = "auto",
    compute_type: str = "default",
    custom_runner: TranscriberFn | None = None,
) -> TranscriptResult:
    """Run speech-to-text transcription using the requested backend."""
    if custom_runner is not None:
        return custom_runner(
            str(media_path),
            language=language,
            model_size=model_size,
            device=device,
            compute_type=compute_type,
        )
    chosen = resolve_transcription_backend(backend)
    runner = TRANSCRIPTION_BACKENDS[chosen]
    return runner(
        str(media_path),
        language=language,
        model_size=model_size,
        device=device,
        compute_type=compute_type,
    )


# --------------------------------------------------------------------------- #
# FFmpeg subtitle burn-in command builder & runner
# --------------------------------------------------------------------------- #

_FORCE_STYLE_UNSAFE_CHARS = frozenset({";", "\n", "\r", "[", "]", "'", "\\", ":", "\x00"})
_FORCE_STYLE_CLAUSE_RE = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^=;\[\]\n\r'\\:\x00]+$")


def escape_ffmpeg_subtitles_path(path: str | Path) -> str:
    """Escape a subtitle path for ffmpeg's ``subtitles`` video filter (POSIX & Windows)."""
    raw = str(path)
    if any(ch in raw for ch in ("\n", "\r", "\x00")):
        raise ValueError("Subtitle path must not contain CR, LF, or NUL characters.")
    posix = raw.replace("\\", "/")
    posix = posix.replace(":", r"\:")
    posix = posix.replace("'", r"\'")
    posix = posix.replace("[", r"\[")
    posix = posix.replace("]", r"\]")
    posix = posix.replace(",", r"\,")
    posix = posix.replace(";", r"\;")
    return posix


def _validate_force_style(force_style: str) -> str:
    """Validate an ASS ``force_style`` string against ffmpeg filtergraph injection."""
    if any(ch in _FORCE_STYLE_UNSAFE_CHARS for ch in force_style):
        raise ValueError(
            "force_style contains unsafe characters (allowed: ASS Key=Value pairs separated by ',')."
        )
    clauses = force_style.split(",")
    for clause in clauses:
        if not _FORCE_STYLE_CLAUSE_RE.fullmatch(clause):
            raise ValueError(
                f"Invalid force_style clause {clause!r}; expected ASS Key=Value pairs."
            )
        if not clause.split("=", 1)[1].strip():
            raise ValueError(
                f"Invalid force_style clause {clause!r}; style value must not be empty."
            )
    return force_style


def build_burn_in_cmd(
    video_path: str,
    subtitle_path: str,
    output_path: str,
    *,
    ffmpeg: str = "ffmpeg",
    force_style: str | None = None,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str = "copy",
) -> list[str]:
    """Build an ffmpeg command to hardcode (burn-in) SRT/WebVTT subtitles onto video."""
    escaped = escape_ffmpeg_subtitles_path(subtitle_path)
    vf = f"subtitles='{escaped}'"
    if force_style:
        safe_style = _validate_force_style(force_style)
        vf = f"{vf}:force_style='{safe_style}'"
    return [
        ffmpeg, "-y",
        "-i", str(video_path),
        "-vf", vf,
        "-c:v", video_codec,
        "-crf", str(crf),
        "-c:a", audio_codec,
        str(output_path),
    ]


def run_burn_in(
    video_path: str,
    subtitle_path: str,
    output_path: str,
    *,
    force_style: str | None = None,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str = "copy",
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> bool:
    """Execute ffmpeg subtitle burn-in. Returns True on success."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_burn_in_cmd(
        video_path,
        subtitle_path,
        str(out),
        ffmpeg=ffmpeg,
        force_style=force_style,
        video_codec=video_codec,
        crf=crf,
        audio_codec=audio_codec,
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            out.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return proc.returncode == 0 and out.exists() and out.stat().st_size > 0
