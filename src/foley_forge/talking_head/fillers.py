"""Word-timestamp filler-word detection, cut planning, and ffmpeg removal (v0.3).

Detects verbal hesitations and filler phrases (``um``, ``uh``, ``umm``, ``uhh``,
``er``, ``ah``, multi-word ``you know``, ``i mean``, etc.) from word-level
timestamps, clamps cut margins against neighboring non-filler words so real
speech is never clipped, and builds ffmpeg jump-cut removal commands.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..ingest import DEFAULT_FFMPEG_TIMEOUT
from .captions import TranscriptResult, WordTiming
from .silence import (
    TimeSpan,
    _extract_filtergraph,
    _merge_spans,
    build_jump_cut_cmd,
    compute_cut_spans,
)

DEFAULT_MARGIN = 0.03
DEFAULT_MAX_PHRASE_GAP = 0.25

DEFAULT_SINGLE_FILLERS: tuple[str, ...] = (
    "um",
    "uh",
    "umm",
    "uhh",
    "uhm",
    "ummm",
    "uhhh",
    "er",
    "erm",
    "ah",
    "ahh",
    "hmm",
    "hm",
    "mm",
)

DEFAULT_MULTI_WORD_FILLERS: tuple[str, ...] = (
    "you know",
    "i mean",
    "uh huh",
)

DEFAULT_FILLER_LEXICON: tuple[str, ...] = DEFAULT_SINGLE_FILLERS + DEFAULT_MULTI_WORD_FILLERS

_EDGE_PUNCT_RE = re.compile(r"^[^\w']+|[^\w']+$")


def _normalize_token(word: str) -> str:
    """Lowercase and strip surrounding punctuation from a transcript word."""
    return _EDGE_PUNCT_RE.sub("", word.strip()).lower()


def _parse_lexicon(
    lexicon: Iterable[str] | None,
) -> tuple[set[str], list[tuple[str, ...]]]:
    entries = DEFAULT_FILLER_LEXICON if lexicon is None else lexicon
    singles: set[str] = set()
    phrases_set: set[tuple[str, ...]] = set()
    for raw in entries:
        tokens = tuple(tok for tok in (_normalize_token(p) for p in str(raw).split()) if tok)
        if not tokens:
            continue
        if len(tokens) == 1:
            singles.add(tokens[0])
        else:
            phrases_set.add(tokens)
    # Longest phrases first so greedy matching prefers more specific multi-word fillers.
    phrases = sorted(phrases_set, key=lambda t: (-len(t), t))
    return singles, phrases


@dataclass
class FillerMatch:
    """A single detected filler word or multi-word filler phrase."""

    text: str
    start: float
    end: float
    cut_start: float
    cut_end: float
    word_indices: list[int] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return max(0.0, self.cut_end - self.cut_start)

    def to_span(self) -> TimeSpan:
        return TimeSpan(start=self.cut_start, end=self.cut_end, label=f"filler:{self.text}")

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": round(float(self.start), 4),
            "end": round(float(self.end), 4),
            "cut_start": round(float(self.cut_start), 4),
            "cut_end": round(float(self.cut_end), 4),
            "duration": round(float(self.duration), 4),
            "word_indices": list(self.word_indices),
        }


@dataclass
class FillerCutPlan:
    """Inspectable cut plan and summary for removing filler words from media."""

    input_path: str
    output_path: str
    duration: float
    margin: float = DEFAULT_MARGIN
    fillers: list[FillerMatch] = field(default_factory=list)
    cut_spans: list[TimeSpan] = field(default_factory=list)
    keep_spans: list[TimeSpan] = field(default_factory=list)
    counts_by_filler: dict[str, int] = field(default_factory=dict)
    command: list[str] = field(default_factory=list)
    filtergraph: str = ""

    @property
    def total_removed(self) -> float:
        return round(sum(s.duration for s in self.cut_spans), 4)

    @property
    def kept_duration(self) -> float:
        return round(sum(s.duration for s in self.keep_spans), 4)

    def summary(self) -> str:
        if not self.fillers:
            return f"0 fillers detected in {self.duration:.2f}s (no cuts needed)"
        top = ", ".join(
            f"{count}x '{term}'"
            for term, count in sorted(
                self.counts_by_filler.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
        )
        pct = (100.0 * self.total_removed / self.duration) if self.duration > 0 else 0.0
        return (
            f"{len(self.fillers)} filler(s) detected ({top}), "
            f"removing {self.total_removed:.2f}s of {self.duration:.2f}s ({pct:.1f}%)"
        )

    def to_dict(self) -> dict:
        return {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "duration": round(float(self.duration), 4),
            "margin": self.margin,
            "filler_count": len(self.fillers),
            "total_removed": self.total_removed,
            "kept_duration": self.kept_duration,
            "counts_by_filler": dict(self.counts_by_filler),
            "summary": self.summary(),
            "fillers": [f.to_dict() for f in self.fillers],
            "cut_spans": [s.to_dict() for s in self.cut_spans],
            "keep_spans": [s.to_dict() for s in self.keep_spans],
            "filtergraph": self.filtergraph,
            "command": self.command,
        }


def _extract_words(source: TranscriptResult | Sequence[WordTiming]) -> tuple[list[WordTiming], float]:
    if isinstance(source, TranscriptResult):
        words = source.iter_words(estimate_missing=True)
        inferred = source.duration
    else:
        words = list(source)
        inferred = 0.0
    ordered = sorted(words, key=lambda w: (w.start, w.end))
    if inferred <= 0.0 and ordered:
        inferred = max(w.end for w in ordered)
    return ordered, inferred


def detect_filler_spans(
    source: TranscriptResult | Sequence[WordTiming],
    *,
    lexicon: Iterable[str] | None = None,
    margin: float = DEFAULT_MARGIN,
    duration: float | None = None,
    max_phrase_gap: float = DEFAULT_MAX_PHRASE_GAP,
) -> list[FillerMatch]:
    """Detect filler words/phrases and compute margin-clamped cut spans.

    Margins expand each filler span by ``margin`` seconds on both sides, clamped
    to ``[0, total_duration]`` and never overlapping adjacent non-filler words.
    """
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if max_phrase_gap < 0:
        raise ValueError(f"max_phrase_gap must be >= 0, got {max_phrase_gap}")

    words, inferred_dur = _extract_words(source)
    if not words:
        return []

    total_duration = float(duration) if duration is not None else inferred_dur
    if total_duration < 0:
        raise ValueError(f"duration must be >= 0, got {total_duration}")
    if total_duration == 0.0:
        total_duration = max(w.end for w in words)

    singles, phrases = _parse_lexicon(lexicon)
    norm_tokens = [_normalize_token(w.word) for w in words]

    # Pass 1: greedy longest-first match over normalized word stream.
    raw_matches: list[tuple[str, list[int]]] = []
    filler_word_indices: set[int] = set()
    i = 0
    n = len(words)
    while i < n:
        matched_phrase: tuple[str, ...] | None = None
        for phrase in phrases:
            plen = len(phrase)
            if i + plen > n:
                continue
            if tuple(norm_tokens[i : i + plen]) != phrase:
                continue
            # Ensure words in a multi-word phrase are contiguous within max_phrase_gap.
            contiguous = True
            for k in range(i, i + plen - 1):
                gap = words[k + 1].start - words[k].end
                if gap > max_phrase_gap + 1e-6:
                    contiguous = False
                    break
            if contiguous:
                matched_phrase = phrase
                break

        if matched_phrase is not None:
            idxs = list(range(i, i + len(matched_phrase)))
            raw_matches.append((" ".join(matched_phrase), idxs))
            filler_word_indices.update(idxs)
            i += len(matched_phrase)
            continue

        if norm_tokens[i] in singles:
            raw_matches.append((norm_tokens[i], [i]))
            filler_word_indices.add(i)
        i += 1

    # Pass 2: apply cut margins while clamping cleanly against adjacent non-filler words.
    results: list[FillerMatch] = []
    for label, idxs in raw_matches:
        first_i = idxs[0]
        last_i = idxs[-1]
        raw_start = max(0.0, float(words[first_i].start))
        raw_end = min(total_duration, max(raw_start, float(words[last_i].end)))

        cut_start = max(0.0, raw_start - margin)
        if first_i > 0 and (first_i - 1) not in filler_word_indices:
            prev_end = max(0.0, float(words[first_i - 1].end))
            # Never clip the preceding spoken word; if ASR timestamps overlap slightly,
            # clamp at raw_start so the cut stays inside the filler.
            lower_bound = min(raw_start, prev_end)
            cut_start = max(cut_start, lower_bound)

        cut_end = min(total_duration, raw_end + margin)
        if last_i + 1 < n and (last_i + 1) not in filler_word_indices:
            next_start = max(0.0, float(words[last_i + 1].start))
            upper_bound = max(raw_end, next_start)
            cut_end = min(cut_end, upper_bound)

        results.append(
            FillerMatch(
                text=label,
                start=round(raw_start, 4),
                end=round(raw_end, 4),
                cut_start=round(cut_start, 4),
                cut_end=round(cut_end, 4),
                word_indices=idxs,
            )
        )
    return results


def _filler_spans_to_keep_spans(
    fillers_or_spans: Sequence[FillerMatch | TimeSpan],
    duration: float,
) -> tuple[list[TimeSpan], list[TimeSpan]]:
    """Convert filler matches/spans into disjoint merged ``(cut_spans, keep_spans)``."""
    raw_cuts = [
        item.to_span() if isinstance(item, FillerMatch) else item
        for item in fillers_or_spans
    ]
    clamped = [
        TimeSpan(
            start=max(0.0, min(duration, s.start)),
            end=max(0.0, min(duration, s.end)),
            label="filler",
        )
        for s in raw_cuts
        if s.end > s.start
    ]
    merged_cuts = [
        TimeSpan(start=round(s.start, 4), end=round(s.end, 4), label="filler")
        for s in _merge_spans(clamped, max_gap=0.0, label="filler")
    ]
    keep_spans = compute_cut_spans(merged_cuts, duration, label="keep")
    return merged_cuts, keep_spans


def build_remove_fillers_cmd(
    input_path: str,
    output_path: str,
    fillers_or_spans: Sequence[FillerMatch | TimeSpan],
    *,
    duration: float,
    ffmpeg: str = "ffmpeg",
    has_video: bool | None = None,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str | None = None,
) -> list[str]:
    """Build an ffmpeg command that removes ``fillers_or_spans`` from ``input_path``.

    Returns ``[]`` if there are no filler spans to remove or no remaining keep spans.
    """
    if duration <= 0:
        raise ValueError(f"duration must be > 0, got {duration}")
    if not fillers_or_spans:
        return []
    cut_spans, keep_spans = _filler_spans_to_keep_spans(fillers_or_spans, duration)
    if not cut_spans or not keep_spans:
        return []
    return build_jump_cut_cmd(
        input_path,
        output_path,
        keep_spans,
        ffmpeg=ffmpeg,
        has_video=has_video,
        video_codec=video_codec,
        crf=crf,
        audio_codec=audio_codec,
    )


def build_filler_cut_plan(
    input_path: str,
    output_path: str,
    transcript: TranscriptResult | Sequence[WordTiming],
    *,
    lexicon: Iterable[str] | None = None,
    margin: float = DEFAULT_MARGIN,
    duration: float | None = None,
    max_phrase_gap: float = DEFAULT_MAX_PHRASE_GAP,
    has_video: bool | None = None,
    ffmpeg: str = "ffmpeg",
) -> FillerCutPlan:
    """Detect fillers, compute keep/cut spans, and build an inspectable :class:`FillerCutPlan`."""
    words, inferred_dur = _extract_words(transcript)
    total_duration = float(duration) if duration is not None else inferred_dur
    if total_duration <= 0.0 and words:
        total_duration = max(w.end for w in words)

    fillers = detect_filler_spans(
        transcript,
        lexicon=lexicon,
        margin=margin,
        duration=total_duration if total_duration > 0 else None,
        max_phrase_gap=max_phrase_gap,
    )
    if total_duration > 0:
        cut_spans, keep_spans = _filler_spans_to_keep_spans(fillers, total_duration)
    else:
        cut_spans, keep_spans = [], []

    cmd = (
        build_jump_cut_cmd(
            input_path,
            output_path,
            keep_spans,
            ffmpeg=ffmpeg,
            has_video=has_video,
        )
        if cut_spans and keep_spans
        else []
    )
    counts = dict(Counter(f.text for f in fillers))
    return FillerCutPlan(
        input_path=str(input_path),
        output_path=str(output_path),
        duration=round(total_duration, 4),
        margin=margin,
        fillers=fillers,
        cut_spans=cut_spans,
        keep_spans=keep_spans,
        counts_by_filler=counts,
        command=cmd,
        filtergraph=_extract_filtergraph(cmd),
    )


def run_remove_fillers(
    input_path: str,
    output_path: str,
    fillers_or_spans: Sequence[FillerMatch | TimeSpan],
    *,
    duration: float,
    has_video: bool | None = None,
    video_codec: str = "libx264",
    crf: int = 18,
    audio_codec: str | None = None,
    timeout: float = DEFAULT_FFMPEG_TIMEOUT,
) -> bool:
    """Execute the ffmpeg filler-removal command. Returns True on success."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = build_remove_fillers_cmd(
        input_path,
        output_path,
        fillers_or_spans,
        duration=duration,
        ffmpeg=ffmpeg,
        has_video=has_video,
        video_codec=video_codec,
        crf=crf,
        audio_codec=audio_codec,
    )
    if not cmd:
        return False
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            out.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    return proc.returncode == 0 and out.exists() and out.stat().st_size > 0
