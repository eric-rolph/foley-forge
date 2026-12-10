"""Beat detection and snapping for aligning SFX/cuts to musical beats.

Prefers ``librosa.beat.beat_track`` when librosa is installed; falls back to a
lightweight, dependency-free numpy autocorrelation beat tracker over the
spectral-flux onset envelope so beat snapping works offline in the default
install as well.
"""

from __future__ import annotations

import numpy as np

from ..audio.onsets import read_wav_mono


def detect_beats(
    wav_path: str,
    min_bpm: float = 60.0,
    max_bpm: float = 180.0,
) -> list[float]:
    """Return beat times (seconds). Uses librosa if installed, else numpy fallback."""
    try:
        import librosa
        y, sr = librosa.load(str(wav_path), sr=None, mono=True)
        _tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
        return [float(b) for b in beats]
    except ImportError:
        y, sr = read_wav_mono(wav_path)
        return _beats_numpy(y, sr, min_bpm=min_bpm, max_bpm=max_bpm)


def _onset_envelope(y: np.ndarray, hop: int = 512, win: int = 1024) -> np.ndarray:
    """Half-wave rectified spectral-flux onset strength envelope."""
    if len(y) < win:
        return np.zeros(0, dtype=np.float32)
    window = np.hanning(win).astype(np.float32)
    n_frames = 1 + (len(y) - win) // hop
    flux = np.zeros(n_frames, dtype=np.float32)
    prev = None
    for i in range(n_frames):
        seg = y[i * hop:i * hop + win] * window
        mag = np.abs(np.fft.rfft(seg))
        if prev is not None:
            d = mag - prev
            flux[i] = float(np.sum(d[d > 0]))
        prev = mag
    return flux


def _beats_numpy(
    y: np.ndarray,
    sr: int,
    hop: int = 512,
    win: int = 1024,
    min_bpm: float = 60.0,
    max_bpm: float = 180.0,
) -> list[float]:
    """Autocorrelation tempo + phase-aligned beat grid fallback (no librosa)."""
    if sr <= 0 or len(y) < win:
        return []
    flux = _onset_envelope(y, hop=hop, win=win)
    if len(flux) < 4:
        return []
    peak = float(flux.max())
    if peak <= 1e-6:
        return []
    env = flux / peak

    fps = sr / hop
    min_lag = max(1, int(round(fps * 60.0 / max(max_bpm, 1.0))))
    max_lag = min(len(env) - 1, int(round(fps * 60.0 / max(min_bpm, 1.0))))
    if min_lag >= max_lag:
        return []

    centered = env - float(env.mean())
    best_lag = -1
    best_score = 0.0
    for lag in range(min_lag, max_lag + 1):
        # Normalized autocorrelation weighted by a standard log-normal tempo prior
        # centered at 120 BPM (Ellis 2007) to resolve half/double-tempo ambiguity.
        corr = float(np.dot(centered[:-lag], centered[lag:])) / (len(centered) - lag)
        if corr <= 0.0:
            continue
        bpm = 60.0 * fps / lag
        prior = float(np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.75) ** 2))
        score = corr * prior
        if score > best_score:
            best_score = score
            best_lag = lag

    if best_lag <= 0 or best_score <= 1e-4:
        return []

    # Pick the phase offset in [0, best_lag) that maximizes onset energy on the grid.
    # Use a tiny +/-1-frame smoothing tolerance so slightly jittered hits still align.
    best_phase = 0
    best_energy = -1.0
    for phase in range(best_lag):
        indices = range(phase, len(env), best_lag)
        energy = 0.0
        for idx in indices:
            lo = max(0, idx - 1)
            hi = min(len(env), idx + 2)
            energy += float(env[lo:hi].max())
        if energy > best_energy:
            best_energy = energy
            best_phase = phase

    duration = len(y) / sr
    beats: list[float] = []
    idx = best_phase
    while idx < len(env):
        # Refine each beat slightly to the strongest local onset within +/-1 frame.
        lo = max(0, idx - 1)
        hi = min(len(env), idx + 2)
        local_idx = lo + int(np.argmax(env[lo:hi]))
        t = local_idx * hop / sr
        if t <= duration:
            beats.append(round(float(t), 4))
        idx += best_lag
    return beats


def estimate_tempo(beats: list[float]) -> float | None:
    """Estimate BPM from a sorted list of beat timestamps, or None if < 2 beats."""
    if len(beats) < 2:
        return None
    ordered = sorted(beats)
    intervals = [b - a for a, b in zip(ordered, ordered[1:], strict=False) if b - a > 1e-3]
    if not intervals:
        return None
    median_ibi = float(np.median(intervals))
    return round(60.0 / median_ibi, 1)


def snap_time_to_beat(
    t: float,
    beats: list[float],
    window: float = 0.12,
) -> tuple[float, bool]:
    """Snap a single timestamp to the nearest beat within ``window`` seconds.

    Returns ``(snapped_time, did_snap)``.
    """
    if not beats or window < 0:
        return float(t), False
    nearest = min(beats, key=lambda b: abs(b - t))
    if abs(nearest - t) <= window:
        return float(nearest), True
    return float(t), False


def snap_to_beats(times: list[float], beats: list[float], window: float = 0.12) -> list[float]:
    """Snap each time to the nearest beat within ``window`` seconds."""
    if not beats:
        return list(times)
    return [snap_time_to_beat(t, beats, window)[0] for t in times]
