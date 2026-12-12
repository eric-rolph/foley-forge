"""Pluggable CLAP audio/text embedding layer with clean optional-dependency fallback.

Requires the optional ``[clap]`` extra (``torch``, ``transformers``, ``soundfile``)
for real HuggingFace CLAP inference. All vector math and the :class:`ClapEmbedder`
protocol depend only on ``numpy`` + stdlib so precomputed embeddings, caching, and
matching are 100% testable and usable without heavy ML dependencies installed.
"""

from __future__ import annotations

import importlib.util
import math
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

DEFAULT_CLAP_MODEL = "laion/clap-htsat-unfused"
CLAP_SAMPLE_RATE = 48000


class ClapUnavailableError(RuntimeError):
    """Raised when CLAP inference is requested without optional ``[clap]`` packages."""


@runtime_checkable
class ClapEmbedder(Protocol):
    """Pluggable interface for CLAP audio + text embedding backends."""

    model_id: str
    embedding_dim: int

    def embed_audio(self, path: str | Path) -> list[float]:
        """Return an L2-normalized embedding vector for an audio file."""
        ...

    def embed_text(self, text: str) -> list[float]:
        """Return an L2-normalized embedding vector for a text query."""
        ...


def clap_available() -> bool:
    """Return True if optional ``torch`` and ``transformers`` packages are importable."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def normalize_embedding(vec: Sequence[float] | np.ndarray) -> list[float]:
    """L2-normalize a 1D numeric vector in float64 and return a Python float list.

    Returns ``[]`` for empty, non-numeric, non-finite, or near-zero-norm vectors.
    """
    if isinstance(vec, (str, bytes)):
        return []
    if isinstance(vec, np.ndarray):
        if vec.dtype == np.bool_:
            return []
    else:
        try:
            if any(isinstance(x, bool) for x in vec):
                return []
        except TypeError:
            return []
    try:
        arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return []
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return []
    max_abs = float(np.max(np.abs(arr)))
    if not math.isfinite(max_abs) or max_abs == 0.0:
        return []
    scaled = arr / max_abs
    scaled_norm = float(np.linalg.norm(scaled))
    norm = max_abs * scaled_norm
    if not math.isfinite(norm) or norm <= 1e-12:
        return []
    unit = scaled / scaled_norm
    if not np.all(np.isfinite(unit)):
        return []
    return [float(x) for x in unit.tolist()]


def cosine_similarity(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Return cosine similarity in ``[-1.0, 1.0]`` between two 1D vectors (0.0 on mismatch)."""
    if isinstance(a, (str, bytes)) or isinstance(b, (str, bytes)):
        return 0.0
    try:
        va = np.asarray(a, dtype=np.float64).reshape(-1)
        vb = np.asarray(b, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return 0.0
    if va.size == 0 or va.size != vb.size:
        return 0.0
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        return 0.0
    max_a = float(np.max(np.abs(va)))
    max_b = float(np.max(np.abs(vb)))
    if max_a == 0.0 or max_b == 0.0:
        return 0.0
    sa = va / max_a
    sb = vb / max_b
    sna = float(np.linalg.norm(sa))
    snb = float(np.linalg.norm(sb))
    na = max_a * sna
    nb = max_b * snb
    if not (math.isfinite(na) and math.isfinite(nb)) or na <= 1e-12 or nb <= 1e-12:
        return 0.0
    sim = float(np.dot(sa / sna, sb / snb))
    if not math.isfinite(sim):
        return 0.0
    return max(-1.0, min(1.0, sim))


def _load_mono_audio(path: str | Path, target_sr: int = CLAP_SAMPLE_RATE) -> np.ndarray:
    """Read an audio file as mono float32 waveform resampled to ``target_sr``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    samples: np.ndarray | None = None
    sr: int = 0

    if importlib.util.find_spec("soundfile") is not None:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        samples = data.mean(axis=1).astype(np.float32)
    else:
        # Stdlib WAV fallback for 8/16/32-bit PCM WAV files.
        with wave.open(str(p), "rb") as w:
            sr = w.getframerate()
            n_ch = w.getnchannels()
            sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(
                f"Unsupported WAV sample width ({sw} bytes) without soundfile installed: {p}"
            )
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        samples = arr.astype(np.float32)

    if samples is None or samples.size == 0:
        return np.zeros(1, dtype=np.float32)

    if sr > 0 and sr != target_sr and samples.size > 1:
        n_out = max(1, int(round(samples.size * (target_sr / float(sr)))))
        x_old = np.linspace(0.0, 1.0, num=samples.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=n_out, dtype=np.float64)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    return samples


class HuggingFaceClapEmbedder:
    """Lazy-loading HuggingFace CLAP audio/text embedder (``transformers.ClapModel``)."""

    def __init__(
        self,
        model_id: str = DEFAULT_CLAP_MODEL,
        *,
        device: str | None = None,
        sample_rate: int = CLAP_SAMPLE_RATE,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.sample_rate = sample_rate
        self.embedding_dim = 512
        self._model = None
        self._processor = None
        self._load_error: Exception | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        if self._load_error is not None:
            raise self._load_error
        if not clap_available():
            err = ClapUnavailableError(
                "CLAP semantic matching requires optional dependencies: "
                'pip install "foley-forge[clap]"'
            )
            self._load_error = err
            raise err
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import ClapModel, ClapProcessor  # type: ignore[import-not-found]

            processor = ClapProcessor.from_pretrained(self.model_id)
            model = ClapModel.from_pretrained(self.model_id)
            target_dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            model = model.to(target_dev)
            model.eval()
        except Exception as exc:
            self._model = None
            self._processor = None
            self._load_error = exc
            raise
        self._processor = processor
        self._model = model
        self._device_resolved = target_dev
        proj_dim = getattr(getattr(self._model, "config", None), "projection_dim", None)
        if isinstance(proj_dim, int) and proj_dim > 0:
            self.embedding_dim = proj_dim

    def embed_audio(self, path: str | Path) -> list[float]:
        self._ensure_loaded()
        import torch  # type: ignore[import-not-found]

        waveform = _load_mono_audio(path, target_sr=self.sample_rate)
        inputs = self._processor(
            audios=[waveform],
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )
        inputs = {k: v.to(self._device_resolved) for k, v in inputs.items()}
        with torch.no_grad():
            feats = self._model.get_audio_features(**inputs)
        vec = feats[0].detach().cpu().numpy()
        normed = normalize_embedding(vec)
        if normed:
            self.embedding_dim = len(normed)
        return normed

    def embed_text(self, text: str) -> list[float]:
        self._ensure_loaded()
        import torch  # type: ignore[import-not-found]

        inputs = self._processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self._device_resolved) for k, v in inputs.items()}
        with torch.no_grad():
            feats = self._model.get_text_features(**inputs)
        vec = feats[0].detach().cpu().numpy()
        normed = normalize_embedding(vec)
        if normed:
            self.embedding_dim = len(normed)
        return normed


def get_clap_embedder(model_id: str = DEFAULT_CLAP_MODEL) -> HuggingFaceClapEmbedder:
    """Create a :class:`HuggingFaceClapEmbedder`, raising :class:`ClapUnavailableError` if deps missing."""
    if not clap_available():
        raise ClapUnavailableError(
            "CLAP semantic matching requires optional dependencies: "
            'pip install "foley-forge[clap]"'
        )
    return HuggingFaceClapEmbedder(model_id=model_id)
