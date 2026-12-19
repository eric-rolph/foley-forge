"""Sound-effect library: load a manifest of assets with license provenance.

Every asset records its license and attribution so the pipeline can honor
obligations (CC0 = free; CC-BY = must credit; CC-BY-NC = exclude from commercial
runs). See ``NOTICE.md`` for policy.

Optionally stores precomputed CLAP audio embeddings (either in a compact
``.clap.npz`` sidecar or inline in the JSON manifest) alongside the CLAP model
identifier so semantic matching can reuse normalized vectors at match time
without re-running audio inference.
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .clap import ClapEmbedder, normalize_embedding

_BUNDLED = Path(__file__).resolve().parent.parent / "assets" / "sfx" / "manifest.json"
VALID_EMBEDDINGS_FORMATS: tuple[str, ...] = ("npz", "json")


@dataclass
class SFXAsset:
    id: str
    name: str
    path: str
    tags: list[str] = field(default_factory=list)
    license: str = "CC0-1.0"
    author: str = ""
    source: str = ""
    url: str = ""
    category: str = ""
    duration: float = 0.0
    embedding: list[float] | None = None
    embedding_model: str = ""

    @property
    def is_cc0(self) -> bool:
        return self.license.upper().startswith("CC0")

    @property
    def is_noncommercial(self) -> bool:
        return "NC" in self.license.upper()

    @property
    def attribution(self) -> str:
        if self.is_cc0:
            return ""
        bits = [self.author or "Unknown"]
        if self.source:
            bits.append(self.source)
        if self.url:
            bits.append(self.url)
        return " — ".join(bits) + f" ({self.license})"

    def has_valid_embedding(self, model_id: str | None = None, dim: int | None = None) -> bool:
        """Return True if this asset carries a non-empty embedding matching optional model/dim."""
        if not self.embedding:
            return False
        if model_id and self.embedding_model != model_id:
            return False
        if dim is not None and dim > 0 and len(self.embedding) != dim:
            return False
        return True


class SFXLibrary:
    def __init__(
        self,
        assets: list[SFXAsset] | None = None,
        *,
        clap_model: str = "",
        clap_embedding_dim: int = 0,
    ):
        self.assets: list[SFXAsset] = assets or []
        self.clap_model: str = clap_model
        self.clap_embedding_dim: int = clap_embedding_dim
        if not self.clap_model or not self.clap_embedding_dim:
            self._sync_embedding_metadata()

    def __len__(self) -> int:
        return len(self.assets)

    def _sync_embedding_metadata(self) -> None:
        for asset in self.assets:
            if asset.embedding:
                if not self.clap_model and asset.embedding_model:
                    self.clap_model = asset.embedding_model
                if not self.clap_embedding_dim:
                    self.clap_embedding_dim = len(asset.embedding)
                break

    @property
    def embedded_count(self) -> int:
        return sum(1 for a in self.assets if a.embedding)

    def has_clap_embeddings(
        self,
        model_id: str | None = None,
        *,
        commercial: bool = False,
    ) -> bool:
        """Return True if any eligible asset has a precomputed embedding for ``model_id``."""
        for asset in self.assets:
            if commercial and asset.is_noncommercial:
                continue
            if asset.has_valid_embedding(model_id=model_id):
                return True
        return False

    def extend(self, other: SFXLibrary) -> None:
        seen = {a.id for a in self.assets}
        for a in other.assets:
            if a.id not in seen:
                self.assets.append(a)
                seen.add(a.id)
        if not self.clap_model and other.clap_model:
            self.clap_model = other.clap_model
        if not self.clap_embedding_dim and other.clap_embedding_dim:
            self.clap_embedding_dim = other.clap_embedding_dim

    def compute_clap_embeddings(
        self,
        embedder: ClapEmbedder,
        *,
        overwrite: bool = False,
    ) -> int:
        """Precompute L2-normalized CLAP audio embeddings for assets in this library.

        Assets that already hold a matching embedding for ``embedder.model_id``
        (with matching dimension) are skipped unless ``overwrite=True``.
        Returns the number of assets newly embedded.
        """
        target_model = str(embedder.model_id)
        expected_dim = int(getattr(embedder, "embedding_dim", 0) or 0)
        embedded = 0
        for asset in self.assets:
            if not overwrite and asset.has_valid_embedding(
                model_id=target_model,
                dim=expected_dim if expected_dim > 0 else None,
            ):
                continue
            raw_vec = embedder.embed_audio(asset.path)
            normed = normalize_embedding(raw_vec)
            if not normed:
                continue
            asset.embedding = normed
            asset.embedding_model = target_model
            expected_dim = len(normed)
            embedded += 1

        if embedded > 0 or any(a.has_valid_embedding(model_id=target_model) for a in self.assets):
            self.clap_model = target_model
            if expected_dim > 0:
                self.clap_embedding_dim = expected_dim
            else:
                self._sync_embedding_metadata()
        return embedded

    @classmethod
    def load_manifest(cls, manifest_path: str | Path) -> SFXLibrary:
        manifest_path = Path(manifest_path)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        base = manifest_path.parent
        base_resolved = manifest_path.resolve().parent

        top_clap_model = str(data.get("clap_model") or "")
        top_clap_dim = int(data.get("clap_embedding_dim") or 0)

        # Load optional sidecar .npz embedding cache if referenced.
        sidecar_embeddings: dict[str, list[float]] = {}
        sidecar_model = top_clap_model
        sidecar_file = data.get("clap_embeddings_file")
        if isinstance(sidecar_file, str) and sidecar_file.strip():
            sidecar_rel = Path(sidecar_file.strip())
            if sidecar_rel.is_absolute() or sidecar_rel.anchor:
                raise ValueError(
                    "clap_embeddings_file must be a relative path within the manifest "
                    f"directory, got {sidecar_file!r}"
                )
            sidecar_path = (base_resolved / sidecar_rel).resolve()
            if not sidecar_path.is_relative_to(base_resolved):
                raise ValueError(
                    f"clap_embeddings_file escapes the manifest directory: {sidecar_file!r}"
                )
            loaded_map, loaded_model, loaded_dim = _load_embeddings_npz(sidecar_path)
            if loaded_map:
                sidecar_embeddings = loaded_map
                if loaded_model:
                    sidecar_model = loaded_model
                if loaded_dim and not top_clap_dim:
                    top_clap_dim = loaded_dim

        assets: list[SFXAsset] = []
        for entry in data.get("assets", []):
            rel = entry.get("file") or entry.get("path", "")
            path = (base / rel).resolve()
            asset_id = entry["id"]

            embedding: list[float] | None = None
            embedding_model = str(entry.get("embedding_model") or "")
            raw_emb = entry.get("embedding")
            if isinstance(raw_emb, list) and raw_emb:
                normed = normalize_embedding(raw_emb)
                if normed:
                    embedding = normed
                    embedding_model = embedding_model or top_clap_model
            elif asset_id in sidecar_embeddings:
                embedding = sidecar_embeddings[asset_id]
                embedding_model = embedding_model or sidecar_model

            assets.append(SFXAsset(
                id=asset_id,
                name=entry.get("name", asset_id),
                path=str(path),
                tags=[t.lower() for t in entry.get("tags", [])],
                license=entry.get("license", "CC0-1.0"),
                author=entry.get("author", ""),
                source=entry.get("source", ""),
                url=entry.get("url", ""),
                category=entry.get("category", ""),
                duration=float(entry.get("duration", 0.0)) or _wav_duration(path),
                embedding=embedding,
                embedding_model=embedding_model,
            ))
        return cls(
            assets,
            clap_model=sidecar_model or top_clap_model,
            clap_embedding_dim=top_clap_dim,
        )

    @classmethod
    def bundled(cls) -> SFXLibrary:
        if _BUNDLED.exists():
            return cls.load_manifest(_BUNDLED)
        return cls([])

    @classmethod
    def from_folder(cls, folder: str | Path, license: str = "CC0-1.0") -> SFXLibrary:
        """Index a folder of audio files, deriving tags from filenames."""
        folder = Path(folder)
        assets: list[SFXAsset] = []
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in (".wav", ".mp3", ".aif", ".aiff", ".flac", ".ogg"):
                continue
            stem = path.stem
            tags = [t for t in stem.replace("-", "_").lower().split("_") if t]
            assets.append(SFXAsset(
                id=stem,
                name=stem.replace("_", " "),
                path=str(path.resolve()),
                tags=tags,
                license=license,
                source=str(folder),
                category="user",
                duration=_wav_duration(path),
            ))
        return cls(assets)

    def to_manifest(
        self,
        *,
        include_embeddings: bool = True,
        embeddings_file: str | None = None,
    ) -> dict[str, Any]:
        has_embeddings = any(a.embedding for a in self.assets)
        manifest: dict[str, Any] = {"version": 1}

        if has_embeddings or embeddings_file:
            self._sync_embedding_metadata()
            if self.clap_model:
                manifest["clap_model"] = self.clap_model
            if self.clap_embedding_dim:
                manifest["clap_embedding_dim"] = self.clap_embedding_dim
            if embeddings_file:
                manifest["clap_embeddings_file"] = embeddings_file

        entries: list[dict[str, Any]] = []
        for a in self.assets:
            item: dict[str, Any] = {
                "id": a.id,
                "name": a.name,
                "file": a.path,
                "tags": a.tags,
                "license": a.license,
                "author": a.author,
                "source": a.source,
                "url": a.url,
                "category": a.category,
                "duration": round(a.duration, 3),
            }
            if include_embeddings and a.embedding:
                item["embedding"] = [round(float(x), 6) for x in a.embedding]
                if a.embedding_model:
                    item["embedding_model"] = a.embedding_model
            elif embeddings_file and a.embedding and a.embedding_model:
                item["embedding_model"] = a.embedding_model
            entries.append(item)

        manifest["assets"] = entries
        return manifest

    def save_manifest(
        self,
        out_path: str | Path,
        *,
        embeddings_format: str = "npz",
    ) -> tuple[Path, Path | None]:
        """Write manifest JSON and optional ``.clap.npz`` sidecar cache.

        Returns ``(manifest_path, embeddings_sidecar_path_or_None)``.
        """
        if embeddings_format not in VALID_EMBEDDINGS_FORMATS:
            raise ValueError(
                f"Invalid embeddings_format {embeddings_format!r} "
                f"(expected one of {', '.join(VALID_EMBEDDINGS_FORMATS)})"
            )
        manifest_path = Path(out_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        embedded_assets = [a for a in self.assets if a.embedding]
        sidecar_path: Path | None = None

        if embedded_assets and embeddings_format == "npz":
            self._sync_embedding_metadata()
            dim = self.clap_embedding_dim or len(embedded_assets[0].embedding or [])
            consistent = [
                a for a in embedded_assets
                if a.embedding is not None and len(a.embedding) == dim
            ]
            if consistent:
                sidecar_name = f"{manifest_path.stem}.clap.npz"
                sidecar_path = manifest_path.parent / sidecar_name
                ids = np.asarray([a.id for a in consistent], dtype=str)
                matrix = np.asarray([a.embedding for a in consistent], dtype=np.float32)
                np.savez_compressed(
                    sidecar_path,
                    ids=ids,
                    embeddings=matrix,
                    model=np.asarray(self.clap_model or consistent[0].embedding_model, dtype=str),
                    dim=np.asarray(dim, dtype=np.int64),
                )
                payload = self.to_manifest(include_embeddings=False, embeddings_file=sidecar_name)
            else:
                payload = self.to_manifest(include_embeddings=True)
        elif embedded_assets and embeddings_format == "json":
            payload = self.to_manifest(include_embeddings=True)
        else:
            payload = self.to_manifest(include_embeddings=False)

        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return manifest_path, sidecar_path


def _load_embeddings_npz(path: Path) -> tuple[dict[str, list[float]], str, int]:
    """Load precomputed embeddings from a ``.clap.npz`` sidecar safely (no pickle)."""
    if not path.is_file():
        return {}, "", 0
    try:
        with np.load(path, allow_pickle=False) as z:
            if "ids" not in z or "embeddings" not in z:
                return {}, "", 0
            ids = z["ids"]
            if ids.ndim != 1:
                return {}, "", 0
            matrix = np.asarray(z["embeddings"], dtype=np.float64)
            if matrix.ndim != 2 or len(ids) != matrix.shape[0]:
                return {}, "", 0
            model = str(z["model"].item()) if "model" in z else ""
            dim = int(z["dim"].item()) if "dim" in z else matrix.shape[1]
            out: dict[str, list[float]] = {}
            for raw_id, row in zip(ids.tolist(), matrix, strict=True):
                normed = normalize_embedding(row)
                if normed:
                    out[str(raw_id)] = normed
            return out, model, dim
    except (OSError, ValueError, KeyError, EOFError, TypeError):
        return {}, "", 0


def _wav_duration(path: str | Path) -> float:
    p = Path(path)
    if p.suffix.lower() != ".wav":
        return 0.0
    try:
        with wave.open(str(p), "rb") as w:
            sr = w.getframerate()
            return (w.getnframes() / float(sr)) if sr > 0 else 0.0
    except (wave.Error, OSError, EOFError, ValueError):
        return 0.0
