"""Tests for Feature B: precomputed CLAP embeddings at `index-sfx` time + matcher reuse.

100% offline — uses a deterministic FakeClapEmbedder so zero model weights or
optional `[clap]` packages (torch/transformers/soundfile) are required in CI.
"""

from __future__ import annotations

import json
import shutil
import sys
import types
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from foley_forge.cli import app
from foley_forge.config import Config
from foley_forge.pipeline import load_library, run, should_enable_clap
from foley_forge.sfx import (
    ClapUnavailableError,
    HuggingFaceClapEmbedder,
    SFXAsset,
    SFXLibrary,
    cosine_similarity,
    get_clap_embedder,
    match_event,
    normalize_embedding,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")
runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_wav(path: Path, freq: float = 440.0, dur: float = 0.2, sr: int = 16000) -> Path:
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    y = 0.25 * np.sin(2.0 * np.pi * freq * t)
    pcm = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


class FakeClapEmbedder:
    """Deterministic offline ClapEmbedder that records every audio/text call."""

    def __init__(self, model_id: str = "fake/clap-v1", dim: int = 4) -> None:
        self.model_id = model_id
        self.embedding_dim = dim
        self.audio_calls: list[str] = []
        self.text_calls: list[str] = []

    def _vector_for_name(self, name: str) -> list[float]:
        low = name.lower()
        if any(k in low for k in ("glass", "shatter", "crystal")):
            raw = [1.0, 0.0, 0.0, 0.0]
        elif any(k in low for k in ("water", "splash", "ocean")):
            raw = [0.0, 1.0, 0.0, 0.0]
        elif any(k in low for k in ("laser", "sci", "zap", "beam")):
            raw = [0.0, 0.0, 1.0, 0.0]
        else:
            raw = [0.0, 0.0, 0.0, 1.0]
        return normalize_embedding(raw)

    def embed_audio(self, path: str | Path) -> list[float]:
        p = Path(path)
        self.audio_calls.append(p.name)
        return self._vector_for_name(p.stem)

    def embed_text(self, text: str) -> list[float]:
        self.text_calls.append(text)
        return self._vector_for_name(text)


def _make_sfx_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "my_sfx"
    folder.mkdir()
    _write_wav(folder / "crystal_shatter.wav", freq=1200.0)
    _write_wav(folder / "ocean_splash.wav", freq=300.0)
    _write_wav(folder / "beam_zap.wav", freq=880.0)
    return folder


# ---------------------------------------------------------------------------
# 1. Vector math helpers
# ---------------------------------------------------------------------------

def test_normalize_and_cosine_similarity():
    v = normalize_embedding([3.0, 4.0])
    assert len(v) == 2
    assert v[0] == pytest.approx(0.6, abs=1e-5)
    assert v[1] == pytest.approx(0.8, abs=1e-5)
    assert normalize_embedding([]) == []
    assert normalize_embedding([0.0, 0.0]) == []
    assert normalize_embedding([1e-15, 0.0]) == []
    assert normalize_embedding([float("nan"), 1.0]) == []
    assert normalize_embedding([float("inf"), 1.0]) == []
    assert normalize_embedding([float("-inf"), 1.0]) == []
    assert normalize_embedding(["bad", "vec"]) == []  # type: ignore[list-item]
    assert normalize_embedding([None, 1.0]) == []  # type: ignore[list-item]
    assert normalize_embedding([True, False]) == []  # type: ignore[list-item]

    # Large-magnitude vectors must not overflow float32 norm/dot products
    big_norm = normalize_embedding([1e25, 0.0])
    assert big_norm == pytest.approx([1.0, 0.0])
    assert cosine_similarity([1e25, 0.0], [-1e25, 0.0]) == pytest.approx(-1.0)

    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([float("nan"), 1.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([float("inf"), 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [float("-inf"), 0.0]) == 0.0
    assert cosine_similarity(["bad"], [1.0]) == 0.0  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# 2. Precomputation, persistence (.npz & .json), reload, and incremental skip
# ---------------------------------------------------------------------------

def test_compute_save_and_reload_clap_embeddings_npz(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    lib = SFXLibrary.from_folder(folder)
    embedder = FakeClapEmbedder(model_id="fake/clap-v1", dim=4)

    count = lib.compute_clap_embeddings(embedder)
    assert count == 3
    assert len(embedder.audio_calls) == 3
    assert lib.clap_model == "fake/clap-v1"
    assert lib.clap_embedding_dim == 4
    assert lib.embedded_count == 3

    # Re-running with same model skips already-embedded assets (zero extra calls)
    count2 = lib.compute_clap_embeddings(embedder)
    assert count2 == 0
    assert len(embedder.audio_calls) == 3

    # Save with default npz sidecar
    manifest_path, sidecar_path = lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")
    assert manifest_path.is_file()
    assert sidecar_path is not None and sidecar_path.is_file()
    assert sidecar_path.name == "sfx_manifest.clap.npz"

    raw_json = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert raw_json["clap_model"] == "fake/clap-v1"
    assert raw_json["clap_embedding_dim"] == 4
    assert raw_json["clap_embeddings_file"] == "sfx_manifest.clap.npz"
    # Inline vectors omitted in JSON when stored in sidecar .npz
    assert all("embedding" not in a for a in raw_json["assets"])

    # Reload manifest and verify exact vectors restored
    reloaded = SFXLibrary.load_manifest(manifest_path)
    assert len(reloaded) == 3
    assert reloaded.clap_model == "fake/clap-v1"
    assert reloaded.clap_embedding_dim == 4
    assert reloaded.embedded_count == 3
    for orig, loaded in zip(lib.assets, reloaded.assets, strict=True):
        assert loaded.embedding_model == "fake/clap-v1"
        assert loaded.embedding is not None
        assert np.allclose(loaded.embedding, orig.embedding, atol=1e-5)


def test_save_and_reload_clap_embeddings_inline_json_and_corrupt_sidecar(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    lib = SFXLibrary.from_folder(folder)
    embedder = FakeClapEmbedder(model_id="fake/clap-inline", dim=4)
    lib.compute_clap_embeddings(embedder)

    manifest_path, sidecar_path = lib.save_manifest(tmp_path / "inline.json", embeddings_format="json")
    assert sidecar_path is None
    raw_json = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert all(isinstance(a.get("embedding"), list) and len(a["embedding"]) == 4 for a in raw_json["assets"])

    reloaded = SFXLibrary.load_manifest(manifest_path)
    assert reloaded.embedded_count == 3
    assert reloaded.clap_model == "fake/clap-inline"

    # Corrupt/missing sidecar degrades gracefully without crashing
    npz_manifest, npz_sidecar = lib.save_manifest(tmp_path / "broken.json", embeddings_format="npz")
    assert npz_sidecar is not None
    npz_sidecar.write_bytes(b"not a valid npz archive")
    degraded = SFXLibrary.load_manifest(npz_manifest)
    assert len(degraded) == 3
    assert degraded.embedded_count == 0


def test_load_manifest_blocks_clap_embeddings_path_traversal(tmp_path: Path):
    subdir = tmp_path / "pack"
    subdir.mkdir()
    wav = _write_wav(subdir / "hit.wav")

    # Write a real .npz outside the manifest directory
    outside_npz = tmp_path / "secret.clap.npz"
    np.savez_compressed(
        outside_npz,
        ids=np.asarray(["hit"], dtype=str),
        embeddings=np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        model=np.asarray("fake/clap-v1", dtype=str),
        dim=np.asarray(4, dtype=np.int64),
    )

    base_manifest = {
        "version": 1,
        "clap_model": "fake/clap-v1",
        "clap_embedding_dim": 4,
        "assets": [{"id": "hit", "name": "Hit", "file": wav.name, "tags": ["hit"]}],
    }

    # Relative parent traversal (`../`) must be rejected
    trav_manifest = subdir / "traversal.json"
    trav_manifest.write_text(
        json.dumps({**base_manifest, "clap_embeddings_file": "../secret.clap.npz"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="clap_embeddings_file"):
        SFXLibrary.load_manifest(trav_manifest)

    # Absolute path must be rejected
    abs_manifest = subdir / "absolute.json"
    abs_manifest.write_text(
        json.dumps({**base_manifest, "clap_embeddings_file": str(outside_npz.resolve())}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="clap_embeddings_file"):
        SFXLibrary.load_manifest(abs_manifest)


def test_load_manifest_handles_malformed_npz_and_non_numeric_inline_embeddings(tmp_path: Path):
    wav1 = _write_wav(tmp_path / "hit.wav")
    wav2 = _write_wav(tmp_path / "splash.wav")

    # 0-D scalar `ids` array in .npz must degrade gracefully instead of raising TypeError
    scalar_npz = tmp_path / "scalar.clap.npz"
    np.savez_compressed(
        scalar_npz,
        ids=np.asarray("hit"),
        embeddings=np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )
    scalar_manifest = tmp_path / "scalar_manifest.json"
    scalar_manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "clap_embeddings_file": scalar_npz.name,
                "assets": [{"id": "hit", "name": "Hit", "file": wav1.name, "tags": ["hit"]}],
            }
        ),
        encoding="utf-8",
    )
    loaded_scalar = SFXLibrary.load_manifest(scalar_manifest)
    assert len(loaded_scalar) == 1
    assert loaded_scalar.embedded_count == 0

    # Non-numeric inline embeddings are ignored without crashing, while valid siblings load
    inline_manifest = tmp_path / "bad_inline.json"
    inline_manifest.write_text(
        json.dumps(
            {
                "version": 1,
                "clap_model": "fake/clap-v1",
                "assets": [
                    {
                        "id": "hit",
                        "name": "Hit",
                        "file": wav1.name,
                        "tags": ["hit"],
                        "embedding": ["not", "a", "number"],
                    },
                    {
                        "id": "splash",
                        "name": "Splash",
                        "file": wav2.name,
                        "tags": ["splash"],
                        "embedding": [3.0, 4.0],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded_inline = SFXLibrary.load_manifest(inline_manifest)
    assert len(loaded_inline) == 2
    by_id = {a.id: a for a in loaded_inline.assets}
    assert by_id["hit"].embedding is None
    assert by_id["splash"].embedding == pytest.approx([0.6, 0.8])
    assert loaded_inline.embedded_count == 1


def test_compute_clap_embeddings_reembeds_on_model_change(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    lib = SFXLibrary.from_folder(folder)

    emb_v1 = FakeClapEmbedder(model_id="fake/clap-v1", dim=4)
    assert lib.compute_clap_embeddings(emb_v1) == 3
    assert len(emb_v1.audio_calls) == 3

    # Switching models detects mismatch and re-embeds all assets
    emb_v2 = FakeClapEmbedder(model_id="fake/clap-v2", dim=4)
    assert lib.compute_clap_embeddings(emb_v2) == 3
    assert len(emb_v2.audio_calls) == 3
    assert lib.clap_model == "fake/clap-v2"
    assert all(a.embedding_model == "fake/clap-v2" for a in lib.assets)


# ---------------------------------------------------------------------------
# 3. CLAP matcher cache reuse (no embed_audio calls!), model mismatch & fallback
# ---------------------------------------------------------------------------

def test_clap_matcher_reuses_precomputed_embeddings_without_reembedding(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    lib = SFXLibrary.from_folder(folder)
    indexer_embedder = FakeClapEmbedder(model_id="fake/clap-v1", dim=4)
    lib.compute_clap_embeddings(indexer_embedder)
    manifest_path, _ = lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    # Reload into a fresh library and create a brand-new embedder for match time
    reloaded = SFXLibrary.load_manifest(manifest_path)
    matcher_embedder = FakeClapEmbedder(model_id="fake/clap-v1", dim=4)

    # Query "sci-fi beam" has NO lexical overlap with "beam_zap" tags ("beam", "zap"),
    # wait: test a purely semantic query ("sci-fi laser") that has ZERO lexical overlap with "beam_zap"!
    m = match_event(
        "sci_fi_laser",
        reloaded,
        min_score=0.2,
        use_clap=True,
        clap_embedder=matcher_embedder,
        query_text="sci-fi laser sound",
    )
    assert m is not None
    assert m.asset_id == "beam_zap"
    assert m.match_type == "clap"
    assert m.score == pytest.approx(1.0)
    # CRITICAL PROOF: embed_audio was NEVER called at match time!
    assert matcher_embedder.audio_calls == []
    assert len(matcher_embedder.text_calls) == 1

    # Second query also reuses cache with zero audio inference
    m2 = match_event(
        "glass_break",
        reloaded,
        use_clap=True,
        clap_embedder=matcher_embedder,
    )
    assert m2 is not None
    assert m2.asset_id == "crystal_shatter"
    assert m2.match_type == "clap"
    assert matcher_embedder.audio_calls == []


def test_clap_matcher_model_mismatch_and_fallback(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    lib = SFXLibrary.from_folder(folder)
    lib.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/clap-v1", dim=4))
    manifest_path, _ = lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    # Case A: model mismatch with allow_on_the_fly_embed=False -> ignores stale embeddings, falls back to lexical
    reloaded_strict = SFXLibrary.load_manifest(manifest_path)
    emb_v2 = FakeClapEmbedder(model_id="fake/clap-v2", dim=4)
    m_lex = match_event(
        "splash",
        reloaded_strict,
        use_clap=True,
        clap_embedder=emb_v2,
        allow_on_the_fly_embed=False,
    )
    assert m_lex is not None
    assert m_lex.asset_id == "ocean_splash"
    assert m_lex.match_type == "lexical"
    assert emb_v2.audio_calls == []

    # Case B: model mismatch with allow_on_the_fly_embed=True -> re-embeds on the fly & caches in memory
    reloaded_otf = SFXLibrary.load_manifest(manifest_path)
    emb_v2_otf = FakeClapEmbedder(model_id="fake/clap-v2", dim=4)
    m_clap = match_event(
        "sci_fi_laser",
        reloaded_otf,
        use_clap=True,
        clap_embedder=emb_v2_otf,
        allow_on_the_fly_embed=True,
    )
    assert m_clap is not None
    assert m_clap.asset_id == "beam_zap"
    assert m_clap.match_type == "clap"
    assert len(emb_v2_otf.audio_calls) == 3

    # Subsequent match reuses the newly cached model-v2 embeddings with 0 extra audio calls
    match_event("glass_break", reloaded_otf, use_clap=True, clap_embedder=emb_v2_otf)
    assert len(emb_v2_otf.audio_calls) == 3


def test_clap_matcher_respects_commercial_license_filter():
    nc_asset = SFXAsset(
        id="nc_laser",
        name="NC Laser",
        path="nc_laser.wav",
        tags=["laser"],
        license="CC-BY-NC-4.0",
        embedding=normalize_embedding([0.0, 0.0, 1.0, 0.0]),
        embedding_model="fake/clap-v1",
    )
    cc0_asset = SFXAsset(
        id="cc0_water",
        name="CC0 Water",
        path="cc0_water.wav",
        tags=["water"],
        license="CC0-1.0",
        embedding=normalize_embedding([0.0, 0.2, 0.8, 0.0]),
        embedding_model="fake/clap-v1",
    )
    lib = SFXLibrary([nc_asset, cc0_asset])
    emb = FakeClapEmbedder(model_id="fake/clap-v1", dim=4)

    m_comm = match_event("laser", lib, commercial=True, use_clap=True, clap_embedder=emb)
    assert m_comm is not None
    assert m_comm.asset_id == "cc0_water"
    assert m_comm.match_type == "clap"

    m_noncomm = match_event("laser", lib, commercial=False, use_clap=True, clap_embedder=emb)
    assert m_noncomm is not None
    assert m_noncomm.asset_id == "nc_laser"


def test_clap_matcher_skips_negative_and_zero_similarity_even_at_min_score_zero():
    # Query "glass" embeds to [1, 0, 0, 0]. Both assets have <= 0 cosine similarity.
    opposite = SFXAsset(
        id="opposite_sound",
        name="Opposite",
        path="opposite.wav",
        tags=["unrelated"],
        embedding=[-1.0, 0.0, 0.0, 0.0],
        embedding_model="fake/clap-v1",
    )
    orthogonal = SFXAsset(
        id="ortho_sound",
        name="Orthogonal",
        path="ortho.wav",
        tags=["impact"],
        embedding=[0.0, 1.0, 0.0, 0.0],
        embedding_model="fake/clap-v1",
    )
    lib = SFXLibrary([opposite, orthogonal])
    emb = FakeClapEmbedder(model_id="fake/clap-v1", dim=4)

    m = match_event(
        "glass_break",
        lib,
        min_score=0.0,
        use_clap=True,
        clap_embedder=emb,
        allow_on_the_fly_embed=False,
    )
    assert m is not None
    # Must NOT return a CLAP match when all cosine similarities are <= 0.0
    assert m.match_type != "clap"


def test_clap_optional_dependency_missing_graceful_fallback():
    with patch("foley_forge.sfx.clap.clap_available", return_value=False):
        with pytest.raises(ClapUnavailableError, match=r"foley-forge\[clap\]"):
            get_clap_embedder()

        # match_event(use_clap=True) degrades cleanly to lexical matching instead of crashing
        lib = SFXLibrary.bundled()
        m = match_event("footstep", lib, use_clap=True)
        assert m is not None
        assert m.asset_id == "footstep"
        assert m.match_type == "lexical"


def test_pipeline_load_library_loads_precomputed_manifest(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    lib = SFXLibrary.from_folder(folder)
    lib.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/clap-v1", dim=4))
    manifest_path, _ = lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    # Passing folder auto-detects sfx_manifest.json and loads its CLAP embeddings
    loaded_from_dir = load_library(Config(sfx_libraries=[str(folder)]))
    beam = next(a for a in loaded_from_dir.assets if a.id == "beam_zap")
    assert beam.has_valid_embedding(model_id="fake/clap-v1", dim=4)

    # Passing manifest path directly also works
    loaded_from_file = load_library(Config(sfx_libraries=[str(manifest_path)]))
    crystal = next(a for a in loaded_from_file.assets if a.id == "crystal_shatter")
    assert crystal.has_valid_embedding(model_id="fake/clap-v1", dim=4)


# ---------------------------------------------------------------------------
# 4. CLI `foley-forge index-sfx` tests
# ---------------------------------------------------------------------------

def test_cli_index_sfx_plain_and_embed_clap(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)

    # Plain index-sfx (no CLAP)
    plain_out = tmp_path / "plain_manifest.json"
    res_plain = runner.invoke(app, ["index-sfx", str(folder), "-o", str(plain_out)])
    assert res_plain.exit_code == 0, res_plain.output
    assert plain_out.is_file()
    assert not (tmp_path / "plain_manifest.clap.npz").exists()

    # index-sfx --embed-clap (npz sidecar)
    clap_out = tmp_path / "clap_manifest.json"
    fake = FakeClapEmbedder(model_id="fake/cli-clap", dim=4)
    with patch("foley_forge.sfx.get_clap_embedder", return_value=fake):
        res_clap = runner.invoke(
            app,
            [
                "index-sfx",
                str(folder),
                "-o",
                str(clap_out),
                "--embed-clap",
                "--clap-model",
                "fake/cli-clap",
            ],
        )
    assert res_clap.exit_code == 0, res_clap.output
    assert "3 CLAP embeddings" in res_clap.output
    assert clap_out.is_file()
    assert (tmp_path / "clap_manifest.clap.npz").is_file()
    reloaded = SFXLibrary.load_manifest(clap_out)
    assert reloaded.embedded_count == 3
    assert reloaded.clap_model == "fake/cli-clap"

    # index-sfx --embed-clap when optional deps missing -> clean exit code 2
    with patch("foley_forge.sfx.clap.clap_available", return_value=False):
        res_missing = runner.invoke(
            app,
            ["index-sfx", str(folder), "-o", str(tmp_path / "fail.json"), "--embed-clap"],
        )
    assert res_missing.exit_code == 2
    assert "foley-forge[clap]" in res_missing.output

    # Invalid embeddings-format -> clean exit code 2
    res_bad_fmt = runner.invoke(
        app,
        ["index-sfx", str(folder), "--embeddings-format", "xml"],
    )
    assert res_bad_fmt.exit_code == 2


@requires_ffmpeg
def test_e2e_pipeline_use_clap_graceful_fallback_without_optional_deps(
    sample_video: Path, tmp_path: Path
):
    cfg = Config(use_clap=True)
    out = tmp_path / "out_clap_fallback"
    with patch("foley_forge.sfx.clap.clap_available", return_value=False):
        summary = run(str(sample_video), cfg, out)
    assert summary["cues"] >= 1
    assert summary["placed"] >= 1
    assert all(c.sfx is not None and c.sfx.match_type != "clap" for c in summary["result"].cues)


@requires_ffmpeg
def test_e2e_pipeline_use_clap_reuses_precomputed_manifest_embeddings(
    sample_video: Path, tmp_path: Path
):
    folder = _make_sfx_folder(tmp_path)
    lib = SFXLibrary.from_folder(folder)
    lib.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/e2e-clap", dim=4))
    manifest_path, _ = lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    match_embedder = FakeClapEmbedder(model_id="fake/e2e-clap", dim=4)
    cfg = Config(
        use_clap=True,
        clap_model="fake/e2e-clap",
        sfx_libraries=[str(manifest_path)],
    )
    out = tmp_path / "out_clap_cached"
    summary = run(str(sample_video), cfg, out, clap_embedder=match_embedder)
    assert summary["cues"] >= 1
    assert any(c.sfx is not None and c.sfx.match_type == "clap" for c in summary["result"].cues)
    # Pre-indexed files from manifest_path must NOT have been re-embedded
    preindexed_names = {"crystal_shatter.wav", "ocean_splash.wav", "beam_zap.wav"}
    assert preindexed_names.isdisjoint(set(match_embedder.audio_calls))


# ---------------------------------------------------------------------------
# 5. Smart Auto-CLAP tri-state activation (None=auto, True=on, False=off)
# ---------------------------------------------------------------------------

def test_config_use_clap_tri_state_parsing(tmp_path: Path):
    # Default is auto (None)
    assert Config().use_clap is None

    # config.example.toml parses cleanly with use_clap = "auto" -> None
    example_toml = Path(__file__).resolve().parent.parent / "config.example.toml"
    assert Config.load(example_toml).use_clap is None

    for raw, expected in (
        ('[match]\nuse_clap = "auto"\n', None),
        ('[match]\nuse_clap = "  AUTO  "\n', None),
        ("[match]\nuse_clap = true\n", True),
        ("[match]\nuse_clap = false\n", False),
        ("[match]\nmin_score = 0.25\n", None),
    ):
        p = tmp_path / "cfg.toml"
        p.write_text(raw, encoding="utf-8")
        assert Config.load(p).use_clap is expected

    for bad in (
        '[match]\nuse_clap = "maybe"\n',
        "[match]\nuse_clap = 1\n",
    ):
        p = tmp_path / "bad_cfg.toml"
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError, match="use_clap"):
            Config.load(p)


def test_should_enable_clap_tri_state_matrix(tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    lib_embedded = SFXLibrary.from_folder(folder)
    lib_embedded.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/clap-v1", dim=4))

    lib_plain = SFXLibrary.from_folder(folder)

    lib_nc_only = SFXLibrary([
        SFXAsset(
            id="nc_hit",
            name="NC Hit",
            path="nc_hit.wav",
            tags=["hit"],
            license="CC-BY-NC-4.0",
            embedding=normalize_embedding([1.0, 0.0, 0.0, 0.0]),
            embedding_model="fake/clap-v1",
        )
    ])

    auto_cfg = Config(use_clap=None, clap_model="fake/clap-v1", commercial=True)

    # 1. Auto (None) + clap_available=True + matching embeddings -> ENABLED
    with patch("foley_forge.sfx.clap.clap_available", return_value=True):
        assert should_enable_clap(auto_cfg, lib_embedded) is True

        # 2. Auto (None) + clap_available=True + NO embeddings -> DISABLED
        assert should_enable_clap(auto_cfg, lib_plain) is False

        # 3. Auto (None) + clap_available=True + model mismatch -> DISABLED
        mismatch_cfg = Config(use_clap=None, clap_model="fake/other-model")
        assert should_enable_clap(mismatch_cfg, lib_embedded) is False

        # 4. Auto (None) + only CC-BY-NC embeddings -> DISABLED for commercial, ENABLED for non-commercial
        assert should_enable_clap(auto_cfg, lib_nc_only) is False
        noncomm_cfg = Config(use_clap=None, clap_model="fake/clap-v1", commercial=False)
        assert should_enable_clap(noncomm_cfg, lib_nc_only) is True

        # 5. Force OFF (False) -> DISABLED even when clap_available=True and embeddings match
        off_cfg = Config(use_clap=False, clap_model="fake/clap-v1")
        assert should_enable_clap(off_cfg, lib_embedded) is False

        # 6. Force ON (True) -> ENABLED even when library has no precomputed embeddings
        on_cfg = Config(use_clap=True, clap_model="fake/clap-v1")
        assert should_enable_clap(on_cfg, lib_plain) is True

    # 7. Auto (None) + clap_available=False -> DISABLED even with matching embeddings
    with patch("foley_forge.sfx.clap.clap_available", return_value=False):
        assert should_enable_clap(auto_cfg, lib_embedded) is False
        # Force ON still requests CLAP (pipeline degrades gracefully via ClapUnavailableError)
        assert should_enable_clap(Config(use_clap=True, clap_model="fake/clap-v1"), lib_embedded) is True


@requires_ffmpeg
def test_e2e_pipeline_auto_clap_tri_state(sample_video: Path, tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    _write_wav(folder / "heavy_thud.wav", freq=180.0)
    lib = SFXLibrary.from_folder(folder)
    lib.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/auto-clap", dim=4))
    manifest_path, _ = lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    # 1. Auto mode (use_clap=None) + clap_available=True + matching embeddings -> CLAP auto-enables
    auto_embedder = FakeClapEmbedder(model_id="fake/auto-clap", dim=4)
    cfg_auto = Config(
        use_clap=None,
        clap_model="fake/auto-clap",
        sfx_libraries=[str(manifest_path)],
    )
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=True),
        patch("foley_forge.sfx.get_clap_embedder", return_value=auto_embedder) as mock_get,
    ):
        summary_auto = run(str(sample_video), cfg_auto, tmp_path / "out_auto_on")
    mock_get.assert_called_once_with(model_id="fake/auto-clap")
    assert any(c.sfx is not None and c.sfx.match_type == "clap" for c in summary_auto["result"].cues)
    # Auto mode uses ONLY precomputed embeddings — zero on-the-fly embed_audio calls!
    assert auto_embedder.audio_calls == []
    assert len(auto_embedder.text_calls) >= 1

    # 2. Auto mode + clap_available=False -> stays lexical (get_clap_embedder never called)
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=False),
        patch("foley_forge.sfx.get_clap_embedder") as mock_get_unavail,
    ):
        summary_unavail = run(str(sample_video), cfg_auto, tmp_path / "out_auto_unavail")
    mock_get_unavail.assert_not_called()
    assert all(c.sfx is not None and c.sfx.match_type != "clap" for c in summary_unavail["result"].cues)

    # 3. Auto mode + clap_available=True + NO precomputed embeddings -> stays lexical
    cfg_no_emb = Config(use_clap=None, clap_model="fake/auto-clap")
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=True),
        patch("foley_forge.sfx.get_clap_embedder") as mock_get_no_emb,
    ):
        summary_no_emb = run(str(sample_video), cfg_no_emb, tmp_path / "out_auto_no_emb")
    mock_get_no_emb.assert_not_called()
    assert all(c.sfx is not None and c.sfx.match_type != "clap" for c in summary_no_emb["result"].cues)

    # 4. Auto mode + clap_available=True + model mismatch -> stays lexical
    cfg_mismatch = Config(
        use_clap=None,
        clap_model="fake/other-model",
        sfx_libraries=[str(manifest_path)],
    )
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=True),
        patch("foley_forge.sfx.get_clap_embedder") as mock_get_mismatch,
    ):
        summary_mismatch = run(str(sample_video), cfg_mismatch, tmp_path / "out_auto_mismatch")
    mock_get_mismatch.assert_not_called()
    assert all(c.sfx is not None and c.sfx.match_type != "clap" for c in summary_mismatch["result"].cues)

    # 5. Force OFF (use_clap=False) -> stays lexical even when clap_available=True + embeddings exist
    forced_off_embedder = FakeClapEmbedder(model_id="fake/auto-clap", dim=4)
    cfg_off = Config(
        use_clap=False,
        clap_model="fake/auto-clap",
        sfx_libraries=[str(manifest_path)],
    )
    with patch("foley_forge.sfx.clap.clap_available", return_value=True):
        summary_off = run(
            str(sample_video),
            cfg_off,
            tmp_path / "out_force_off",
            clap_embedder=forced_off_embedder,
        )
    assert forced_off_embedder.text_calls == []
    assert forced_off_embedder.audio_calls == []
    assert all(c.sfx is not None and c.sfx.match_type != "clap" for c in summary_off["result"].cues)


@requires_ffmpeg
def test_cli_analyze_auto_clap_and_no_use_clap_flag(sample_video: Path, tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    _write_wav(folder / "heavy_thud.wav", freq=180.0)
    lib = SFXLibrary.from_folder(folder)
    lib.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/cli-auto", dim=4))
    lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    # Default CLI (no --use-clap / --no-use-clap) auto-activates when clap_available() + embeddings match
    out_auto = tmp_path / "cli_auto"
    fake_auto = FakeClapEmbedder(model_id="fake/cli-auto", dim=4)
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=True),
        patch("foley_forge.sfx.get_clap_embedder", return_value=fake_auto) as mock_get,
    ):
        res_auto = runner.invoke(
            app,
            [
                "analyze",
                str(sample_video),
                "-o",
                str(out_auto),
                "--sfx-dir",
                str(folder),
                "--clap-model",
                "fake/cli-auto",
                "--formats",
                "otio",
            ],
        )
    assert res_auto.exit_code == 0, res_auto.output
    mock_get.assert_called_once_with(model_id="fake/cli-auto")
    narr_auto = json.loads((out_auto / "scene_narrative.json").read_text(encoding="utf-8"))
    assert any(c["sfx"]["match_type"] == "clap" for c in narr_auto["cues"] if c.get("sfx"))

    # CLI --no-use-clap forces lexical even when clap_available() == True and embeddings exist
    out_off = tmp_path / "cli_off"
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=True),
        patch("foley_forge.sfx.get_clap_embedder") as mock_get_off,
    ):
        res_off = runner.invoke(
            app,
            [
                "analyze",
                str(sample_video),
                "-o",
                str(out_off),
                "--sfx-dir",
                str(folder),
                "--clap-model",
                "fake/cli-auto",
                "--no-use-clap",
                "--formats",
                "otio",
            ],
        )
    assert res_off.exit_code == 0, res_off.output
    mock_get_off.assert_not_called()
    narr_off = json.loads((out_off / "scene_narrative.json").read_text(encoding="utf-8"))
    assert all(c["sfx"]["match_type"] != "clap" for c in narr_off["cues"] if c.get("sfx"))


# ---------------------------------------------------------------------------
# 6. Offline CLAP weight-load failure degradation & TOML precedence
# ---------------------------------------------------------------------------

class FailingClapEmbedder:
    """ClapEmbedder whose ``embed_text`` raises OSError (simulating offline HF weight load)."""

    def __init__(self, model_id: str = "fake/offline-clap", dim: int = 4) -> None:
        self.model_id = model_id
        self.embedding_dim = dim
        self.text_calls: list[str] = []
        self.audio_calls: list[str] = []

    def embed_audio(self, path: str | Path) -> list[float]:
        self.audio_calls.append(str(path))
        raise OSError("offline: cannot download CLAP weights")

    def embed_text(self, text: str) -> list[float]:
        self.text_calls.append(text)
        raise OSError("offline: cannot download CLAP weights")


def test_hf_clap_embedder_memoizes_load_failure_and_matcher_falls_back(
    monkeypatch: pytest.MonkeyPatch,
):
    load_attempts = 0

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)

    class _StubProcessor:
        @classmethod
        def from_pretrained(cls, model_id: str):
            nonlocal load_attempts
            load_attempts += 1
            raise OSError(f"offline weight download failed for {model_id}")

    class _StubModel:
        @classmethod
        def from_pretrained(cls, model_id: str):
            raise AssertionError("should not be reached after processor failure")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.ClapProcessor = _StubProcessor
    fake_transformers.ClapModel = _StubModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    embedder = HuggingFaceClapEmbedder(model_id="laion/offline-test")
    with patch("foley_forge.sfx.clap.clap_available", return_value=True):
        with pytest.raises(OSError, match="offline weight download failed"):
            embedder.embed_text("glass shatter")
        # Repeated call fails fast from memoized _load_error without retrying from_pretrained
        with pytest.raises(OSError, match="offline weight download failed"):
            embedder.embed_text("footstep")
    assert load_attempts == 1

    # Standalone match_event(use_clap=True) degrades cleanly to lexical on OSError
    lib = SFXLibrary.bundled()
    failing = FailingClapEmbedder()
    m = match_event("footstep", lib, use_clap=True, clap_embedder=failing)
    assert m is not None
    assert m.asset_id == "footstep"
    assert m.match_type == "lexical"
    assert len(failing.text_calls) == 1


@requires_ffmpeg
def test_e2e_pipeline_offline_clap_failure_falls_back_once(
    sample_video: Path, tmp_path: Path
):
    folder = _make_sfx_folder(tmp_path)
    _write_wav(folder / "heavy_thud.wav", freq=180.0)
    lib = SFXLibrary.from_folder(folder)
    lib.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/offline-clap", dim=4))
    manifest_path, _ = lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    failing = FailingClapEmbedder(model_id="fake/offline-clap", dim=4)
    cfg = Config(
        use_clap=None,  # auto-CLAP enables because clap_available() + matching embeddings
        clap_model="fake/offline-clap",
        sfx_libraries=[str(manifest_path)],
    )
    with patch("foley_forge.sfx.clap.clap_available", return_value=True):
        summary = run(
            str(sample_video),
            cfg,
            tmp_path / "out_offline_fallback",
            clap_embedder=failing,
        )

    assert summary["cues"] >= 2
    assert summary["placed"] >= 2
    assert all(c.sfx is not None and c.sfx.match_type != "clap" for c in summary["result"].cues)
    # Must attempt embed_text only once, then disable CLAP for all remaining cues
    assert len(failing.text_calls) == 1
    assert failing.audio_calls == []


@requires_ffmpeg
def test_cli_analyze_toml_use_clap_false_precedence(sample_video: Path, tmp_path: Path):
    folder = _make_sfx_folder(tmp_path)
    _write_wav(folder / "heavy_thud.wav", freq=180.0)
    lib = SFXLibrary.from_folder(folder)
    lib.compute_clap_embeddings(FakeClapEmbedder(model_id="fake/toml-off", dim=4))
    lib.save_manifest(folder / "sfx_manifest.json", embeddings_format="npz")

    toml_cfg = tmp_path / "foley.toml"
    toml_cfg.write_text(
        '[match]\nuse_clap = false\nclap_model = "fake/toml-off"\n',
        encoding="utf-8",
    )

    # Omitting --use-clap / --no-use-clap on CLI must preserve TOML use_clap = false
    out_toml_off = tmp_path / "cli_toml_off"
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=True),
        patch("foley_forge.sfx.get_clap_embedder") as mock_get_off,
    ):
        res = runner.invoke(
            app,
            [
                "analyze",
                str(sample_video),
                "-o",
                str(out_toml_off),
                "--config",
                str(toml_cfg),
                "--sfx-dir",
                str(folder),
                "--formats",
                "otio",
            ],
        )
    assert res.exit_code == 0, res.output
    mock_get_off.assert_not_called()
    narr = json.loads((out_toml_off / "scene_narrative.json").read_text(encoding="utf-8"))
    assert len(narr["cues"]) >= 1
    assert all(c["sfx"]["match_type"] != "clap" for c in narr["cues"] if c.get("sfx"))

    # Explicit CLI --use-clap overrides TOML use_clap = false
    out_cli_override = tmp_path / "cli_override_on"
    fake_on = FakeClapEmbedder(model_id="fake/toml-off", dim=4)
    with (
        patch("foley_forge.sfx.clap.clap_available", return_value=True),
        patch("foley_forge.sfx.get_clap_embedder", return_value=fake_on) as mock_get_on,
    ):
        res_on = runner.invoke(
            app,
            [
                "analyze",
                str(sample_video),
                "-o",
                str(out_cli_override),
                "--config",
                str(toml_cfg),
                "--sfx-dir",
                str(folder),
                "--use-clap",
                "--formats",
                "otio",
            ],
        )
    assert res_on.exit_code == 0, res_on.output
    mock_get_on.assert_called_once_with(model_id="fake/toml-off")
    narr_on = json.loads((out_cli_override / "scene_narrative.json").read_text(encoding="utf-8"))
    assert any(c["sfx"]["match_type"] == "clap" for c in narr_on["cues"] if c.get("sfx"))
