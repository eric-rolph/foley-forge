"""Unit, real-WAV, real-ffmpeg, HTTP server, and Typer CLI tests for v0.4:
- Highlight / Shorts extraction (foley_forge.repurpose.highlights)
- Interactive Local Cue Review Web UI (foley_forge.review.server)
- CLI subcommands: `foley-forge highlights` and `foley-forge review`
"""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
import wave
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from foley_forge.cli import app
from foley_forge.ingest import probe
from foley_forge.repurpose import (
    HighlightClip,
    SceneCut,
    build_highlight_extract_cmd,
    build_highlight_plan,
    export_highlights_edl,
    load_highlights_context,
    run_highlight_extract,
    score_highlights,
    write_highlights_edl,
)
from foley_forge.review import (
    STATIC_DIR,
    ReviewSession,
    create_review_server,
)
from foley_forge.talking_head import CaptionSegment, TranscriptResult

HAS_FFMPEG = shutil.which("ffmpeg") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")

runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_wav(path: Path, y: np.ndarray, sr: int = 16000) -> Path:
    data = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())
    return path


def _make_highlight_wav(path: Path, duration: float = 30.0, sr: int = 16000) -> Path:
    """Synthesize a 30s WAV with a loud, transient-rich climax during [12.0s, 20.0s]."""
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float32) / sr
    # Quiet low background throughout
    y = 0.015 * np.sin(2.0 * np.pi * 120.0 * t)
    # Energetic climax with sharp percussion transients in [12.0, 20.0]
    i0, i1 = int(12.0 * sr), int(20.0 * sr)
    y[i0:i1] += 0.45 * np.sin(2.0 * np.pi * 440.0 * t[i0:i1])
    for hit_t in np.arange(12.2, 19.8, 0.35):
        idx = int(hit_t * sr)
        hit_len = min(int(0.06 * sr), n - idx)
        if hit_len > 0:
            env = np.exp(-np.arange(hit_len, dtype=np.float32) / (0.012 * sr))
            y[idx : idx + hit_len] += 0.5 * env * np.sin(
                2.0 * np.pi * 1100.0 * np.arange(hit_len, dtype=np.float32) / sr
            )
    return _write_wav(path, y, sr=sr)


def _sample_timeline_json(tmp_path: Path) -> Path:
    """Create a realistic scene_narrative.json referencing bundled starter SFX."""
    from foley_forge.sfx import SFXLibrary

    lib = SFXLibrary.bundled()
    assets = lib.assets
    assert len(assets) >= 3
    a0, a1, a2 = assets[0], assets[1], assets[2]

    payload = {
        "video_path": str(tmp_path / "demo_clip.mp4"),
        "fps": 30.0,
        "duration": 15.0,
        "resolution": [1920, 1080],
        "backend": "mock",
        "cuts": [3.0, 8.5, 12.0],
        "beats": [0.5, 1.0, 1.5, 2.0],
        "onsets": [1.2, 4.5, 9.1],
        "observations": [
            {"t": 0.0, "description": "Opening shot of studio desk", "interactions": [], "source": "mock"},
            {"t": 4.5, "description": "Door slams shut firmly", "interactions": [], "source": "mock"},
        ],
        "cues": [
            {
                "t": 1.2,
                "event": "whoosh",
                "confidence": 0.85,
                "source": "cut",
                "description": "Fast camera pan",
                "gain_db": -6.0,
                "sfx": {
                    "asset_id": a0.id,
                    "name": a0.name,
                    "path": a0.path,
                    "license": a0.license,
                    "attribution": a0.attribution,
                    "score": 0.9,
                    "match_type": "lexical",
                    "duration": a0.duration,
                },
            },
            {
                "t": 4.5,
                "event": "impact",
                "confidence": 0.92,
                "source": "vlm+onset",
                "description": "Door slam hit",
                "gain_db": -4.0,
                "sfx": {
                    "asset_id": a1.id,
                    "name": a1.name,
                    "path": a1.path,
                    "license": a1.license,
                    "attribution": a1.attribution,
                    "score": 0.88,
                    "match_type": "lexical",
                    "duration": a1.duration,
                },
            },
            {
                "t": 9.1,
                "event": "bell",
                "confidence": 0.77,
                "source": "vlm",
                "description": "Notification chime",
                "gain_db": -8.0,
                "sfx": {
                    "asset_id": a2.id,
                    "name": a2.name,
                    "path": a2.path,
                    "license": a2.license,
                    "attribution": a2.attribution,
                    "score": 0.81,
                    "match_type": "lexical",
                    "duration": a2.duration,
                },
            },
        ],
    }
    p = tmp_path / "scene_narrative.json"
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def _http_request(
    url: str,
    *,
    method: str = "GET",
    json_body: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = dict(headers or {})
    data: bytes | None = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, {k.lower(): v for k, v in err.headers.items()}, err.read()


# ---------------------------------------------------------------------------
# 1. Highlight / Shorts Extraction unit tests
# ---------------------------------------------------------------------------

def test_scene_cut_and_highlight_clip_roundtrip():
    sc = SceneCut(t=12.3456, strength=0.9, label="hard_cut")
    assert SceneCut.from_dict(sc.to_dict()) == SceneCut(t=12.3456, strength=0.9, label="hard_cut")

    clip = HighlightClip(
        start=10.0,
        end=25.5,
        score=0.842,
        reasons=["high audio energy", "hook keywords: secret"],
        excerpt="Here is the secret hack!",
        cut_count=3,
        onset_density=2.1,
        audio_energy=0.35,
        keyword_hits=["secret", "hack"],
    )
    assert clip.duration == 15.5
    d = clip.to_dict()
    assert d["duration"] == 15.5
    restored = HighlightClip.from_dict(d)
    assert restored.start == 10.0
    assert restored.end == 25.5
    assert restored.score == 0.842
    assert restored.reasons == clip.reasons
    assert restored.excerpt == clip.excerpt


def test_score_highlights_finds_energetic_climax_on_real_wav(tmp_path: Path):
    wav = _make_highlight_wav(tmp_path / "show.wav", duration=30.0)
    cuts = [SceneCut(t=12.0), SceneCut(t=14.5), SceneCut(t=17.0), SceneCut(t=20.0)]
    tr = TranscriptResult(
        segments=[
            CaptionSegment(start=1.0, end=8.0, text="Setting up the tripod in the room."),
            CaptionSegment(
                start=12.0,
                end=19.8,
                text="Wait, here's the secret hack that makes this insane!",
            ),
            CaptionSegment(start=22.0, end=28.0, text="Thanks for watching the outro."),
        ],
        duration=30.0,
    )

    clips = score_highlights(
        wav_path=wav,
        cuts=cuts,
        transcript=tr,
        min_dur=6.0,
        max_dur=10.0,
        max_clips=3,
    )
    assert 1 <= len(clips) <= 3
    top = clips[0]
    # Top clip should strongly overlap the [12, 20] climax window.
    overlap = max(0.0, min(top.end, 20.0) - max(top.start, 12.0))
    assert overlap >= 5.0
    assert top.score > 0.6
    assert any("secret" in k or "insane" in k or "hack" in k for k in top.keyword_hits)
    assert "secret" in top.excerpt.lower() or "insane" in top.excerpt.lower()
    assert len(top.reasons) >= 2

    # Verify strict constraints: duration bounds, descending score, non-overlapping.
    for idx, c in enumerate(clips):
        assert 6.0 - 1e-3 <= c.duration <= 10.0 + 1e-3
        if idx > 0:
            assert clips[idx - 1].score >= c.score
    for i in range(len(clips)):
        for j in range(i + 1, len(clips)):
            a, b = clips[i], clips[j]
            assert a.end <= b.start + 1e-6 or b.end <= a.start + 1e-6


def test_score_highlights_accepts_float_cuts_and_min_gap():
    cuts = [5.0, 7.0, 9.0, 11.0, 28.0, 30.0, 32.0, 50.0, 52.0]
    clips = score_highlights(
        duration=60.0,
        cuts=cuts,
        min_dur=8.0,
        max_dur=15.0,
        max_clips=4,
        min_gap=2.0,
    )
    assert 1 <= len(clips) <= 4
    for i in range(len(clips)):
        for j in range(i + 1, len(clips)):
            a, b = clips[i], clips[j]
            assert a.end + 2.0 <= b.start + 1e-4 or b.end + 2.0 <= a.start + 1e-4


def test_score_highlights_edge_cases_and_validation():
    assert score_highlights(duration=5.0, min_dur=10.0, max_dur=20.0) == []
    assert score_highlights(duration=0.0, min_dur=5.0, max_dur=10.0) == []

    with pytest.raises(ValueError, match="min_dur"):
        score_highlights(duration=30.0, min_dur=0.0, max_dur=10.0)
    with pytest.raises(ValueError, match="max_dur"):
        score_highlights(duration=30.0, min_dur=20.0, max_dur=10.0)
    with pytest.raises(ValueError, match="max_clips"):
        score_highlights(duration=30.0, min_dur=5.0, max_dur=10.0, max_clips=0)
    with pytest.raises(ValueError, match="min_gap"):
        score_highlights(duration=30.0, min_dur=5.0, max_dur=10.0, min_gap=-1.0)


def test_build_highlight_extract_cmd_landscape_vertical_and_audio():
    clip = HighlightClip(start=12.5, end=27.5, score=0.9)

    cmd_land = build_highlight_extract_cmd("in.mp4", "out.mp4", clip, vertical=False)
    assert "-ss" in cmd_land and "12.5000" in cmd_land
    assert "-t" in cmd_land and "15.0000" in cmd_land
    assert "-vf" not in cmd_land
    assert cmd_land[-1] == "out.mp4"

    cmd_vert = build_highlight_extract_cmd("in.mp4", "out_short.mp4", clip, vertical=True)
    assert "-vf" in cmd_vert
    vf = cmd_vert[cmd_vert.index("-vf") + 1]
    assert "crop=" in vf and "9/16" in vf and "scale=1080:1920" in vf

    cmd_wav = build_highlight_extract_cmd("in.wav", "out.wav", (2.0, 6.0), vertical=True)
    assert "-vf" not in cmd_wav
    assert "-vn" in cmd_wav
    assert "pcm_s16le" in cmd_wav


def test_export_highlights_edl_and_context_loader(tmp_path: Path):
    clips = [
        HighlightClip(start=10.0, end=25.0, score=0.91, reasons=["high audio energy"], excerpt="Secret hack!"),
        HighlightClip(start=40.0, end=52.0, score=0.78, reasons=["fast pacing"], excerpt="Watch this!"),
    ]
    edl_text = export_highlights_edl(clips, "podcast.mp4", fps=30.0)
    assert "TITLE: FOLEY_FORGE_HIGHLIGHTS" in edl_text
    assert "FCM: NON-DROP FRAME" in edl_text
    assert "001  AX       B     C" in edl_text
    assert "002  AX       B     C" in edl_text
    assert "* FROM CLIP NAME: podcast.mp4" in edl_text
    assert "score=0.91" in edl_text
    assert "* EXCERPT: Secret hack!" in edl_text

    edl_file = write_highlights_edl(clips, "podcast.mp4", tmp_path / "reels.edl", fps=30.0)
    assert edl_file.exists()

    # Context loader: scene_narrative.json
    narr_path = _sample_timeline_json(tmp_path)
    tr, cuts, obs = load_highlights_context(narr_path)
    assert tr is None
    assert len(cuts) == 3
    assert len(obs) == 2

    # Context loader: SRT file
    srt = tmp_path / "subs.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:04,000\nThis is an insane trick!\n", encoding="utf-8")
    tr2, cuts2, obs2 = load_highlights_context(srt)
    assert tr2 is not None and len(tr2.segments) == 1
    assert cuts2 == [] and obs2 == []

    # Plan builder
    plan = build_highlight_plan("podcast.mp4", tmp_path / "clips", clips, 90.0, vertical=True)
    assert len(plan.commands) == 2
    assert all("_vertical" in f for f in plan.output_files)
    assert "9:16 vertical" in plan.summary()


@requires_ffmpeg
def test_run_highlight_extract_vertical_real_ffmpeg(sample_video: Path, tmp_path: Path):
    out_short = tmp_path / "short_9x16.mp4"
    clip = HighlightClip(start=0.5, end=2.0, score=0.95)
    ok = run_highlight_extract(
        sample_video,
        out_short,
        clip,
        vertical=True,
        target_width=360,
        target_height=640,
    )
    assert ok is True
    info = probe(str(out_short))
    assert info.width == 360
    assert info.height == 640
    assert 1.0 <= info.duration <= 2.2


# ---------------------------------------------------------------------------
# 2. Interactive Local Cue Review Web UI & HTTP server tests
# ---------------------------------------------------------------------------

@pytest.fixture
def review_server(tmp_path: Path):
    timeline_path = _sample_timeline_json(tmp_path)
    extra_sfx = tmp_path / "extra_sfx"
    extra_sfx.mkdir()
    _write_wav(extra_sfx / "custom_laser.wav", np.zeros(4000, dtype=np.float32), sr=16000)

    srv = create_review_server(
        timeline_path,
        host="127.0.0.1",
        port=0,
        sfx_dir=extra_sfx,
        export_dir=tmp_path / "exports",
        quiet=True,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv, tmp_path / "exports"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_review_static_assets_packaged_and_served(review_server):
    srv, _ = review_server
    assert (STATIC_DIR / "index.html").is_file()
    assert (STATIC_DIR / "styles.css").is_file()
    assert (STATIC_DIR / "app.js").is_file()

    status, headers, body = _http_request(f"{srv.url}/")
    assert status == 200
    assert "text/html" in headers["content-type"]
    assert b"foley-forge" in body
    assert b"/static/app.js" in body

    status_css, hdr_css, css = _http_request(f"{srv.url}/static/styles.css")
    assert status_css == 200
    assert "text/css" in hdr_css["content-type"]
    assert b"--bg:" in css

    status_js, hdr_js, js = _http_request(f"{srv.url}/static/app.js")
    assert status_js == 200
    assert "javascript" in hdr_js["content-type"]
    assert b"/api/timeline" in js

    # Traversal attempts must be rejected
    bad_status, _, _ = _http_request(f"{srv.url}/static/..%2F..%2Fpyproject.toml")
    assert bad_status in (400, 403, 404)


def test_review_api_timeline_and_sfx_streaming(review_server):
    srv, _ = review_server

    status, headers, body = _http_request(f"{srv.url}/api/timeline")
    assert status == 200
    assert "application/json" in headers["content-type"]
    data = json.loads(body.decode("utf-8"))
    assert data["fps"] == 30.0
    assert data["duration"] == 15.0
    assert len(data["cues"]) == 3
    assert len(data["scenes"]) == 2
    assert data["stats"]["accepted"] == 3
    catalog_ids = {item["id"] for item in data["sfx_catalog"]}
    assert "custom_laser" in catalog_ids
    assert "whoosh_soft" in catalog_ids

    # Stream bundled starter SFX WAV
    s_wav, h_wav, wav_bytes = _http_request(f"{srv.url}/api/sfx/whoosh_soft")
    assert s_wav == 200
    assert h_wav["content-type"] == "audio/wav"
    assert h_wav.get("accept-ranges") == "bytes"
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"

    # Stream extra SFX dir WAV with HTTP Range header (206 Partial Content)
    s_part, h_part, part_bytes = _http_request(
        f"{srv.url}/api/sfx/custom_laser",
        headers={"Range": "bytes=0-43"},
    )
    assert s_part == 206
    assert len(part_bytes) == 44
    assert h_part["content-range"].startswith("bytes 0-43/")

    # Unknown asset and traversal rejected
    s_404, _, _ = _http_request(f"{srv.url}/api/sfx/does_not_exist")
    assert s_404 == 404
    s_trav, _, _ = _http_request(f"{srv.url}/api/sfx/..%2Fpyproject.toml")
    assert s_trav == 404


def test_review_api_cue_edits_and_export(review_server):
    srv, export_dir = review_server

    # Reject cue 1
    st, _, body = _http_request(
        f"{srv.url}/api/cues/1",
        method="POST",
        json_body={"status": "rejected"},
    )
    assert st == 200
    res = json.loads(body.decode("utf-8"))
    assert res["cue"]["status"] == "rejected"
    assert res["stats"]["accepted"] == 2
    assert res["stats"]["rejected"] == 1

    # Swap SFX, adjust time & gain_db on cue 0
    st0, _, body0 = _http_request(
        f"{srv.url}/api/cues/0",
        method="POST",
        json_body={"sfx_id": "custom_laser", "t": 2.25, "gain_db": -3.5, "action": "accept"},
    )
    assert st0 == 200
    res0 = json.loads(body0.decode("utf-8"))
    assert res0["cue"]["sfx"]["asset_id"] == "custom_laser"
    assert res0["cue"]["t"] == 2.25
    assert res0["cue"]["gain_db"] == -3.5
    assert res0["cue"]["status"] == "accepted"

    # Validation errors on /api/cues/<index>
    st_oob, _, _ = _http_request(f"{srv.url}/api/cues/99", method="POST", json_body={"status": "accepted"})
    assert st_oob == 404
    st_bad, _, _ = _http_request(f"{srv.url}/api/cues/0", method="POST", json_body={"t": -1.0})
    assert st_bad == 400
    st_bad_sfx, _, _ = _http_request(f"{srv.url}/api/cues/0", method="POST", json_body={"sfx_id": "nope"})
    assert st_bad_sfx == 400

    # Export accepted cues to FCPXML, FCP7 XML, and EDL
    for fmt in ("fcpxml", "fcp7xml", "edl"):
        st_exp, _, exp_body = _http_request(
            f"{srv.url}/api/export",
            method="POST",
            json_body={"format": fmt, "write": True},
        )
        assert st_exp == 200
        exp = json.loads(exp_body.decode("utf-8"))
        assert exp["success"] is True
        assert exp["format"] == fmt
        assert exp["cue_count"] == 2  # cue 1 was rejected!
        written = Path(exp["written_path"])
        assert written.exists()
        assert written.parent == export_dir
        assert "custom laser" in exp["content"].lower() or "custom_laser" in exp["content"].lower()

        if fmt in ("fcpxml", "fcp7xml"):
            root = ET.fromstring(exp["content"])
            assert root.tag in ("fcpxml", "xmeml")
        else:
            assert "TITLE:" in exp["content"]
            assert "002" in exp["content"]
            assert "003" not in exp["content"]

    # Invalid export format
    st_inv, _, _ = _http_request(
        f"{srv.url}/api/export",
        method="POST",
        json_body={"format": "unknown_fmt"},
    )
    assert st_inv == 400


def test_review_session_unit_defaults():
    session = ReviewSession({"cues": [{"t": 1.0, "event": "hit", "sfx": None}]})
    payload = session.get_timeline_payload()
    assert payload["cues"][0]["status"] == "pending"
    assert payload["stats"]["pending"] == 1
    assert payload["duration"] > 0


def test_review_export_path_confinement_and_non_wav_assets(tmp_path: Path):
    import http.client

    timeline_path = _sample_timeline_json(tmp_path)
    extra_sfx = tmp_path / "extra_sfx"
    extra_sfx.mkdir()
    _write_wav(extra_sfx / "good.wav", np.zeros(1600, dtype=np.float32), sr=16000)
    # Non-WAV catalog assets (fake bytes) must not crash _wav_duration or catalog load.
    mp3_path = extra_sfx / "ambient_whoosh.mp3"
    mp3_path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00fake-mp3-data")
    flac_path = extra_sfx / "metal_hit.flac"
    flac_path.write_bytes(b"fLaC\x00\x00\x00\x22fake-flac-data")

    # Add a cue referencing a non-WAV asset without explicit duration.
    tl_data = json.loads(timeline_path.read_text(encoding="utf-8"))
    tl_data["cues"].append(
        {
            "t": 11.0,
            "event": "ambient",
            "confidence": 0.9,
            "source": "vlm",
            "gain_db": -6.0,
            "status": "accepted",
            "sfx": {
                "asset_id": "ambient_whoosh",
                "name": "Ambient Whoosh",
                "path": str(mp3_path),
                "license": "CC0-1.0",
                "score": 0.9,
                "match_type": "lexical",
            },
        }
    )
    timeline_path.write_text(json.dumps(tl_data, indent=2), encoding="utf-8")

    export_dir = tmp_path / "exports"
    outside_target = tmp_path / "outside_escape.edl"

    srv = create_review_server(
        timeline_path,
        host="127.0.0.1",
        port=0,
        sfx_dir=extra_sfx,
        export_dir=export_dir,
        quiet=True,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # Catalog loaded .mp3 and .flac safely with duration 0.0 and serves audio bytes.
        st_tl, _, tl_body = _http_request(f"{srv.url}/api/timeline")
        assert st_tl == 200
        tl_payload = json.loads(tl_body.decode("utf-8"))
        by_id = {a["id"]: a for a in tl_payload["sfx_catalog"]}
        assert by_id["ambient_whoosh"]["duration"] == 0.0
        assert by_id["metal_hit"]["duration"] == 0.0

        st_mp3, hdr_mp3, mp3_bytes = _http_request(f"{srv.url}/api/sfx/ambient_whoosh")
        assert st_mp3 == 200
        assert "audio/" in hdr_mp3["content-type"]
        assert mp3_bytes.startswith(b"ID3")

        # Allowed relative path inside export_dir works.
        st_ok, _, ok_body = _http_request(
            f"{srv.url}/api/export",
            method="POST",
            json_body={"format": "edl", "out_path": "nested/custom.edl", "write": True},
        )
        assert st_ok == 200
        ok_res = json.loads(ok_body.decode("utf-8"))
        assert Path(ok_res["written_path"]).resolve() == (export_dir / "nested" / "custom.edl").resolve()
        assert Path(ok_res["written_path"]).is_file()

        # Allowed absolute path strictly inside export_dir works.
        inside_abs = export_dir / "inside_abs.edl"
        st_abs_ok, _, _ = _http_request(
            f"{srv.url}/api/export",
            method="POST",
            json_body={"format": "edl", "out_path": str(inside_abs), "write": True},
        )
        assert st_abs_ok == 200
        assert inside_abs.is_file()

        # Traversal & outside paths MUST be rejected with HTTP 400 (and never written).
        for bad_path in (
            "../outside_escape.edl",
            "nested/../../outside_escape.edl",
            str(outside_target),
            "/etc/passwd",
            ".",
            "",
            "   ",
        ):
            st_bad, _, _ = _http_request(
                f"{srv.url}/api/export",
                method="POST",
                json_body={"format": "edl", "out_path": bad_path, "write": True},
            )
            assert st_bad == 400, f"expected 400 for {bad_path!r}, got {st_bad}"
        assert not outside_target.exists()

        # Even with write=False, traversal out_path is rejected.
        st_bad_nowrite, _, _ = _http_request(
            f"{srv.url}/api/export",
            method="POST",
            json_body={"format": "edl", "out_path": "../outside_escape.edl", "write": False},
        )
        assert st_bad_nowrite == 400

        # Direct Python ReviewSession.export_timeline confinement also raises ValueError.
        with pytest.raises(ValueError):
            srv.session.export_timeline("edl", out_path=outside_target)
        with pytest.raises(ValueError):
            srv.session.export_timeline("edl", out_path="../escape.edl")

        # Origin & Host validation on POST endpoints.
        host_ip, port = srv.server_address[:2]

        # Valid same-origin Origin matching Host -> 200.
        st_same, _, _ = _http_request(
            f"{srv.url}/api/cues/accept-auto",
            method="POST",
            json_body={},
            headers={"Origin": f"http://{host_ip}:{port}"},
        )
        assert st_same == 200

        # Valid localhost Host + matching Origin -> 200.
        conn = http.client.HTTPConnection(host_ip, port, timeout=5.0)
        conn.request(
            "POST",
            "/api/cues/accept-auto",
            body=b"{}",
            headers={
                "Host": f"localhost:{port}",
                "Origin": f"http://localhost:{port}",
                "Content-Type": "application/json",
            },
        )
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 200
        conn.close()

        # Cross-origin / untrusted Origin / null Origin / Sec-Fetch-Site -> 403.
        for bad_hdrs in (
            {"Origin": "https://evil.example"},
            {"Origin": "null"},
            {"Origin": f"http://{host_ip}:{port + 1}"},
            {"Origin": f"http://localhost:{port}"},  # mismatches 127.0.0.1 Host
            {"Referer": "https://evil.example/csrf.html"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            for endpoint in ("/api/export", "/api/cues/0", "/api/cues/accept-auto"):
                st_csrf, _, _ = _http_request(
                    f"{srv.url}{endpoint}",
                    method="POST",
                    json_body={},
                    headers=bad_hdrs,
                )
                assert st_csrf == 403, f"expected 403 for {endpoint} {bad_hdrs}, got {st_csrf}"

        # DNS rebinding / bad Host header -> 403.
        for bad_host in ("evil.example", f"evil.example:{port}", f"{host_ip}:{port + 1}"):
            conn = http.client.HTTPConnection(host_ip, port, timeout=5.0)
            conn.request(
                "POST",
                "/api/export",
                body=b'{"format":"edl"}',
                headers={"Host": bad_host, "Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 403, f"expected 403 for Host {bad_host!r}, got {resp.status}"
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 3. Typer CLI tests (`highlights` & `review`)
# ---------------------------------------------------------------------------

def test_cli_highlights_dry_run_json_offline():
    res = runner.invoke(
        app,
        [
            "highlights",
            "nonexistent_podcast.mp4",
            "--min-dur", "15",
            "--max-dur", "45",
            "--max-clips", "3",
            "--vertical",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["executed"] is False
    assert payload["placeholder"] is True
    plan = payload["plan"]
    assert plan["vertical"] is True
    assert 1 <= len(plan["clips"]) <= 3
    assert len(plan["commands"]) == len(plan["clips"])
    assert any("scale=1080:1920" in " ".join(cmd) for cmd in plan["commands"])


def test_cli_highlights_real_wav_dry_run_and_validation(tmp_path: Path):
    wav = _make_highlight_wav(tmp_path / "talk.wav", duration=20.0)
    res = runner.invoke(
        app,
        [
            "highlights",
            str(wav),
            "--min-dur", "4",
            "--max-dur", "8",
            "--max-clips", "2",
            "--dry-run",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["placeholder"] is False
    assert 1 <= len(payload["plan"]["clips"]) <= 2

    bad = runner.invoke(app, ["highlights", str(wav), "--min-dur", "20", "--max-dur", "10", "--dry-run"])
    assert bad.exit_code == 2

    missing = runner.invoke(app, ["highlights", str(tmp_path / "missing.mp4")])
    assert missing.exit_code == 2


@requires_ffmpeg
def test_cli_highlights_real_extract_and_edl(tmp_path: Path):
    wav = _make_highlight_wav(tmp_path / "episode.wav", duration=16.0)
    out_dir = tmp_path / "out_highlights"
    edl_path = tmp_path / "reel.edl"
    res = runner.invoke(
        app,
        [
            "highlights",
            str(wav),
            "-o", str(out_dir),
            "--min-dur", "4",
            "--max-dur", "6",
            "--max-clips", "1",
            "--edl", str(edl_path),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["executed"] is True
    assert edl_path.exists()
    out_files = payload["plan"]["output_files"]
    assert len(out_files) == 1
    assert Path(out_files[0]).exists()
    assert Path(out_files[0]).stat().st_size > 44


def test_cli_review_wiring_and_validation(tmp_path: Path):
    timeline_path = _sample_timeline_json(tmp_path)

    with patch("foley_forge.review.server.serve_review") as mock_serve:
        res = runner.invoke(
            app,
            [
                "review",
                str(timeline_path),
                "--port", "8899",
                "--no-browser",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "127.0.0.1:8899" in res.output
        mock_serve.assert_called_once()
        _, kwargs = mock_serve.call_args
        assert kwargs["port"] == 8899
        assert kwargs["open_browser"] is False

    bad = runner.invoke(
        app,
        [
            "review",
            str(timeline_path),
            "--sfx-dir", str(tmp_path / "does_not_exist"),
            "--no-browser",
        ],
    )
    assert bad.exit_code == 2
