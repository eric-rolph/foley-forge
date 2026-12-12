"""Tests for Feature A: confidence-thresholded auto vs. review cue routing.

Covers:
- Cue routing score & boundary classification (`auto` vs `needs_review`)
- Pipeline routing + `review_mode` ("auto" vs "review") timeline export gating
- Timeline JSON & Markdown narrative serialization
- Config TOML `[review]` loading
- ReviewSession backward compatibility with legacy JSONs lacking `review_status`
- Review HTTP server endpoints (`/api/timeline`, `/api/cues/accept-auto`, `/api/export`)
- Review Web UI static assets (badges, routing filter toggle, Accept All Auto)
- CLI options on `analyze` and `review`
"""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.request
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from typer.testing import CliRunner

from foley_forge.cli import app
from foley_forge.config import Config
from foley_forge.ingest import VideoInfo
from foley_forge.models import (
    AnalysisResult,
    Cue,
    SFXMatch,
    classify_cue_dict_review_status,
    classify_cue_review_status,
    cue_routing_confidence,
)
from foley_forge.narrative import write_narrative
from foley_forge.pipeline import build_timeline, route_cues, run
from foley_forge.review import STATIC_DIR, ReviewSession, create_review_server
from foley_forge.sfx import SFXLibrary

HAS_FFMPEG = shutil.which("ffmpeg") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")
runner = CliRunner()


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict | None = None,
) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _make_sfx(asset_id: str = "impact_hit", score: float = 0.9, match_type: str = "lexical") -> SFXMatch:
    lib = SFXLibrary.bundled()
    asset = next((a for a in lib.assets if a.id == asset_id), lib.assets[0])
    return SFXMatch(
        asset_id=asset.id,
        name=asset.name,
        path=asset.path,
        license=asset.license,
        attribution=asset.attribution,
        score=score,
        match_type=match_type,
        duration=asset.duration,
    )


def _write_mixed_timeline_json(tmp_path: Path, *, legacy: bool = False) -> Path:
    """Create a timeline JSON with both high-confidence and low-confidence cues."""
    lib = SFXLibrary.bundled()
    a0, a1, a2 = lib.assets[0], lib.assets[1], lib.assets[2]

    cues = [
        {
            "t": 1.0,
            "event": "whoosh",
            "confidence": 0.90,
            "source": "cut",
            "description": "Fast pan",
            "gain_db": -6.0,
            "sfx": {
                "asset_id": a0.id,
                "name": a0.name,
                "path": a0.path,
                "license": a0.license,
                "attribution": a0.attribution,
                "score": 0.95,
                "match_type": "lexical",
                "duration": a0.duration,
            },
        },
        {
            "t": 3.5,
            "event": "impact",
            "confidence": 0.62,
            "source": "vlm",
            "description": "Uncertain motion",
            "gain_db": -6.0,
            "sfx": {
                "asset_id": a1.id,
                "name": a1.name,
                "path": a1.path,
                "license": a1.license,
                "attribution": a1.attribution,
                "score": 0.75,
                "match_type": "lexical",
                "duration": a1.duration,
            },
        },
        {
            "t": 6.0,
            "event": "door_slam",
            "confidence": 0.85,
            "source": "vlm+onset",
            "description": "Strong slam with weak fallback SFX",
            "gain_db": -6.0,
            "sfx": {
                "asset_id": a2.id,
                "name": a2.name,
                "path": a2.path,
                "license": a2.license,
                "attribution": a2.attribution,
                "score": 0.40,
                "match_type": "fallback",
                "duration": a2.duration,
            },
        },
    ]

    payload: dict = {
        "video_path": str(tmp_path / "clip.mp4"),
        "fps": 30.0,
        "duration": 10.0,
        "resolution": [1920, 1080],
        "backend": "mock",
        "cuts": [1.0],
        "beats": [],
        "onsets": [1.0, 6.0],
        "observations": [],
        "cues": cues,
    }
    if not legacy:
        payload["review_mode"] = "review"
        payload["auto_threshold"] = 0.75
        cues[0]["review_status"] = "auto"
        cues[1]["review_status"] = "needs_review"
        cues[2]["review_status"] = "needs_review"

    p = tmp_path / ("legacy_narrative.json" if legacy else "scene_narrative.json")
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# 1. Classification & boundary tests
# ---------------------------------------------------------------------------

def test_classify_cue_review_status_boundaries():
    # Exact boundary: min(0.75, 0.75) == 0.75 -> "auto"
    at_boundary = Cue(t=1.0, event="impact", confidence=0.75, source="vlm", sfx=_make_sfx(score=0.75))
    assert classify_cue_review_status(at_boundary, auto_threshold=0.75) == "auto"

    # Just below boundary on detection confidence -> "needs_review"
    low_det = Cue(t=1.0, event="impact", confidence=0.749, source="vlm", sfx=_make_sfx(score=1.0))
    assert classify_cue_review_status(low_det, auto_threshold=0.75) == "needs_review"

    # High detection confidence but weak/fallback SFX score -> "needs_review"
    low_sfx = Cue(
        t=1.0,
        event="mystery",
        confidence=0.95,
        source="vlm",
        sfx=_make_sfx(score=0.50, match_type="fallback"),
    )
    assert classify_cue_review_status(low_sfx, auto_threshold=0.75) == "needs_review"

    # Unmatched cue (sfx=None) is ALWAYS needs_review even at threshold 0.0
    unmatched = Cue(t=1.0, event="impact", confidence=1.0, source="vlm", sfx=None)
    assert cue_routing_confidence(1.0, None, has_sfx=False) == 0.0
    assert classify_cue_review_status(unmatched, auto_threshold=0.0) == "needs_review"

    # Threshold 1.0 requires perfect 1.0 detection and 1.0 match
    perfect = Cue(t=1.0, event="whoosh", confidence=1.0, source="vlm", sfx=_make_sfx(score=1.0))
    assert classify_cue_review_status(perfect, auto_threshold=1.0) == "auto"
    assert classify_cue_review_status(at_boundary, auto_threshold=1.0) == "needs_review"

    # Validation
    with pytest.raises(ValueError, match="auto_threshold"):
        classify_cue_review_status(at_boundary, auto_threshold=-0.1)
    with pytest.raises(ValueError, match="auto_threshold"):
        classify_cue_review_status(at_boundary, auto_threshold=1.05)
    with pytest.raises(ValueError, match="auto_threshold"):
        classify_cue_review_status(at_boundary, auto_threshold=float("nan"))
    with pytest.raises(ValueError, match="auto_threshold"):
        classify_cue_review_status(at_boundary, auto_threshold=float("inf"))


def test_cue_routing_confidence_rejects_non_finite_values():
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert cue_routing_confidence(bad, 0.9, has_sfx=True) == 0.0
        assert cue_routing_confidence(0.9, bad, has_sfx=True) == 0.0
        assert cue_routing_confidence(bad, None, has_sfx=True) == 0.0
        cue = Cue(t=1.0, event="impact", confidence=bad, source="vlm", sfx=_make_sfx(score=0.95))
        assert classify_cue_review_status(cue, auto_threshold=0.5) == "needs_review"
        status, score = classify_cue_dict_review_status(cue.to_dict(), auto_threshold=0.5)
        assert status == "needs_review"
        assert score == 0.0


def test_classify_cue_dict_matches_cue_dataclass():
    cue = Cue(t=2.0, event="whoosh", confidence=0.82, source="cut", sfx=_make_sfx(score=0.78))
    status_obj = classify_cue_review_status(cue, 0.75)
    status_dict, score = classify_cue_dict_review_status(cue.to_dict(), 0.75)
    assert status_dict == status_obj == "auto"
    assert score == 0.78


# ---------------------------------------------------------------------------
# 2. Pipeline routing, timeline gating, narrative, and config
# ---------------------------------------------------------------------------

def test_route_cues_and_build_timeline_modes():
    info = VideoInfo(path="demo.mp4", fps=30.0, duration=10.0, width=1920, height=1080, has_audio=True)
    cues = [
        Cue(t=1.0, event="whoosh", confidence=0.90, source="cut", sfx=_make_sfx("whoosh_soft", score=0.95)),
        Cue(t=3.0, event="impact", confidence=0.60, source="vlm", sfx=_make_sfx("impact_hit", score=0.80)),
        Cue(t=5.0, event="bell", confidence=0.85, source="vlm", sfx=_make_sfx("bell_ding", score=0.40, match_type="fallback")),
    ]

    # Mode "auto": annotates review_status, places all 3 matched cues on timeline
    cfg_auto = Config(review_mode="auto", auto_threshold=0.75, include_source_video=False)
    route_cues(cues, cfg_auto)
    assert [c.review_status for c in cues] == ["auto", "needs_review", "needs_review"]
    tl_auto = build_timeline(info, cues, cfg_auto)
    assert len(tl_auto.audio_clips) == 3

    # Mode "review": places ONLY "auto" cues on timeline; holds back needs_review cues
    cfg_review = Config(review_mode="review", auto_threshold=0.75, include_source_video=False)
    route_cues(cues, cfg_review)
    tl_review = build_timeline(info, cues, cfg_review)
    assert len(tl_review.audio_clips) == 1
    assert tl_review.audio_clips[0].start == 1.0

    # Lowering threshold to 0.55 promotes cue 1 (0.60 >= 0.55) to "auto"
    cfg_relaxed = Config(review_mode="review", auto_threshold=0.55, include_source_video=False)
    route_cues(cues, cfg_relaxed)
    assert [c.review_status for c in cues] == ["auto", "auto", "needs_review"]
    tl_relaxed = build_timeline(info, cues, cfg_relaxed)
    assert len(tl_relaxed.audio_clips) == 2

    # Invalid review_mode rejected
    with pytest.raises(ValueError, match="review_mode"):
        route_cues(cues, Config(review_mode="bogus"))


def test_narrative_writes_routing_metadata_json_and_md(tmp_path: Path):
    cues = [
        Cue(t=1.0, event="whoosh", confidence=0.9, source="cut", sfx=_make_sfx(score=0.9), review_status="auto"),
        Cue(t=2.5, event="impact", confidence=0.5, source="vlm", sfx=_make_sfx(score=0.5), review_status="needs_review"),
    ]
    res = AnalysisResult(
        video_path="clip.mp4",
        fps=30.0,
        duration=5.0,
        width=1280,
        height=720,
        backend="mock",
        cues=cues,
        auto_threshold=0.80,
        review_mode="review",
    )
    paths = write_narrative(res, tmp_path)
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert data["review_mode"] == "review"
    assert data["auto_threshold"] == 0.80
    assert [c["review_status"] for c in data["cues"]] == ["auto", "needs_review"]

    md = paths["markdown"].read_text(encoding="utf-8")
    assert "| Review |" in md
    assert "needs_review" in md
    assert "auto=1, needs_review=1" in md


def test_config_loads_review_and_clap_sections(tmp_path: Path):
    cfg_file = tmp_path / "foley.toml"
    cfg_file.write_text(
        "[match]\n"
        "use_clap = true\n"
        'clap_model = "custom/clap-test"\n'
        "[review]\n"
        'mode = "review"\n'
        "auto_threshold = 0.82\n",
        encoding="utf-8",
    )
    cfg = Config.load(cfg_file)
    assert cfg.use_clap is True
    assert cfg.clap_model == "custom/clap-test"
    assert cfg.review_mode == "review"
    assert cfg.auto_threshold == pytest.approx(0.82)

    # Mode normalization (whitespace + case)
    norm_file = tmp_path / "norm.toml"
    norm_file.write_text('[review]\nmode = "  ReViEw  "\nauto_threshold = 0.6\n', encoding="utf-8")
    assert Config.load(norm_file).review_mode == "review"

    # Invalid TOML review settings raise ValueError
    for bad_toml in (
        '[review]\nmode = "bogus"\n',
        "[review]\nauto_threshold = 1.5\n",
        "[review]\nauto_threshold = -0.1\n",
        "[review]\nauto_threshold = nan\n",
        "[review]\nauto_threshold = inf\n",
        "[review]\nauto_threshold = true\n",
        '[review]\nauto_threshold = "high"\n',
    ):
        bad_file = tmp_path / "bad.toml"
        bad_file.write_text(bad_toml, encoding="utf-8")
        with pytest.raises(ValueError):
            Config.load(bad_file)


# ---------------------------------------------------------------------------
# 3. ReviewSession backward compatibility & HTTP API / UI tests
# ---------------------------------------------------------------------------

def test_review_session_backward_compatibility_legacy_json(tmp_path: Path):
    legacy_path = _write_mixed_timeline_json(tmp_path, legacy=True)
    session = ReviewSession.from_file(legacy_path)
    payload = session.get_timeline_payload()

    # Legacy JSONs without review_status still compute review_status badges/stats
    assert [c["review_status"] for c in payload["cues"]] == ["auto", "needs_review", "needs_review"]
    assert payload["stats"]["auto"] == 1
    assert payload["stats"]["needs_review"] == 2
    # And preserve legacy default status="accepted" for matched cues
    assert [c["status"] for c in payload["cues"]] == ["accepted", "accepted", "accepted"]

    # When auto_threshold is explicitly supplied, below-threshold cues start as "pending"
    strict_session = ReviewSession.from_file(legacy_path, auto_threshold=0.75)
    strict_payload = strict_session.get_timeline_payload()
    assert [c["status"] for c in strict_payload["cues"]] == ["accepted", "pending", "pending"]
    assert strict_payload["stats"]["accepted"] == 1
    assert strict_payload["stats"]["pending"] == 2


def test_review_server_accept_all_auto_and_export(tmp_path: Path):
    timeline_path = _write_mixed_timeline_json(tmp_path, legacy=False)
    # Also write a tiny WAV to keep all paths realistic
    wav = tmp_path / "dummy.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(1600, dtype="<i2").tobytes())

    srv = create_review_server(
        timeline_path,
        host="127.0.0.1",
        port=0,
        export_dir=tmp_path / "exports",
        quiet=True,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # Initial timeline state: 1 auto (accepted), 2 needs_review (pending)
        st, data = _http_json(f"{srv.url}/api/timeline")
        assert st == 200
        assert data["auto_threshold"] == 0.75
        assert data["review_mode"] == "review"
        assert data["stats"]["auto"] == 1
        assert data["stats"]["needs_review"] == 2
        assert data["stats"]["accepted"] == 1
        assert data["stats"]["pending"] == 2
        assert [c["review_status"] for c in data["cues"]] == ["auto", "needs_review", "needs_review"]

        # Reset cue 0 to pending and test one-click POST /api/cues/accept-auto
        st_pend, _ = _http_json(f"{srv.url}/api/cues/0", method="POST", body={"status": "pending"})
        assert st_pend == 200

        st_acc, acc_data = _http_json(f"{srv.url}/api/cues/accept-auto", method="POST", body={})
        assert st_acc == 200
        assert acc_data["updated_count"] == 1
        assert acc_data["cues"][0]["status"] == "accepted"
        # Needs-review cues MUST remain pending!
        assert acc_data["cues"][1]["status"] == "pending"
        assert acc_data["cues"][2]["status"] == "pending"
        assert acc_data["stats"]["accepted"] == 1
        assert acc_data["stats"]["pending"] == 2

        # Calling accept-auto again is idempotent (updated_count == 0)
        st_acc2, acc_data2 = _http_json(f"{srv.url}/api/cues/accept-auto", method="POST", body={})
        assert st_acc2 == 200
        assert acc_data2["updated_count"] == 0

        # Explicitly rejecting an auto cue MUST NOT be overwritten by accept-auto
        st_rej, _ = _http_json(f"{srv.url}/api/cues/0", method="POST", body={"status": "rejected"})
        assert st_rej == 200
        st_acc3, acc_data3 = _http_json(f"{srv.url}/api/cues/accept-auto", method="POST", body={})
        assert st_acc3 == 200
        assert acc_data3["updated_count"] == 0
        assert acc_data3["cues"][0]["status"] == "rejected"

        # Accept cue 0 again and verify export includes only accepted cues
        st_reacc, _ = _http_json(f"{srv.url}/api/cues/0", method="POST", body={"status": "accepted"})
        assert st_reacc == 200
        st_exp, exp = _http_json(
            f"{srv.url}/api/export",
            method="POST",
            body={"format": "edl", "write": True},
        )
        assert st_exp == 200
        assert exp["cue_count"] == 1
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_accept_all_auto_accepts_pending_and_preserves_rejected():
    lib = SFXLibrary.bundled()
    a0, a1, a2 = lib.assets[0], lib.assets[1], lib.assets[2]
    data = {
        "fps": 30.0,
        "duration": 10.0,
        "auto_threshold": 0.75,
        "cues": [
            {
                "t": 1.0,
                "event": "whoosh",
                "confidence": 0.9,
                "review_status": "auto",
                "status": "pending",
                "sfx": {"asset_id": a0.id, "name": a0.name, "path": a0.path, "score": 0.9, "duration": a0.duration},
            },
            {
                "t": 2.0,
                "event": "impact",
                "confidence": 0.95,
                "review_status": "auto",
                "status": "rejected",
                "sfx": {"asset_id": a1.id, "name": a1.name, "path": a1.path, "score": 0.95, "duration": a1.duration},
            },
            {
                "t": 3.0,
                "event": "bell",
                "confidence": 0.5,
                "review_status": "needs_review",
                "status": "pending",
                "sfx": {"asset_id": a2.id, "name": a2.name, "path": a2.path, "score": 0.5, "duration": a2.duration},
            },
        ],
    }
    session = ReviewSession(data)
    res = session.accept_all_auto()
    assert res["updated_count"] == 1
    assert res["cues"][0]["status"] == "accepted"
    assert res["cues"][1]["status"] == "rejected"
    assert res["cues"][2]["status"] == "pending"
    assert res["stats"]["accepted"] == 1
    assert res["stats"]["rejected"] == 1
    assert res["stats"]["pending"] == 1


def test_review_session_update_cue_recomputes_review_status(tmp_path: Path):
    timeline_path = _write_mixed_timeline_json(tmp_path, legacy=False)
    session = ReviewSession.from_file(timeline_path)
    lib = SFXLibrary.bundled()
    replacement_id = lib.assets[0].id

    # Cue 0 starts as "auto" (routing_score 0.90). Clearing SFX must flip it to "needs_review" (0.0).
    cleared = session.update_cue(0, {"sfx_id": None})
    assert cleared["cue"]["sfx"] is None
    assert cleared["cue"]["review_status"] == "needs_review"
    assert cleared["cue"]["routing_score"] == 0.0
    assert cleared["stats"]["auto"] == 0
    assert cleared["stats"]["needs_review"] == 3

    # Cue 2 has confidence=0.85 and fallback SFX score=0.40 ("needs_review").
    # Swapping to a catalog SFX (score=1.0) must flip it to "auto" (routing_score 0.85).
    swapped = session.update_cue(2, {"sfx_id": replacement_id})
    assert swapped["cue"]["review_status"] == "auto"
    assert swapped["cue"]["routing_score"] == pytest.approx(0.85)
    assert swapped["stats"]["auto"] == 1
    assert swapped["stats"]["needs_review"] == 2

    # Cue 1 has confidence=0.62 (< 0.75). Swapping SFX raises score to 1.0,
    # but min(0.62, 1.0) == 0.62 keeps review_status == "needs_review".
    swapped_low = session.update_cue(1, {"sfx_id": replacement_id})
    assert swapped_low["cue"]["review_status"] == "needs_review"
    assert swapped_low["cue"]["routing_score"] == pytest.approx(0.62)


def test_review_session_validates_auto_threshold_and_update_cue_non_finite():
    base = {
        "fps": 30.0,
        "duration": 10.0,
        "cues": [
            {"t": 1.0, "event": "whoosh", "confidence": 0.9, "gain_db": -6.0, "sfx": None},
        ],
    }

    # Explicit null auto_threshold in JSON falls back to DEFAULT_AUTO_THRESHOLD (0.75)
    session = ReviewSession({**base, "auto_threshold": None})
    assert session.auto_threshold == pytest.approx(0.75)

    # Non-finite or out-of-range auto_threshold in JSON or argument raises ValueError
    for bad in (float("nan"), float("inf"), float("-inf"), -0.1, 1.5, True, "bad"):
        with pytest.raises(ValueError, match="auto_threshold"):
            ReviewSession({**base, "auto_threshold": bad})
        with pytest.raises(ValueError, match="auto_threshold"):
            ReviewSession(base, auto_threshold=bad)  # type: ignore[arg-type]

    # Non-finite t or gain_db in update_cue raises ValueError
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Cue time"):
            session.update_cue(0, {"t": bad})
        with pytest.raises(ValueError, match="gain_db"):
            session.update_cue(0, {"gain_db": bad})


def test_review_ui_static_contains_routing_controls():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    assert 'id="routing-filter-group"' in html
    assert 'data-routing="needs_review"' in html
    assert 'data-routing="auto"' in html
    assert 'id="btn-accept-auto"' in html
    assert "Accept All Auto" in html
    assert 'id="insp-routing"' in html

    assert "/api/cues/accept-auto" in js
    assert "routingFilter" in js
    assert "routing-auto" in js
    assert "routing-review" in js
    # Regression guard for stored XSS: scene descriptions must be inserted as text nodes, never innerHTML
    assert "sc.description" in js
    assert "createTextNode(sc.description" in js
    for line in js.splitlines():
        if "sc.description" in line:
            assert "innerHTML" not in line

    assert ".routing-badge.routing-auto" in css
    assert ".routing-badge.routing-review" in css


# ---------------------------------------------------------------------------
# 4. CLI & E2E tests
# ---------------------------------------------------------------------------

def test_cli_review_and_analyze_routing_validation(tmp_path: Path):
    timeline_path = _write_mixed_timeline_json(tmp_path, legacy=False)

    with patch("foley_forge.review.server.serve_review") as mock_serve:
        res = runner.invoke(
            app,
            ["review", str(timeline_path), "--auto-threshold", "0.82", "--no-browser"],
        )
        assert res.exit_code == 0, res.output
        _, kwargs = mock_serve.call_args
        assert kwargs["auto_threshold"] == pytest.approx(0.82)

    bad_rev = runner.invoke(
        app,
        ["review", str(timeline_path), "--auto-threshold", "1.5", "--no-browser"],
    )
    assert bad_rev.exit_code == 2

    dummy_vid = tmp_path / "clip.mp4"
    dummy_vid.write_bytes(b"")
    bad_mode = runner.invoke(app, ["analyze", str(dummy_vid), "--review-mode", "invalid"])
    assert bad_mode.exit_code == 2

    bad_thresh = runner.invoke(app, ["analyze", str(dummy_vid), "--auto-threshold", "-0.2"])
    assert bad_thresh.exit_code == 2

    bad_nan_analyze = runner.invoke(app, ["analyze", str(dummy_vid), "--auto-threshold", "nan"])
    assert bad_nan_analyze.exit_code == 2

    bad_nan_review = runner.invoke(
        app,
        ["review", str(timeline_path), "--auto-threshold", "nan", "--no-browser"],
    )
    assert bad_nan_review.exit_code == 2

    bad_cfg = tmp_path / "bad_review.toml"
    bad_cfg.write_text("[review]\nauto_threshold = 2.0\n", encoding="utf-8")
    bad_cfg_res = runner.invoke(app, ["analyze", str(dummy_vid), "--config", str(bad_cfg)])
    assert bad_cfg_res.exit_code == 2
    assert "config error" in bad_cfg_res.output.lower()

    bad_mode_cfg = tmp_path / "bad_mode.toml"
    bad_mode_cfg.write_text('[review]\nmode = "unknown"\n', encoding="utf-8")
    bad_mode_cfg_res = runner.invoke(app, ["analyze", str(dummy_vid), "--config", str(bad_mode_cfg)])
    assert bad_mode_cfg_res.exit_code == 2
    assert "config error" in bad_mode_cfg_res.output.lower()


@requires_ffmpeg
def test_e2e_analyze_review_mode_annotates_and_gates_timeline(sample_video: Path, tmp_path: Path):
    # Threshold 0.99 forces cues into needs_review; review mode holds them from exported timeline
    out_review = tmp_path / "out_review"
    cfg = Config(review_mode="review", auto_threshold=0.99)
    summary = run(str(sample_video), cfg, out_review)

    assert summary["cues"] >= 1
    assert summary["needs_review_cues"] == summary["cues"]
    assert summary["auto_cues"] == 0
    assert summary["placed"] == 0

    data = json.loads((out_review / "scene_narrative.json").read_text(encoding="utf-8"))
    assert data["review_mode"] == "review"
    assert data["auto_threshold"] == 0.99
    assert all(c["review_status"] == "needs_review" for c in data["cues"])

    # Threshold 0.0 promotes all matched cues to auto and exports them
    out_auto = tmp_path / "out_auto"
    cfg_low = Config(review_mode="review", auto_threshold=0.0)
    summary_low = run(str(sample_video), cfg_low, out_auto)
    assert summary_low["auto_cues"] == summary_low["cues"]
    assert summary_low["placed"] == summary_low["cues"]
