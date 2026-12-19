import json
import shutil
import sys
import threading
import types
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from foley_forge.cli import app
from foley_forge.config import Config
from foley_forge.exporters import (
    export_edl,
    export_fcp7xml,
    export_fcpxml,
    export_otio,
    otio_available,
    write_exports,
)
from foley_forge.exporters.otio import _export_native_otio
from foley_forge.ingest import VideoInfo
from foley_forge.models import Cue, SFXMatch, Timeline, TimelineClip
from foley_forge.pipeline import build_timeline
from foley_forge.review.server import ReviewSession, create_review_server

HAS_FFMPEG = shutil.which("ffmpeg") is not None
requires_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not on PATH")
runner = CliRunner()


def _parse(xml_str: str) -> ET.Element:
    lines = [
        ln for ln in xml_str.splitlines()
        if not ln.startswith("<?xml") and not ln.startswith("<!DOCTYPE")
    ]
    return ET.fromstring("\n".join(lines))


def test_fcp7xml_structure(simple_timeline):
    xml = export_fcp7xml(simple_timeline)
    assert xml.startswith("<?xml")
    assert "<!DOCTYPE xmeml>" in xml
    root = _parse(xml)
    assert root.tag == "xmeml"
    assert root.get("version") == "5"

    rate = root.find("./sequence/rate")
    assert rate.findtext("timebase") == "30"
    assert rate.findtext("ntsc") == "FALSE"

    audio_items = root.findall("./sequence/media/audio/track/clipitem")
    assert len(audio_items) == 3

    whoosh = next(c for c in audio_items if c.findtext("name") == "whoosh")
    assert whoosh.findtext("start") == "30"   # 1.0s @ 30fps
    assert whoosh.findtext("end") == "45"     # +0.5s = 15 frames
    assert whoosh.find("file/pathurl").text.startswith("file://localhost")

    # Overlapping whoosh (1.0-1.5) and impact (1.2-1.7) must land on separate tracks.
    tracks = root.findall("./sequence/media/audio/track")
    assert len(tracks) >= 2


def test_fcpxml_structure(simple_timeline):
    xml = export_fcpxml(simple_timeline)
    assert "<!DOCTYPE fcpxml>" in xml
    root = _parse(xml)
    assert root.tag == "fcpxml"
    assert root.get("version") == "1.9"

    fmt = root.find("./resources/format")
    assert fmt.get("frameDuration") == "100/3000s"

    sfx = [c for c in root.iter("asset-clip") if c.get("lane")]
    assert len(sfx) == 3
    whoosh = next(c for c in sfx if c.get("name") == "whoosh")
    assert whoosh.get("offset") == "3000/3000s"     # 1.0s @ 30fps
    assert int(whoosh.get("lane")) < 0

    asset = root.find("./resources/asset[@hasAudio='1']")
    assert asset.find("media-rep").get("src").startswith("file:///")


def test_edl_structure(simple_timeline):
    edl = export_edl(simple_timeline)
    lines = edl.splitlines()
    assert lines[0] == "TITLE: foley-forge"
    assert lines[1] == "FCM: NON-DROP FRAME"
    events = [ln for ln in lines if ln[:3].isdigit()]
    assert len(events) == 3
    assert any("00:00:01:00" in ln for ln in events)      # whoosh rec-in
    assert edl.count("* FROM CLIP NAME:") == 3
    # Overlapping whoosh (1.0-1.5) and impact (1.2-1.7) must land on different channels.
    channels = [ln.split()[2] for ln in events]
    assert channels[0] == "A"          # first event on audio channel 1
    assert set(channels) == {"A", "A2"}


def test_exporters_gain_db_and_silent_video_has_audio(tmp_path: Path):
    wav = tmp_path / "hit.wav"
    wav.write_bytes(b"RIFF0000WAVEfmt ")
    tl = Timeline(fps=30.0, name="gain-and-silent")
    tl.add(
        TimelineClip(
            name="silent.mp4",
            media_path=str(tmp_path / "silent.mp4"),
            start=0.0,
            duration=5.0,
            kind="video",
            channels=0,
            has_audio=False,
        )
    )
    tl.add(
        TimelineClip(
            name="hit_attenuated",
            media_path=str(wav),
            start=1.0,
            duration=0.5,
            gain_db=-6.0,
        )
    )
    tl.add(
        TimelineClip(
            name="hit_unity",
            media_path=str(wav),
            start=2.0,
            duration=0.5,
            gain_db=0.0,
        )
    )

    # FCPXML: silent video asset has hasAudio='0' and no audioSources; attenuated audio clip has adjust-volume.
    fcpxml = export_fcpxml(tl)
    fcp_root = _parse(fcpxml)
    vid_asset = fcp_root.find("./resources/asset[@name='silent.mp4']")
    assert vid_asset is not None
    assert vid_asset.get("hasVideo") == "1"
    assert vid_asset.get("hasAudio") == "0"
    assert "audioSources" not in vid_asset.attrib

    sfx_asset = fcp_root.find("./resources/asset[@name='hit_attenuated']")
    assert sfx_asset is not None
    assert sfx_asset.get("hasAudio") == "1"
    assert sfx_asset.get("audioSources") == "1"

    att_clip = next(c for c in fcp_root.iter("asset-clip") if c.get("name") == "hit_attenuated")
    adj = att_clip.find("adjust-volume")
    assert adj is not None
    assert adj.get("amount") == "-6dB"

    unity_clip = next(c for c in fcp_root.iter("asset-clip") if c.get("name") == "hit_unity")
    assert unity_clip.find("adjust-volume") is None

    # FCP7 XML: attenuated audio clip emits audiolevels filter with linear amplitude; unity does not.
    xmeml = export_fcp7xml(tl)
    x_root = _parse(xmeml)
    audio_items = x_root.findall("./sequence/media/audio/track/clipitem")
    x_att = next(c for c in audio_items if c.findtext("name") == "hit_attenuated")
    assert x_att.findtext("filter/effect/effectid") == "audiolevels"
    level_val = float(x_att.findtext("filter/effect/parameter/value"))
    assert level_val == pytest.approx(10.0 ** (-6.0 / 20.0), abs=1e-4)
    x_unity = next(c for c in audio_items if c.findtext("name") == "hit_unity")
    assert x_unity.find("filter") is None

    # EDL: attenuated audio clip emits * GAIN comment; unity does not.
    edl = export_edl(tl)
    assert "* GAIN: -6.00 dB" in edl
    assert edl.count("* GAIN:") == 1

    # pipeline.build_timeline & ReviewSession propagate VideoInfo.has_audio=False -> FCPXML hasAudio='0'.
    info_silent = VideoInfo(
        path=str(tmp_path / "silent.mp4"),
        fps=30.0,
        duration=4.0,
        width=1280,
        height=720,
        has_audio=False,
    )
    cue = Cue(
        t=0.5,
        event="impact",
        confidence=0.9,
        source="vlm",
        sfx=SFXMatch(asset_id="hit", name="Hit", path=str(wav), duration=0.4, score=0.9),
        gain_db=-3.5,
    )
    built_tl = build_timeline(info_silent, [cue], Config())
    built_root = _parse(export_fcpxml(built_tl))
    assert built_root.find("./resources/asset[@name='silent.mp4']").get("hasAudio") == "0"
    assert built_root.find(".//asset-clip[@name='Hit']/adjust-volume").get("amount") == "-3.5dB"

    sess = ReviewSession(
        {
            "video_path": str(tmp_path / "silent.mp4"),
            "has_audio": False,
            "fps": 30.0,
            "duration": 4.0,
            "cues": [
                {
                    "t": 0.5,
                    "event": "impact",
                    "confidence": 0.9,
                    "gain_db": -4.0,
                    "status": "accepted",
                    "sfx": {"asset_id": "hit", "name": "Hit", "path": str(wav), "duration": 0.4, "score": 0.9},
                }
            ],
        }
    )
    sess_res = sess.export_timeline("fcpxml", write=False)
    sess_root = _parse(sess_res["content"])
    assert sess_root.find("./resources/asset[@name='silent.mp4']").get("hasAudio") == "0"
    assert sess_root.find(".//asset-clip[@name='Hit']/adjust-volume").get("amount") == "-4dB"


# ---------------------------------------------------------------------------
# OpenTimelineIO (.otio) exporter tests
# ---------------------------------------------------------------------------

def test_otio_schema_structure_and_multi_lane(simple_timeline, tmp_path: Path):
    out_file = tmp_path / "exported" / "timeline.otio"
    content = export_otio(simple_timeline, out_file, use_native=False)

    assert out_file.is_file()
    assert out_file.read_text(encoding="utf-8") == content

    doc = json.loads(content)
    assert doc["OTIO_SCHEMA"] == "Timeline.1"
    assert doc["name"] == "test"
    assert doc["global_start_time"] == {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": 30.0,
        "value": 0.0,
    }
    assert doc["metadata"]["foley_forge"]["fps"] == 30.0
    assert doc["metadata"]["foley_forge"]["width"] == 1920
    assert doc["metadata"]["foley_forge"]["height"] == 1080

    stack = doc["tracks"]
    assert stack["OTIO_SCHEMA"] == "Stack.1"
    tracks = stack["children"]
    video_tracks = [t for t in tracks if t["kind"] == "Video"]
    audio_tracks = [t for t in tracks if t["kind"] == "Audio"]
    assert len(video_tracks) == 1
    # Overlapping whoosh (1.0-1.5s) and impact (1.2-1.7s) must pack into 2 Audio tracks.
    assert len(audio_tracks) == 2

    # Verify Track.1 / Gap.1 / Clip.1 / ExternalReference.1 / TimeRange.1 / RationalTime.1
    lane1 = audio_tracks[0]
    assert lane1["OTIO_SCHEMA"] == "Track.1"
    assert [c["OTIO_SCHEMA"] for c in lane1["children"]] == [
        "Gap.1", "Clip.1", "Gap.1", "Clip.1",
    ]
    # Lane 1: Gap(30) -> whoosh(15) -> Gap(105) -> ding(18) => ding starts at frame 150 (5.0s)
    assert lane1["children"][0]["source_range"]["OTIO_SCHEMA"] == "TimeRange.1"
    assert lane1["children"][0]["source_range"]["duration"] == {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": 30.0,
        "value": 30.0,
    }
    whoosh_clip = lane1["children"][1]
    assert whoosh_clip["name"] == "whoosh"
    assert whoosh_clip["source_range"]["duration"]["value"] == 15.0
    assert lane1["children"][2]["source_range"]["duration"]["value"] == 105.0
    ding_clip = lane1["children"][3]
    assert ding_clip["name"] == "ding"
    assert ding_clip["source_range"]["duration"]["value"] == 18.0

    # ExternalReference covers longest placed instance of shared wav (18 frames)
    ref = whoosh_clip["media_reference"]
    assert ref["OTIO_SCHEMA"] == "ExternalReference.1"
    assert ref["target_url"].startswith("file:///")
    assert ref["available_range"]["duration"]["value"] == 18.0
    assert ref["available_image_bounds"] is None

    # Lane 2: Gap(36) -> impact(15) (1.2s @ 30fps = frame 36)
    lane2 = audio_tracks[1]
    assert [c["OTIO_SCHEMA"] for c in lane2["children"]] == ["Gap.1", "Clip.1"]
    assert lane2["children"][0]["source_range"]["duration"]["value"] == 36.0
    assert lane2["children"][1]["name"] == "impact"
    assert lane2["children"][1]["source_range"]["duration"]["value"] == 15.0

    # If opentimelineio is installed in this environment, verify native reader accepts our JSON.
    if otio_available():
        import opentimelineio as otio

        parsed = otio.adapters.read_from_string(content, adapter_name="otio_json")
        assert parsed.name == "test"
        assert len(parsed.tracks) == 3


def test_otio_clip_metadata_scene_markers_and_no_source_video(tmp_path: Path):
    wav = tmp_path / "door_slam.wav"
    wav.write_bytes(b"RIFF0000WAVEfmt ")
    tl = Timeline(fps=24.0, name="meta-test", width=1280, height=720, cuts=[2.5, 6.0])
    tl.add(TimelineClip(name="vid.mp4", media_path=str(tmp_path / "vid.mp4"), start=0.0, duration=8.0, kind="video"))
    tl.add(
        TimelineClip(
            name="Door Slam",
            media_path=str(wav),
            start=1.0,
            duration=0.5,
            gain_db=-8.5,
            role="effects",
            channels=2,
            metadata={
                "event": "door_slam",
                "confidence": 0.62,
                "review_status": "needs_review",
                "license": "CC-BY-4.0",
                "attribution": "Alice (Freesound)",
            },
        )
    )

    doc = json.loads(export_otio(tl, include_source_video=False, use_native=False))
    # Video track excluded when include_source_video=False
    tracks = doc["tracks"]["children"]
    assert len(tracks) == 1
    assert tracks[0]["kind"] == "Audio"

    clip = tracks[0]["children"][1]
    ff_meta = clip["metadata"]["foley_forge"]
    assert ff_meta["gain_db"] == -8.5
    assert ff_meta["role"] == "effects"
    assert ff_meta["channels"] == 2
    assert ff_meta["event"] == "door_slam"
    assert ff_meta["confidence"] == 0.62
    assert ff_meta["review_status"] == "needs_review"
    assert ff_meta["license"] == "CC-BY-4.0"
    assert ff_meta["attribution"] == "Alice (Freesound)"

    # Scene cut Marker.1 entries on Stack.1
    markers = doc["tracks"]["markers"]
    assert len(markers) == 2
    assert markers[0]["OTIO_SCHEMA"] == "Marker.1"
    assert markers[0]["name"] == "Scene Cut 1"
    assert markers[0]["color"] == "CYAN"
    assert markers[0]["marked_range"]["start_time"] == {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": 24.0,
        "value": 60.0,  # 2.5s @ 24fps
    }
    assert markers[0]["marked_range"]["duration"]["value"] == 0.0
    assert markers[0]["metadata"]["foley_forge"] == {"kind": "scene_cut", "time_seconds": 2.5}
    assert markers[1]["marked_range"]["start_time"]["value"] == 144.0  # 6.0s @ 24fps


def test_otio_empty_timeline_and_subframe_packing(tmp_path: Path):
    empty = Timeline(fps=25.0, name="empty")
    doc = json.loads(export_otio(empty, use_native=False))
    assert doc["OTIO_SCHEMA"] == "Timeline.1"
    assert doc["global_start_time"]["rate"] == 25.0
    assert doc["tracks"]["children"] == []
    assert doc["tracks"]["markers"] == []

    # Sub-frame adjacent clips whose quantized frame ranges collide must split onto 2 lanes
    wav = tmp_path / "tick.wav"
    wav.write_bytes(b"RIFF0000WAVEfmt ")
    tl = Timeline(fps=30.0, name="subframe")
    tl.add(TimelineClip(name="tick1", media_path=str(wav), start=1.0, duration=0.01))
    tl.add(TimelineClip(name="tick2", media_path=str(wav), start=1.01, duration=0.1))
    sf_doc = json.loads(export_otio(tl, use_native=False))
    audio_tracks = [t for t in sf_doc["tracks"]["children"] if t["kind"] == "Audio"]
    assert len(audio_tracks) == 2
    for track in audio_tracks:
        for item in track["children"]:
            assert item["source_range"]["duration"]["value"] >= 1.0


def test_otio_write_exports_and_native_dispatch(simple_timeline, tmp_path: Path):
    written = write_exports(simple_timeline, tmp_path / "out", formats=["otio"])
    assert "otio" in written
    assert written["otio"].name == "drop.otio"
    parsed = json.loads(written["otio"].read_text(encoding="utf-8"))
    assert parsed["OTIO_SCHEMA"] == "Timeline.1"

    # Forcing native when opentimelineio is absent raises actionable RuntimeError
    with patch("foley_forge.exporters.otio.otio_available", return_value=False):
        with pytest.raises(RuntimeError, match=r"foley-forge\[otio\]"):
            export_otio(simple_timeline, use_native=True)

    # When opentimelineio is available, default auto dispatch uses native serializer
    sentinel = '{"OTIO_SCHEMA": "Timeline.1", "name": "native"}\n'
    with (
        patch("foley_forge.exporters.otio.otio_available", return_value=True),
        patch("foley_forge.exporters.otio._export_native_otio", return_value=sentinel) as mock_nat,
    ):
        assert export_otio(simple_timeline) == sentinel
        mock_nat.assert_called_once()


@requires_ffmpeg
def test_cli_analyze_formats_otio(sample_video: Path, tmp_path: Path):
    out = tmp_path / "cli_otio"
    res = runner.invoke(app, ["analyze", str(sample_video), "-o", str(out), "--formats", "otio"])
    assert res.exit_code == 0, res.output
    otio_file = out / "drop.otio"
    assert otio_file.is_file()
    doc = json.loads(otio_file.read_text(encoding="utf-8"))
    assert doc["OTIO_SCHEMA"] == "Timeline.1"
    audio_tracks = [t for t in doc["tracks"]["children"] if t["kind"] == "Audio"]
    assert len(audio_tracks) >= 1
    clips = [c for t in audio_tracks for c in t["children"] if c["OTIO_SCHEMA"].startswith("Clip.")]
    assert len(clips) >= 1
    ff_meta = clips[0]["metadata"]["foley_forge"]
    assert ff_meta["review_status"] in ("auto", "needs_review")
    assert "confidence" in ff_meta
    assert "license" in ff_meta


def test_review_server_otio_export(tmp_path: Path):
    wav = tmp_path / "pop.wav"
    wav.write_bytes(b"RIFF0000WAVEfmt ")
    tl_json = tmp_path / "scene_narrative.json"
    tl_json.write_text(
        json.dumps(
            {
                "video_path": str(tmp_path / "clip.mp4"),
                "fps": 30.0,
                "duration": 10.0,
                "resolution": [1920, 1080],
                "backend": "mock",
                "cuts": [3.0, 7.5],
                "cues": [
                    {
                        "t": 1.0,
                        "event": "whoosh",
                        "confidence": 0.92,
                        "source": "vlm+onset",
                        "gain_db": -5.0,
                        "review_status": "auto",
                        "status": "accepted",
                        "sfx": {
                            "asset_id": "pop",
                            "name": "Pop One",
                            "path": str(wav),
                            "license": "CC0-1.0",
                            "score": 0.95,
                            "match_type": "lexical",
                            "duration": 0.5,
                        },
                    },
                    {
                        "t": 2.0,
                        "event": "impact",
                        "confidence": 0.40,
                        "source": "vlm",
                        "gain_db": -6.0,
                        "review_status": "needs_review",
                        "status": "rejected",
                        "sfx": {
                            "asset_id": "pop",
                            "name": "Rejected Impact",
                            "path": str(wav),
                            "license": "CC0-1.0",
                            "score": 0.45,
                            "match_type": "lexical",
                            "duration": 0.5,
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    srv = create_review_server(
        tl_json,
        host="127.0.0.1",
        port=0,
        export_dir=tmp_path / "review_exports",
        quiet=True,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # HTML select includes OTIO option
        with urllib.request.urlopen(f"{srv.url}/") as resp:
            html = resp.read().decode("utf-8")
        assert 'value="otio"' in html

        # POST /api/export with format="otio"
        req = urllib.request.Request(
            f"{srv.url}/api/export",
            data=json.dumps({"format": "otio", "write": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))

        assert payload["success"] is True
        assert payload["format"] == "otio"
        assert payload["filename"] == "reviewed_drop.otio"
        assert payload["mime_type"] == "application/json; charset=utf-8"
        assert payload["cue_count"] == 1
        assert Path(payload["written_path"]).is_file()

        otio_doc = json.loads(payload["content"])
        assert otio_doc["OTIO_SCHEMA"] == "Timeline.1"
        audio_tracks = [t for t in otio_doc["tracks"]["children"] if t["kind"] == "Audio"]
        clips = [c for t in audio_tracks for c in t["children"] if c["OTIO_SCHEMA"].startswith("Clip.")]
        assert len(clips) == 1
        assert clips[0]["name"] == "Pop One"
        assert clips[0]["metadata"]["foley_forge"]["gain_db"] == -5.0
        assert clips[0]["metadata"]["foley_forge"]["review_status"] == "auto"
        assert clips[0]["metadata"]["foley_forge"]["confidence"] == 0.92
        assert clips[0]["metadata"]["foley_forge"]["license"] == "CC0-1.0"
        assert len(otio_doc["tracks"]["markers"]) == 2
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def _make_strict_stub_otio() -> types.ModuleType:
    """Build a stub ``opentimelineio`` enforcing the real pybind11 ExternalReference signature."""
    otio_mod = types.ModuleType("opentimelineio")
    opentime_mod = types.ModuleType("opentimelineio.opentime")
    schema_mod = types.ModuleType("opentimelineio.schema")
    adapters_mod = types.ModuleType("opentimelineio.adapters")

    class RationalTime:
        def __init__(self, value: float = 0.0, rate: float = 1.0) -> None:
            self.value = float(value)
            self.rate = float(rate)

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "RationalTime.1",
                "rate": self.rate,
                "value": self.value,
            }

    class TimeRange:
        def __init__(
            self,
            start_time: RationalTime | None = None,
            duration: RationalTime | None = None,
        ) -> None:
            self.start_time = start_time or RationalTime(0.0, 1.0)
            self.duration = duration or RationalTime(0.0, 1.0)

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "TimeRange.1",
                "duration": self.duration.to_dict(),
                "start_time": self.start_time.to_dict(),
            }

    class ExternalReference:
        # Mirrors real pybind11 C++ binding: NO ``name=`` keyword argument!
        def __init__(
            self,
            target_url: str = "",
            available_range: TimeRange | None = None,
            metadata: dict | None = None,
            available_image_bounds: object = None,
        ) -> None:
            self.name = ""
            self.target_url = target_url
            self.available_range = available_range
            self.metadata = dict(metadata or {})
            self.available_image_bounds = available_image_bounds

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "ExternalReference.1",
                "metadata": self.metadata,
                "name": self.name,
                "available_range": (
                    self.available_range.to_dict() if self.available_range is not None else None
                ),
                "available_image_bounds": self.available_image_bounds,
                "target_url": self.target_url,
            }

    class MissingReference:
        def __init__(
            self,
            name: str = "",
            available_range: TimeRange | None = None,
            metadata: dict | None = None,
            available_image_bounds: object = None,
        ) -> None:
            self.name = name
            self.available_range = available_range
            self.metadata = dict(metadata or {})
            self.available_image_bounds = available_image_bounds

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "MissingReference.1",
                "metadata": self.metadata,
                "name": self.name,
                "available_range": (
                    self.available_range.to_dict() if self.available_range is not None else None
                ),
                "available_image_bounds": self.available_image_bounds,
            }

    class Gap:
        def __init__(
            self,
            name: str = "",
            source_range: TimeRange | None = None,
            effects: list | None = None,
            markers: list | None = None,
            enabled: bool = True,
            metadata: dict | None = None,
        ) -> None:
            self.name = name
            self.source_range = source_range
            self.effects = list(effects or [])
            self.markers = list(markers or [])
            self.enabled = enabled
            self.metadata = dict(metadata or {})

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "Gap.1",
                "metadata": self.metadata,
                "name": self.name,
                "source_range": (
                    self.source_range.to_dict() if self.source_range is not None else None
                ),
                "effects": self.effects,
                "markers": self.markers,
                "enabled": self.enabled,
            }

    class Clip:
        def __init__(
            self,
            name: str = "",
            media_reference: ExternalReference | MissingReference | None = None,
            source_range: TimeRange | None = None,
            metadata: dict | None = None,
            effects: list | None = None,
            markers: list | None = None,
            enabled: bool = True,
        ) -> None:
            self.name = name
            self.media_reference = media_reference
            self.source_range = source_range
            self.metadata = dict(metadata or {})
            self.effects = list(effects or [])
            self.markers = list(markers or [])
            self.enabled = enabled

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "Clip.1",
                "metadata": self.metadata,
                "name": self.name,
                "source_range": (
                    self.source_range.to_dict() if self.source_range is not None else None
                ),
                "effects": self.effects,
                "markers": self.markers,
                "enabled": self.enabled,
                "media_reference": (
                    self.media_reference.to_dict() if self.media_reference is not None else None
                ),
            }

    class Marker:
        def __init__(
            self,
            name: str = "",
            marked_range: TimeRange | None = None,
            color: str = "RED",
            metadata: dict | None = None,
        ) -> None:
            self.name = name
            self.marked_range = marked_range
            self.color = color
            self.metadata = dict(metadata or {})

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "Marker.1",
                "metadata": self.metadata,
                "name": self.name,
                "color": self.color,
                "marked_range": (
                    self.marked_range.to_dict() if self.marked_range is not None else None
                ),
            }

    class Track:
        def __init__(
            self,
            name: str = "",
            children: list | None = None,
            source_range: TimeRange | None = None,
            kind: str = "Video",
            metadata: dict | None = None,
        ) -> None:
            self.name = name
            self.children = list(children or [])
            self.source_range = source_range
            self.kind = kind
            self.metadata = dict(metadata or {})
            self.effects: list = []
            self.markers: list = []
            self.enabled = True

        def append(self, item: object) -> None:
            self.children.append(item)

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "Track.1",
                "metadata": self.metadata,
                "name": self.name,
                "source_range": (
                    self.source_range.to_dict() if self.source_range is not None else None
                ),
                "effects": self.effects,
                "markers": self.markers,
                "enabled": self.enabled,
                "children": [c.to_dict() for c in self.children],
                "kind": self.kind,
            }

    class Stack:
        def __init__(self, name: str = "tracks") -> None:
            self.name = name
            self.children: list[Track] = []
            self.markers: list[Marker] = []
            self.effects: list = []
            self.metadata: dict = {}
            self.source_range = None
            self.enabled = True

        def append(self, track: Track) -> None:
            self.children.append(track)

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "Stack.1",
                "metadata": self.metadata,
                "name": self.name,
                "source_range": self.source_range,
                "effects": self.effects,
                "markers": [m.to_dict() for m in self.markers],
                "enabled": self.enabled,
                "children": [t.to_dict() for t in self.children],
            }

    class TimelineObj:
        def __init__(
            self,
            name: str = "",
            tracks: Stack | None = None,
            global_start_time: RationalTime | None = None,
            metadata: dict | None = None,
        ) -> None:
            self.name = name
            self.tracks = tracks if tracks is not None else Stack("tracks")
            self.global_start_time = global_start_time
            self.metadata = dict(metadata or {})

        def to_dict(self) -> dict:
            return {
                "OTIO_SCHEMA": "Timeline.1",
                "metadata": self.metadata,
                "name": self.name,
                "global_start_time": (
                    self.global_start_time.to_dict() if self.global_start_time is not None else None
                ),
                "tracks": self.tracks.to_dict(),
            }

    class TrackKind:
        Video = "Video"
        Audio = "Audio"

    class MarkerColor:
        CYAN = "CYAN"

    def write_to_string(tl: TimelineObj, adapter_name: str = "otio_json") -> str:
        assert adapter_name == "otio_json"
        return json.dumps(tl.to_dict(), indent=2, allow_nan=False) + "\n"

    opentime_mod.RationalTime = RationalTime
    opentime_mod.TimeRange = TimeRange
    schema_mod.ExternalReference = ExternalReference
    schema_mod.MissingReference = MissingReference
    schema_mod.Gap = Gap
    schema_mod.Clip = Clip
    schema_mod.Marker = Marker
    schema_mod.Track = Track
    schema_mod.Stack = Stack
    schema_mod.Timeline = TimelineObj
    schema_mod.TrackKind = TrackKind
    schema_mod.MarkerColor = MarkerColor
    adapters_mod.write_to_string = write_to_string

    otio_mod.opentime = opentime_mod
    otio_mod.schema = schema_mod
    otio_mod.adapters = adapters_mod
    return otio_mod


def test_otio_native_exporter_strict_signature_and_parity(
    simple_timeline: Timeline,
    monkeypatch: pytest.MonkeyPatch,
):
    stub_otio = _make_strict_stub_otio()

    # Confirm the stub strictly rejects ``name=`` just like real pybind11 ExternalReference.
    with pytest.raises(TypeError):
        stub_otio.schema.ExternalReference(target_url="file:///a.wav", name="bad")

    # Augment timeline with scene cuts, whitespace-only media_path (MissingReference),
    # and nested non-finite metadata to verify exact native vs. stdlib parity.
    tl = Timeline(
        fps=simple_timeline.fps,
        name=simple_timeline.name,
        width=simple_timeline.width,
        height=simple_timeline.height,
        duration=simple_timeline.duration,
        clips=list(simple_timeline.clips),
        cuts=[1.5, -2.0, float("nan"), 4.25],
    )
    tl.add(
        TimelineClip(
            name="missing_sfx",
            media_path="   ",
            start=2.0,
            duration=0.4,
            gain_db=-4.5,
            metadata={"score": float("nan"), "nested": {"ok": 1.0, "bad": float("inf")}},
        )
    )

    monkeypatch.setitem(sys.modules, "opentimelineio", stub_otio)
    native_json = _export_native_otio(tl, include_source_video=True)
    stdlib_json = export_otio(tl, include_source_video=True, use_native=False)

    native_doc = json.loads(native_json)
    stdlib_doc = json.loads(stdlib_json)
    assert native_doc == stdlib_doc

    # Verify both ExternalReference.1 (with post-assigned .name) and MissingReference.1 appear.
    audio_tracks = [t for t in native_doc["tracks"]["children"] if t["kind"] == "Audio"]
    clips = [c for t in audio_tracks for c in t["children"] if c["OTIO_SCHEMA"] == "Clip.1"]
    by_name = {c["name"]: c for c in clips}
    assert by_name["whoosh"]["media_reference"]["OTIO_SCHEMA"] == "ExternalReference.1"
    assert by_name["whoosh"]["media_reference"]["name"] == "whoosh.wav"
    assert by_name["missing_sfx"]["media_reference"]["OTIO_SCHEMA"] == "MissingReference.1"
    assert by_name["missing_sfx"]["media_reference"]["name"] == "missing_sfx"
    assert by_name["missing_sfx"]["media_reference"]["available_range"]["duration"]["value"] == 12.0


def test_otio_edge_cases_sanitization_and_missing_reference(tmp_path: Path):
    # 1. Invalid fps values (<= 0, NaN, Inf) fall back to 30.0
    for bad_fps in (0.0, -24.0, float("nan"), float("inf"), float("-inf")):
        doc = json.loads(export_otio(Timeline(fps=bad_fps, name="bad-fps"), use_native=False))
        assert doc["global_start_time"]["rate"] == 30.0
        assert doc["metadata"]["foley_forge"]["fps"] == 30.0

    # 2. Non-finite/negative numerics, 0-duration clips, bad cuts, relative paths,
    #    uppercase scheme URLs, and empty/whitespace media_path -> MissingReference.1
    tl = Timeline(
        fps=30.0,
        name="edge-cases",
        duration=float("nan"),
        cuts=[-1.0, float("nan"), float("inf"), 2.0, 2.0],
    )
    tl.clips.extend(
        [
            TimelineClip(
                name="neg_start",
                media_path="relative/sub/hit.wav",
                start=-3.5,
                duration=0.0,
                gain_db=float("nan"),
                metadata={
                    "bad_float": float("inf"),
                    "nested": {"a": float("-inf"), "b": 0.5},
                    "arr": [1.0, float("nan"), 2.0],
                },
            ),
            TimelineClip(
                name="nan_start_inf_dur",
                media_path="  HTTPS://example.com/sfx/pop.wav  ",
                start=float("nan"),
                duration=float("inf"),
                gain_db=float("-inf"),
            ),
            TimelineClip(
                name="inf_start_neg_dur",
                media_path="",
                start=float("inf"),
                duration=-5.0,
            ),
            TimelineClip(
                name="ws_missing_short",
                media_path="   ",
                start=1.0,
                duration=0.2,  # 6 frames
            ),
            TimelineClip(
                name="ws_missing_long",
                media_path="",
                start=2.0,
                duration=1.0,  # 30 frames
            ),
        ]
    )

    raw_json = export_otio(tl, use_native=False)
    # Strict RFC 8259 JSON: no bare NaN/Infinity tokens
    assert "NaN" not in raw_json
    assert "Infinity" not in raw_json
    doc = json.loads(raw_json)

    assert doc["metadata"]["foley_forge"]["duration"] == 0.0
    # Only the single valid finite non-negative cut (2.0s -> frame 60) survives dedup
    assert len(doc["tracks"]["markers"]) == 1
    assert doc["tracks"]["markers"][0]["marked_range"]["start_time"]["value"] == 60.0

    audio_tracks = [t for t in doc["tracks"]["children"] if t["kind"] == "Audio"]
    clips = [c for t in audio_tracks for c in t["children"] if c["OTIO_SCHEMA"] == "Clip.1"]
    by_name = {c["name"]: c for c in clips}

    # Relative path resolved to file:/// URI; 0-duration clamped to 1 frame; metadata sanitized
    neg_clip = by_name["neg_start"]
    assert neg_clip["source_range"]["duration"]["value"] == 1.0
    assert neg_clip["media_reference"]["OTIO_SCHEMA"] == "ExternalReference.1"
    assert neg_clip["media_reference"]["target_url"].startswith("file:///")
    assert neg_clip["media_reference"]["name"] == "hit.wav"
    ff_meta = neg_clip["metadata"]["foley_forge"]
    assert ff_meta["gain_db"] == 0.0
    assert "bad_float" not in ff_meta
    assert ff_meta["nested"] == {"a": None, "b": 0.5}
    assert ff_meta["arr"] == [1.0, None, 2.0]

    # Stripped uppercase HTTPS URL preserved verbatim
    url_clip = by_name["nan_start_inf_dur"]
    assert url_clip["source_range"]["duration"]["value"] == 1.0
    assert url_clip["media_reference"]["OTIO_SCHEMA"] == "ExternalReference.1"
    assert url_clip["media_reference"]["target_url"] == "HTTPS://example.com/sfx/pop.wav"
    assert url_clip["media_reference"]["name"] == "pop.wav"
    assert url_clip["metadata"]["foley_forge"]["gain_db"] == 0.0

    # Empty & whitespace media_paths emit MissingReference.1 with independent durations
    for cname, expected_dur in (
        ("inf_start_neg_dur", 1.0),
        ("ws_missing_short", 6.0),
        ("ws_missing_long", 30.0),
    ):
        ref = by_name[cname]["media_reference"]
        assert ref["OTIO_SCHEMA"] == "MissingReference.1"
        assert ref["name"] == cname
        assert ref["available_range"]["duration"]["value"] == expected_dur
        assert ref["available_image_bounds"] is None
        assert "target_url" not in ref
