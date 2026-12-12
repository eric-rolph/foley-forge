"""Timeline exporters and a small dispatch layer."""

from __future__ import annotations

from pathlib import Path

from ..models import Timeline
from .base import Exporter
from .edl import EDLExporter, export_edl
from .fcp7xml import FCP7XMLExporter, export_fcp7xml
from .fcpxml import FCPXMLExporter, export_fcpxml
from .otio import OTIOExporter, export_otio, otio_available

__all__ = [
    "Exporter",
    "FCP7XMLExporter", "FCPXMLExporter", "EDLExporter", "OTIOExporter",
    "export_fcp7xml", "export_fcpxml", "export_edl", "export_otio", "otio_available",
    "write_exports", "FORMAT_FILENAMES",
]

# Output filename per format id.
FORMAT_FILENAMES = {
    "fcp7xml": "drop.xml",
    "fcpxml": "drop.fcpxml",
    "edl": "drop.edl",
    "otio": "drop.otio",
}


def _exporter(fmt: str, include_source_video: bool, audio_role: str) -> Exporter:
    if fmt == "fcp7xml":
        return FCP7XMLExporter(include_source_video=include_source_video)
    if fmt == "fcpxml":
        return FCPXMLExporter(include_source_video=include_source_video, audio_role=audio_role)
    if fmt == "edl":
        return EDLExporter()
    if fmt == "otio":
        return OTIOExporter(include_source_video=include_source_video)
    raise ValueError(f"unknown export format: {fmt!r}")


def write_exports(
    timeline: Timeline,
    outdir: str | Path,
    formats: list[str],
    include_source_video: bool = True,
    audio_role: str = "effects",
) -> dict[str, Path]:
    """Write each requested format into ``outdir``; return ``{fmt: path}``."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for fmt in formats:
        exporter = _exporter(fmt, include_source_video, audio_role)
        path = outdir / FORMAT_FILENAMES.get(fmt, f"drop{exporter.ext}")
        exporter.write(timeline, path)
        written[fmt] = path
    return written
