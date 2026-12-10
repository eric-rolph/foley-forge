# Changelog

All notable changes to foley-forge are documented here. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); this project uses semantic versioning.

## [0.4.0] — 2026-12-10
### Added
- **Highlight / Shorts Extraction (`foley_forge.repurpose.highlights`, `foley-forge highlights`)**:
  - Multi-signal candidate highlight scorer (`score_highlights`) combining scene cuts (`SceneCut` or
    cut timestamps), audio RMS energy and onset density (`read_wav_mono` + `detect_onsets`), and
    optional transcript / scene narrative hook keywords (`TranscriptResult`, SRT/VTT, or
    `scene_narrative.json`).
  - Ranked, non-overlapping `HighlightClip` candidates (`start`, `end`, `duration`, `score`,
    `reasons`, `excerpt`) respecting `--min-dur`, `--max-dur`, and `--max-clips`.
  - Pure `ffmpeg` clip extraction (`build_highlight_extract_cmd`, `run_highlight_extract`) with
    optional `--vertical` 9:16 center-crop (`1080x1920`), CMX3600 EDL reel export
    (`export_highlights_edl`, `write_highlights_edl`), and offline `--dry-run` / `--json` inspection.
- **Interactive Local Cue Review Web UI (`foley_forge.review`, `foley-forge review`)**:
  - Zero-external-dependency stdlib `ThreadingHTTPServer` (`ReviewServer`, `ReviewSession`) serving
    a packaged dark NLE-inspired browser interface (`index.html`, `styles.css`, `app.js`).
  - Loads any project timeline / `scene_narrative.json` alongside the bundled CC0 starter SFX pack
    and optional `--sfx-dir` custom libraries.
  - REST API: `GET /` & `/static/*`, `GET /api/timeline`, `GET /api/sfx/<name>` (WAV streaming with
    HTTP byte-range support for in-browser auditioning), `POST /api/cues/<index>` (accept / reject /
    swap SFX / nudge time & `gain_db`), and `POST /api/export` (exports accepted cues to FCPXML,
    FCP7 XML, or EDL on disk and returns downloadable content).
- **Packaging & test coverage**: packaged `review/static` assets in `pyproject.toml`, and added
  unit, real-WAV, real-ffmpeg, HTTP API, and Typer CLI tests in `tests/test_repurpose_and_review.py`.

## [0.3.0] — 2026-12-10
### Added
- **Talking-Head Toolkit (`foley_forge.talking_head`)**: zero-required-heavyweight-dependency
  modules for talking-head editing workflows, with optional `faster-whisper` integration and
  offline mock / pure-NumPy fallbacks so CI and local tests pass without GPU or model downloads.
- **Captions & subtitle burn-in (`foley-forge captions`)**: `WordTiming`, `CaptionSegment`, and
  `TranscriptResult` dataclasses; pluggable transcription runner (`auto | faster-whisper | mock`);
  standards-compliant **SRT** and **WebVTT** exporters (`format_srt`, `format_vtt`, `write_captions`);
  word-timestamp JSON round-trip (`--transcript-out`); and cross-platform `ffmpeg` subtitle burn-in
  (`--burn-in`, `build_burn_in_cmd`) with `--dry-run` and `--json`.
- **Silence / dead-air trim & jump-cuts (`foley-forge trim-silence`)**: pure-NumPy RMS/VAD
  speech-activity detector (`detect_speech_spans` with `--threshold-db`, `--min-silence`, `--margin`),
  keep/cut span planner (`compute_keep_spans`), `ffmpeg` jump-cut trim+concat builder
  (`build_jump_cut_cmd`), and CMX3600 EDL / `Timeline` span export (`--edl`).
- **Filler-word removal (`foley-forge cut-fillers`)**: word-timestamp filler detector
  (`detect_filler_spans`) supporting single-word (`um`, `uh`, `umm`, `uhh`, `er`, `ah`, ...) and
  multi-word (`you know`, `i mean`, `uh huh`) fillers plus custom `--lexicon`, with margin clamping
  against adjacent non-filler words, cut-plan summaries, and `ffmpeg` filler removal
  (`build_remove_fillers_cmd`).
- **Test coverage**: comprehensive unit, real-WAV, real-ffmpeg, and Typer CLI tests in
  `tests/test_talking_head.py`.

## [0.2.0] — 2026-12-10
### Added
- **`foley-forge enhance` CLI subcommand & mix-finishing runner**: two-pass EBU R128 `ffmpeg loudnorm`
  (−14 LUFS, −1 dBTP, LRA 11) + `sidechaincompress` auto-ducking of SFX/music under a speech/voice track
  (stem-only or `--mix-voice` combined master), with `--dry-run` and `--json` filtergraph inspection that
  works without media files or ffmpeg.
- **Pipeline mix render (`analyze --enhance`)**: renders placed SFX cues into a WAV stem (`adelay` + `amix`),
  ducks it under the source audio track, and writes a loudnorm-normalized `enhanced_mix.wav`.
- **Beat detection & snapping (`--beat-snap`, `--beat-window`)**: uses `librosa.beat.beat_track` when
  installed plus a dependency-free numpy spectral-flux autocorrelation fallback (`_beats_numpy`) and
  `estimate_tempo` helper to snap cues and scene transitions to musical beats.
- **Beat-snapped scene-cue transitions (`--transitions`, `--transition-style whoosh|riser|alternate`)**:
  auto-places whooshes and pre-rolled risers on detected scene cuts via `enhance/transitions.py`, with
  `riser` added to the event taxonomy and a synthesized CC0 `riser.wav` added to the starter SFX pack.
- **Configuration & narrative**: `[transitions]`, `[beats]`, and `[enhance]` sections in `Config` /
  `config.example.toml`, plus `cuts` and `beats` recorded in `AnalysisResult` and `scene_narrative`.
- **Test coverage**: unit, ffmpeg execution, and CLI integration tests in `tests/test_enhance.py`.

## [0.1.0] — 2026-07-09
### Added
- End-to-end pipeline: ingest → scenes → sample → caption → onsets → fuse → match → export.
- Any-container ingest via `ffprobe`/`ffmpeg`; 16 kHz mono audio extraction.
- Frame sampling with PySceneDetect scene detection (frame-diff fallback when not installed).
- Pluggable caption backends: `mock` (offline heuristic), `openai` (OpenAI-compatible vision server),
  `anthropic` (Claude vision), `opencv5` (experimental PaliGemma2 via `cv.dnn`).
- Audio onset detection (librosa with a dependency-free numpy spectral-flux fallback).
- Event taxonomy + lexical SFX matcher. (CLAP semantic matching is planned — see
  ROADMAP.md — and is not implemented in 0.1; the `use_clap` flag is currently a no-op.)
- Timeline exporters: FCP7 XML (xmeml), FCPXML v1.9, CMX3600 EDL — with correct DF/NDF timecode and
  `file://` media URIs.
- Timestamped scene narrative (`.md`/`.json`) and license-provenance `CREDITS.md`.
- CC0 synthetic starter SFX pack + `index-sfx` to build a manifest from any folder.
- Frame-accurate `timecode` module and a full pytest suite (timecode, exporters, matcher, e2e).

### Known limitations
- `opencv5` backend is a scaffold: it requires OpenCV 5 plus self-exported ONNX graphs and raises a clear
  guidance error until configured.
- CLAP semantic matching is **not implemented** in 0.1 (roadmap); only lexical tag matching runs today.
- Freesound is a **library-only helper** (`foley_forge.sfx.freesound.FreesoundClient`) — there is no
  one-command import yet; bring downloaded files in via `index-sfx`.
- The mock backend is intentionally content-agnostic (motion + onsets), not a real detector.
