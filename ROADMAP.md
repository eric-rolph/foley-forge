# Roadmap

foley-forge's core is **video → detected interactions → matched SFX → editor timeline**. Everything below
either sharpens that core or extends it into a broader "automated editing" assistant. Priority reflects
*synergy with the SFX engine* (does it reuse the decode + audio-analysis pipeline we already run?) and
*OSS maturity on Windows*.

## v0.1 — shipped (alpha)
- [x] Any-container ingest (`ffprobe`/`ffmpeg`) + 16 kHz mono audio extraction
- [x] Frame sampling + scene-cut detection (PySceneDetect, frame-diff fallback)
- [x] Pluggable caption backends: `mock` (offline), `openai`, `anthropic`, `opencv5` (experimental)
- [x] Audio onset detection (librosa + numpy fallback) for precise cue timing
- [x] Event taxonomy + lexical SFX matcher (CLAP semantic matcher optional)
- [x] Timeline exporters: FCP7 XML (xmeml), FCPXML v1.9, CMX3600 EDL
- [x] Timestamped scene narrative (`.md` / `.json`) + license-provenance `CREDITS.md`
- [x] CC0 synthetic starter SFX pack

## v0.2 — finish the mix (shipped)
- [x] **Loudness normalization + auto-ducking** — `ffmpeg loudnorm` (two-pass → −14 LUFS, −1 dBTP) then
      `sidechaincompress` to duck SFX/music under the speech track. *(wired via `foley-forge enhance` with
      `--dry-run` / `--json` filtergraph inspection + `analyze --enhance` mix render.)*
- [x] **Scene-cue transitions** — auto-place whooshes/risers on detected cuts, beat-aware (`--transitions`,
      `--transition-style whoosh|riser|alternate`). *(reuses scenes + CC0 starter `riser.wav`)*
- [x] **Beat detection** — `librosa.beat.beat_track` (plus numpy autocorrelation fallback) to snap cues/cuts
      to musical beats (`--beat-snap`, `--beat-window`).
- [x] **Interactive review Web UI** — local zero-dependency dark NLE Cue Review server (`foley-forge review`)
      to audition SFX in-browser, accept/reject/swap cues, nudge timing & gain, and export accepted cues to
      FCPXML / FCP7 XML / EDL. *(shipped in v0.4)*

## v0.3 — the talking-head toolkit (shipped)
- [x] **Captions / subtitles** — pluggable `faster-whisper` / offline `mock` transcription runner →
      standards-compliant SRT / WebVTT export + `ffmpeg` burn-in (`foley-forge captions`).
- [x] **Silence / dead-air trim + jump-cuts** — pure-NumPy RMS/VAD speech-activity detector,
      auto-editor-style `--margin`, `ffmpeg` jump-cut trimming, and CMX3600 EDL span export
      (`foley-forge trim-silence`).
- [x] **Filler-word removal** — word-timestamp filler detector (`um`, `uh`, `umm`, `uhh`, `er`, `ah`,
      `you know`, `i mean`, custom `--lexicon`) with neighbor-safe margin clamping + `ffmpeg` cut
      builder (`foley-forge cut-fillers`).

## v0.4 — repurposing & interactive cue review (shipped)
- [x] **Highlight / Shorts extraction** — scene cuts + audio energy/onset density + optional transcript/narrative
      keyword scoring → ranked non-overlapping `HighlightClip` candidates, `ffmpeg` clip extraction with optional
      9:16 vertical center-crop, and CMX3600 EDL reel export (`foley-forge highlights`).
- [x] **Interactive Local Cue Review Web UI** — zero-external-dependency stdlib HTTP server + dark NLE-inspired
      browser UI (`foley-forge review <timeline_json>`) with in-browser WAV auditioning, cue accept/reject/swap/nudge,
      gain slider, and FCPXML / FCP7 XML / EDL export of accepted cues.

## v0.5 — next up
- [ ] **Auto-reframe to vertical** — subject-tracked 16:9 → 9:16 *(highest-risk; OSS options immature)*
- [ ] **Speaker diarization** — pyannote 3.1 (per-speaker SFX/duck lanes)

## Cross-cutting
- [x] Precomputed CLAP embeddings at `index-sfx` time (`--embed-clap`, `.clap.npz` sidecar / inline JSON) + semantic CLAP SFX matcher (`--use-clap`, graceful lexical fallback when `.[clap]` is not installed)
- [x] Enable CLAP semantic SFX ranking by default when `.[clap]` and cached embeddings are available (tri-state `use_clap`: `auto` / `--use-clap` / `--no-use-clap`)
- [x] Confidence-thresholded auto vs. review modes (`--review-mode auto|review`, `--auto-threshold`, timeline JSON `review_status`, and Review UI badges / filter / Accept All Auto)
- [x] OpenTimelineIO export path (`.[otio]`, plus pure-Python spec-compliant `.otio` JSON export in CLI & Review UI)
- [ ] Track the OpenCV 5.1+ `cv.dnn` VLM path (GPU, broader model set) and promote `opencv5` out of experimental
- [ ] Package a one-file desktop build (PyInstaller) with bundled ffmpeg (LGPL) + whisper.cpp CPU binary
