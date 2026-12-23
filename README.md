# 🎬 foley-forge

[![CI](https://github.com/eric-rolph/foley-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/eric-rolph/foley-forge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-34d399)](LICENSE)

**Automatic sound effects for video editors.** Point foley-forge at a video. It finds the moments that need a
sound, lines each one up with the audio, picks an effect and writes a timeline you open in DaVinci Resolve,
Premiere Pro or Final Cut. No manual scrubbing for "where does the *whoosh* go", and you keep final say on
every cue.

How much it recognizes depends on the mode you choose:

- **Without an AI model (the default)** it works offline. It finds movement and cuts, and places general impact,
  movement and whoosh sounds.
- **With a vision model**, local or in the cloud, it looks for **physical interactions**: a door slam, a punch,
  footsteps, a glass breaking, a keyboard clack.

It is an early version (v0.4, alpha).

## Quickstart

You need Python 3.11 or newer and [ffmpeg](https://ffmpeg.org) on your PATH (check with `ffmpeg -version`).

```bash
git clone https://github.com/eric-rolph/foley-forge
cd foley-forge
python -m venv .venv && . .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[audio,scenes]"

# analyze a clip offline, no model needed:
foley-forge analyze myclip.mp4 -o out/
```

Then:

1. Open `out/drop.xml` in DaVinci Resolve or Premiere Pro, or `out/drop.fcpxml` in Final Cut.
2. Read `out/scene_narrative.md` to see what it detected and why.
3. To hear, accept, reject or swap cues first, open the review page in your browser. It runs on your own machine
   (port 8765, or choose with `--port`):

   ```bash
   foley-forge review out/scene_narrative.json
   ```

This is the cue list from a four-second test clip with one cut:

| Timecode | Event | Conf | Source | Sound | Match | Review |
|----------|-------|------|--------|-------|-------|--------|
| 00:00:02:00 | whoosh | 0.60 | vlm+onset | Whoosh (hard) | lexical 1.00 | needs_review |

`needs_review` marks cues below the confidence threshold (`--auto-threshold`, default 0.75). They still go on the
timeline unless you pass `--review-mode review`.

## Use a vision model

Any OpenAI-compatible vision server works (llama.cpp, Ollama, LM Studio, vLLM):

```bash
foley-forge analyze myclip.mp4 --backend openai \
    --base-url http://localhost:8080/v1 --model qwen2.5-vl-7b-instruct -o out/
```

Or use Claude in the cloud. This sends frames from your video to Anthropic:

```bash
pip install -e ".[cloud]"     # then set ANTHROPIC_API_KEY
foley-forge analyze myclip.mp4 --backend anthropic --model claude-sonnet-5 -o out/
```

If the local server can't be reached, the run still finishes, but `scene_narrative.md` shows `[backend error]` for
each frame.

### Caption backends

| What it is | `--backend` | Needs |
|------------|-------------|-------|
| Motion, cuts and audio peaks. **Runs offline, no model, no GPU.** | `mock` *(default)* | nothing |
| Any OpenAI-compatible `/v1/chat/completions` vision server | `openai` | a running server |
| Claude vision (cloud) | `anthropic` | the `cloud` extra and `ANTHROPIC_API_KEY` |
| PaliGemma2-3B through OpenCV 5. **A placeholder: it does not caption yet.** | `opencv5` | see [the OpenCV 5 note](#an-honest-note-on-opencv-5-vlm) |

`foley-forge backends` shows which ones can run on your machine.

Recommended local model: a small quantized one such as **Qwen2.5-VL-7B**, **MiniCPM-V 2.6** or **Moondream2**,
served with GGUF + mmproj through llama.cpp, or `ollama run qwen2.5vl`.

## Which file to open

No single timeline format imports everywhere. Premiere reads xmeml but *not* FCPXML; Final Cut reads FCPXML but
*not* xmeml. foley-forge writes several, so you pick the one your editor wants.

| For | File in the output folder |
|-----|---------------------------|
| **DaVinci Resolve and Premiere Pro** | `drop.xml` (FCP7 XML, also called xmeml) |
| **Final Cut Pro** (and Resolve) | `drop.fcpxml` (FCPXML v1.9) |
| Other editors, with some detail lost | `drop.edl` (CMX3600 EDL) |
| OpenTimelineIO tools | `drop.otio`, only if you add `otio` to `--formats` |
| Reading what was detected and chosen | `scene_narrative.md` and `.json` |
| Attribution for sounds that need it | `CREDITS.md` |

## More tools

These commands write new files and leave your originals alone. Each has `--help`. `enhance`, `captions`,
`trim-silence`, `cut-fillers` and `highlights` also take `--dry-run` to preview and `--json` to print the plan.

**Transitions and mixing**

```bash
# place whooshes and risers on cuts, snapped to the beat, and render a mix:
foley-forge analyze myclip.mp4 --transitions --transition-style alternate --beat-snap --enhance -o out/

# finish any mix: two-pass -14 LUFS loudness (loudnorm), effects lowered under the voice (sidechain ducking):
foley-forge enhance sfx_bed.wav --voice speech.wav --mix-voice -o master.wav
```

`analyze --enhance` mixes with the 16 kHz mono copy of your audio that it uses for analysis. Treat that file as a
preview, and use `enhance` with your full-quality audio for the final mix.

**Talking-head videos**

```bash
pip install -e ".[captions]"   # speech recognition (faster-whisper)

# captions, saving word timings for the next command:
foley-forge captions talk.mp4 --format srt --burn-in --transcript-out transcript.json

# cut "um", "uh", "you know":
foley-forge cut-fillers talk.mp4 --transcript transcript.json --dry-run

# cut silences, and save the cut list:
foley-forge trim-silence talk.mp4 --threshold-db -35 --min-silence 0.4 --margin 0.1 --edl trim.edl
```

Install the `captions` extra first. Without it, `captions` writes placeholder text ("Segment 1 spoken audio."), not
what was said, and `cut-fillers` finds nothing to cut.

**Highlights and Shorts**

```bash
# pick up to three clips and center-crop them to 9:16:
foley-forge highlights long_video.mp4 --min-dur 15 --max-dur 45 --max-clips 3 --vertical \
    --transcript transcript.json --dry-run
```

**Settings file.** [`config.example.toml`](config.example.toml) lists everything you can tune. Copy it, edit it and
pass it with `--config`.

## Sound library & licensing (read this before you monetize)

foley-forge ships a tiny **CC0** starter pack (original, procedurally-synthesized sounds, genuinely
public-domain and redistributable). To go beyond it:

* **Bring your own packs.** `--sfx-dir <dir>` adds a folder of `.wav`/`.mp3` sounds to a run. To record licenses, run
  `foley-forge index-sfx <dir>`, correct the manifest it writes, and pass that file to `--sfx-dir` instead. Truly
  bundle-able free sources include **Kenney.nl** (CC0) and CC0-filtered **OpenGameArt**.
* **Freesound (bring-your-own API key).** `pip install -e ".[freesound]"` adds a Python helper
  (`foley_forge.sfx.freesound.FreesoundClient`) to search **CC0 / CC-BY** sounds and download previews with
  your own token. There's no one-command import yet, so bring the files in with `index-sfx`.

> [!WARNING]
> Files without a recorded license are treated as **CC0**. Set the correct `license` and `author` for each file in
> the manifest (or `index-sfx --license` for a whole folder). `CREDITS.md` and the default exclusion of CC-BY-NC
> sounds from commercial runs both depend on it.

⚠️ **Do not bundle** Sonniss GDC, Zapsplat, Mixkit, Pixabay, or BBC Sound Effects. All permit use *inside
your own production* but **forbid redistributing the raw files** as a library (BBC is also non-commercial and
revocable). foley-forge will never cache those into a shareable pack. See [`NOTICE.md`](NOTICE.md).

## How it works

```mermaid
flowchart LR
    V["Input Video<br/>(MP4 / MOV / MKV)"] --> A["Scene Narrative &<br/>Interaction Detection"]
    A --> B["Transient Alignment &<br/>SFX Matching"]
    B --> C["Editable NLE Timeline<br/>FCPXML · Resolve XML · EDL"]
```

| Stage | What happens | Built on |
|-------|--------------|----------|
| **Ingest** | Read frame rate and duration, extract a 16 kHz mono WAV | `ffprobe` / `ffmpeg` |
| **Scenes** | Find the cuts | PySceneDetect *(optional)* → frame-diff fallback |
| **Sample** | Pick frames at a steady rate, plus one per cut | OpenCV `VideoCapture` |
| **Caption ("what")** | Describe each frame and list its interactions | the caption backend you choose |
| **Onsets ("when")** | Find sharp audio peaks, so the effect lands on the *hit* | librosa *(optional)* → numpy flux fallback |
| **Fuse** | Snap each interaction to the nearest peak, drop duplicates | — |
| **Match** | Event → sound file, by tags or by meaning (CLAP) | AudioSet-style taxonomy |
| **Export** | Place cues on a timeline your editor imports | hand-rolled FCPXML / FCP7 XML / EDL / OTIO |

Matching by meaning needs `pip install -e ".[clap]"` and sounds indexed with `index-sfx --embed-clap`. It then turns
on by itself; `--no-use-clap` turns it off.

### An honest note on "OpenCV 5 VLM"

OpenCV **5.0** (June 2026) really did add on-device LLM/VLM *execution* inside `cv::dnn` (new graph engine,
`cv.dnn.Tokenizer`, opt-in KV-cache). But as of 5.0 it is **not** a turnkey captioning API: there is no
`net.caption(image)`. The only reference vision-language model (VLM) is **PaliGemma2-3B**, run as a hand-assembled
3-graph ONNX pipeline, **CPU-only**, without a VLM KV-cache. That is a promising 1.0 capability, not something a
shipping tool should depend on for fast, many-frame captioning.

So foley-forge uses **OpenCV** for what it is genuinely excellent at (decoding, frame I/O, resizing, scene
diffing) and sends frames to the caption backend you choose. The `opencv5` backend checks your setup and then stops
with a clear message, until OpenCV 5.1+ makes that path practical.

## Roadmap

Next up are vertical reframing that follows the subject, and speaker diarization (telling speakers apart). See
[`ROADMAP.md`](ROADMAP.md) for these and everything already shipped, and [`CHANGELOG.md`](CHANGELOG.md) for each
version. To help, read [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT (code). Bundled sounds CC0. Third-party dependency notices in [`NOTICE.md`](NOTICE.md).
