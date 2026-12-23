# Whisper GUI

A small Windows app that transcribes audio/video files **locally** (nothing is uploaded anywhere),
using the same Whisper models as `python -m whisper`, via whisper.cpp.

## Using it

1. Unzip the folder anywhere and run `WhisperGUI.exe`. Nothing needs to be installed.
2. **Model**: click *Download* (needs internet once) or copy a `ggml-*.bin` file into the `models` folder.
   Good defaults: `large-v3-turbo (quantized q5_0)` (~570 MB, fast and accurate) or `large-v3` (most accurate, slowest).
3. Add audio/video files (button, pasted path, or drag & drop). mp3, wav, flac, ogg, m4a/aac, mp4, mkv/webm audio are supported.
4. Choose language (or auto-detect), options and the output formats (txt, srt, vtt, tsv, json), then **Start transcription**.

Output files are named like the input (`Meeting.mp3` -> `Meeting.txt`, `Meeting.srt`, ...) and saved next to it,
or in a folder you choose.

## Options

| Option | What it does |
| --- | --- |
| Language | Fixing it (e.g. Italian) is more reliable than auto-detect |
| Translate to English | Whisper's built-in translate task |
| Initial prompt | Names, acronyms and jargon that appear in the audio, to help spelling |
| Use GPU / CPU threads | GPU is used when the build supports it; otherwise CPU threads |
| Beam size | 1 = fastest (greedy), 5 = same default as the Python CLI |
| Temperature, no-speech threshold | Same meaning as in the Python CLI |
| Condition on previous text | Off by default; avoids repetition loops on long recordings |
| Max characters per segment | 0 = natural segments; ~42 gives short subtitle lines |

## Two downloads

* **Vulkan** build: uses any GPU (NVIDIA, AMD, Intel) through the normal graphics driver. Try this one first.
  It needs `vulkan-1.dll`, which comes with essentially every graphics driver. If Windows says it is missing
  (some virtual machines / remote desktops), use the CPU build.
* **CPU** build: runs everywhere, slower on long recordings.

## Requirements

64-bit Windows 10 or 11 and a reasonably recent CPU (AVX2). The large models need roughly 3-6 GB of free RAM/VRAM.

## Not included

* No speaker recognition (who is talking). For that, use WhisperX.
* Formats Windows apps rarely use (e.g. Opus-in-Ogg, WMA) are not decoded; convert them to mp3/wav first.

## Building (GitHub does it for you)

1. Create a free repository on github.com and upload everything from this folder (including the hidden-looking `.github` folder).
2. Open the **Actions** tab -> **Build Windows app** -> **Run workflow**.
3. After ~15-25 minutes, open the finished run and download the zips under **Artifacts**.
4. To publish a download page for others: create a release/tag named like `v0.1.0`; the zips are attached automatically.

Local build (needs Rust, CMake, LLVM, Visual Studio Build Tools, and for GPU the Vulkan SDK):

```
cargo build --release --features vulkan
```

Whisper models and whisper.cpp are MIT licensed.
