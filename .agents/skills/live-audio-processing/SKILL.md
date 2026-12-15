---
name: live-audio-processing
description: Prepare and process audio for live subtitle and ASR work. Use when agent needs to extract audio from video/audio containers, create FLAC files, make short audio samples for difficult subtitle ranges, validate duration or timeline offsets, or hand audio assets to ja-zh live subtitle review workflows while preserving subtitle timecode alignment.
---

# Live Audio Processing

## Overview

Use this skill when audio must become a reliable subtitle-timeline asset. Prefer the bundled script over ad hoc ffmpeg commands so full extracts and clips consistently use FLAC, write logs, and record timeline offset metadata.

## Core Rules

- Use FLAC for extracted audio unless the user explicitly asks for another format.
- Live subtitle project roots default to `live/<livename>/` under the workspace. If the user gives only a live name, locate media and write audio assets inside that project; if the user gives a media path, resolve the project root upward from that file before choosing output directories.
- Treat the original video timeline as the source of truth. Do not silently reset, trim, or shift audio in a way that makes ASR timestamps unusable for subtitles.
- For full-program extraction, use timestamp-preserving extraction with `aresample=async=1:first_pts=0` so an audio stream that starts after video time zero is padded instead of moved earlier.
- For clips, record `timeline_offset_seconds` and add that offset back to any ASR timestamp before patching subtitles.
- Keep the generated `.timeline.json` and `.ffmpeg.log` beside the FLAC; they are part of the deliverable evidence for timing-sensitive subtitle work.
- In live subtitle projects, keep `音频/` for source/full audio only. Full-program FLAC/JSON/log extracted from project media must go there, not beside the video or in the project root. Clip samples and follow-up audio clips must go under `asr-analysis/audio/samples/` as complete FLAC/JSON/log trios only; missing JSON/log sidecars or orphan sample FLAC/log files are layout failures and belong in `asr-analysis/audio/quarantine/` until regenerated. Clip/full-audio ASR transcripts go under `asr-analysis/audio/transcripts/` or the relevant block `audio-evidence/`; full-program accent/onset analysis belongs under `asr-analysis/audio/accent-validation/`; ambiguous legacy artifacts belong under `asr-analysis/audio/quarantine/`. This applies to any recognizable `*.timeline.*` trio, not only files named with this script's default `.audio.timeline.*` pattern.
- The extraction script enforces this layout for detected live projects before writing files. `-AllowUnsafeOutputDir` and `-SkipLayoutValidation` are for isolated debugging only and must not be used in source-only generation, alignment work, delivery, or scoring preparation.
- Keep extracted full timeline audio in `音频/` and clip samples in `asr-analysis/audio/samples/`; do not leave clip samples, sample ASR, plots, caches, or analysis logs in `音频/`, and do not leave full timeline audio in the project root.
- If duration validation warns about a large mismatch, do not use the audio for final alignment until the source container and selected audio stream are inspected.
- For live songs with ASR gaps, use waveform/onset/quiet-gap/beat density as timing evidence to decide whether a gap likely contains missed vocals; do not treat it as lyric identity proof without lyric order, ASR context, and neighboring anchors.

## Quick Start

Use the cross-platform Python script (`extract_audio_flac.py`, works on Windows / macOS / Linux with Python 3.10+ and `ffmpeg`/`ffprobe`):

Extract full timestamp-preserving audio:

```bash
python .agents/skills/live-audio-processing/scripts/extract_audio_flac.py "/path/to/concert.mkv" --output-dir "live/<livename>/音频"
```

Extract a subtitle-review sample clip and preserve the absolute offset in JSON:

```bash
python .agents/skills/live-audio-processing/scripts/extract_audio_flac.py "/path/to/concert.mkv" --start 00:38:38 --end 00:44:30 --output-dir "live/<livename>/asr-analysis/audio/samples"
```

On Windows, the legacy PowerShell wrapper (`extract_audio_flac.ps1`) is also bundled for compatibility:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .agents/skills/live-audio-processing/scripts/extract_audio_flac.ps1 "concert.mkv"
```

When the input is under a detected live project, clips default to `asr-analysis/audio/samples/`. Outside a detected project, clips default beside the source unless the source is already under a recognizable `音频/` or `asr-analysis/audio/` layout; pass `-OutputDir` when another destination is required.

Run the fast path/default-directory self-check without invoking ffmpeg:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .agents\skills\live-audio-processing\scripts\extract_audio_flac.ps1 -SelfCheck
```

The root helper `拖拽提取音频_FLAC_时间码准确.bat` calls the same script for drag-and-drop full extraction.

## Workflow

1. Locate the source media and prefer the highest-quality original container, not a previously extracted MP3/AAC proxy.
2. Run `scripts/extract_audio_flac.ps1` for the full source or the requested time range. For live subtitle projects, full extraction should land in `音频/`; requested time ranges should land in `asr-analysis/audio/samples/`, not beside source media or source/full audio. If a clip is later transcribed, put the transcript in `asr-analysis/audio/transcripts/` or the relevant block workdir, not in `音频/` or `samples/`.
3. Read the emitted `.timeline.json` before using the FLAC. Check `status`, `warnings`, `input_duration_seconds`, `output_duration_seconds`, and `timeline_offset_seconds`.
4. For live subtitle projects, let the script run `validate_project_layout.py --project <project>` after extraction, or run it manually if validation was explicitly skipped. Fix any misplaced full/clip/audio-analysis files and any incomplete FLAC/JSON/log timeline groups before ASR, evidence building, or alignment work.
5. For ASR on clips, convert local clip timestamps back to source time by adding `timeline_offset_seconds`.
6. For subtitle fixes, cite the FLAC path, JSON path, and any duration warning in the working notes or audit.

## Audio Sampling Guidance

Use short FLAC samples when ASR or subtitle review is uncertain around MC, weak singing, audience calls, DJ medleys, reprises, acoustic sections, or timing drift. Sampling often improves recognition because the agent can focus on a noisy block without carrying the whole concert context, but it does not replace timeline validation. A correct transcript with the wrong offset is still wrong for subtitles.

## Failure Conditions

- Missing `ffmpeg` / `ffprobe`: install via `brew install ffmpeg` (macOS), `sudo apt install ffmpeg` (Linux), or `winget install Gyan.FFmpeg` (Windows), or set `FFMPEG_BIN` / `FFPROBE_BIN`.
- Output duration differs from expected duration by more than the warning threshold: inspect the selected audio stream, source start time, and whether the source has long silent head/tail sections.
- Clip ASR timestamps are applied directly to the full subtitle without offset conversion: stop and redo the patch with `timeline_offset_seconds`.
