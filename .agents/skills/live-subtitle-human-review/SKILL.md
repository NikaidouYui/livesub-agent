---
name: live-subtitle-human-review
description: 在人工审查日语 live/演唱会中日字幕时保护人工修改并协作做局部修复。Use when the user is manually reviewing an SRT, adjusting timings, deleting invalid cues, reporting a local lyric/timing/mismatch problem, missing MC translation, asking agent to analyze or patch a cue/time range, or asking to continue subtitle work after human edits. Enforces current SRT as the sole source of truth, local-only patches, write-before-read validation, patch dry-run boundary checks, MC translation handling, and no full regeneration from audit/state/old outputs.
---

# Live Subtitle Human Review

## Core Rule

Treat the human-edited subtitle file (`.ass` or `.srt`) as the only authoritative subtitle file during review. Do not regenerate the whole subtitle, do not render subtitles from audit/state files, and do not overwrite human timing/text changes.

If this skill conflicts with an auto-final or ASR generation workflow, this skill wins for the target SRT.

This is route 4 of the live subtitle workflow. Routes 1-3 are intake/cleaning, source-only generation, and isolated comparison. Once route 4 starts, the current SRT on disk is the sole subtitle source of truth; the ASR alignment core five, audit, coverage, state, reviewer reports, and feedback notes are evidence or tracking only.

Do not delegate human feedback to a separate Feedback Agent workflow. Handle it here as an analysis-only request, patch proposal, or bounded local edit.

## Default Mode

Unless the user explicitly says to apply changes, analyze first and avoid editing the SRT.

Accepted user modes:

- `只分析`: read evidence and report findings only.
- `给补丁建议`: provide exact cue edits or a patch plan, but do not write.
- `直接局部修改`: edit only the specified local range after validation.

If the mode is unclear and the request may modify the active human-edited SRT, default to `只分析`.

## Required Inputs

Prefer user feedback that includes:

- target SRT path, or the known active project SRT if already established;
- cue numbers plus time range, for example `80-92 / 00:10:19-00:11:11`;
- problem type: `歌词错配`, `疑似即兴`, `时间轴偏移`, `应删除`, `漏歌词`, `MC/喊话`, `翻译问题`;
- requested mode: `只分析`, `给补丁建议`, or `直接局部修改`.

Cue numbers are unstable after human deletion or merge. Use time range and surrounding text as the stronger locator.

## Workflow

1. Read the project `README.md` when working inside a live subtitle project.
2. If the user gives only a live name, locate the project at `live/<livename>/`; if the user gives a file path, resolve the project root upward from that file before reading evidence.
3. Read the current target SRT from disk, not from previous conversation memory.
4. Read only the requested cue/time range plus nearby context, usually 3-5 cues before and after.
5. Check `git diff` for the target SRT before editing. Treat existing diff as likely human work.
6. Use lyrics, cleaned ASR, source ASR, and web verification only as evidence for the local issue.
7. Decide whether the issue is lyric mismatch, live arrangement, ad-lib, ASR error, missing lyric, timing-only, invalid cue, or uncertain.
8. If editing is allowed, re-read the target range immediately before writing and confirm it still matches the analyzed text.
9. Before writing, produce a dry-run impact summary: deleted cue ids/time range/text, inserted cue ids/time range/text, earliest and latest affected time, track/block labels if known, whether the patch crosses the requested range, and any new gap over 5 seconds. Abort if impact exceeds the requested local range.
10. Apply the smallest possible patch to the current SRT. Do not renumber unrelated cues or normalize the whole file.
11. After editing, show the exact changed cue/dialogue range and run a narrow validation. When patching a multi-track `.ass` file, run `python ./gemini_hybrid_asr.py --audit-ass <target.ass>` to verify zero formatting regressions, no overlaps, and no neighboring lyric order inversions.

## Report Sync From SRT Diff

When audit/risk/coverage/uncertain report files exist and the current SRT has human or agent edits, use the SRT git diff to reconcile reports after the local subtitle repair.

Use git diff as a locator, not as semantic truth:

- Read the current SRT hash before analysis and after editing.
- Use `git diff -- <target.srt>` or a recorded base revision/hash to identify changed cue blocks, time ranges, deletions, insertions, and text-only edits.
- Re-read the current SRT blocks by cue id plus time range before updating any report. Deleted or renumbered cue ids are unstable; time range and neighboring text are stronger locators.
- For each changed range, reclassify the issue from current SRT, source/cleaned ASR, lyrics, and web verification when needed: lyric correction, lyrics-source correction, timing-only edit, deletion of invalid cue, MC translation, unresolved risk, or human override.
- Update only affected rows in audit/coverage/risk/uncertain files. Do not regenerate whole reports from old state.
- When updating audit rows, preserve the assembler canonical columns: `cue_id, source_row, time_range, block, block_type, track, coverage_status, action, confidence, evidence, risk, text_zh, text_original`; map legacy aliases once instead of maintaining a second schema.
- If a report row is no longer valid, mark it as corrected/superseded or replace the affected row with the current conclusion; do not leave old high-risk labels that contradict the current SRT.
- Record `report-sync-from-srt-diff`, previous SRT hash, current SRT hash, affected cue/time range, and remaining risk in the report or state when those files exist.
- If the diff crosses multiple songs, includes broad renumbering, or cannot be mapped back to current SRT blocks, stop report sync and write a short manual-review note instead of rewriting reports.

## Write Safety

Before modifying an active SRT:

- capture file modified time or hash;
- capture the exact current cue blocks being edited;
- re-read before write;
- if the file changed, stop and report that the human may have edited concurrently;
- never write broad generated output over the file.

Do not use `git reset`, `git checkout --`, full subtitle builders, or audit-to-SRT scripts to repair a local problem unless the user explicitly asks for a restore operation and the exact target is confirmed.

## Patch Guardrails

- Do not patch SRT by list index slices such as `cues[:78] + replacement + cues[99:]`.
- Locate replacement targets by exact current cue blocks and explicit time range. Require the current block text/time to match before writing.
- The target range must be bounded by time and, when known, by track/block. If a patch touches the next song, MC, or interlude, stop unless the user requested that expanded range.
- Validate against semantic loss, not only SRT syntax: detect newly created long gaps, removed lyric-bearing cues, changed neighboring track text, and audit/coverage entries that claim `in-srt` while no matching SRT cue exists.
- If cue renumbering is necessary after insertion/deletion, renumber only mechanically after the edited range and report that no downstream text/time was changed.

## Evidence Rules

- Current SRT: authoritative for existing timing, cue deletion, merges, and manual text.
- Source/cleaned ASR: evidence for what the recognizer heard; not authoritative subtitle text.
- Lyrics files and web sources: evidence for official lyrics and live versions.
- Audit/state/coverage/uncertain lists: tracking aids only; never a source for rebuilding subtitle text.
- Old agent outputs, reference answers, `old-agent`, `别读`, `勿读`, `do-not-read`, `ground-truth`, and similar paths are pollution sources unless the user explicitly requests comparison.

When ASR and lyrics differ, verify lyric version first, then judge live arrangement, ad-lib, cut, weak vocal, MC insertion, or ASR error. Mark uncertain cases instead of forcing a confident fix.

If a placeholder such as `ASR 候选` appears inside a song block, do not assume it is MC or free-form ad-lib. First check whether the local lyric file is incomplete or wrong, especially when the placeholder range starts after the apparent end of the local LRC but before the next song/MC, or when two adjacent local lyric lines have a long ASR-bearing gap and the following lyrics are shifted early. If external lyrics confirm a missing verse/bridge/refrain/tail, treat the repair as a lyric-source correction plus local subtitle patch; keep the current SRT timing authoritative.

## MC Translation During Review

When the user reports missing MC translation or a cue contains placeholder text such as `ASR 候选`, `MC 口播待补`, or `需听辨翻译`:

1. Treat it as a local translation repair, not a full subtitle regeneration.
2. Read the current SRT cue range plus surrounding context, then read source/cleaned ASR for the same time range.
3. Translate the MC naturally into Chinese while preserving uncertain Japanese terms, names, song titles, audience calls, and jokes.
4. If ASR is clearly wrong or incomplete, write a cautious translation with `（听辨不明）` only for the unclear phrase, not for the entire cue.
5. Do not delete MC cues just because they are not lyrics.
6. For long MC, split only when the current timing already supports it or the user asks for timing edits.

## Output

For analysis-only responses, include:

- checked cue/time range;
- current SRT text summary;
- evidence used;
- conclusion and confidence;
- recommended local action;
- cues that remain uncertain.

For applied edits, include:

- changed file;
- changed cue numbers and time range;
- what changed;
- validation performed;
- any remaining manual review points.

When useful, write a separate report under `asr-analysis/reports/feedback-XX.md` or a patch note under `asr-analysis/patches/feedback-XX.patch.md`. Do not treat reports as future subtitle sources.

## Prohibited

- Do not regenerate the whole SRT during human review.
- Do not rebuild SRT from audit, state, coverage, or uncertain-cues files.
- Do not replace user-adjusted timings outside the requested range.
- Do not delete low-confidence or strange cues unless the user requested deletion or the local evidence is clear.
- Do not assume cue numbers are stable after human edits.
- Do not silently read old/reference/answer directories for generation.
