# -*- coding: utf-8 -*-
"""
L1 复调/漏主音高风险自动检出 + L2 多模态音频双声部听辨复核引擎。

工作流定位：
- L1（零网络开销）：在最终盲对齐完成后，结合 `final_cues`、`summaries_final` 与
  未消费 ASR 词 (`leftover_words`)，自动锁定最可能存在“主音与和声同时唱不同歌词（复调）”
  或“网易云 LRC 漏主音/错位挤压”的少数短高风险片段（通常 20~55s）。
- L2（定向多模态音频听辨）：仅对 L1 锁定的高风险短片段切出 192kbps 立体声原混音 MP3，
  调用 Gemini 多模态音频理解（Interactions API + 严格 JSON Schema），直接听辨原声场，
  分离输出主唱 (`lead_lines`) 与和声叠唱 (`harmony_lines`) 及其精确时间轴和中文译文，
  支持断点缓存复用，并自动合流至最终多轨 ASS 字幕。
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .aligner import format_srt_time, norm_ja
from .api_client import DEFAULT_POLYPHONY_MODEL, GeminiTranscribeClient
from .audio_ops import cut_stereo_mp3_clip

POLYPHONY_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "has_polyphony": {
            "type": "boolean",
            "description": "True if this clip contains overlapping lead + backing vocals singing DIFFERENT lyrics simultaneously, OR if the local LRC clearly missed lead vocal lines causing timing shift/squeeze.",
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
            "description": "Overall confidence based on audio clarity.",
        },
        "diagnosis": {
            "type": "string",
            "description": "Concise Chinese diagnosis explaining what the lead vocal sings vs what backing/harmony vocals sing, and what was missing or shifted in the local LRC.",
        },
        "lead_lines": {
            "type": "array",
            "description": "Lead vocal lines actually sung by the main singer in chronological order, using clip-relative seconds.",
            "items": {
                "type": "object",
                "properties": {
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "text_original": {"type": "string"},
                    "text_zh": {"type": "string"},
                },
                "required": ["start_sec", "end_sec", "text_original", "text_zh"],
            },
        },
        "harmony_lines": {
            "type": "array",
            "description": "Backing/harmony vocal lines singing DIFFERENT lyrics overlapping with lead vocals (omit pure unison/octave doubling of identical words).",
            "items": {
                "type": "object",
                "properties": {
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "text_original": {"type": "string"},
                    "text_zh": {"type": "string"},
                },
                "required": ["start_sec", "end_sec", "text_original", "text_zh"],
            },
        },
    },
    "required": ["has_polyphony", "confidence", "diagnosis", "lead_lines", "harmony_lines"],
}


def _count_meaningful_words(words: list[dict], lo: float, hi: float) -> list[dict]:
    out = []
    for w in words:
        st = float(w.get("start", 0.0))
        if lo <= st <= hi and len(norm_ja(str(w.get("text", "")))) >= 1:
            out.append(w)
    return out


def detect_polyphony_candidates(
    final_cues: list[dict],
    summaries_final: list[dict],
    leftover_words: list[dict],
    total_dur: float,
    max_windows: int = 6,
) -> list[dict]:
    """
    L1 复调 / LRC 漏主音高风险自动检出器：
    扫描每首已对齐曲目，识别三类高信号异常：
      1. squeeze_with_unconsumed_vocal：出现连续 >=2 条短于 0.45s 的 LRC 挤压塌陷，
         且周边 [-8s, +22s] 存在未消费实唱词（如《Until I Die》尾声复调）。
      2. tail_unconsumed_vocal：曲尾结束后 25s 内仍有密集未消费实唱词（复调尾奏/现场加唱）。
      3. unanchored_with_vocal：内部大跨度或压缩告警段内夹杂 >=8 个未消费实唱词。
    返回按优先级排序、去重合并后的候选窗列表（单窗 <= 55s）。
    """
    song_cues = [c for c in final_cues if str(c.get("src", "")) != "asr_mc"]
    ok_songs = [s for s in summaries_final if s.get("status") == "ok" and "start_sec" in s]
    raw_cands: list[dict] = []

    for idx, s in enumerate(ok_songs):
        song_name = str(s["song"])
        s_st = float(s["start_sec"])
        s_ed = float(s["end_sec"])
        next_st = float(ok_songs[idx + 1]["start_sec"]) if idx + 1 < len(ok_songs) else total_dur

        sc = [c for c in song_cues if s_st - 2.0 <= float(c["start"]) <= s_ed + 2.0]
        sc.sort(key=lambda x: float(x["start"]))

        # --- 信号 1：LRC 连续挤压塌陷 + 周边未消费实唱词 ---
        i = 0
        while i < len(sc):
            dur_i = float(sc[i]["end"]) - float(sc[i]["start"])
            if dur_i < 0.45:
                j = i
                while j + 1 < len(sc) and (
                    (float(sc[j + 1]["end"]) - float(sc[j + 1]["start"])) < 0.45
                    or (float(sc[j + 1]["start"]) - float(sc[j]["end"])) < 0.25
                ):
                    if (float(sc[j + 1]["end"]) - float(sc[j + 1]["start"])) >= 1.2:
                        break
                    j += 1
                cluster_len = j - i + 1
                if cluster_len >= 2:
                    c_lo = float(sc[i]["start"])
                    c_hi = float(sc[j]["end"])
                    near_left = _count_meaningful_words(
                        leftover_words,
                        max(s_st, c_lo - 8.0),
                        min(next_st - 2.0, c_hi + 22.0),
                    )
                    if len(near_left) >= 4 or cluster_len >= 3:
                        w_lo = max(0.0, max(s_st - 2.0, c_lo - 6.0))
                        last_left_end = max((float(w["end"]) for w in near_left), default=c_hi)
                        w_hi = min(total_dur, min(next_st - 1.5, max(c_hi + 8.0, last_left_end + 3.0)))
                        if w_hi <= w_lo + 1.0:
                            i = j + 1
                            continue
                        score = 100 + cluster_len * 10 + min(40, len(near_left) * 2)
                        raw_cands.append(
                            {
                                "song": song_name,
                                "start_sec": w_lo,
                                "end_sec": w_hi,
                                "reason": f"squeeze({cluster_len}L)+unconsumed({len(near_left)}w)",
                                "score": score,
                            }
                        )
                i = j + 1
            else:
                i += 1

        # --- 信号 2：曲尾后密集未消费唱词（尾奏复调 / 现场加唱） ---
        tail_hi_limit = min(next_st - 3.0, s_ed + 28.0)
        if tail_hi_limit > s_ed + 3.0:
            tail_left = _count_meaningful_words(leftover_words, s_ed - 2.0, tail_hi_limit)
            if len(tail_left) >= 6:
                span = float(tail_left[-1]["end"]) - float(tail_left[0]["start"])
                if span >= 3.0:
                    w_lo = max(0.0, s_ed - 10.0)
                    w_hi = min(total_dur, min(next_st - 1.5, float(tail_left[-1]["end"]) + 3.5))
                    score = 70 + min(40, len(tail_left) * 2)
                    raw_cands.append(
                        {
                            "song": song_name,
                            "start_sec": w_lo,
                            "end_sec": w_hi,
                            "reason": f"tail_unconsumed({len(tail_left)}w,{span:.1f}s)",
                            "score": score,
                        }
                    )

        # --- 信号 3：内部压缩或无锚告警段内夹杂高密度未消费实唱词 ---
        for w in s.get("unanchored_drift_warnings") or []:
            w_reason = str(w.get("reason", ""))
            w_st = float(w.get("start_sec", s_st))
            w_ed = float(w.get("end_sec", s_ed))
            lo_w, hi_w = min(w_st, w_ed), max(w_st, w_ed)
            in_left = _count_meaningful_words(leftover_words, lo_w - 4.0, hi_w + 4.0)
            if (w_reason == "compressed_gap" and len(in_left) >= 3) or len(in_left) >= 10:
                score = 80 if w_reason == "compressed_gap" else (55 + min(30, len(in_left)))
                raw_cands.append(
                    {
                        "song": song_name,
                        "start_sec": max(0.0, lo_w - 5.0),
                        "end_sec": min(total_dur, min(next_st - 1.5, hi_w + 5.0)),
                        "reason": f"{w_reason}+unconsumed({len(in_left)}w)",
                        "score": score,
                    }
                )

    if not raw_cands:
        return []

    # 按曲目与时间合并邻近候选窗，并限制单窗 <= 55s
    raw_cands.sort(key=lambda x: (x["start_sec"], x["end_sec"]))
    merged: list[dict] = []
    for cand in raw_cands:
        if (
            merged
            and merged[-1]["song"] == cand["song"]
            and cand["start_sec"] <= merged[-1]["end_sec"] + 8.0
            and (max(merged[-1]["end_sec"], cand["end_sec"]) - merged[-1]["start_sec"]) <= 55.0
        ):
            merged[-1]["end_sec"] = max(merged[-1]["end_sec"], cand["end_sec"])
            merged[-1]["reason"] += " + " + cand["reason"]
            merged[-1]["score"] = max(merged[-1]["score"], cand["score"]) + 10
        else:
            item = dict(cand)
            if item["end_sec"] - item["start_sec"] > 55.0:
                item["end_sec"] = item["start_sec"] + 55.0
            if item["end_sec"] - item["start_sec"] >= 8.0:
                merged.append(item)

    # 选出最高优先级的前 max_windows 个，再按时间顺序返回
    merged.sort(key=lambda x: -x["score"])
    selected = sorted(merged[:max_windows], key=lambda x: x["start_sec"])
    for item in selected:
        item["start"] = format_srt_time(item["start_sec"])[:8]
        item["end"] = format_srt_time(item["end_sec"])[:8]
        item["duration_sec"] = round(item["end_sec"] - item["start_sec"], 1)
    return selected


def _build_l2_prompt(
    song_name: str,
    clip_dur: float,
    lrc_context: list[str],
    asr_context: list[str],
    reason: str,
) -> str:
    lrc_block = "\n".join(f"  - {ln}" for ln in lrc_context[:25]) or "  (none)"
    asr_block = "\n".join(f"  - {ln}" for ln in asr_context[:25]) or "  (none)"
    return (
        f"You are an expert live concert audio analyst specializing in bilingual Japanese/English live vocals.\n"
        f"Song: {song_name}\n"
        f"Clip duration: {clip_dur:.2f} seconds (timestamps MUST be relative to this clip: 0.0 to {clip_dur:.2f}).\n"
        f"Trigger reason: {reason}\n\n"
        f"Reference local LRC lines around this window (MAY be incomplete, missing lead vocal lines, or only contain backing harmony):\n"
        f"{lrc_block}\n\n"
        f"Reference single-track ASR words heard around this window:\n"
        f"{asr_block}\n\n"
        f"TASK:\n"
        f"1. Listen carefully to the ACTUAL stereo live audio clip. Do NOT blindly copy the reference LRC if the singer actually sings different or additional lead lines.\n"
        f"2. Identify whether there is genuine polyphony (main lead singer and backing/harmony vocal singing DIFFERENT lyrics at the same time) OR missing/shifted lead lines compared to the local LRC.\n"
        f"3. Output precise clip-relative timestamps (`start_sec`, `end_sec`) for:\n"
        f"   - `lead_lines`: all vocal lines sung by the main lead singer.\n"
        f"   - `harmony_lines`: ONLY backing/harmony vocal lines that sing DIFFERENT lyrics simultaneously with the lead (do NOT duplicate pure unison/octave doubling of identical words).\n"
        f"4. Provide accurate, natural Simplified Chinese translation (`text_zh`) for EVERY line (no Japanese kana in `text_zh`, no placeholders).\n"
        f"5. If the clip is purely instrumental or has NO polyphony and NO missing/shifted lyrics, set `has_polyphony: false` and return empty arrays.\n"
    )


def _sanitize_l2_lines(raw_lines: list[dict], window_start: float, clip_dur: float) -> list[dict]:
    cleaned: list[dict] = []
    for item in raw_lines or []:
        try:
            st = float(item["start_sec"])
            ed = float(item["end_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        orig = str(item.get("text_original") or "").strip()
        zh = str(item.get("text_zh") or "").strip()
        if not orig or not zh:
            continue
        if st < -0.5 or st > clip_dur + 0.5:
            continue
        st = max(0.0, min(clip_dur, st))
        ed = max(st + 0.30, min(clip_dur + 0.5, ed))
        cleaned.append(
            {
                "start": round(window_start + st, 3),
                "end": round(window_start + ed, 3),
                "rel_start": round(st, 3),
                "rel_end": round(ed, 3),
                "text_original": orig,
                "text_zh": zh,
            }
        )
    cleaned.sort(key=lambda x: (x["start"], x["end"]))
    return cleaned


def prepare_polyphony_local_tasks(
    ffmpeg_bin: str,
    source_media: Path,
    candidates: list[dict],
    final_cues: list[dict],
    words_final: list[dict],
    review_dir: Path,
    audio_stream_spec: str = "0:a:0",
) -> tuple[list[dict], list[dict]]:
    """
    L2 默认本地模式（零额外网络 API 调用）：
    仅针对 L1 检出的高风险复调/漏主音短段，切出 192kbps 立体声原混音 MP3 并打包上下文，
    供 Agent 在下游精修阶段直接用 read_file 亲耳听辨双声部。
    若对应 `<tag>.resolved.json` 已由 Agent 本地听辨并落盘，则直接复用为已解决复调结果。
    返回 (tasks_list, resolved_overlays_list)。
    """
    if not candidates:
        return [], []

    review_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[dict] = []
    resolved: list[dict] = []

    for idx, cand in enumerate(candidates):
        lo = float(cand["start_sec"])
        hi = float(cand["end_sec"])
        dur = max(1.0, hi - lo)
        tag = f"poly_{idx:02d}_{int(lo):05d}_{int(hi):05d}"
        clip_mp3 = review_dir / f"{tag}.mp3"
        resolved_json = review_dir / f"{tag}.resolved.json"

        if not (clip_mp3.exists() and clip_mp3.stat().st_size > 2000):
            cut_stereo_mp3_clip(
                ffmpeg_bin=ffmpeg_bin,
                source_media=source_media,
                start_sec=lo,
                dur_sec=dur,
                out_mp3=clip_mp3,
                audio_stream_spec=audio_stream_spec,
            )

        lrc_ctx = [
            f"[{max(0.0, float(c['start']) - lo):.1f}s~{max(0.0, float(c['end']) - lo):.1f}s] "
            f"{c.get('ja', '')} // {c.get('zh', '')}"
            for c in final_cues
            if str(c.get("src", "")) != "asr_mc"
            and float(c["end"]) >= lo - 2.0
            and float(c["start"]) <= hi + 2.0
        ]
        win_words = [w for w in words_final if lo <= float(w["start"]) <= hi]
        asr_ctx: list[str] = []
        buf_txt: list[str] = []
        buf_st: float | None = None
        for w in win_words:
            wst = float(w["start"]) - lo
            if buf_st is None:
                buf_st = wst
            if wst - buf_st > 4.0 and buf_txt:
                asr_ctx.append(f"[{buf_st:.1f}s] {' '.join(buf_txt)}")
                buf_txt = []
                buf_st = wst
            buf_txt.append(str(w["text"]))
        if buf_txt and buf_st is not None:
            asr_ctx.append(f"[{buf_st:.1f}s] {' '.join(buf_txt)}")

        is_done = resolved_json.exists()
        if is_done:
            rec = json.loads(resolved_json.read_text(encoding="utf-8"))
            resolved.append(rec)

        tasks.append(
            {
                "tag": tag,
                "song": cand["song"],
                "window_start": round(lo, 3),
                "window_end": round(hi, 3),
                "start": cand["start"],
                "end": cand["end"],
                "duration_sec": round(dur, 1),
                "trigger_reason": cand["reason"],
                "audio_mp3": str(clip_mp3),
                "resolved_json": str(resolved_json),
                "status": "resolved" if is_done else "pending_agent_listen",
                "lrc_context": lrc_ctx,
                "asr_context": asr_ctx,
            }
        )

    return tasks, resolved


def run_polyphony_l2_review(
    ffmpeg_bin: str,
    source_media: Path,
    candidates: list[dict],
    final_cues: list[dict],
    words_final: list[dict],
    review_dir: Path,
    client: GeminiTranscribeClient,
    polyphony_model: str = DEFAULT_POLYPHONY_MODEL,
    audio_stream_spec: str = "0:a:0",
    clean_remote_files: bool = True,
) -> list[dict]:
    """
    对 L1 检出的高风险复调窗口执行 L2 多模态音频听辨复核（支持断点缓存复用）。
    返回每个窗口的结构化复核结果列表。
    """
    if not candidates:
        return []

    review_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for idx, cand in enumerate(candidates):
        lo = float(cand["start_sec"])
        hi = float(cand["end_sec"])
        dur = max(1.0, hi - lo)
        tag = f"poly_{idx:02d}_{int(lo):05d}_{int(hi):05d}"
        cache_json = review_dir / f"{tag}.json"
        clip_mp3 = review_dir / f"{tag}.mp3"

        if cache_json.exists():
            cached = json.loads(cache_json.read_text(encoding="utf-8"))
            status = "复调命中" if cached.get("has_polyphony") else "无复调"
            print(
                f"  [L2复核缓存] {tag} ({cand['song']} {cand['start']}~{cand['end']}) -> {status} "
                f"(lead={len(cached.get('lead_lines', []))}, harm={len(cached.get('harmony_lines', []))})",
                flush=True,
            )
            results.append(cached)
            continue

        if not (clip_mp3.exists() and clip_mp3.stat().st_size > 2000):
            cut_stereo_mp3_clip(
                ffmpeg_bin=ffmpeg_bin,
                source_media=source_media,
                start_sec=lo,
                dur_sec=dur,
                out_mp3=clip_mp3,
                audio_stream_spec=audio_stream_spec,
            )

        # 收集该窗口附近的参考 LRC 与单轨 ASR 上下文
        lrc_ctx = [
            f"[{max(0.0, float(c['start']) - lo):.1f}s~{max(0.0, float(c['end']) - lo):.1f}s] "
            f"{c.get('ja', '')} // {c.get('zh', '')}"
            for c in final_cues
            if str(c.get("src", "")) != "asr_mc"
            and float(c["end"]) >= lo - 2.0
            and float(c["start"]) <= hi + 2.0
        ]
        # 按每秒合并窗口内单轨 ASR 词以便可读
        win_words = [w for w in words_final if lo <= float(w["start"]) <= hi]
        asr_ctx: list[str] = []
        buf_txt: list[str] = []
        buf_st: float | None = None
        for w in win_words:
            wst = float(w["start"]) - lo
            if buf_st is None:
                buf_st = wst
            if wst - buf_st > 4.0 and buf_txt:
                asr_ctx.append(f"[{buf_st:.1f}s] {' '.join(buf_txt)}")
                buf_txt = []
                buf_st = wst
            buf_txt.append(str(w["text"]))
        if buf_txt and buf_st is not None:
            asr_ctx.append(f"[{buf_st:.1f}s] {' '.join(buf_txt)}")

        prompt = _build_l2_prompt(
            song_name=cand["song"],
            clip_dur=dur,
            lrc_context=lrc_ctx,
            asr_context=asr_ctx,
            reason=cand["reason"],
        )

        print(
            f"  [L2多模态听辨] {tag} ({cand['song']} {cand['start']}~{cand['end']}, {dur:.1f}s, {polyphony_model}) | {cand['reason']}",
            flush=True,
        )
        try:
            uploaded = client.upload_audio(clip_mp3, mime_type="audio/mpeg")
            try:
                raw_res, used_model = client.analyze_audio_json(
                    file_uri=uploaded["uri"],
                    prompt=prompt,
                    json_schema=POLYPHONY_RESPONSE_SCHEMA,
                    mime_type="audio/mpeg",
                    model=polyphony_model,
                    tag=tag,
                )
            finally:
                if clean_remote_files and uploaded.get("name"):
                    client.delete_file_quiet(uploaded["name"])
        except Exception as exc:
            print(f"    -> [L2安全降级] {tag} 复核失败，保留 L1 原轨道继续: {str(exc)[:140]}", flush=True)
            results.append(
                {
                    "tag": tag,
                    "song": cand["song"],
                    "window_start": round(lo, 3),
                    "window_end": round(hi, 3),
                    "start": cand["start"],
                    "end": cand["end"],
                    "duration_sec": round(dur, 1),
                    "trigger_reason": cand["reason"],
                    "model": polyphony_model,
                    "has_polyphony": False,
                    "confidence": "low",
                    "diagnosis": f"L2 API 复核失败已安全降级: {str(exc)[:200]}",
                    "lead_lines": [],
                    "harmony_lines": [],
                    "error": str(exc)[:300],
                }
            )
            continue

        lead_lines = _sanitize_l2_lines(raw_res.get("lead_lines") or [], lo, dur)
        harm_lines = _sanitize_l2_lines(raw_res.get("harmony_lines") or [], lo, dur)
        has_poly = bool(raw_res.get("has_polyphony")) and bool(lead_lines or harm_lines)
        confidence = str(raw_res.get("confidence") or "low").lower()
        if confidence not in ("high", "medium", "low"):
            confidence = "low"

        record = {
            "tag": tag,
            "song": cand["song"],
            "window_start": round(lo, 3),
            "window_end": round(hi, 3),
            "start": cand["start"],
            "end": cand["end"],
            "duration_sec": round(dur, 1),
            "trigger_reason": cand["reason"],
            "model": used_model,
            "has_polyphony": has_poly,
            "confidence": confidence,
            "diagnosis": str(raw_res.get("diagnosis") or "").strip(),
            "lead_lines": lead_lines,
            "harmony_lines": harm_lines,
        }
        cache_json.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        status = "复调命中" if has_poly else "无复调"
        print(
            f"    -> {status} (conf={confidence}) | lead={len(lead_lines)} harm={len(harm_lines)} | {record['diagnosis'][:80]}",
            flush=True,
        )
        results.append(record)

    return results
