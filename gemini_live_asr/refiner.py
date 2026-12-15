# -*- coding: utf-8 -*-
"""
纯人声前置 CTC 自动精校、RMS 能量尾音定界与 MC 内部微空洞 VAD 扫描模块。

核心价值：
1. 纯人声专供物理对齐（绝不用于整场 Gemini 转录，避免长间奏相位幻觉）：
   - 前置 CTC 自动修正高置信起唱偏差（±30ms 级）并补足早灭尾音；
   - 基于 50ms 帧纯人声 RMS 能量包络自适应追踪长拖音真实衰减终点（如 7s~9.5s 尾音），
     同时在长间奏前人声静默时利落收尾，绝不挂屏吞掉紧随 MC；
2. MC 内部微空洞扫描（5.5s~25.0s）：精准捕获轻声抒情独白漏句（如钢琴伴奏下漏录的 10s 台词），
   自动回送短窗补录。
"""
from __future__ import annotations

import array
import math
import subprocess
from pathlib import Path
from typing import Any

from .audio_ops import measure_speech_activity
from .forced_aligner import run_mms_ctc_alignment
from .merger import norm_ja


def decode_vocal_rms_envelope(
    ffmpeg_bin: str,
    vocal_media: Path,
    frame_ms: int = 50,
    audio_stream_spec: str = "0:a:0",
) -> tuple[list[float], float]:
    """
    一次性将纯人声音频解码为 8kHz mono 并按 frame_ms (默认 50ms) 计算短时 RMS dBFS 序列。
    96 分钟音频仅耗时 ~1.5s，返回 (frame_dbs, frame_sec)。
    """
    sr = 8000
    frame_samples = max(80, int(sr * frame_ms / 1000))
    frame_sec = frame_samples / float(sr)

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(vocal_media),
        "-map",
        audio_stream_spec,
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < frame_samples * 2:
        return [], frame_sec

    pcm = array.array("h")
    pcm.frombytes(proc.stdout[: (len(proc.stdout) // 2) * 2])
    n_frames = len(pcm) // frame_samples
    inv_scale = 1.0 / (frame_samples * 32768.0 * 32768.0)

    dbs: list[float] = []
    for i in range(n_frames):
        base = i * frame_samples
        seg = pcm[base : base + frame_samples]
        s2 = sum(v * v for v in seg)
        dbs.append(10.0 * math.log10(s2 * inv_scale + 1e-12))
    return dbs, frame_sec


def refine_cue_tail_with_rms(
    start_sec: float,
    end_sec: float,
    next_start_sec: float,
    frame_dbs: list[float],
    frame_sec: float,
    is_interp: bool = False,
    ctc_end_sec: float | None = None,
) -> tuple[float, str]:
    """
    依据纯人声 50ms RMS 包络对单条后方存在空隙的歌词做声学尾音定界：
    1. 拖音延长：若 end_sec 处纯人声仍显著高于噪底，顺延追踪到人声持续跌落静默 0.30s 处 + 0.15s；
    2. 挂屏收束：若长插值句在唱完后静默超过 0.85s，提前干净收尾至真实静默点 + 0.25s。
    """
    if not frame_dbs or frame_sec <= 0:
        return end_sec, "none"

    n_f = len(frame_dbs)
    max_end = min(next_start_sec - 0.10, start_sec + 11.20)
    if max_end <= start_sec + 0.45:
        return min(end_sec, max_end), "none"

    # 取局部前后 15s 的 12% 分位作为局部噪底（适配全场动态）
    loc_lo = max(0, int((start_sec - 10.0) / frame_sec))
    loc_hi = min(n_f, int((max_end + 10.0) / frame_sec))
    loc_slice = sorted(frame_dbs[loc_lo:loc_hi])
    if not loc_slice:
        return end_sec, "none"
    noise_floor = loc_slice[max(0, int(len(loc_slice) * 0.12))]
    # 纯人声活跃门槛：高于局部噪底 +13dB 且至少 -35 dBFS
    active_thr = max(-35.0, min(-20.0, noise_floor + 13.0))

    # 同时参考当前句内部自身人声峰值，防止伴奏微漏导致门限过低
    body_lo = max(0, int(start_sec / frame_sec))
    body_hi = min(n_f, max(body_lo + 2, int(end_sec / frame_sec)))
    body_peak = max(frame_dbs[body_lo:body_hi]) if body_hi > body_lo else -25.0
    if body_peak > -25.0:
        active_thr = max(active_thr, body_peak - 20.0)

    # A. 检查是否处于拖音未唱完（end_sec 后方有 >=1.2s 空隙，且当前结尾处人声仍明显活跃）
    gap_after = next_start_sec - end_sec
    if gap_after >= 1.20 and max_end > end_sec + 0.25:
        idx_cur = min(n_f - 1, max(0, int(end_sec / frame_sec)))
        idx_max = min(n_f - 1, max(idx_cur, int(max_end / frame_sec)))
        # 确认当前结尾附近（±150ms）确实还在发声，才往后追拖音（避免跨静音段误连下一段人声/MC）
        near_lo = max(0, idx_cur - 3)
        near_hi = min(n_f, idx_cur + 2)
        if any(frame_dbs[k] >= active_thr for k in range(near_lo, near_hi)):
            silent_run = 0
            last_active = idx_cur
            # 连续静默满 6 帧 (0.30s) 视为尾音真正结束
            for k in range(idx_cur, idx_max + 1):
                if frame_dbs[k] >= active_thr:
                    last_active = k
                    silent_run = 0
                else:
                    silent_run += 1
                    if silent_run >= 6:
                        break
            new_end = round(min(max_end, (last_active + 1) * frame_sec + 0.15), 3)
            if new_end > end_sec + 0.25:
                return new_end, "rms_extend"

    # B. 检查长插值挂屏（dur >= 4.5s 且尾部大段静默 >= 0.90s）
    if is_interp and (end_sec - start_sec) >= 4.50:
        min_keep = max(start_sec + 2.20, (ctc_end_sec + 0.20) if ctc_end_sec else (start_sec + 2.50))
        idx_min = min(n_f - 1, max(0, int(min_keep / frame_sec)))
        idx_end = min(n_f - 1, max(idx_min, int(end_sec / frame_sec)))
        last_active = idx_min
        for k in range(idx_end, idx_min - 1, -1):
            if frame_dbs[k] >= active_thr:
                last_active = k
                break
        silent_tail = end_sec - (last_active + 1) * frame_sec
        if silent_tail >= 0.90:
            trimmed = round(max(min_keep, (last_active + 1) * frame_sec + 0.25), 3)
            if trimmed < end_sec - 0.35:
                return trimmed, "rms_trim"

    return end_sec, "none"


def refine_song_cues_with_ctc_and_rms(
    song_cues: list[dict],
    mc_cues: list[dict],
    source_media: Path,
    ffmpeg_bin: str,
    audio_stream_spec: str = "0:a:0",
    vocal_media: Path | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """
    预对齐后置纯人声 CTC 物理精校 + RMS 尾音定界：
    1. 在纯人声（优先）或原混音上对全部歌曲句运行 MMS_FA 强制对齐；
    2. 对高置信单句自动精校起唱（ctc_start - 0.04s）与早灭尾音（ctc_end + 0.22s）；
    3. 当存在纯人声时，对拖音句与长插值挂屏句执行 50ms RMS 能量尾音定界；
    4. 严格维持全片底部视觉区（song_cues + mc_cues）单调不重叠与安全最小持续时间。
    """
    if not song_cues:
        return song_cues, {"enabled": False, "reason": "no_song_cues"}

    # 为 CTC 构建临时输入结构（lineno 为 song_cues 下标）
    ctc_inputs = [
        {
            "lineno": idx,
            "track": "Main",
            "start": float(c["start"]),
            "end": float(c["end"]),
            "text": str(c.get("ja", "")),
        }
        for idx, c in enumerate(song_cues)
    ]

    ctc_raw = run_mms_ctc_alignment(
        cues=ctc_inputs,
        source_media=source_media,
        audio_stream_spec=audio_stream_spec,
        prefer_vocal_track=True,
        pad_sec=5.0,
        explicit_vocal_media=vocal_media,
    )
    if ctc_raw.get("status") != "ok":
        return song_cues, {
            "enabled": False,
            "reason": f"ctc_{ctc_raw.get('status')}",
            "detail": ctc_raw.get("reason", ""),
        }

    used_vocal = bool(ctc_raw.get("used_vocal"))
    ctc_media = Path(ctc_raw["media"]) if ctc_raw.get("media") else vocal_media
    ctc_by_idx = {int(r["lineno"]): r for r in ctc_raw.get("results", [])}

    # 纯人声下置信分可信度更高；原混音下适当提高门槛防误修
    start_score_thr = 0.22 if used_vocal else 0.30
    end_score_thr = 0.18 if used_vocal else 0.24

    refined = [dict(c) for c in song_cues]
    start_adjusted = 0
    end_ctc_extended = 0
    end_rms_extended = 0
    end_rms_trimmed = 0

    # 构建所有非歌曲 MC 起点列表，确保歌曲尾音延长绝不撞到紧随的真实曲间 MC
    mc_starts = sorted(float(m["start"]) for m in mc_cues)

    def next_boundary(idx: int, cur_st: float, cur_ed: float, *, include_mc: bool = True) -> float:
        cand = refined[idx + 1]["start"] if (idx + 1 < len(refined)) else (cur_ed + 30.0)
        if include_mc:
            # 仅避让位于当前歌句主体尾部附近或之后的真实 MC，避免被歌句内部残词 MC 卡死
            mc_floor = max(cur_st + 0.50, cur_ed - 0.25)
            for ms in mc_starts:
                if ms >= mc_floor:
                    cand = min(cand, ms)
                    break
        return float(cand)

    # Pass 1: 高置信 CTC 起唱精校（严格防撞前句与防翻转；仅看歌曲轨邻句，精校后由 pipeline 重滤 MC）
    for i, c in enumerate(refined):
        r = ctc_by_idx.get(i)
        if not r or r.get("is_filler") or r.get("boundary_clipped") or r.get("has_stripped_digits"):
            continue
        sc = float(r.get("ctc_score") or 0.0)
        dt = float(r.get("delta_start") or 0.0)
        ctc_s = float(r["ctc_start"])
        ctc_e = float(r["ctc_end"])
        if sc < start_score_thr or (ctc_e - ctc_s) < 0.35:
            continue
        if 0.22 <= abs(dt) <= 4.50:
            new_st = max(0.0, round(ctc_s - 0.04, 3))
            prev_st = float(refined[i - 1]["start"]) if i > 0 else -10.0
            nxt_st = next_boundary(i, float(c["start"]), float(c["end"]), include_mc=False)
            # 确保不会压扁前一句（至少保留前句 0.45s）且不越过下一句起点
            if new_st >= prev_st + 0.48 and new_st <= nxt_st - 0.45:
                c["start"] = new_st
                if i > 0 and float(refined[i - 1]["end"]) > new_st - 0.03:
                    refined[i - 1]["end"] = round(new_st - 0.03, 3)
                if float(c["end"]) < max(new_st + 0.55, ctc_e + 0.20):
                    c["end"] = round(min(nxt_st - 0.05, max(new_st + 0.60, ctc_e + 0.22)), 3)
                c["ctc_refined_start"] = True
                start_adjusted += 1

    # Pass 2: CTC 物理尾音补足（消灭早于 ctc_end 熄灭）
    for i, c in enumerate(refined):
        r = ctc_by_idx.get(i)
        if not r or r.get("boundary_clipped"):
            continue
        sc = float(r.get("ctc_score") or 0.0)
        if sc < end_score_thr:
            continue
        ctc_e = float(r["ctc_end"])
        cur_st = float(c["start"])
        cur_ed = float(c["end"])
        nxt_st = next_boundary(i, cur_st, cur_ed)
        if ctc_e > cur_ed + 0.12 and (ctc_e - cur_st) <= 10.80:
            new_ed = round(min(nxt_st - 0.05, cur_st + 11.40, ctc_e + 0.22), 3)
            if new_ed > cur_ed + 0.08:
                c["end"] = new_ed
                end_ctc_extended += 1

    # Pass 3: 纯人声 50ms RMS 包络尾音定界（长拖音自动延长 + 长插值挂屏收束）
    if used_vocal and ctc_media is not None and ctc_media.exists():
        frame_dbs, frame_sec = decode_vocal_rms_envelope(ffmpeg_bin, ctc_media, frame_ms=50)
        if frame_dbs:
            for i, c in enumerate(refined):
                cur_st = float(c["start"])
                cur_ed = float(c["end"])
                nxt_st = next_boundary(i, cur_st, cur_ed)
                r = ctc_by_idx.get(i)
                ctc_e = float(r["ctc_end"]) if (r and float(r.get("ctc_score") or 0.0) >= 0.16) else None
                is_interp = str(c.get("src", "")).startswith("interp")
                new_ed, action = refine_cue_tail_with_rms(
                    start_sec=cur_st,
                    end_sec=cur_ed,
                    next_start_sec=nxt_st,
                    frame_dbs=frame_dbs,
                    frame_sec=frame_sec,
                    is_interp=is_interp,
                    ctc_end_sec=ctc_e,
                )
                if action == "rms_extend":
                    c["end"] = new_ed
                    end_rms_extended += 1
                elif action == "rms_trim":
                    c["end"] = new_ed
                    end_rms_trimmed += 1

    stats = {
        "enabled": True,
        "used_vocal": used_vocal,
        "vocal_media": str(ctc_media) if (used_vocal and ctc_media) else None,
        "ctc_elapsed_sec": ctc_raw.get("elapsed_sec"),
        "start_adjusted": start_adjusted,
        "end_ctc_extended": end_ctc_extended,
        "end_rms_extended": end_rms_extended,
        "end_rms_trimmed": end_rms_trimmed,
    }
    return refined, stats


def scan_mc_internal_speech_gaps(
    song_cues: list[dict],
    mc_cues: list[dict],
    words: list[dict],
    audio_media: Path,
    ffmpeg_bin: str,
    audio_stream_spec: str = "0:a:0",
    min_gap_sec: float = 5.5,
    max_gap_sec: float = 28.0,
    min_active_sec: float = 1.6,
) -> list[tuple[float, float, str]]:
    """
    MC 内部微空洞人声活动扫描：
    在已识别的 MC 段落中，检测相邻两条 MC 之间 5.5s~28.0s 的零词/极少词空隙，
    通过语音带通能量（或纯人声）验证内部是否确实存在人声说话（如钢琴轻伴奏下漏录的 10s 独白），
    返回需要送短窗上下文补录的时间窗列表。
    """
    if len(mc_cues) < 2:
        return []

    mc_sorted = sorted(mc_cues, key=lambda x: (float(x["start"]), float(x["end"])))
    song_spans = [(float(s["start"]), float(s["end"])) for s in song_cues]

    def overlaps_song(lo: float, hi: float) -> bool:
        return any(min(hi, se) - max(lo, ss) > 0.5 for ss, se in song_spans)

    gaps: list[tuple[float, float, str]] = []
    for i in range(len(mc_sorted) - 1):
        lo = float(mc_sorted[i]["end"])
        hi = float(mc_sorted[i + 1]["start"])
        dur = hi - lo
        if dur < min_gap_sec or dur > max_gap_sec:
            continue
        if overlaps_song(lo, hi):
            continue
        # 检查空洞内部是否已存在足够词
        inner_words = sum(
            1 for w in words
            if (lo + 0.5) <= float(w["start"]) <= (hi - 0.5) and norm_ja(str(w.get("text", "")))
        )
        if inner_words >= 3:
            continue

        act = measure_speech_activity(
            ffmpeg_bin=ffmpeg_bin,
            audio_path=audio_media,
            start_sec=lo + 0.3,
            dur_sec=max(0.5, dur - 0.6),
            audio_stream_spec=audio_stream_spec,
        )
        if act["active_sec"] >= min_active_sec and act["max_db"] >= -32.0:
            # 前后各附带 6s MC 上下文送 Gemini 短窗补录
            w_lo = max(0.0, lo - 6.0)
            w_hi = hi + 6.0
            gaps.append(
                (
                    w_lo,
                    w_hi,
                    f"mc_speech_gap({int(dur)}s,act={act['active_sec']:.1f}s,{int(act['max_db'])}dB)",
                )
            )
    return gaps
