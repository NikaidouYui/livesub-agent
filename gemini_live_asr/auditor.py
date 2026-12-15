# -*- coding: utf-8 -*-
"""
最终成品字幕（多轨 ASS）语义、节拍与语音一致性深度审计引擎。

定位：弥补纯格式校验（BOM/成对/不重叠/时长区间）的盲区，直接以“最终交付 ASS”为唯一真相源，
交叉核对 words.json（真实发声词流）与 歌词/*.lrc（官方词序与节拍），用单调 DP 与物理时长约束
以极低误报率精准检出以下 5 类严重质量缺陷：
  1. [P0] ORPHAN_ASR_IN_GAP     : 字幕空白期内落入显著有效 ASR 词流（有人唱/说却无字幕）
  2. [P0] ORDER_INVERSION       : 句内合并歌词逆序，或同乐段非重复句局部逆序
  3. [P0] OFFSET_JUMP           : 相对官方 LRC 局部偏移突变（前后锚点稳定，非加长间奏却提前/滞后 >2.8s）
  4. [P0] PHYSICAL_COMPRESSION  : 物理不可能的时长压缩（如两句合并的 ASS 时长远小于 LRC 起唱跨度）
  5. [P1] UNVERIFIED_BLOCK      : 连续多句（>=3句且>=7s，或含大段0词）缺乏 ASR 读音实证，自动输出待听辨切片任务

支持直接作为交付前硬门禁使用：
  python gemini_hybrid_asr.py --audit-ass <final.ass> --words-json <words.json> --lyrics-dir <歌词> --report-json <report.json>
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .aligner import detect_uniform_synthetic_indices, parse_bilingual_lrc, to_phonetic
from .audio_ops import cut_stereo_mp3_clip, find_existing_preseparated_vocal, find_ffmpeg_tools, measure_clip_volume_db
from .merger import format_srt_time, norm_ja

_RE_TAG = re.compile(r"\{[^}]*\}")
_RE_ASS_TS = re.compile(r"^(\d+):(\d{2}):(\d{2})\.(\d{2})$")
_RE_HAN = re.compile(r"[\u4e00-\u9fff]")
_RE_KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_RE_PLACEHOLDER = re.compile(r"(待译|待翻|TODO|FIXME|TBD|\?\?\?|\[未译\]|\[翻译\])", re.I)
_RE_WATERMARK = re.compile(
    r"(作词\s*[:：]|作曲\s*[:：]|编曲\s*[:：]|歌词制作|字幕制作|翻译\s*[:：]|校对\s*[:：]|网易云|QQ音乐|酷狗|酷我|LRC\s*by)",
    re.I,
)


def parse_ass_ts(s: str) -> float:
    m = _RE_ASS_TS.match(s.strip())
    if not m:
        raise ValueError(f"非法 ASS 时间戳: {s}")
    h, mn, sec, cs = map(int, m.groups())
    return h * 3600.0 + mn * 60.0 + sec + cs / 100.0


def fmt_ts(t: float) -> str:
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def load_ass_dialogue_events(ass_path: Path) -> tuple[bool, list[dict]]:
    """读取 ASS 全部 Dialogue 事件并返回 (has_bom, events)。"""
    raw = ass_path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig")
    events: list[dict] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.startswith("Dialogue:"):
            continue
        parts = line[len("Dialogue:") :].strip().split(",", 9)
        if len(parts) != 10:
            continue
        style = parts[3].strip()
        clean_txt = _RE_TAG.sub("", parts[9]).strip()
        events.append(
            {
                "lineno": lineno,
                "layer": int(parts[0].strip()),
                "start": parse_ass_ts(parts[1]),
                "end": parse_ass_ts(parts[2]),
                "start_str": parts[1].strip(),
                "end_str": parts[2].strip(),
                "style": style,
                "actor": parts[4].strip(),
                "text": clean_txt,
            }
        )
    return has_bom, events


_ALLOWED_STYLES = {"Main_ZH", "Main_SRC", "MC_ZH", "MC_SRC", "Harmony_ZH", "Harmony_SRC"}


def check_ass_format_gate(ass_path: Path) -> dict[str, Any]:
    """内置 ASS 格式与排版硬门禁（含空文件与未知样式拦截），避免每个项目手写重复脚本。"""
    has_bom, events = load_ass_dialogue_events(ass_path)
    violations: dict[str, list[str]] = {
        "missing_utf8_bom": [],
        "empty_file": [],
        "unknown_style": [],
        "unpaired_zh_src": [],
        "empty_text": [],
        "zh_no_han": [],
        "zh_has_kana": [],
        "same_bilingual": [],
        "placeholder": [],
        "watermark_meta": [],
        "non_positive_dur": [],
        "flash_lt_030": [],
        "long_gt_120": [],
        "same_style_overlap": [],
        "same_style_tight_gap_lt_10ms": [],
        "bottom_zone_overlap": [],
        "bottom_zone_tight_gap_lt_10ms": [],
    }
    if not has_bom:
        violations["missing_utf8_bom"].append("缺少 UTF-8 BOM")
    if not events:
        violations["empty_file"].append("ASS 不包含任何 Dialogue 事件")

    by_style: dict[str, list[dict]] = {}
    for e in events:
        by_style.setdefault(e["style"], []).append(e)
        if e["style"] not in _ALLOWED_STYLES:
            violations["unknown_style"].append(f"L{e['lineno']} 未知样式 {e['style']}")
        if not e["text"]:
            violations["empty_text"].append(f"L{e['lineno']} {e['style']} {e['start_str']}")
        dur = e["end"] - e["start"]
        if dur <= 0:
            violations["non_positive_dur"].append(f"L{e['lineno']} {e['style']} {e['start_str']}~{e['end_str']}")
        elif dur < 0.30 - 1e-6:
            violations["flash_lt_030"].append(f"L{e['lineno']} {e['style']} {e['start_str']} dur={dur:.2f}s")
        if dur > 12.0 + 1e-6:
            violations["long_gt_120"].append(f"L{e['lineno']} {e['style']} {e['start_str']} dur={dur:.2f}s")
        if _RE_PLACEHOLDER.search(e["text"]):
            violations["placeholder"].append(f"L{e['lineno']} {e['style']} {e['text']}")
        if _RE_WATERMARK.search(e["text"]):
            violations["watermark_meta"].append(f"L{e['lineno']} {e['style']} {e['text']}")

    pair_counts: dict[str, int] = {}
    for tr in ("Main", "MC", "Harmony"):
        zh_list = sorted(by_style.get(f"{tr}_ZH", []), key=lambda x: (x["start"], x["end"], x["lineno"]))
        src_list = sorted(by_style.get(f"{tr}_SRC", []), key=lambda x: (x["start"], x["end"], x["lineno"]))
        pair_counts[tr] = len(zh_list)
        if len(zh_list) != len(src_list):
            violations["unpaired_zh_src"].append(f"{tr}: ZH={len(zh_list)} != SRC={len(src_list)}")
        for z, s in zip(zh_list, src_list):
            if z["start_str"] != s["start_str"] or z["end_str"] != s["end_str"] or z["layer"] != s["layer"]:
                violations["unpaired_zh_src"].append(
                    f"{tr} 不匹配: ZH({z['start_str']}~{z['end_str']}) vs SRC({s['start_str']}~{s['end_str']})"
                )
            if not _RE_HAN.search(z["text"]):
                violations["zh_no_han"].append(f"L{z['lineno']} {tr}_ZH {z['start_str']}: {z['text']}")
            if _RE_KANA.search(z["text"]):
                violations["zh_has_kana"].append(f"L{z['lineno']} {tr}_ZH {z['start_str']}: {z['text']}")
            if z["text"].lower() == s["text"].lower():
                violations["same_bilingual"].append(f"L{z['lineno']} {tr} {z['start_str']}: {z['text']}")

    for st, items in sorted(by_style.items()):
        items_s = sorted(items, key=lambda x: (x["start"], x["end"]))
        for i in range(len(items_s) - 1):
            a, b = items_s[i], items_s[i + 1]
            gap = b["start"] - a["end"]
            if gap < -1e-6:
                violations["same_style_overlap"].append(f"{st}: {a['start_str']}~{a['end_str']} vs {b['start_str']}~{b['end_str']}")
            elif gap < 0.010 - 1e-6:
                violations["same_style_tight_gap_lt_10ms"].append(f"{st}: {a['end_str']} -> {b['start_str']}")

    bottom_zh = sorted(
        by_style.get("Main_ZH", []) + by_style.get("MC_ZH", []),
        key=lambda x: (x["start"], x["end"]),
    )
    for i in range(len(bottom_zh) - 1):
        a, b = bottom_zh[i], bottom_zh[i + 1]
        gap = b["start"] - a["end"]
        if gap < -1e-6:
            violations["bottom_zone_overlap"].append(f"{a['style']}({a['start_str']}) vs {b['style']}({b['start_str']})")
        elif gap < 0.010 - 1e-6:
            violations["bottom_zone_tight_gap_lt_10ms"].append(f"{a['style']}({a['end_str']}) -> {b['style']}({b['start_str']})")

    total_bad = sum(len(v) for v in violations.values())
    return {
        "passed": total_bad == 0,
        "total_violations": total_bad,
        "pair_counts": pair_counts,
        "violations": {k: v for k, v in violations.items() if v},
    }


def _best_substr_sim(needle: str, haystack: str) -> float:
    if not needle or not haystack:
        return 0.0
    if len(needle) <= 2:
        return 1.0 if needle in haystack else 0.0
    if needle in haystack:
        return 1.0
    n, h = len(needle), len(haystack)
    if h <= int(n * 1.45) + 4:
        return SequenceMatcher(None, needle, haystack).ratio()
    best = 0.0
    step = max(1, n // 6)
    win = int(n * 1.18) + 2
    for i in range(0, max(1, h - n + 1), step):
        r = SequenceMatcher(None, needle, haystack[i : i + win]).ratio()
        if r > best:
            best = r
    return best


def detect_orphan_asr_in_gaps(
    src_cues: list[dict],
    words: list[dict],
    pad_sec: float = 0.45,
    min_words: int = 4,
    min_chars: int = 10,
    min_span_sec: float = 1.5,
) -> list[dict]:
    """
    探针 1：全片扫描无字幕空白期内落入的显著 ASR 词簇。
    剔除首尾 pad_sec 缓冲与过短语气词碎片，精准捕捉“明明有人在唱/说，但字幕真空”的漏段/错位。
    """
    if not words:
        return []
    words_sorted = sorted(words, key=lambda w: (float(w["start"]), float(w["end"])))
    synth_indices = detect_uniform_synthetic_indices(words_sorted)
    intervals = sorted((c["start"] - pad_sec, c["end"] + pad_sec) for c in src_cues)
    merged: list[list[float]] = []
    for st, ed in intervals:
        if not merged or st > merged[-1][1]:
            merged.append([st, ed])
        else:
            merged[-1][1] = max(merged[-1][1], ed)

    orphans: list[tuple[int, dict]] = []
    idx = 0
    for wi, w in enumerate(words_sorted):
        wt = float(w["start"])
        while idx < len(merged) and merged[idx][1] < wt:
            idx += 1
        if idx < len(merged) and merged[idx][0] <= wt <= merged[idx][1]:
            continue
        if norm_ja(str(w.get("text", ""))):
            orphans.append((wi, w))

    clusters: list[list[tuple[int, dict]]] = []
    for wi, w in orphans:
        if not clusters or float(w["start"]) - float(clusters[-1][-1][1]["end"]) > 3.2:
            clusters.append([(wi, w)])
        else:
            clusters[-1].append((wi, w))

    findings: list[dict] = []
    for cl_pairs in clusters:
        cl = [w for _, w in cl_pairs]
        txt = "".join(str(w.get("text", "")) for w in cl).strip()
        n_txt = norm_ja(txt)
        span = float(cl[-1]["end"]) - float(cl[0]["start"])
        # 过滤重复单字/语气词幻觉（如 "oh oh oh" 或单字母乱码）
        uniq_chars = len(set(n_txt))
        if len(cl) >= min_words and len(n_txt) >= min_chars and span >= min_span_sec and uniq_chars >= 4:
            # 过滤 Gemini 脱锁后在纯间奏期产生的“等步长复读回声幻觉”（>=80% 属等步长伪插值且复读紧邻前 12s 已播字幕）
            synth_ratio = sum(1 for wi, _ in cl_pairs if wi in synth_indices) / max(1, len(cl_pairs))
            if synth_ratio >= 0.80:
                cl_start = float(cl[0]["start"])
                prev_text = "".join(
                    str(c.get("text", ""))
                    for c in src_cues
                    if (cl_start - 12.0) <= float(c["end"]) <= (cl_start + 1.0)
                )
                prev_phon = to_phonetic(prev_text)
                cl_phon = to_phonetic(txt)
                if prev_phon and cl_phon and _best_substr_sim(cl_phon, prev_phon) >= 0.50:
                    continue
            sev = "P0" if (span >= 3.0 or len(n_txt) >= 16) else "P1"
            findings.append(
                {
                    "severity": sev,
                    "type": "ORPHAN_ASR_IN_GAP",
                    "start": round(float(cl[0]["start"]), 2),
                    "end": round(float(cl[-1]["end"]), 2),
                    "word_count": len(cl),
                    "detail": f"无字幕空白期存在 {len(cl)} 个孤儿词 ({len(n_txt)}字, 跨{span:.1f}s): 「{txt[:72]}」",
                }
            )
    return findings


def detect_short_cues_with_gap(
    src_cues: list[dict],
    max_dur_sec: float = 1.20,
    min_gap_sec: float = 1.00,
    min_chars: int = 4,
) -> list[dict]:
    """
    探针 1b：检测时值过短但后方存在充足空白的主唱歌词句（如 0.6s 闪现截断后空 4s），
    提醒精修阶段结合尾音或 LRC 句长自然延长结束时间。
    """
    bottom = sorted(
        [c for c in src_cues if c["track"] in ("Main", "MC")],
        key=lambda x: (x["start"], x["end"]),
    )
    findings: list[dict] = []
    for i, c in enumerate(bottom):
        if c["track"] != "Main":
            continue
        dur = float(c["end"]) - float(c["start"])
        if dur >= max_dur_sec:
            continue
        gap_next = (float(bottom[i + 1]["start"]) - float(c["end"])) if (i + 1 < len(bottom)) else 10.0
        if gap_next < min_gap_sec:
            continue
        if len(norm_ja(str(c.get("text", "")))) < min_chars:
            continue
        findings.append(
            {
                "severity": "P1",
                "type": "SHORT_CUE_WITH_GAP",
                "lineno": c["lineno"],
                "start": round(float(c["start"]), 2),
                "end": round(float(c["end"]), 2),
                "detail": (
                    f"歌词时值偏短 ({dur:.2f}s) 且后方存在 {gap_next:.2f}s 空白可自然延长 | 「{c['text']}」"
                ),
            }
        )
    return findings


def detect_suspicious_mc_cues(
    src_cues: list[dict],
    words: list[dict] | None = None,
    coarse_step_min_sec: float = 0.80,
    coarse_step_min_words: int = 3,
    tail_attach_max_sec: float = 2.00,
    tail_after_gap_min_sec: float = 4.00,
    short_mc_max_dur_sec: float = 2.50,
    short_mc_max_chars: int = 10,
) -> list[dict]:
    """
    探针 1c：针对 MC 轨的高危幻觉自动标危（仅报 P1 并切短音频直听核销，避免误杀真实 MC）：
      1. MC_COARSE_UNIFORM_STEP：MC 落入上游超大步长（>=0.80s 连续 >=3 词）等步长伪插值段且字速偏低，
         典型表现为掌声/尾奏/欢呼期间被拉丝误识的幻觉碎片；
      2. TAIL_ISOLATED_SHORT_MC：紧邻主唱歌词末尾（<=2.0s 内）且后方存在 >=4.0s 空白的孤立短 MC，
         典型表现为曲尾合唱吟唱/混响被误识成短问候（如“谢谢/감사합니다”）。
    """
    findings: list[dict] = []
    if not src_cues:
        return findings

    # 1. 预扫 words.json 中的超大步长等步长伪插值区间
    coarse_runs: list[tuple[float, float, float, int]] = []
    if words:
        ws = sorted(words, key=lambda w: (float(w.get("start", 0.0)), float(w.get("end", 0.0))))
        i = 0
        n = len(ws)
        while i < n:
            d0 = float(ws[i].get("end", 0.0)) - float(ws[i].get("start", 0.0))
            if d0 < coarse_step_min_sec:
                i += 1
                continue
            j = i + 1
            while j < n:
                dj = float(ws[j].get("end", 0.0)) - float(ws[j].get("start", 0.0))
                gap = float(ws[j].get("start", 0.0)) - float(ws[j - 1].get("end", 0.0))
                if abs(dj - d0) <= 0.04 and -0.02 <= gap <= 0.08:
                    j += 1
                else:
                    break
            if j - i >= coarse_step_min_words:
                coarse_runs.append(
                    (
                        float(ws[i]["start"]),
                        float(ws[j - 1]["end"]),
                        d0,
                        j - i,
                    )
                )
                i = j
            else:
                i += 1

    bottom = sorted(
        [c for c in src_cues if c["track"] in ("Main", "MC")],
        key=lambda x: (x["start"], x["end"], x.get("lineno", 0)),
    )

    for idx, c in enumerate(bottom):
        if c["track"] != "MC":
            continue
        st = float(c["start"])
        ed = float(c["end"])
        dur = max(0.01, ed - st)
        text = str(c.get("text", "")).strip()
        # 统计有效字符（保留中日韩文与英文字母数字）
        eff_chars = len(re.sub(r"[\s\W_]+", "", text))

        # 子规则 A：大步长等步长伪插值 MC
        matched_coarse = None
        for r_st, r_ed, r_step, r_cnt in coarse_runs:
            ov = min(ed, r_ed) - max(st, r_st)
            if ov <= 0.0:
                continue
            ov_ratio = ov / dur
            char_rate = eff_chars / dur
            if (dur >= 4.0 and ov >= 1.5) or (ov_ratio >= 0.60 and char_rate < 1.8):
                matched_coarse = (r_step, r_cnt)
                break
        if matched_coarse is not None:
            r_step, r_cnt = matched_coarse
            findings.append(
                {
                    "severity": "P1",
                    "type": "MC_COARSE_UNIFORM_STEP",
                    "lineno": c["lineno"],
                    "start": round(st, 2),
                    "end": round(ed, 2),
                    "detail": (
                        f"MC 命中上游大步长等步长伪插值 (step={r_step:.2f}s×{r_cnt}, 时长 {dur:.2f}s, "
                        f"疑似掌声/尾奏拉丝幻觉待直听核销) | 「{text}」"
                    ),
                }
            )

        # 子规则 B：紧邻曲尾的孤立短 MC
        prev_c = bottom[idx - 1] if idx > 0 else None
        next_c = bottom[idx + 1] if idx + 1 < len(bottom) else None
        if prev_c is not None and prev_c["track"] == "Main":
            gap_prev = st - float(prev_c["end"])
            gap_next = (float(next_c["start"]) - ed) if next_c is not None else 10.0
            if (
                0.0 <= gap_prev <= tail_attach_max_sec
                and gap_next >= tail_after_gap_min_sec
                and dur <= short_mc_max_dur_sec
                and 1 <= eff_chars <= short_mc_max_chars
            ):
                findings.append(
                    {
                        "severity": "P1",
                        "type": "TAIL_ISOLATED_SHORT_MC",
                        "lineno": c["lineno"],
                        "start": round(st, 2),
                        "end": round(ed, 2),
                        "detail": (
                            f"紧邻主歌尾句 ({gap_prev:.2f}s 后) 且后空 {gap_next:.1f}s 的孤立短 MC "
                            f"({eff_chars}字/{dur:.2f}s, 疑似尾奏吟唱幻觉待直听核销) | 「{text}」"
                        ),
                    }
                )
    return findings


def detect_ctc_coherent_block_drift(
    ctc_items: list[dict],
    lineno_to_song: dict[int, str] | None = None,
    min_run: int = 3,
    min_abs_dt: float = 1.10,
    max_abs_dt: float = 6.00,
    min_item_score: float = 0.06,
    min_peak_score: float = 0.14,
) -> list[dict]:
    """
    探针 6b：重伴奏低置信段“连续同向 CTC 偏移聚合检测”。
    在强失真摇滚/电子伴奏下，单句原混音 CTC 分常仅 0.07~0.22 而低于单句 P0/P1 门槛；
    但若连续 >=3 句同向（全偏早或全偏晚）偏移均 >=1.10s 且至少 1 句分 >=0.14，
    几乎必为整块系统性时间轴偏移，聚合输出 P1 告警并强制切片核查。
    """
    song_map = lineno_to_song or {}
    ordered = sorted(ctc_items, key=lambda r: (float(r["ass_start"]), int(r.get("lineno", 0))))
    findings: list[dict] = []
    run: list[dict] = []
    run_sign = 0

    def flush() -> None:
        if len(run) < min_run:
            return
        peak_sc = max(float(x.get("ctc_score") or 0.0) for x in run)
        if peak_sc < min_peak_score:
            return
        dts = [float(x["delta_start"]) for x in run]
        med_dt = sorted(dts)[len(dts) // 2]
        song = song_map.get(int(run[0].get("lineno", 0)), "")
        findings.append(
            {
                "severity": "P1",
                "type": "CTC_COHERENT_BLOCK_DRIFT",
                "song": song,
                "lineno": int(run[0].get("lineno", 0)),
                "start": round(float(run[0]["ass_start"]), 2),
                "end": round(float(run[-1]["ass_end"]), 2),
                "count": len(run),
                "median_delta_start": round(med_dt, 2),
                "peak_ctc_score": round(peak_sc, 2),
                "detail": (
                    f"连续 {len(run)} 句同向 CTC 偏移 (中位 {med_dt:+.2f}s, 峰值分={peak_sc:.2f}, "
                    f"疑似整块系统性偏移待波形/音频核实) | 首句「{run[0]['text']}」"
                ),
            }
        )

    for r in ordered:
        dt = float(r.get("delta_start") or 0.0)
        sc = float(r.get("ctc_score") or 0.0)
        valid = (
            not r.get("is_filler")
            and not r.get("boundary_clipped")
            and not r.get("has_stripped_digits")
            and min_abs_dt <= abs(dt) <= max_abs_dt
            and sc >= min_item_score
        )
        if not valid:
            flush()
            run = []
            run_sign = 0
            continue
        sgn = 1 if dt > 0 else -1
        if run:
            gap = float(r["ass_start"]) - float(run[-1]["ass_end"])
            same_song = song_map.get(int(r.get("lineno", 0)), "") == song_map.get(int(run[-1].get("lineno", 0)), "")
            if sgn != run_sign or gap > 10.0 or not same_song:
                flush()
                run = [r]
                run_sign = sgn
                continue
        else:
            run_sign = sgn
        run.append(r)

    flush()
    return findings


def _monotonic_map_cues_to_lrc(song_cues: list[dict], lrc_lines: list[dict]) -> list[dict]:
    """
    使用全局单调 DP（结合曲内中位数偏移引导）将最终 ASS 字幕映射回官方 LRC 索引，
    彻底消除重复副歌（如多遍 I want your love）导致的贪心误匹配假警报。
    同时支持单条字幕合并两句 LRC（含正向与逆序检测）。
    """
    n_c = len(song_cues)
    n_l = len(lrc_lines)
    if n_c == 0 or n_l == 0:
        return []

    # 1. 先估算整首歌主干偏移（仅使用在 LRC 中唯一出现的较长歌词行投票，避免重复副歌干扰）
    phon_freq: dict[str, int] = {}
    for ln in lrc_lines:
        phon_freq[ln["phon"]] = phon_freq.get(ln["phon"], 0) + 1

    off_votes: list[float] = []
    for c in song_cues:
        if len(c["phon"]) < 8:
            continue
        best_r, best_li = 0.0, -1
        for li, ln in enumerate(lrc_lines):
            if phon_freq.get(ln["phon"], 0) != 1:
                continue
            r = SequenceMatcher(None, c["phon"], ln["phon"]).ratio()
            if r > best_r:
                best_r, best_li = r, li
        if best_r >= 0.78 and best_li >= 0:
            off_votes.append(c["start"] - lrc_lines[best_li]["lrc_t"])
    song_med_off = sorted(off_votes)[len(off_votes) // 2] if off_votes else None

    # 2. 为每条 ASS 字幕构建候选 LRC 匹配（单句 + 去括号主唱兼容 + 相邻两句合并）
    lrc_stripped_phons = [to_phonetic(re.sub(r"[（(][^）)]*[）)]", "", ln["ja"])) for ln in lrc_lines]
    cands_per_cue: list[list[dict | None]] = []
    for c in song_cues:
        cands: list[dict | None] = []
        # 单句候选（兼容括号和声拆入 Harmony 轨后 Main 轨仅留主唱半句）
        for li, ln in enumerate(lrc_lines):
            if not ln["phon"] or not c["phon"]:
                continue
            r = SequenceMatcher(None, c["phon"], ln["phon"]).ratio()
            sp = lrc_stripped_phons[li]
            if sp and sp != ln["phon"] and len(sp) >= 6:
                r = max(r, SequenceMatcher(None, c["phon"], sp).ratio())
            if r >= 0.65:
                t_pen = 0.0
                if song_med_off is not None:
                    t_err = abs((c["start"] - ln["lrc_t"]) - song_med_off)
                    t_pen = min(t_err, 60.0) * 0.004
                cands.append(
                    {
                        "kind": "SINGLE",
                        "li": li,
                        "li_end": li,
                        "sim": r,
                        "score": r * 2.0 - t_pen,
                    }
                )
        # 句内相邻两句合并候选（检查正向与逆序；要求两句都非极短语气词，且合并匹配明显优于任一单句匹配）
        if len(c["phon"]) >= 16:
            best_single_r = max((x["sim"] for x in cands if x is not None), default=0.0)
            for li in range(n_l - 1):
                p1, p2 = lrc_lines[li]["phon"], lrc_lines[li + 1]["phon"]
                if len(p1) < 6 or len(p2) < 6:
                    continue
                if len(set(p1)) <= 2 or len(set(p2)) <= 2:
                    continue
                r_fwd = SequenceMatcher(None, c["phon"], p1 + p2).ratio()
                r_rev = SequenceMatcher(None, c["phon"], p2 + p1).ratio()
                if r_rev >= 0.80 and r_rev > r_fwd + 0.08 and r_rev > best_single_r + 0.08:
                    cands.append(
                        {
                            "kind": "MERGED_REV",
                            "li": li,
                            "li_end": li + 1,
                            "sim": r_rev,
                            "score": r_rev * 2.4,
                        }
                    )
                elif r_fwd >= 0.82 and r_fwd > best_single_r + 0.08:
                    cands.append(
                        {
                            "kind": "MERGED_FWD",
                            "li": li,
                            "li_end": li + 1,
                            "sim": r_fwd,
                            "score": r_fwd * 2.4,
                        }
                    )
        # 仅保留 top-6 候选 + None（未匹配/现场即兴加词）
        cands.sort(key=lambda x: x["score"], reverse=True)
        cands = cands[:6]
        cands.append(None)
        cands_per_cue.append(cands)

    # 3. 单调 Viterbi DP（允许 Live 现场重复副歌回跳，但对小范围 1~3 行局部倒置施加明确惩罚以区分真实顺序 vs 错序）
    dp: list[dict[int, float]] = [{} for _ in range(n_c)]
    parent: list[dict[int, int | None]] = [{} for _ in range(n_c)]
    for j, cd in enumerate(cands_per_cue[0]):
        dp[0][j] = cd["score"] if cd else 0.0
        parent[0][j] = None

    for i in range(1, n_c):
        for j, cd in enumerate(cands_per_cue[i]):
            emit = cd["score"] if cd else 0.0
            best_v = -1e9
            best_p = None
            for pj, pv in dp[i - 1].items():
                pcd = cands_per_cue[i - 1][pj]
                trans = 0.0
                if cd is not None and pcd is not None:
                    d_idx = cd["li"] - pcd["li_end"]
                    if d_idx == 1:
                        trans = 0.85  # 严格顺延下一行：最高奖励
                    elif 2 <= d_idx <= 4:
                        trans = 0.35 - (d_idx - 1) * 0.08
                    elif d_idx == 0:
                        trans = -0.35  # 同一行连唱两次（现场偶发）
                    elif d_idx < 0:
                        # 回跳：惩罚较重，迫使 DP 优先找后面的重复副歌行
                        trans = -1.6
                    else:
                        # 大跨度向前跳（可能是现场删段）
                        trans = -min(d_idx, 20) * 0.04
                val = pv + emit + trans
                if val > best_v:
                    best_v = val
                    best_p = pj
            dp[i][j] = best_v
            parent[i][j] = best_p

    last_j = max(dp[-1], key=lambda k: dp[-1][k])
    chosen: list[dict | None] = [None] * n_c
    cur = last_j
    for i in range(n_c - 1, -1, -1):
        chosen[i] = cands_per_cue[i][cur]
        cur = parent[i][cur]

    results: list[dict] = []
    for i, c in enumerate(song_cues):
        cd = chosen[i]
        if cd is None:
            results.append({"cue": c, "match": None})
        else:
            li, li_end = cd["li"], cd["li_end"]
            results.append(
                {
                    "cue": c,
                    "match": cd,
                    "lrc_idx": li,
                    "lrc_end_idx": li_end,
                    "lrc_t": lrc_lines[li]["lrc_t"],
                    "lrc_end_t": lrc_lines[li_end]["lrc_t"],
                }
            )
    return results


def _is_high_conf_timing_word(w: dict) -> bool:
    """区分高精度逐字词源（Gemini / Vocal-Gemini）与低时间精度的 Whisper 线性切词（fallback_*）。"""
    src = str(w.get("source", "")).lower()
    return ("fallback" not in src) and ("whisper" not in src)


def audit_song_cues(
    song_name: str,
    lrc_lines: list[dict],
    song_cues: list[dict],
    words: list[dict],
    vocal_media: Path | None = None,
    ffmpeg_bin: str | None = None,
    song_floor_sec: float = 0.0,
    song_ceil_sec: float = 1e9,
    mc_intervals: list[tuple[float, float]] | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """对单曲执行 6 项高精度审计（逆序、偏移突变、宽基线稳态漂移、物理压缩、无实证连续区段、首尾/中部成片漏句+人声能量核查）。"""
    findings: list[dict] = []
    if not song_cues or not lrc_lines:
        return findings, {"song": song_name, "cues": len(song_cues), "verified": 0, "verified_ratio": 0.0}

    # 先计算每条字幕的 ASR 实证度（严格区分全词源与高置信逐字词源）
    high_conf_words = [w for w in words if _is_high_conf_timing_word(w)]
    verified_flags: list[bool] = []
    hc_verified_by_lineno: dict[int, bool] = {}
    hc_short_verified_by_lineno: dict[int, bool] = {}
    for c in song_cues:
        win_ws = [w for w in words if c["start"] - 1.3 <= float(w["start"]) <= c["end"] + 1.3]
        win_phon = "".join(to_phonetic(str(w.get("text", ""))) for w in win_ws)
        sim = _best_substr_sim(c["phon"], win_phon) if c["phon"] else 1.0
        ok = (sim >= 0.42) or (len(c["phon"]) <= 4 and len(win_phon) >= 2)
        verified_flags.append(ok)

        hc_ws = [w for w in high_conf_words if c["start"] - 0.9 <= float(w["start"]) <= c["end"] + 0.9]
        hc_phon = "".join(to_phonetic(str(w.get("text", ""))) for w in hc_ws)
        hc_sim = _best_substr_sim(c["phon"], hc_phon) if c["phon"] else 1.0
        hc_verified_by_lineno[c["lineno"]] = (len(c["phon"]) >= 6 and hc_sim >= 0.58)
        hc_short_verified_by_lineno[c["lineno"]] = (len(c["phon"]) >= 3 and hc_sim >= 0.72)

    mapped = _monotonic_map_cues_to_lrc(song_cues, lrc_lines)
    valid = [m for m in mapped if m["match"] is not None]

    # A. 句内合并逆序 & 物理不可能压缩（只用真实的 LRC 两句起唱间隔，不受句尾间奏干扰！）
    for m in valid:
        cd = m["match"]
        c = m["cue"]
        if cd["kind"] == "MERGED_REV":
            i1, i2 = cd["li"], cd["li_end"]
            findings.append(
                {
                    "severity": "P0",
                    "type": "ORDER_INVERSION",
                    "song": song_name,
                    "lineno": c["lineno"],
                    "start": round(c["start"], 2),
                    "end": round(c["end"], 2),
                    "detail": f"单条字幕内两句歌词顺序倒置! 应为 L{i1+1}→L{i2+1}，实为 L{i2+1}+L{i1+1} | 「{c['text']}」",
                }
            )
        if cd["kind"] in ("MERGED_FWD", "MERGED_REV"):
            i1, i2 = cd["li"], cd["li_end"]
            # 第一句起唱到第二句起唱的真实间隔 + 第二句最低唱时（按字数估计至少 1.2s）
            min_phys_dur = (lrc_lines[i2]["lrc_t"] - lrc_lines[i1]["lrc_t"]) + min(2.0, max(1.0, len(lrc_lines[i2]["phon"]) * 0.08))
            ass_dur = c["end"] - c["start"]
            if min_phys_dur >= 4.0 and ass_dur < min_phys_dur * 0.48:
                findings.append(
                    {
                        "severity": "P0",
                        "type": "PHYSICAL_COMPRESSION",
                        "song": song_name,
                        "lineno": c["lineno"],
                        "start": round(c["start"], 2),
                        "end": round(c["end"], 2),
                        "detail": f"合并句时长物理压缩: ASS={ass_dur:.2f}s vs LRC最小跨度={min_phys_dur:.2f}s (比值 {ass_dur/min_phys_dur:.2f}) | 「{c['text']}」",
                    }
                )

    # B. 单调映射后的相邻逆序 & 局部偏移跳变 & 连续两句极端压缩
    for k, m in enumerate(valid):
        c = m["cue"]
        off_i = c["start"] - m["lrc_t"]
        # 取左右各 3 条非重复索引的邻居检验基准偏移稳定性
        left_nb = valid[max(0, k - 3) : k]
        right_nb = valid[k + 1 : min(len(valid), k + 4)]
        if len(left_nb) >= 2 and len(right_nb) >= 2:
            l_offs = sorted(x["cue"]["start"] - x["lrc_t"] for x in left_nb)
            r_offs = sorted(x["cue"]["start"] - x["lrc_t"] for x in right_nb)
            l_med = l_offs[len(l_offs) // 2]
            r_med = r_offs[len(r_offs) // 2]
            # 确认前后处于同一稳定基准（不是加长间奏阶跃），且邻居内部方差小
            l_spread = l_offs[-1] - l_offs[0]
            r_spread = r_offs[-1] - r_offs[0]
            if abs(l_med - r_med) <= 2.2 and l_spread <= 3.0 and r_spread <= 3.0:
                med = (l_med + r_med) / 2.0
                drift = off_i - med
                if abs(drift) >= 2.8:
                    findings.append(
                        {
                            "severity": "P0",
                            "type": "OFFSET_JUMP",
                            "song": song_name,
                            "lineno": c["lineno"],
                            "start": round(c["start"], 2),
                            "end": round(c["end"], 2),
                            "drift_sec": round(drift, 2),
                            "detail": f"局部相对 LRC 偏移突变 {drift:+.2f}s (前后基准稳定 Δ={abs(l_med-r_med):.2f}s) | 「{c['text']}」",
                        }
                    )

        if k > 0:
            pm = valid[k - 1]
            # 确认是真实的小范围局部逆序（1~3 行内，非同文重复句，且非现场高潮副歌的交替循环重唱）
            d_back = pm["lrc_idx"] - m["lrc_idx"]
            if 1 <= d_back <= 3 and pm["cue"]["phon"] != c["phon"]:
                p_ph = lrc_lines[pm["lrc_idx"]]["phon"]
                c_ph = lrc_lines[m["lrc_idx"]]["phon"]
                # 若本句在紧邻前 4 句内已出现过（如 A-B-A-B-A-B 高潮反复副歌），属现场加唱循环而非错序
                recent_phons = [x["cue"]["phon"] for x in valid[max(0, k - 4) : k]]
                is_chorus_loop = c["phon"] in recent_phons
                if not is_chorus_loop and p_ph != c_ph and SequenceMatcher(None, p_ph, c_ph).ratio() < 0.72:
                    findings.append(
                        {
                            "severity": "P0",
                            "type": "ORDER_INVERSION",
                            "song": song_name,
                            "lineno": c["lineno"],
                            "start": round(c["start"], 2),
                            "end": round(c["end"], 2),
                            "detail": f"相邻行局部逆序: 上句 L{pm['lrc_idx']+1}「{pm['cue']['text'][:24]}」→ 本句 L{m['lrc_idx']+1}「{c['text'][:24]}」",
                        }
                    )

            # 连续顺延句之间的起唱间隔极端压缩（如 LRC 隔 9 秒，ASS 只隔 1.5 秒）
            if m["lrc_idx"] == pm["lrc_end_idx"] + 1:
                lrc_dt = m["lrc_t"] - pm["lrc_t"]
                ass_dt = c["start"] - pm["cue"]["start"]
                if lrc_dt >= 5.0 and ass_dt < lrc_dt * 0.40 and (lrc_dt - ass_dt) >= 3.5:
                    findings.append(
                        {
                            "severity": "P0",
                            "type": "PHYSICAL_COMPRESSION",
                            "song": song_name,
                            "lineno": pm["cue"]["lineno"],
                            "start": round(pm["cue"]["start"], 2),
                            "end": round(c["start"], 2),
                            "detail": f"连唱句起唱间隔极端压缩: ASS间隔={ass_dt:.2f}s vs LRC间隔={lrc_dt:.2f}s | 「{pm['cue']['text'][:22]}」→「{c['text'][:22]}」",
                        }
                    )

    # B2. 机制 A：宽基线“高置信真锚点”稳态漂移检测（专杀连续 3~6 句集体偏 1~2s 骗过局部邻域）
    flagged_jump_linenos = {f["lineno"] for f in findings if f["type"] == "OFFSET_JUMP" and "lineno" in f}
    hc_anchor_idxs = [k for k, m in enumerate(valid) if hc_verified_by_lineno.get(m["cue"]["lineno"], False)]
    if len(hc_anchor_idxs) >= 2:
        for k, m in enumerate(valid):
            c = m["cue"]
            if c["lineno"] in flagged_jump_linenos:
                continue
            # 本句自己就已被高精度 Gemini 实证锁定则跳过（尊重现场真实节奏，含短句豁免）
            if hc_verified_by_lineno.get(c["lineno"], False) or hc_short_verified_by_lineno.get(c["lineno"], False):
                continue
            left_a = [idx for idx in hc_anchor_idxs if idx < k][-2:]
            right_a = [idx for idx in hc_anchor_idxs if idx > k][:2]
            if not left_a or not right_a:
                continue
            l_anchor = valid[left_a[-1]]
            r_anchor = valid[right_a[0]]
            # 要求左右高置信真锚点间距合理，且当前句的 LRC 时间严格落在左右真锚点之间（防副歌重复乱夹）
            lrc_span = r_anchor["lrc_t"] - l_anchor["lrc_t"]
            if lrc_span <= 1.0 or lrc_span > 45.0:
                continue
            if not (l_anchor["lrc_t"] <= m["lrc_t"] <= r_anchor["lrc_t"]):
                continue
            l_off = l_anchor["cue"]["start"] - l_anchor["lrc_t"]
            r_off = r_anchor["cue"]["start"] - r_anchor["lrc_t"]
            # 左右真锚点几乎无漂移（<= 1.6s），证明中间是稳态乐段、无 Live 间奏加长或删减
            if abs(l_off - r_off) <= 1.6:
                frac = (m["lrc_t"] - l_anchor["lrc_t"]) / lrc_span
                exp_off = l_off + (r_off - l_off) * frac
                drift = (c["start"] - m["lrc_t"]) - exp_off
                if abs(drift) >= 1.15:
                    sev = "P0" if (abs(drift) >= 1.25 and len(c["phon"]) >= 6) else "P1"
                    findings.append(
                        {
                            "severity": sev,
                            "type": "WIDE_BASELINE_DRIFT",
                            "song": song_name,
                            "lineno": c["lineno"],
                            "start": round(c["start"], 2),
                            "end": round(c["end"], 2),
                            "drift_sec": round(drift, 2),
                            "expected_start": round(m["lrc_t"] + exp_off, 2),
                            "detail": (
                                f"宽基线稳态漂移 {drift:+.2f}s (左右高置信真锚点 Δ={abs(l_off-r_off):.2f}s, "
                                f"预期起唱 {fmt_ts(m['lrc_t'] + exp_off)}) | 「{c['text']}」"
                            ),
                        }
                    )

    # C. 连续 >=3 句且跨度 >=7s 缺乏 ASR 实证（或连续 >=2 句且完全 0 词 >=6s）-> P1 强制本地听辨核销
    run_start = None
    for i, ok in enumerate(verified_flags + [True]):
        if not ok and run_start is None:
            run_start = i
        elif ok and run_start is not None:
            run_len = i - run_start
            st0, ed0 = song_cues[run_start]["start"], song_cues[i - 1]["end"]
            span = ed0 - st0
            w_cnt = sum(1 for w in words if st0 - 0.5 <= float(w["start"]) <= ed0 + 0.5)
            is_zero_hole = (run_len >= 2 and span >= 6.0 and w_cnt <= 2)
            is_long_unver = (run_len >= 3 and span >= 7.0)
            if is_zero_hole or is_long_unver:
                findings.append(
                    {
                        "severity": "P1",
                        "type": "UNVERIFIED_BLOCK",
                        "song": song_name,
                        "lineno": song_cues[run_start]["lineno"],
                        "start": round(st0, 2),
                        "end": round(ed0, 2),
                        "lines_count": run_len,
                        "asr_words_in_span": w_cnt,
                        "detail": f"连续 {run_len} 句 ({span:.1f}s) 缺乏 ASR 读音实证 (窗内仅 {w_cnt} 词) | 首句「{song_cues[run_start]['text'][:30]}」",
                    }
                )
            run_start = None

    # D. 单曲首尾/中部成片漏句探针（专杀弱音耳语轻吟段 0 词被截断而遗漏）
    if valid and len(lrc_lines) >= 6:
        covered_lrc: set[int] = set()
        for m in valid:
            for idx_c in range(m["lrc_idx"], m["lrc_end_idx"] + 1):
                covered_lrc.add(idx_c)
        n_lrc = len(lrc_lines)
        # 找出所有连续未覆盖 LRC 区间
        miss_runs: list[tuple[str, int, int]] = []
        run_s = None
        for idx_l in range(n_lrc + 1):
            if idx_l < n_lrc and idx_l not in covered_lrc:
                if run_s is None:
                    run_s = idx_l
            elif run_s is not None:
                run_e = idx_l - 1
                cnt = run_e - run_s + 1
                if run_s == 0 and cnt >= 3:
                    miss_runs.append(("HEAD", run_s, run_e))
                elif run_e == n_lrc - 1 and cnt >= 3:
                    miss_runs.append(("TAIL", run_s, run_e))
                elif cnt >= 4:
                    miss_runs.append(("MID", run_s, run_e))
                run_s = None

        # 依据最邻近的已匹配锚点推算缺失段的预期音频时间窗，并用纯人声能量过滤真删段
        first_v = valid[0]
        last_v = valid[-1]
        for pos_kind, r_s, r_e in miss_runs:
            cnt = r_e - r_s + 1
            if pos_kind == "HEAD":
                anchor_off = first_v["cue"]["start"] - first_v["lrc_t"]
                exp_st = max(song_floor_sec, lrc_lines[r_s]["lrc_t"] + anchor_off)
                exp_ed = min(song_ceil_sec, first_v["cue"]["start"] - 0.2)
            elif pos_kind == "TAIL":
                anchor_off = last_v["cue"]["start"] - last_v["lrc_t"]
                exp_st = max(song_floor_sec, last_v["cue"]["end"] + 0.2, lrc_lines[r_s]["lrc_t"] + anchor_off)
                exp_ed = min(song_ceil_sec, max(exp_st + 2.0, lrc_lines[r_e]["lrc_t"] + lrc_lines[r_e]["lrc_dur"] + anchor_off))
            else:
                left_v = max((x for x in valid if x["lrc_end_idx"] < r_s), key=lambda x: x["lrc_end_idx"], default=first_v)
                right_v = min((x for x in valid if x["lrc_idx"] > r_e), key=lambda x: x["lrc_idx"], default=last_v)
                exp_st = left_v["cue"]["end"] + 0.2
                exp_ed = right_v["cue"]["start"] - 0.2
                if exp_ed - exp_st < 3.0:
                    # 说明左右两句紧挨在一起，属于现场删段而非空白期漏句
                    continue

            # 夹紧相邻 MC 区间：防止紧跟曲尾/曲头的 MC 讲话被误测为“曲尾漏唱纯人声”
            if pos_kind == "TAIL" and mc_intervals:
                next_mc_st = min((ms for ms, _ in mc_intervals if ms >= last_v["cue"]["end"] - 0.5), default=None)
                if next_mc_st is not None:
                    exp_ed = min(exp_ed, next_mc_st - 0.3)
            elif pos_kind == "HEAD" and mc_intervals:
                prev_mc_ed = max((me for _, me in mc_intervals if me <= first_v["cue"]["start"] + 0.5), default=None)
                if prev_mc_ed is not None:
                    exp_st = max(exp_st, prev_mc_ed + 0.3)

            if exp_ed - exp_st < 1.5:
                continue

            # 若提供纯人声轨，实测该段纯人声 RMS/峰值能量，剔除纯掌声/纯间奏/现场删段误报；
            # 若无纯人声轨（新场次未整场人声分离），绝不伪造高置信 P0 锁死短版曲目，降级为 P1 人工核实！
            db_note = ""
            has_vocal_evidence = False
            vocal_verified = False
            if vocal_media and vocal_media.exists() and ffmpeg_bin:
                vocal_verified = True
                mean_db, max_db = measure_clip_volume_db(ffmpeg_bin, vocal_media, exp_st, min(25.0, exp_ed - exp_st))
                db_note = f", 纯人声 {mean_db:.0f}dB/peak {max_db:.0f}dB"
                # 耳语轻吟在 Kim_Vocal_2 纯人声中仍有明显峰值（实测 >-26dB），纯静音/掌声远低
                has_vocal_evidence = not (mean_db < -44.0 or max_db < -28.0)
            else:
                has_vocal_evidence = True
                db_note = ", 无纯人声轨待核实是否删段"

            if has_vocal_evidence:
                preview_first = lrc_lines[r_s]["ja"][:24]
                preview_last = lrc_lines[r_e]["ja"][:24]
                sev = "P0" if (vocal_verified and pos_kind in ("HEAD", "TAIL") and cnt >= 4) else "P1"
                findings.append(
                    {
                        "severity": sev,
                        "type": "MISSING_LRC_BLOCK",
                        "song": song_name,
                        "position": pos_kind,
                        "missing_lines": cnt,
                        "start": round(exp_st, 2),
                        "end": round(exp_ed, 2),
                        "detail": (
                            f"曲{ {'HEAD':'头','TAIL':'尾','MID':'中'}[pos_kind] }成片缺失官方 LRC {cnt} 句 "
                            f"(L{r_s+1}~L{r_e+1}{db_note}) | 「{preview_first}」…「{preview_last}」"
                        ),
                    }
                )

    ver_n = sum(1 for x in verified_flags if x)
    return findings, {
        "song": song_name,
        "cues": len(song_cues),
        "verified": ver_n,
        "verified_ratio": round(ver_n / max(1, len(song_cues)), 3),
    }


def audit_final_ass(
    ass_path: Path,
    words_path: Path,
    lyrics_dir: Path | None = None,
    report_path: Path | None = None,
    source_media: Path | None = None,
    ffmpeg_bin: str | None = None,
    cut_review_dir: Path | None = None,
    audio_stream_spec: str = "0:a:0",
    enable_ctc_audit: bool = False,
) -> dict[str, Any]:
    """
    执行端到端双门禁审计（15 项格式门禁 + 语义/节拍/宽基线漂移 + 可选本地 GPU MMS_FA 音素级强制对齐独立裁判）。
    可选自动将所有 P0 异常与 P1 高危段合并切片为 <=18s 192k 立体声 MP3，供 Agent 本地直听核销。
    """
    fmt_gate = check_ass_format_gate(ass_path)
    _, events = load_ass_dialogue_events(ass_path)
    src_cues = [
        {
            "lineno": e["lineno"],
            "track": e["style"][:-4],
            "start": e["start"],
            "end": e["end"],
            "text": e["text"],
            "phon": to_phonetic(e["text"]),
        }
        for e in events
        if e["style"].endswith("_SRC")
    ]
    src_cues.sort(key=lambda x: (x["start"], x["end"], x["lineno"]))
    words = json.loads(words_path.read_text(encoding="utf-8"))

    all_findings: list[dict] = []
    all_findings.extend(detect_orphan_asr_in_gaps(src_cues, words))
    all_findings.extend(detect_short_cues_with_gap(src_cues))
    all_findings.extend(detect_suspicious_mc_cues(src_cues, words))

    vocal_for_missing: Path | None = None
    ff_for_missing = ffmpeg_bin
    if source_media and source_media.exists():
        vocal_for_missing = find_existing_preseparated_vocal(source_media)
        if vocal_for_missing and not ff_for_missing:
            ff_for_missing, _ = find_ffmpeg_tools()

    song_stats: list[dict] = []
    resolved_songs: list[dict] = []
    if lyrics_dir and lyrics_dir.exists() and report_path and report_path.exists():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        songs_meta = rep.get("alignment", {}).get("songs_final", [])
        main_cues = [c for c in src_cues if c["track"] == "Main"]
        mc_intervals = [(c["start"], c["end"]) for c in src_cues if c["track"] == "MC"]

        # 1. 构建曲目区间列表，并对初版 missed 但成品 ASS 已补回的曲目动态反查真实区间
        raw_songs: list[dict] = []
        for idx_sm, sm in enumerate(songs_meta):
            lrc_p = lyrics_dir / sm["song"]
            if not lrc_p.exists():
                continue
            lrc_lines = parse_bilingual_lrc(lrc_p)
            if not lrc_lines:
                continue
            if sm.get("status") == "ok":
                raw_songs.append(
                    {
                        "song": sm["song"],
                        "lrc_lines": lrc_lines,
                        "start_sec": float(sm["start_sec"]),
                        "end_sec": float(sm["end_sec"]),
                    }
                )
            else:
                # 估算前后已定位曲目的间隙并在成品 main_cues 中反查是否已补回
                prev_ed = max((float(x["end_sec"]) for x in songs_meta[:idx_sm] if x.get("status") == "ok"), default=0.0)
                next_st = min((float(x["start_sec"]) for x in songs_meta[idx_sm + 1 :] if x.get("status") == "ok"), default=1e9)
                cand_cues = [c for c in main_cues if (prev_ed - 5.0) <= c["start"] <= (next_st + 5.0)]
                hits_t: list[float] = []
                for c in cand_cues:
                    if len(c["phon"]) < 6:
                        continue
                    if any(SequenceMatcher(None, c["phon"], ln["phon"]).ratio() >= 0.75 for ln in lrc_lines if len(ln["phon"]) >= 6):
                        hits_t.append(c["start"])
                if len(hits_t) >= 3:
                    raw_songs.append(
                        {
                            "song": sm["song"],
                            "lrc_lines": lrc_lines,
                            "start_sec": min(hits_t),
                            "end_sec": max(hits_t) + 3.0,
                        }
                    )

        raw_songs.sort(key=lambda x: x["start_sec"])
        # 2. 计算严格互不重叠的中点分割界：保证任意一条 Main cue 至多归属一首歌，杜绝相邻曲目串曲误报！
        for si, rs in enumerate(raw_songs):
            if si > 0:
                prev_ed = raw_songs[si - 1]["end_sec"]
                gap_l = rs["start_sec"] - prev_ed
                if gap_l >= 0:
                    s_st = max(rs["start_sec"] - 45.0, prev_ed + gap_l * 0.5)
                else:
                    s_st = (prev_ed + rs["start_sec"]) * 0.5
            else:
                s_st = max(0.0, rs["start_sec"] - 45.0)

            if si + 1 < len(raw_songs):
                next_st = raw_songs[si + 1]["start_sec"]
                gap_r = next_st - rs["end_sec"]
                if gap_r >= 0:
                    s_ed = min(rs["end_sec"] + 45.0, rs["end_sec"] + gap_r * 0.5)
                else:
                    s_ed = (rs["end_sec"] + next_st) * 0.5
            else:
                s_ed = rs["end_sec"] + 45.0

            resolved_songs.append({**rs, "win_start": s_st, "win_end": s_ed})
            scues = [c for c in main_cues if s_st <= c["start"] < s_ed]
            fnds, st = audit_song_cues(
                rs["song"],
                rs["lrc_lines"],
                scues,
                words,
                vocal_media=vocal_for_missing,
                ffmpeg_bin=ff_for_missing,
                song_floor_sec=s_st,
                song_ceil_sec=s_ed,
                mc_intervals=mc_intervals,
            )
            all_findings.extend(fnds)
            song_stats.append(st)

    # 机制 C：本地 GPU 音素级 CTC 强制对齐独立裁判（torchaudio.pipelines.MMS_FA）
    ctc_audit_info: dict[str, Any] = {"enabled": False}
    if enable_ctc_audit:
        if not (source_media and source_media.exists()):
            ctc_audit_info = {"enabled": True, "error": "source_media_missing"}
            all_findings.append(
                {
                    "severity": "P0",
                    "type": "CTC_AUDIT_UNAVAILABLE",
                    "start": 0.0,
                    "end": 0.0,
                    "detail": f"已显式启用 --ctc-audit，但源音频/视频不可达 ({source_media})，拒绝静默跳过放行！",
                }
            )
        else:
            from .forced_aligner import run_mms_ctc_alignment

            # 优先自动复用同目录/项目缓存中的整场纯人声 ctc_vocal.flac，大幅提升重伴奏段 CTC 物理精度
            explicit_vocal: Path | None = None
            if report_path and report_path.exists():
                cand_v = report_path.parent / "ctc_vocal.flac"
                if cand_v.exists() and cand_v.stat().st_size > 100_000:
                    explicit_vocal = cand_v
                else:
                    try:
                        rep_v = json.loads(report_path.read_text(encoding="utf-8")).get("ctc_refinement", {}).get("vocal_media")
                        if rep_v and Path(rep_v).exists():
                            explicit_vocal = Path(rep_v)
                    except Exception:
                        pass

            main_cues_all = [c for c in src_cues if c["track"] == "Main"]
            ctc_raw = run_mms_ctc_alignment(
                cues=main_cues_all,
                source_media=source_media,
                audio_stream_spec=audio_stream_spec,
                prefer_vocal_track=True,
                explicit_vocal_media=explicit_vocal,
            )
            ctc_items = ctc_raw.get("results", [])
            used_vocal_ctc = bool(ctc_raw.get("used_vocal"))
            blocks_total = int(ctc_raw.get("blocks_total", 0))
            blocks_failed = int(ctc_raw.get("blocks_failed", 0))
            if blocks_total > 0 and blocks_failed > 0:
                fail_ratio = blocks_failed / blocks_total
                all_findings.append(
                    {
                        "severity": "P0" if fail_ratio >= 0.30 else "P1",
                        "type": "CTC_PARTIAL_FAILURE",
                        "start": 0.0,
                        "end": 0.0,
                        "detail": f"CTC 对齐存在 {blocks_failed}/{blocks_total} 个音频块解码或推理失败（覆盖不完整）",
                    }
                )

            # 复用无重叠曲目区间建立行号到曲名与后方空白间隙映射
            lineno_to_song: dict[int, str] = {}
            for rs in resolved_songs:
                for c in main_cues_all:
                    if rs["win_start"] <= c["start"] < rs["win_end"]:
                        lineno_to_song[c["lineno"]] = rs["song"]

            bottom_sorted = sorted(
                [c for c in src_cues if c["track"] in ("Main", "MC")],
                key=lambda x: (x["start"], x["end"]),
            )
            lineno_gap_next: dict[int, float] = {}
            for bi, bc in enumerate(bottom_sorted):
                lineno_gap_next[bc["lineno"]] = (
                    float(bottom_sorted[bi + 1]["start"]) - float(bc["end"])
                    if (bi + 1 < len(bottom_sorted))
                    else 10.0
                )

            # 回退原混音时背景伴奏噪声强，适当抬高 CTC 报 P0 置信分门槛防假阳性
            p0_score_thr = 0.18 if used_vocal_ctc else 0.28
            p1_score_thr = 0.20 if used_vocal_ctc else 0.26

            scored = [r for r in ctc_items if (not r["is_filler"]) and r["ctc_score"] >= 0.14]
            abs_dts = sorted(abs(r["delta_start"]) for r in scored)
            n_sc = max(1, len(abs_dts))
            ctc_audit_info = {
                "enabled": True,
                "device": ctc_raw.get("device"),
                "used_vocal_track": used_vocal_ctc,
                "elapsed_sec": ctc_raw.get("elapsed_sec"),
                "blocks_total": blocks_total,
                "blocks_failed": blocks_failed,
                "aligned_cues": len(ctc_items),
                "high_conf_cues": len(scored),
                "median_abs_dt_sec": round(abs_dts[len(abs_dts) // 2], 3) if abs_dts else 0.0,
                "le_030_pct": round(sum(1 for x in abs_dts if x <= 0.30) / n_sc * 100.0, 2),
                "le_050_pct": round(sum(1 for x in abs_dts if x <= 0.50) / n_sc * 100.0, 2),
                "le_075_pct": round(sum(1 for x in abs_dts if x <= 0.75) / n_sc * 100.0, 2),
                "gt_110_count": sum(1 for x in abs_dts if x >= 1.10),
                "results": ctc_items,
            }
            for r in scored:
                dt = r["delta_start"]
                ctc_dur = r["ctc_end"] - r["ctc_start"]
                if ctc_dur < 0.35 or r["ctc_score"] < 0.16:
                    continue
                caveats: list[str] = []
                if r.get("has_stripped_digits"):
                    caveats.append("含被剥离数字")
                if r.get("boundary_clipped"):
                    caveats.append("贴块边界")
                caveat_tag = f" [{'+'.join(caveats)}->降P1]" if caveats else ""

                if abs(dt) >= 1.10 and r["ctc_score"] >= p0_score_thr:
                    sev = "P1" if caveats else "P0"
                    all_findings.append(
                        {
                            "severity": sev,
                            "type": "CTC_TIME_DRIFT" if caveats else "CTC_TIME_MISMATCH",
                            "song": lineno_to_song.get(r["lineno"], ""),
                            "lineno": r["lineno"],
                            "start": round(r["ass_start"], 2),
                            "end": round(r["ass_end"], 2),
                            "ctc_start": r["ctc_start"],
                            "ctc_end": r["ctc_end"],
                            "delta_start": dt,
                            "ctc_score": r["ctc_score"],
                            "detail": (
                                f"CTC 物理起唱偏差 {dt:+.2f}s (score={r['ctc_score']:.2f}, "
                                f"CTC物理起止 {fmt_ts(r['ctc_start'])}~{fmt_ts(r['ctc_end'])}){caveat_tag} | 「{r['text']}」"
                            ),
                        }
                    )
                elif abs(dt) >= 0.75 and r["ctc_score"] >= p1_score_thr:
                    all_findings.append(
                        {
                            "severity": "P1",
                            "type": "CTC_TIME_DRIFT",
                            "song": lineno_to_song.get(r["lineno"], ""),
                            "lineno": r["lineno"],
                            "start": round(r["ass_start"], 2),
                            "end": round(r["ass_end"], 2),
                            "ctc_start": r["ctc_start"],
                            "ctc_end": r["ctc_end"],
                            "delta_start": dt,
                            "ctc_score": r["ctc_score"],
                            "detail": (
                                f"CTC 物理起唱微偏 {dt:+.2f}s (score={r['ctc_score']:.2f}, "
                                f"CTC物理起止 {fmt_ts(r['ctc_start'])}~{fmt_ts(r['ctc_end'])}){caveat_tag} | 「{r['text']}」"
                            ),
                        }
                    )

                # 尾音提前熄灭检测：歌手物理尚未唱完且后方存在充足空白，却提前灭掉 >=0.85s -> P1 提示延长 end
                early_cut = float(r["ctc_end"]) - float(r["ass_end"])
                gap_next = lineno_gap_next.get(r["lineno"], 0.0)
                if (
                    not caveats
                    and early_cut >= 0.85
                    and gap_next >= 0.50
                    and r["ctc_score"] >= p1_score_thr
                    and (float(r["ctc_end"]) - float(r["ass_start"])) <= 11.5
                ):
                    all_findings.append(
                        {
                            "severity": "P1",
                            "type": "CTC_EARLY_CUTOFF",
                            "song": lineno_to_song.get(r["lineno"], ""),
                            "lineno": r["lineno"],
                            "start": round(r["ass_start"], 2),
                            "end": round(r["ass_end"], 2),
                            "ctc_start": r["ctc_start"],
                            "ctc_end": r["ctc_end"],
                            "early_cut_sec": round(early_cut, 2),
                            "ctc_score": r["ctc_score"],
                            "detail": (
                                f"CTC 尾音提前熄灭 -{early_cut:.2f}s (score={r['ctc_score']:.2f}, "
                                f"CTC物理唱完 {fmt_ts(r['ctc_end'])}, 后空 {gap_next:.2f}s) | 「{r['text']}」"
                            ),
                        }
                    )

            # 聚合检测低置信重伴奏段连续 >=3 句同向 CTC 偏移（防止单句低分静默漏网）
            all_findings.extend(detect_ctc_coherent_block_drift(ctc_items, lineno_to_song))

    all_findings.sort(key=lambda x: (0 if x["severity"] == "P0" else 1, x["start"]))
    p0 = [f for f in all_findings if f["severity"] == "P0"]
    p1 = [f for f in all_findings if f["severity"] == "P1"]

    # 按时间顺序将相近的 P0/P1 异常合并成高危待审短窗（超 18s 单异常自动切片拆窗，保障直听精度）
    review_windows: list[dict] = []
    for f in sorted(all_findings, key=lambda x: (float(x["start"]), float(x["end"]))):
        if float(f["end"]) <= 0.0 and float(f["start"]) <= 0.0:
            # 全局元告警（如 CTC_AUDIT_UNAVAILABLE）无音频时间段，不切 MP3
            continue
        lo = max(0.0, float(f["start"]) - 3.0)
        hi = max(lo + 4.0, float(f["end"]) + 3.0)
        sub_spans: list[tuple[float, float]] = []
        if hi - lo <= 18.0:
            sub_spans.append((lo, hi))
        else:
            cur_t = lo
            while cur_t < hi - 1.0:
                nxt_t = min(hi, cur_t + 16.0)
                sub_spans.append((cur_t, nxt_t))
                if nxt_t >= hi:
                    break
                cur_t = nxt_t - 1.5
        for s_lo, s_hi in sub_spans:
            if (
                review_windows
                and s_lo <= review_windows[-1]["end_sec"] + 3.0
                and (max(review_windows[-1]["end_sec"], s_hi) - review_windows[-1]["start_sec"]) <= 18.0
            ):
                rw = review_windows[-1]
                rw["end_sec"] = round(max(rw["end_sec"], s_hi), 2)
                rw["end"] = fmt_ts(rw["end_sec"])
                rw["severity"] = "P0" if (rw["severity"] == "P0" or f["severity"] == "P0") else "P1"
                if not rw["song"] and f.get("song"):
                    rw["song"] = f["song"]
                if f not in rw["findings"]:
                    rw["findings"].append(f)
            else:
                review_windows.append(
                    {
                        "idx": len(review_windows) + 1,
                        "severity": f["severity"],
                        "song": f.get("song", ""),
                        "start_sec": round(s_lo, 2),
                        "end_sec": round(s_hi, 2),
                        "start": fmt_ts(s_lo),
                        "end": fmt_ts(s_hi),
                        "findings": [f],
                    }
                )

    if cut_review_dir and source_media and source_media.exists() and ffmpeg_bin:
        cut_review_dir.mkdir(parents=True, exist_ok=True)
        # 清理目录中上次遗留的旧 audit_*.mp3，避免历史旧窗干扰新一轮听辨
        for old_mp3 in cut_review_dir.glob("audit_*.mp3"):
            try:
                old_mp3.unlink()
            except OSError:
                pass
        for rw in review_windows:
            dur = max(4.0, rw["end_sec"] - rw["start_sec"])
            mp3_p = cut_review_dir / f"audit_{rw['idx']:02d}_{rw['severity']}_{int(rw['start_sec']):05d}_{int(rw['end_sec']):05d}.mp3"
            cut_stereo_mp3_clip(
                ffmpeg_bin=ffmpeg_bin,
                source_media=source_media,
                start_sec=rw["start_sec"],
                dur_sec=dur,
                out_mp3=mp3_p,
                audio_stream_spec=audio_stream_spec,
                bitrate="192k",
            )
            rw["audio_clip"] = str(mp3_p)

    tot_c = sum(s["cues"] for s in song_stats)
    tot_v = sum(s["verified"] for s in song_stats)
    return {
        "ass_path": str(ass_path),
        "format_gate": fmt_gate,
        "summary": {
            "total_bilingual_pairs": len(src_cues),
            "p0_count": len(p0),
            "p1_count": len(p1),
            "review_windows_count": len(review_windows),
            "song_cues_audited": tot_c,
            "song_cues_asr_verified": tot_v,
            "asr_verified_pct": round(tot_v / max(1, tot_c) * 100.0, 2),
            "release_ready": fmt_gate["passed"] and len(p0) == 0,
        },
        "ctc_audit": {k: v for k, v in ctc_audit_info.items() if k != "results"},
        "ctc_results": ctc_audit_info.get("results", []),
        "p0_findings": p0,
        "p1_findings": p1,
        "review_windows": review_windows,
        "song_stats": song_stats,
    }


def format_audit_report_text(res: dict[str, Any]) -> str:
    """将审计结果格式化为易读终端报告。"""
    s = res["summary"]
    fg = res["format_gate"]
    fmt_status = "PASS (0 违规)" if fg["passed"] else f"FAIL ({fg['total_violations']} 违规)"
    lines = [
        "=== 最终 ASS 双门禁深度审计报告 ===",
        f"文件: {res['ass_path']}",
        f"格式硬门禁 (17项): {fmt_status}",
        f"语义/时间轴审计 : P0(严重阻断)={s['p0_count']} | P1(待听辨核销)={s['p1_count']} | 待审合并窗={s['review_windows_count']}",
        f"上游ASR实证率   : {s['song_cues_asr_verified']}/{s['song_cues_audited']} ({s['asr_verified_pct']:.1f}%) [仅反映上游ASR覆盖，不代表字幕错误率]",
    ]
    ctc = res.get("ctc_audit") or {}
    if ctc.get("enabled"):
        if ctc.get("error"):
            lines.append(f"CTC 物理强制对齐: [失败/不可用] error={ctc['error']}")
        else:
            fail_note = f", 失败块={ctc['blocks_failed']}/{ctc['blocks_total']}" if ctc.get("blocks_failed") else ""
            lines.append(
                f"CTC 物理强制对齐: 高置信 {ctc['high_conf_cues']}/{ctc['aligned_cues']} 句 | "
                f"中位误差={ctc['median_abs_dt_sec']:.2f}s | "
                f"≤0.3s:{ctc['le_030_pct']:.1f}% | ≤0.5s:{ctc['le_050_pct']:.1f}% | ≤0.75s:{ctc['le_075_pct']:.1f}% | "
                f"≥1.1s:{ctc['gt_110_count']} 句 ({'纯人声' if ctc.get('used_vocal_track') else '原混音'}, {ctc.get('elapsed_sec')}s{fail_note})"
            )
    lines.append(f"放行判定        : {'[RELEASE READY]' if s['release_ready'] else '[BLOCKED - 存在 P0 缺陷或格式违规]'}")
    if not fg["passed"]:
        lines.append("\n--- [格式门禁违规] ---")
        for k, v in fg["violations"].items():
            lines.append(f"  * {k}: {len(v)} ({v[0]})")
    if res["p0_findings"]:
        lines.append("\n--- [P0 严重阻断缺陷] ---")
        for f in res["p0_findings"]:
            ln = f"L{f['lineno']} " if "lineno" in f else ""
            sg = f"[{f['song']}] " if f.get("song") else ""
            lines.append(f"  [P0][{f['type']}] {fmt_ts(f['start'])}~{fmt_ts(f['end'])} {ln}{sg}{f['detail']}")
    if res["p1_findings"]:
        lines.append("\n--- [P1 风险 / 待听辨核销项] ---")
        for f in res["p1_findings"]:
            ln = f"L{f['lineno']} " if "lineno" in f else ""
            sg = f"[{f['song']}] " if f.get("song") else ""
            lines.append(f"  [P1][{f['type']}] {fmt_ts(f['start'])}~{fmt_ts(f['end'])} {ln}{sg}{f['detail']}")
    if res["song_stats"]:
        lines.append("\n--- [分曲上游 ASR 实证率（参考值，请以 P0 与 CTC 物理对齐为准）] ---")
        for st in res["song_stats"]:
            mark = " <-- 上游ASR偏稀疏" if st["verified_ratio"] < 0.80 else ""
            lines.append(f"  {st['song']:32s} | {st['verified']:3d}/{st['cues']:3d} ({st['verified_ratio']*100:5.1f}%){mark}")
    return "\n".join(lines)
