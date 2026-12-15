# -*- coding: utf-8 -*-
"""
词级时间戳合并、Live 专用断句器与标准 SRT 读写模块。
"""

import re
from pathlib import Path

_SRT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)


def norm_ja(text: str) -> str:
    """移除空白、标点与装饰符号，仅保留日文/字母/数字用于文本相似度比对。"""
    return re.sub(r"[\s。、！？!?.,・「」『』（）()\[\]…ー\-~〜♪♫\"'‘’“”]+", "", text).lower()


def format_srt_time(seconds: float) -> str:
    """将秒数格式化为标准 SRT 时间码 HH:MM:SS,mmm。"""
    seconds = max(0.0, seconds)
    ms = int(round(seconds * 1000))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def parse_srt(path: Path) -> list[dict]:
    """解析单语标准 SRT 文件为 [{start, end, text}]。"""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    cues: list[dict] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        t_idx = -1
        for i, ln in enumerate(lines[:2]):
            m = _SRT_TIME_RE.search(ln)
            if m:
                t_idx = i
                break
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        start = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        end = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        body = " ".join(lines[t_idx + 1 :]).strip()
        if body:
            cues.append({"start": start, "end": end, "text": body})
    return cues


def parse_bilingual_srt_ja(path: Path) -> list[dict]:
    """解析双语 SRT（默认中文在上、日文在下），返回 [{start, end, text(ja), zh}]。"""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    cues: list[dict] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        m = None
        t_idx = -1
        for i, ln in enumerate(lines[:2]):
            m = _SRT_TIME_RE.search(ln)
            if m:
                t_idx = i
                break
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        start = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        end = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        body_lines = lines[t_idx + 1 :]
        if not body_lines:
            continue
        ja_line = body_lines[-1]
        zh_line = body_lines[0] if len(body_lines) >= 2 else ""
        cues.append({"start": start, "end": end, "text": ja_line, "zh": zh_line})
    return cues


def write_srt(cues: list[dict], out_path: Path) -> None:
    """写出标准单语 UTF-8 SRT 文件。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, c in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(c['start'])} --> {format_srt_time(c['end'])}")
        lines.append(c["text"])
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_bilingual_srt(cues: list[dict], out_bi: Path, out_ja: Path | None = None) -> None:
    """写出双语 SRT（中文在上、日文在下）及可选纯日文 SRT。"""
    out_bi.parent.mkdir(parents=True, exist_ok=True)
    bi_lines: list[str] = []
    ja_lines: list[str] = []
    for idx, c in enumerate(cues, start=1):
        ts = f"{format_srt_time(c['start'])} --> {format_srt_time(c['end'])}"
        bi_lines.append(str(idx))
        bi_lines.append(ts)
        if c.get("zh"):
            bi_lines.append(c["zh"])
        bi_lines.append(c["ja"])
        bi_lines.append("")

        ja_lines.append(str(idx))
        ja_lines.append(ts)
        ja_lines.append(c["ja"])
        ja_lines.append("")

    out_bi.write_text("\n".join(bi_lines), encoding="utf-8")
    if out_ja is not None:
        out_ja.parent.mkdir(parents=True, exist_ok=True)
        out_ja.write_text("\n".join(ja_lines), encoding="utf-8")


def merge_overlapping_chunks(chunk_results: list[dict]) -> list[dict]:
    """
    将带重叠的滑动分片 word_info 无缝拼接到全局时间轴：
    1. 按分片 start 平移至全局时间；
    2. 在相邻分片重叠区内优先寻找最大自然停顿作为切分点 T_cut；
    3. 切点边界做 1~3 字符轻量去重。
    """
    shifted = []
    for item in sorted(chunk_results, key=lambda x: x["spec"]["idx"]):
        off = float(item["spec"]["start"])
        ws = []
        for w in item["words"]:
            if w.get("start") is None or w.get("end") is None:
                continue
            ws.append(
                {
                    "text": w["text"],
                    "start": round(float(w["start"]) + off, 3),
                    "end": round(float(w["end"]) + off, 3),
                    "source": item.get("source", f"gemini_chunk_{item['spec']['idx']:02d}"),
                }
            )
        ws.sort(key=lambda x: (x["start"], x["end"]))
        shifted.append({"spec": item["spec"], "words": ws})

    merged: list[dict] = []
    for i, ch in enumerate(shifted):
        ws = ch["words"]
        if not ws:
            continue
        if not merged:
            merged.extend(ws)
            continue

        prev_spec = shifted[i - 1]["spec"]
        ov_start = float(ch["spec"]["start"])
        ov_end = float(prev_spec["end"])
        if ov_end <= ov_start + 0.5:
            # 无重叠直接拼接
            merged.extend(ws)
            continue

        # 若前一片在重叠区内完全无词（如纯音乐首片或前片尾部漏识别），绝不硬砍后片前 7.5s 好词
        prev_in_ov = [w for w in merged if ov_start - 0.5 <= w["start"] <= ov_end + 0.5]
        if not prev_in_ov:
            last_end = float(merged[-1]["end"])
            merged.extend([w for w in ws if float(w["start"]) >= last_end - 0.15])
            continue

        ov_mid = (ov_start + ov_end) / 2.0
        lo, hi = ov_start + 2.0, ov_end - 2.0
        tail_idx = [k for k in range(len(merged)) if lo <= merged[k]["start"] <= hi]
        best_cut = ov_mid
        best_score = -1e9
        for k in tail_idx:
            if k + 1 < len(merged):
                gap = merged[k + 1]["start"] - merged[k]["end"]
                cut_t = (merged[k]["end"] + merged[k + 1]["start"]) / 2.0
                score = min(gap, 2.0) * 3.0 - abs(cut_t - ov_mid) * 0.15
                if any(merged[k]["text"].endswith(p) for p in ("。", "！", "？", "、")):
                    score += 0.5
                if score > best_score:
                    best_score = score
                    best_cut = cut_t

        merged = [w for w in merged if w["start"] < best_cut]
        incoming = [w for w in ws if w["start"] >= best_cut]

        if merged and incoming:
            for k in (3, 2, 1):
                if len(merged) >= k and len(incoming) >= k:
                    t1 = norm_ja("".join(x["text"] for x in merged[-k:]))
                    t2 = norm_ja("".join(x["text"] for x in incoming[:k]))
                    if t1 and t1 == t2 and (incoming[0]["start"] - merged[-1]["end"]) < 0.45:
                        incoming = incoming[k:]
                        break

        merged.extend(incoming)

    return merged


def build_live_cues(words: list[dict], onset_shift: float = -0.12) -> list[dict]:
    """
    Live 专用断句器：
    - 裁切单字超 1.2s 拖尾，防止间奏被吸收进句尾字幕；
    - 依据停顿间隙 (>=0.60s)、句末强标点、以及长度+次级停顿生成可读逐句字幕；
    - 可选应用全局声学起音补偿（默认 -0.12s，并严格防重叠）。
    """
    cleaned = []
    for i, w in enumerate(words):
        st = float(w["start"])
        ed = float(w["end"])
        if ed < st:
            ed = st + 0.08
        if ed - st > 1.20:
            ed = round(st + 1.20, 3)
        if i + 1 < len(words) and float(words[i + 1]["start"]) > st:
            ed = min(ed, float(words[i + 1]["start"]))
        cleaned.append({"text": w["text"], "start": st, "end": ed})

    cues: list[dict] = []
    buf: list[dict] = []

    def flush():
        nonlocal buf
        if not buf:
            return
        text = "".join(x["text"] for x in buf).strip()
        if text:
            st = max(0.0, buf[0]["start"] + onset_shift)
            ed = max(st + 0.25, buf[-1]["end"] + onset_shift * 0.5)
            cues.append({"start": round(st, 3), "end": round(ed, 3), "text": text})
        buf = []

    strong_end = ("。", "！", "？", "!", "?")
    weak_end = ("、", "，", ",")

    for w in cleaned:
        if buf:
            prev = buf[-1]
            gap = w["start"] - prev["end"]
            cur_text = "".join(x["text"] for x in buf)
            cur_dur = prev["end"] - buf[0]["start"]
            if gap >= 0.60:
                flush()
            elif len(cur_text) >= 18 and gap >= 0.25:
                flush()
            elif cur_dur >= 5.0 and gap >= 0.18:
                flush()
            elif len(cur_text) >= 32:
                flush()

        buf.append(w)
        cur_text = "".join(x["text"] for x in buf)
        if any(w["text"].endswith(p) for p in strong_end):
            flush()
        elif len(cur_text) >= 20 and any(w["text"].endswith(p) for p in weak_end):
            flush()

    flush()

    for i in range(len(cues) - 1):
        if cues[i + 1]["start"] <= cues[i]["start"]:
            cues[i + 1]["start"] = round(cues[i]["start"] + 0.10, 3)
            cues[i + 1]["end"] = max(cues[i + 1]["end"], round(cues[i + 1]["start"] + 0.20, 3))
        if cues[i]["end"] > cues[i + 1]["start"] - 0.01:
            cues[i]["end"] = round(max(cues[i]["start"] + 0.05, cues[i + 1]["start"] - 0.01), 3)
    return cues
