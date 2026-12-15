# -*- coding: utf-8 -*-
"""
日语读音字级歌词对齐引擎与自动异常盲区判定模块：
- 使用 pykakasi 将单字级词流与 Setlist LRC 歌词转为统一平假名读音串；
- 按 Setlist 顺序盲跑全局单调曲目定位（带严格上曲结束下界防跨曲吞并）；
- 单曲内执行局部读音滑窗 + 单调 Viterbi DP + 多阶段动态二次重锚定（适配 Live 加长 Solo/间奏）；
- 自动判定 missed 夹缝与低覆盖 (<80%) 异常盲区，支持融合局部 GPU 兜底 Whisper 词流。
"""

import re
from difflib import SequenceMatcher
from pathlib import Path

from .merger import format_srt_time, norm_ja

_META_RE = re.compile(
    r"^(作词|作曲|编曲|制作人|吉他|贝斯|鼓|键盘|和声|录音|混音|母带|弦乐|Lyrics|Music|Arranged)\s*[:：]",
    re.I,
)
_LRC_TAG_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,4}))?\]")
_SMALL_KANA_TRANS = str.maketrans("ぁぃぅぇぉゃゅょゎっ", "あいうえおやゆよわつ")

_KKS = None


def _get_kakasi():
    global _KKS
    if _KKS is None:
        try:
            import pykakasi

            _KKS = pykakasi.kakasi()
        except ImportError as exc:
            raise RuntimeError("缺少 pykakasi 依赖，请执行 `pip install pykakasi`") from exc
    return _KKS


def to_phonetic(text: str) -> str:
    """将日文转为归一化平假名 + 小写英文读音串，提升歌唱同音空耳匹配容错。"""
    s = re.sub(r"[\s。、！？!?.,・「」『』（）()\[\]…~〜♪♫\"'‘’“”\-]+", "", text)
    if not s:
        return ""
    kks = _get_kakasi()
    hira = "".join(item["hira"] for item in kks.convert(s)).lower()
    hira = hira.translate(_SMALL_KANA_TRANS)
    hira = re.sub(r"[ー\-]", "", hira)
    hira = re.sub(r"[^ぁ-んa-z0-9]", "", hira)
    return hira


def parse_bilingual_lrc(path: Path) -> list[dict]:
    """解析双语 LRC（支持单行多时间戳与 1~4 位小数，同行时间戳：日文行 + ♪ 开头的中文翻译行）。"""
    raw_lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    raw_items: list[tuple[float, int, str]] = []
    for line_no, ln in enumerate(raw_lines):
        s = ln.strip()
        if not s:
            continue
        tags = list(_LRC_TAG_RE.finditer(s))
        if not tags or tags[0].start() != 0:
            continue
        body = s[tags[-1].end():].strip()
        if not body or _META_RE.match(body):
            continue
        for m in tags:
            mm, ss, frac = m.groups()
            frac_sec = int(frac) / (10 ** len(frac)) if frac else 0.0
            t = int(mm) * 60 + int(ss) + frac_sec
            raw_items.append((t, line_no, body))

    # 按时间戳稳定排序（保持同时间戳日文在前、♪ 译文在后）
    raw_items.sort(key=lambda x: (x[0], 1 if x[2].startswith("♪") else 0, x[1]))

    entries: list[dict] = []
    for t, _, body in raw_items:
        if body.startswith("♪"):
            zh = body.lstrip("♪").strip()
            if entries and abs(entries[-1]["lrc_t"] - t) <= 0.15 and not entries[-1]["zh"]:
                entries[-1]["zh"] = zh
        else:
            ph = to_phonetic(body)
            if not ph:
                continue
            entries.append({"lrc_t": t, "ja": body, "zh": "", "phon": ph})

    for i, e in enumerate(entries):
        if i + 1 < len(entries):
            e["lrc_dur"] = min(max(entries[i + 1]["lrc_t"] - e["lrc_t"], 0.8), 10.0)
        else:
            e["lrc_dur"] = 4.0
    return entries


def _detect_collapsed_word_indices(words: list[dict]) -> set[int]:
    """
    检测 Gemini 偶发时间戳坍缩脉冲（连续 >=8 个词的时间总跨度 <0.30s），
    返回坍缩词索引集合，避免对齐器将多句歌词锚定在同一个 50ms 脉冲上制造重叠。
    """
    collapsed: set[int] = set()
    n = len(words)
    i = 0
    while i < n:
        j = i
        st0 = float(words[i]["start"])
        while j < n and (float(words[j]["start"]) - st0) < 0.30:
            j += 1
        if j - i >= 8:
            collapsed.update(range(i, j))
            i = j
        else:
            i += 1
    return collapsed


def detect_uniform_synthetic_indices(words: list[dict]) -> set[int]:
    """
    检测 Gemini 服务端强对齐脱锁后生成的“等步长伪插值词段”：
    连续 >= 6 个词的相邻单字时长完全一致（差值 <= 0.004s）。
    此类词段文本可信，但内部时间戳是服务端线性均分伪造的，常导致整段偏移 2~8 秒，
    严禁作为高置信时间锚点参与单曲定位与精对齐。
    """
    synthetic: set[int] = set()
    n = len(words)
    i = 0
    while i <= n - 6:
        # 仅检测 Gemini 来源（局部 Whisper 注入词本身单独标记，不混检）
        src = str(words[i].get("source", ""))
        if "fallback" in src:
            i += 1
            continue
        d0 = float(words[i]["end"]) - float(words[i]["start"])
        if d0 > 0.0005:
            j = i + 1
            while j < n:
                if "fallback" in str(words[j].get("source", "")):
                    break
                dj = float(words[j]["end"]) - float(words[j]["start"])
                if abs(dj - d0) <= 0.004:
                    j += 1
                else:
                    break
            if j - i >= 6:
                # 保留伪段首字作为弱边界参考，将内部假均分词标为 synthetic（若步长极端异常 <0.05s 或 >1.0s 则整段标为 synthetic）
                if d0 < 0.05 or d0 > 1.0:
                    synthetic.update(range(i, j))
                else:
                    synthetic.update(range(i + 1, j))
                i = j
                continue
        i += 1
    return synthetic


def build_asr_phonetic_stream(words: list[dict], skip_collapsed: bool = True) -> tuple[str, list[int]]:
    """将词级时间戳流展开为连续读音串，同时维护每个假名索引 -> word_info 索引的映射。"""
    collapsed = _detect_collapsed_word_indices(words) if skip_collapsed else set()
    chars: list[str] = []
    char_to_w: list[int] = []
    for idx, w in enumerate(words):
        if idx in collapsed:
            continue
        ph = to_phonetic(w["text"])
        if not ph:
            continue
        for ch in ph:
            chars.append(ch)
            char_to_w.append(idx)
    return "".join(chars), char_to_w


def best_submatch(needle: str, haystack: str, lo: int, hi: int, step: int = 2) -> list[tuple[float, int, int]]:
    """在 haystack[lo:hi] 内利用 2-gram 粗筛 + SequenceMatcher 边界精算找 Top-5 非重叠候选。"""
    n = len(needle)
    lo = max(0, lo)
    hi = min(len(haystack), hi)
    if n == 0 or hi - lo < max(2, n // 2):
        return []

    sub = haystack[lo:hi]
    stride = 1 if n <= 8 else step
    n_grams = {needle[i : i + 2] for i in range(max(1, n - 1))} if n >= 2 else {needle}

    coarse = []
    max_pos = max(0, len(sub) - max(1, int(n * 0.65)))
    for pos in range(0, max_pos + 1, stride):
        cand = sub[pos : pos + n + 2]
        if n >= 3:
            hits = sum(1 for g in n_grams if g in cand)
            if hits < max(1, int(len(n_grams) * 0.25)):
                continue
        sim = SequenceMatcher(None, needle, sub[pos : pos + n]).ratio()
        if sim >= 0.38:
            coarse.append((sim, pos))

    if not coarse:
        return []
    coarse.sort(reverse=True)

    picked = []
    for sim, pos in coarse:
        if any(abs(pos - p) < max(4, n // 2) for _, p, _ in picked):
            continue
        best_s, best_a, best_b = sim, pos, min(len(sub), pos + n)
        for da in range(-3, 4):
            a = max(0, pos + da)
            for db in range(-3, 4):
                b = min(len(sub), a + max(2, n + db))
                if b <= a:
                    continue
                s = SequenceMatcher(None, needle, sub[a:b]).ratio()
                if s > best_s:
                    best_s, best_a, best_b = s, a, b
        picked.append((best_s, lo + best_a, lo + best_b))
        if len(picked) >= 5:
            break
    return picked


def refine_match_span_bounds(
    needle: str,
    asr_phon: str,
    a: int,
    b: int,
    char_to_w: list[int],
    words: list[dict],
    silence_gap_sec: float = 2.0,
) -> tuple[int, int]:
    """
    精确裁剪滑窗匹配区间 [a, b)，根治“跨长静音偷沾前句尾字/后句首字”漂移 Bug：
    1. 用 SequenceMatcher.get_matching_blocks() 剥离滑窗首尾未参与匹配的边缘字符；
    2. 静音鸿沟保护：若首部 <=3 字符（且 <25% 区间长度）与后续正文词之间存在 >= silence_gap_sec
       的纯伴奏/静音断层，自动将起点推进至断层后的真实开唱字；尾部对称截断。
    """
    if b <= a or a < 0 or b > len(asr_phon):
        return a, b

    # 1. 剥离首尾未参与匹配的游离边缘字符
    blocks = [blk for blk in SequenceMatcher(None, needle, asr_phon[a:b]).get_matching_blocks() if blk.size > 0]
    if blocks:
        ra = a + blocks[0].b
        rb = a + blocks[-1].b + blocks[-1].size
        if rb > ra:
            a, b = ra, rb

    # 2. 跨静音鸿沟边界保护（防止前句尾字偶合字母跨 10s+ 间奏拉早整句起点；扫描至最内侧断层）
    span_len = b - a
    if span_len >= 4:
        edge_limit = min(6, max(1, span_len // 3))
        # 2a. 检查前部 edge_limit 字符内最靠内的静音断层
        new_a = a
        for k in range(a, min(b - 1, a + edge_limit)):
            w_cur = words[char_to_w[k]]
            w_nxt = words[char_to_w[k + 1]]
            if char_to_w[k] != char_to_w[k + 1]:
                gap = float(w_nxt["start"]) - float(w_cur["end"])
                if gap >= silence_gap_sec:
                    new_a = k + 1
        a = new_a
        # 2b. 检查尾部 edge_limit 字符内最靠内的静音断层
        span_len = b - a
        edge_limit = min(6, max(1, span_len // 3))
        new_b = b
        for k in range(b - 1, max(a, b - 1 - edge_limit), -1):
            w_prev = words[char_to_w[k - 1]]
            w_cur = words[char_to_w[k]]
            if char_to_w[k - 1] != char_to_w[k]:
                gap = float(w_cur["start"]) - float(w_prev["end"])
                if gap >= silence_gap_sec:
                    new_b = k
        b = new_b

    return a, b


def locate_song_window(
    lrc_lines: list[dict],
    asr_phon: str,
    char_to_w: list[int],
    words: list[dict],
    min_time: float,
    max_time: float,
) -> dict | None:
    """通过单曲多行歌词在 [min_time, max_time] 内的偏移直方图投票定位曲目真实时间窗口。"""
    lo_c = 0
    while lo_c < len(char_to_w) and words[char_to_w[lo_c]]["start"] < min_time:
        lo_c += 1
    hi_c = lo_c
    while hi_c < len(char_to_w) and words[char_to_w[hi_c]]["start"] <= max_time:
        hi_c += 1
    if hi_c - lo_c < 30:
        return None

    probe_lines = [ln for ln in lrc_lines if len(ln["phon"]) >= 8]
    if len(probe_lines) < 4:
        # 兼容大量短句构成的摇滚/呼喊曲，避免探针行不足 2 条直接误判 missed
        probe_lines = [ln for ln in lrc_lines if len(ln["phon"]) >= 4]
    if len(probe_lines) < 2:
        probe_lines = [ln for ln in lrc_lines if len(ln["phon"]) >= 2]
    if len(probe_lines) > 24:
        step = len(probe_lines) / 24.0
        probe_lines = [probe_lines[int(i * step)] for i in range(24)]

    votes = []
    for ln in probe_lines:
        for sim, a, _ in best_submatch(ln["phon"], asr_phon, lo_c, hi_c, step=3)[:2]:
            if sim >= 0.52:
                asr_t = words[char_to_w[a]]["start"]
                votes.append((asr_t - ln["lrc_t"], sim, asr_t, ln["lrc_t"]))

    if not votes:
        return None

    best_score = -1.0
    best_offset = None
    best_inliers = []
    for off, _, _, _ in votes:
        inliers = [v for v in votes if abs(v[0] - off) <= 12.0]
        score = sum(v[1] ** 2 for v in inliers)
        if score > best_score:
            best_score = score
            best_inliers = inliers
            best_offset = sorted(v[0] for v in inliers)[len(inliers) // 2]

    if best_score < 1.2 or len(best_inliers) < 2:
        return None

    # 对现场删段/短版曲目（如跳过第2番），避免单一全局 offset 将 est_start 提前拉偏倒灌进上一首歌：
    # 结合主簇内最早真实命中时间做合理夹紧
    earliest_inlier_t = min(v[2] for v in best_inliers)
    est_start_by_off = best_offset + lrc_lines[0]["lrc_t"] - 20.0
    est_start = max(min_time, min(est_start_by_off, earliest_inlier_t - 15.0))
    if earliest_inlier_t - est_start > 120.0:
        est_start = max(min_time, earliest_inlier_t - 90.0)
    est_end = min(max_time, best_offset + lrc_lines[-1]["lrc_t"] + 35.0)
    return {
        "offset": best_offset,
        "score": round(best_score, 2),
        "inliers": len(best_inliers),
        "earliest_inlier_t": earliest_inlier_t,
        "est_start": est_start,
        "est_end": est_end,
    }


def _smooth_and_interpolate_anchors(
    lrc_lines: list[dict],
    chosen: list[dict | None],
    words: list[dict],
    synthetic_word_idxs: set[int],
    char_to_w: list[int],
) -> tuple[list[dict], list[dict]]:
    """
    核心泛化防漂移模块（单曲局部中位数离群清洗 + 乐段保速插值）：
    1. 标记落在 Gemini 等步长伪插值段 (synthetic_uniform) 的锚点为“低时间可信”；
    2. 对真实锚点计算局部偏移 off_i = start_i - lrc_t_i，用邻近真实锚点中位数剔除孤立跳变坏锚点 (>1.8s)
       以及时间伪造的 synthetic 偏移锚点 (>0.9s)，同时完整保留 Live 真实加长间奏导致的群体阶跃偏移；
    3. 缺失行采用“乐段保速插值”：相邻 lrc_dt <= 5.5s 的连续唱句按真实演奏速率 (~1.0x) 紧贴前/后锚点推进，
       将 Live 间奏加长/缩短的时间差全部吸收在 lrc_dt > 5.5s 的真实间奏间隙里，绝不扭曲非间奏唱句！
    4. 返回 (aligned_cues, unanchored_warnings)。
    """
    n_lines = len(lrc_lines)
    # 1. 标注每条命中锚点是否落在 Gemini 伪插值段内
    is_synth = [False] * n_lines
    for i, c in enumerate(chosen):
        if c is None:
            continue
        span_w = [char_to_w[k] for k in range(c["a"], max(c["a"] + 1, c["b"]))]
        if span_w:
            s_ratio = sum(1 for wi in span_w if wi in synthetic_word_idxs) / len(span_w)
            # 起始字就在伪段内，或整句超 50% 落在伪段内 -> 标记为伪时间戳锚点
            if (span_w[0] in synthetic_word_idxs) or (s_ratio >= 0.50):
                is_synth[i] = True

    # 2. 收集高置信“真实非伪造锚点”，并用局部邻域中位数过滤孤立坏锚点
    trusted: list[int] = [i for i, c in enumerate(chosen) if c is not None and not is_synth[i]]
    if len(trusted) < 3:
        trusted = [i for i, c in enumerate(chosen) if c is not None]

    # 对每个候选锚点（包含 synthetic 和普通锚点）做局部中位数偏移检验
    good_chosen: list[dict | None] = list(chosen)
    if len(trusted) >= 4:
        for i, c in enumerate(chosen):
            if c is None:
                continue
            off_i = c["start"] - lrc_lines[i]["lrc_t"]
            # 取左右各最多 3 个不同索引的真实锚点（优先同一乐段或相近行）
            left_nb = [k for k in trusted if k < i][-3:]
            right_nb = [k for k in trusted if k > i][:3]
            nbs = left_nb + right_nb
            if len(nbs) < 2:
                continue
            nb_offs = sorted(chosen[k]["start"] - lrc_lines[k]["lrc_t"] for k in nbs)
            med_off = nb_offs[len(nb_offs) // 2]
            # 若左右邻居彼此偏移一致（说明中间没有发生 Live 真实间奏阶跃）
            left_med = sorted(chosen[k]["start"] - lrc_lines[k]["lrc_t"] for k in left_nb)[len(left_nb) // 2] if left_nb else med_off
            right_med = sorted(chosen[k]["start"] - lrc_lines[k]["lrc_t"] for k in right_nb)[len(right_nb) // 2] if right_nb else med_off
            same_regime = abs(left_med - right_med) <= 2.2

            if is_synth[i] and abs(off_i - med_off) > 0.75:
                # Gemini 等步长伪时间戳发生明显偏移 -> 丢弃其假时间，交由保速插值恢复！
                good_chosen[i] = None
            elif same_regime and abs(off_i - med_off) > 1.80:
                # 左右均一致但单句孤立跳变 >1.8s -> 典型重复副歌错锚/坏锚点，降级重插！
                good_chosen[i] = None

    # 2b. 反复词 ASR 塌缩压缩清洗：若相邻两句（或连续短簇）实际起唱间隔远小于官方 LRC 跨度
    # （如 2.8s 节奏句被塌缩挤压到 <0.8s，常见于重摇滚重复英文副歌），统一降级为 None，
    # 交由右侧/左侧高置信实唱锚点按 tempo_scale 与 LRC 恒定节拍网格展开！
    cur_anchors = [i for i, c in enumerate(good_chosen) if c is not None]
    collapsed_idxs: set[int] = set()
    for k in range(len(cur_anchors) - 1):
        p, q = cur_anchors[k], cur_anchors[k + 1]
        if q - p <= 2:
            ldt = lrc_lines[q]["lrc_t"] - lrc_lines[p]["lrc_t"]
            adt = good_chosen[q]["start"] - good_chosen[p]["start"]
            if ldt >= 1.8 and adt < min(0.95, ldt * 0.35):
                # 仅淘汰偏离右侧高置信主干更远、或处于连续塌缩团块内的锚点
                collapsed_idxs.add(p)
                collapsed_idxs.add(q)
    # 保护块末真正恢复正常节拍的高置信锚点（避免把紧随其后的正常句误删）
    for ci in list(collapsed_idxs):
        if ci + 1 < len(lrc_lines) and good_chosen[ci + 1] is not None and (ci + 1) not in collapsed_idxs:
            ldt_r = lrc_lines[ci + 1]["lrc_t"] - lrc_lines[ci]["lrc_t"]
            adt_r = good_chosen[ci + 1]["start"] - good_chosen[ci]["start"]
            if ldt_r >= 1.5 and 0.65 * ldt_r <= adt_r <= 1.45 * ldt_r:
                collapsed_idxs.discard(ci)
    for ci in collapsed_idxs:
        good_chosen[ci] = None

    anchors = [i for i, c in enumerate(good_chosen) if c is not None]
    if not anchors:
        anchors = [i for i, c in enumerate(chosen) if c is not None]
        good_chosen = list(chosen)
    if not anchors:
        return [], []

    # 估算本首歌整体真实演奏倍率（相邻无间奏真锚点对的实际时长 / LRC时长 中位数，钳位在 0.92~1.08）
    rates = []
    for k in range(len(anchors) - 1):
        p, q = anchors[k], anchors[k + 1]
        ldt = lrc_lines[q]["lrc_t"] - lrc_lines[p]["lrc_t"]
        adt = good_chosen[q]["start"] - good_chosen[p]["start"]
        if 2.0 <= ldt <= 12.0 and adt > 0.5:
            # 确认中间没有大间奏
            max_gap = max(lrc_lines[m + 1]["lrc_t"] - lrc_lines[m]["lrc_t"] for m in range(p, q))
            if max_gap <= 5.5:
                r = adt / ldt
                if 0.88 <= r <= 1.12:
                    rates.append(r)
    tempo_scale = sorted(rates)[len(rates) // 2] if rates else 1.0

    # 3. 乐段保速插值生成最终每行起止时间
    aligned: list[dict] = []
    warnings: list[dict] = []
    recorded_gap_spans: set[tuple[int, int]] = set()

    for i, ln in enumerate(lrc_lines):
        c = good_chosen[i]
        if c is not None:
            st, ed = c["start"], c["end"]
            src = f"matched({c['sim']:.2f})"
        else:
            prev_a = max((a for a in anchors if a < i), default=None)
            next_a = min((a for a in anchors if a > i), default=None)

            if prev_a is not None and next_a is not None:
                t_p, t_q = good_chosen[prev_a]["start"], good_chosen[next_a]["start"]
                l_p, l_q = lrc_lines[prev_a]["lrc_t"], lrc_lines[next_a]["lrc_t"]
                actual_span = t_q - t_p
                lrc_span = l_q - l_p
                if lrc_span <= 0.0 or actual_span <= 0.0 or actual_span >= max(45.0, lrc_span * 2.2):
                    continue

                # 下限保护：若 4 句以上且原唱跨度 >=12s 被极端压缩到不到原唱时长的 45%，
                # 说明中间极可能是 Live 删段或锚点压缩异常，绝不硬塞一堆 0.2s 闪现假插值！
                if (next_a - prev_a) >= 4 and lrc_span >= 12.0 and actual_span < lrc_span * 0.45:
                    if (prev_a, next_a) not in recorded_gap_spans:
                        recorded_gap_spans.add((prev_a, next_a))
                        warnings.append(
                            {
                                "start": format_srt_time(t_p)[:8],
                                "end": format_srt_time(t_q)[:8],
                                "start_sec": round(t_p, 2),
                                "end_sec": round(t_q, 2),
                                "gap_sec": round(actual_span, 1),
                                "missing_lines": next_a - prev_a - 1,
                                "reason": "compressed_gap",
                            }
                        )
                    continue

                # 检查 [prev_a, next_a] 内部是否存在明显的间奏间隙 (lrc_dt > 5.5s)
                interlude_idxs = [
                    m for m in range(prev_a, next_a)
                    if (lrc_lines[m + 1]["lrc_t"] - lrc_lines[m]["lrc_t"]) > 5.5
                ]

                if (prev_a, next_a) not in recorded_gap_spans:
                    missing_cnt = next_a - prev_a - 1
                    inner_words = sum(
                        1
                        for w in words
                        if (t_p + 0.8) <= float(w["start"]) <= (t_q - 0.8) and norm_ja(str(w.get("text", "")))
                    )
                    if actual_span >= 22.0 and missing_cnt >= 4:
                        recorded_gap_spans.add((prev_a, next_a))
                        warnings.append(
                            {
                                "start": format_srt_time(t_p)[:8],
                                "end": format_srt_time(t_q)[:8],
                                "start_sec": round(t_p, 2),
                                "end_sec": round(t_q, 2),
                                "gap_sec": round(actual_span, 1),
                                "missing_lines": missing_cnt,
                                "inner_words": inner_words,
                                "reason": "unanchored_gap",
                            }
                        )
                    elif actual_span >= 8.0 and missing_cnt >= 2 and inner_words <= 2:
                        # 局部重伴奏零词空洞（如 10~20s 摇滚桥段漏识别）：即使整曲锚定率较高也须切短窗分离人声补扫
                        recorded_gap_spans.add((prev_a, next_a))
                        warnings.append(
                            {
                                "start": format_srt_time(t_p)[:8],
                                "end": format_srt_time(t_q)[:8],
                                "start_sec": round(t_p, 2),
                                "end_sec": round(t_q, 2),
                                "gap_sec": round(actual_span, 1),
                                "missing_lines": missing_cnt,
                                "inner_words": inner_words,
                                "reason": "local_zero_hole",
                            }
                        )

                if interlude_idxs:
                    # 乐段保速原则：间奏之前的唱句紧贴左锚点按 tempo_scale 保速推进；
                    # 间奏之后的唱句紧贴右锚点按 tempo_scale 保速回推；伸缩差全部由间奏吸收！
                    first_inter = interlude_idxs[0]
                    last_inter = interlude_idxs[-1]
                    if i <= first_inter:
                        st = t_p + (ln["lrc_t"] - l_p) * tempo_scale
                        src = "interp_tempo_left"
                    elif i > last_inter:
                        st = t_q - (l_q - ln["lrc_t"]) * tempo_scale
                        src = "interp_tempo_right"
                    else:
                        ratio = (ln["lrc_t"] - l_p) / lrc_span
                        st = t_p + ratio * actual_span
                        src = "interp_mid"
                    # 确保严格落在左右锚点之内
                    st = max(t_p + 0.25, min(t_q - 0.35, st))
                else:
                    # 同一连续乐段内无间奏：若两端偏移差很小用线性比例，否则按距离更近的锚点保速贴合
                    ratio = (ln["lrc_t"] - l_p) / lrc_span
                    st = t_p + ratio * actual_span
                    src = "interp_mid"
                ed = st + ln["lrc_dur"] * tempo_scale

            elif prev_a is not None and (i - prev_a) <= 4:
                st = good_chosen[prev_a]["start"] + (ln["lrc_t"] - lrc_lines[prev_a]["lrc_t"]) * tempo_scale
                ed = st + ln["lrc_dur"] * tempo_scale
                has_evidence = any(st - 1.5 <= float(w["start"]) <= ed + 1.5 for w in words)
                if not has_evidence:
                    continue
                src = "interp_tail"
            elif next_a is not None and (next_a - i) <= 4:
                st = good_chosen[next_a]["start"] - (lrc_lines[next_a]["lrc_t"] - ln["lrc_t"]) * tempo_scale
                ed = st + ln["lrc_dur"] * tempo_scale
                has_evidence = any(st - 1.5 <= float(w["start"]) <= ed + 1.5 for w in words)
                if not has_evidence:
                    continue
                src = "interp_head"
            else:
                continue

        # 严格单句停留上限与防短截断下限保护：
        # 1. 先夹紧负起点，防止负时长或拖入纯间奏；
        # 2. 对长间奏前的插值句，若尾部出现与当前歌词读音明显无关的新词群（如开场/曲间 MC），
        #    提前收束歌词 end，杜绝 7.5s 假延伸吞噬紧随 MC；
        # 3. 对只匹配到前半截 ASR 词的 matched 句，结合官方 LRC 句长做尾音延展下限保护，杜绝 0.5s 闪现截断。
        st = max(0.0, float(st))
        lrc_exp = float(ln["lrc_dur"]) * tempo_scale
        max_dur = min(7.5, max(2.0, lrc_exp * 1.18 + 0.8))
        ed = min(float(ed), st + max_dur)

        if c is not None:
            # 实唱匹配句防过早截断：若 ASR 仅匹配到前几个词导致时值远短于 LRC 自然跨度，温和补足尾音时值
            is_last_line = (i == len(lrc_lines) - 1)
            lrc_cap = 6.5 if is_last_line else 5.0
            lrc_safe = min(lrc_cap, max(1.6, lrc_exp * 0.85))
            ja_chars = len(norm_ja(ln["ja"]))
            min_read = min(lrc_safe, max(1.45, ja_chars * 0.16 + 0.45))
            if (ed - st) < lrc_safe and lrc_exp >= 1.8:
                desired_ed = st + min(lrc_safe, max(min_read, lrc_exp * 0.78))
                if desired_ed > ed + 0.15:
                    # 防越界护栏：若延展区间内存在 >=3 个与本句无关的后续词（如紧跟的 MC），止步于其前 0.10s
                    ext_words = [
                        w for w in words
                        if (ed + 0.25) <= float(w["start"]) <= (desired_ed + 0.15)
                        and norm_ja(str(w.get("text", "")))
                    ]
                    if len(ext_words) >= 3:
                        ext_txt = "".join(str(w.get("text", "")) for w in ext_words)
                        ext_phon = to_phonetic(ext_txt)
                        sim_ext = SequenceMatcher(None, ext_phon, ln["phon"]).ratio() if (ext_phon and ln["phon"]) else 0.0
                        if sim_ext < 0.25:
                            desired_ed = min(desired_ed, float(ext_words[0]["start"]) - 0.10)
                    ed = max(ed, min(st + max_dur, desired_ed))
        else:
            # 长间奏前插值句防吞 MC：自身唱词自然长度外若出现明显无关词簇（如 Hello, happy. レオナです），提前让出空间
            if lrc_exp >= 6.0 and (ed - st) >= 4.5:
                ja_chars = len(norm_ja(ln["ja"]))
                nat_end = st + min(4.8, max(2.2, ja_chars * 0.24 + 1.0))
                tail_words = [
                    w for w in words
                    if nat_end <= float(w["start"]) <= (ed + 1.2)
                    and norm_ja(str(w.get("text", "")))
                ]
                if len(tail_words) >= 3:
                    t_txt = "".join(str(w.get("text", "")) for w in tail_words)
                    t_phon = to_phonetic(t_txt)
                    sim_tail = SequenceMatcher(None, t_phon, ln["phon"]).ratio() if (t_phon and ln["phon"]) else 0.0
                    if sim_tail < 0.28:
                        ed = min(ed, max(st + 1.8, float(tail_words[0]["start"]) - 0.15))

        aligned.append(
            {
                "start": round(st, 3),
                "end": round(max(st + 0.35, ed), 3),
                "ja": ln["ja"],
                "zh": ln["zh"],
                "src": src,
                "lrc_idx": i,
            }
        )

    return aligned, warnings


def _align_single_stage(
    lrc_lines: list[dict],
    asr_phon: str,
    char_to_w: list[int],
    words: list[dict],
    win: dict,
    synthetic_word_idxs: set[int] | None = None,
) -> tuple[list[dict], set[int], list[dict]]:
    """单曲内基于局部读音滑窗 + 单调 Viterbi DP + 保速平滑的精确字级行对齐。"""
    if synthetic_word_idxs is None:
        synthetic_word_idxs = detect_uniform_synthetic_indices(words)

    est_start, est_end, base_off = win["est_start"], win["est_end"], win["offset"]
    lo_song = 0
    while lo_song < len(char_to_w) and words[char_to_w[lo_song]]["start"] < est_start:
        lo_song += 1
    hi_song = lo_song
    while hi_song < len(char_to_w) and words[char_to_w[hi_song]]["start"] <= est_end:
        hi_song += 1

    all_cands: list[list[dict | None]] = []
    for ln in lrc_lines:
        exp_t = base_off + ln["lrc_t"]
        t_lo = max(est_start, exp_t - 28.0)
        t_hi = min(est_end, exp_t + 28.0)
        c_lo = lo_song
        while c_lo < hi_song and words[char_to_w[c_lo]]["start"] < t_lo:
            c_lo += 1
        c_hi = c_lo
        while c_hi < hi_song and words[char_to_w[c_hi]]["start"] <= t_hi:
            c_hi += 1

        cands: list[dict | None] = []
        for sim, a, b in best_submatch(ln["phon"], asr_phon, c_lo, c_hi, step=2):
            if sim < 0.42:
                continue
            a, b = refine_match_span_bounds(ln["phon"], asr_phon, a, b, char_to_w, words)
            if b <= a:
                continue
            w_st = words[char_to_w[a]]["start"]
            w_ed_idx = char_to_w[max(a, b - 1)]
            w_ed = min(words[w_ed_idx]["end"], words[w_ed_idx]["start"] + 1.2)
            time_err = abs(w_st - exp_t)
            cands.append(
                {
                    "sim": sim,
                    "score": sim * 1.4 - min(time_err, 25.0) * 0.012,
                    "a": a,
                    "b": b,
                    "start": w_st,
                    "end": max(w_ed, w_st + 0.35),
                }
            )
        cands.append(None)
        all_cands.append(cands)

    n_lines = len(lrc_lines)
    if n_lines == 0:
        return [], set(), []

    # 跳行全局单调 Viterbi DP：无论中间跳过多少未命中行(None)，严格要求前后任意两个命中锚点
    # 均满足字符索引与时间戳单调递增，彻底消除经由 None 转移导致的倒退匹配与倒向插值。
    dp: list[dict[int, float]] = [{} for _ in range(n_lines)]
    parent: list[dict[int, tuple[int, int] | None]] = [{} for _ in range(n_lines)]
    best_global_val = 0.0
    best_global_key: tuple[int, int] | None = None

    for i in range(n_lines):
        for ci, cand in enumerate(all_cands[i]):
            if cand is None:
                continue
            emit = cand["score"]
            best_val = emit
            best_prev: tuple[int, int] | None = None
            for p in range(i):
                if not dp[p]:
                    continue
                lrc_dt = lrc_lines[i]["lrc_t"] - lrc_lines[p]["lrc_t"]
                for pi, prev_val in dp[p].items():
                    pcand = all_cands[p][pi]
                    if pcand is None:
                        continue
                    if cand["a"] < pcand["b"] - 2:
                        continue
                    actual_dt = cand["start"] - pcand["start"]
                    if actual_dt < 0.2:
                        continue
                    trans = -min(abs(actual_dt - lrc_dt), 15.0) * 0.03
                    val = prev_val + emit + trans
                    if val > best_val:
                        best_val = val
                        best_prev = (p, pi)
            dp[i][ci] = best_val
            parent[i][ci] = best_prev
            if best_val > best_global_val:
                best_global_val = best_val
                best_global_key = (i, ci)

    chosen: list[dict | None] = [None] * n_lines
    cur = best_global_key
    while cur is not None:
        ci_row, ci_idx = cur
        chosen[ci_row] = all_cands[ci_row][ci_idx]
        cur = parent[ci_row][ci_idx]

    used_words: set[int] = set()
    for c in chosen:
        if c is not None:
            for k in range(c["a"], c["b"]):
                used_words.add(char_to_w[k])

    aligned, warnings = _smooth_and_interpolate_anchors(
        lrc_lines, chosen, words, synthetic_word_idxs, char_to_w
    )
    if not aligned:
        return [], set(), []

    for i in range(len(aligned) - 1):
        if aligned[i]["end"] > aligned[i + 1]["start"] - 0.02:
            aligned[i]["end"] = round(max(aligned[i]["start"] + 0.05, aligned[i + 1]["start"] - 0.02), 3)

    # 仅将真正落入歌曲主唱时间窗内的词标记为已消费，收紧尾部缓冲（实唱 +0.35s / 插值 +0.10s），
    # 避免过宽的缓冲窗口把紧贴歌曲尾音开口的 MC（如开场问候）误吞进 used_words。
    s0, s1 = aligned[0]["start"] - 0.6, aligned[-1]["end"] + 0.5
    for wi, w in enumerate(words):
        wt = float(w["start"])
        if s0 <= wt <= s1:
            for ac in aligned:
                pad_pre = 0.50 if str(ac.get("src", "")).startswith("matched") else 0.25
                pad_post = 0.35 if str(ac.get("src", "")).startswith("matched") else 0.10
                if (ac["start"] - pad_pre) <= wt <= (ac["end"] + pad_post):
                    used_words.add(wi)
                    break
    return aligned, used_words, warnings


def extract_non_overlapping_mc_cues(
    song_cues: list[dict],
    mc_raw: list[dict],
) -> list[dict]:
    """
    从歌曲未消费词生成的 MC 候选中安全筛选主轨 MC：
    - 完整包在歌曲内部或仅曲内碎片的候选丢弃（交由 L1 复调处理）；
    - 若某条 MC 仅头部与前一条歌曲尾音擦边，但主体显著延伸出歌曲结尾之外（>=1.2s）且不侵入后续歌曲，
      不再整条丢弃，而是视前句类型微收前句长尾或顺移 MC 起点，完整保留真实 MC。
    """
    mc_cues: list[dict] = []
    for c in mc_raw:
        n_txt = norm_ja(str(c.get("text", "")))
        if len(n_txt) < 2:
            continue
        c_st = float(c["start"])
        c_ed = float(c["end"])
        c_mid = (c_st + c_ed) / 2.0

        overlapping = [
            sc for sc in song_cues
            if (min(c_ed, float(sc["end"])) - max(c_st, float(sc["start"])) > 0.15)
            or (float(sc["start"]) <= c_mid <= float(sc["end"]))
        ]
        if not overlapping:
            mc_cues.append({"start": round(c_st, 3), "end": round(c_ed, 3), "ja": c["text"], "zh": "", "src": "asr_mc"})
            continue

        # 仅与单条前序歌曲尾部擦边、且 MC 显著延伸到该句之后 >= 1.2s 时，救回该 MC
        if len(overlapping) == 1:
            sc = overlapping[0]
            sc_st, sc_ed = float(sc["start"]), float(sc["end"])
            protrude = c_ed - sc_ed
            head_ov = sc_ed - c_st
            if c_st >= sc_st + 1.5 and protrude >= 1.20:
                is_interp = str(sc.get("src", "")).startswith("interp")
                if is_interp and (sc_ed - sc_st) >= 3.5 and (c_st - sc_st) >= 2.0:
                    sc["end"] = round(c_st - 0.05, 3)
                    mc_cues.append(
                        {"start": round(c_st, 3), "end": round(c_ed, 3), "ja": c["text"], "zh": "", "src": "asr_mc"}
                    )
                elif head_ov <= 1.20:
                    new_mc_st = round(sc_ed + 0.05, 3)
                    if c_ed - new_mc_st >= 0.80:
                        mc_cues.append(
                            {"start": new_mc_st, "end": round(c_ed, 3), "ja": c["text"], "zh": "", "src": "asr_mc"}
                        )
    return mc_cues


def align_song_multi_stage(
    lrc_lines: list[dict],
    asr_phon: str,
    char_to_w: list[int],
    words: list[dict],
    win: dict,
    floor_time: float,
    ceiling_time: float,
    synthetic_word_idxs: set[int] | None = None,
) -> tuple[list[dict], set[int], list[dict]]:
    """多阶段动态重锚定：对被 Live 加长间奏/Solo 隔断的曲尾或曲头做二次偏移投票接回。"""
    cues1, used1, warns1 = _align_single_stage(
        lrc_lines, asr_phon, char_to_w, words, win, synthetic_word_idxs=synthetic_word_idxs
    )
    if not cues1:
        return cues1, used1, warns1

    covered_idxs = [c["lrc_idx"] for c in cues1 if "lrc_idx" in c]
    if not covered_idxs:
        return cues1, used1, warns1

    first_idx, last_idx = min(covered_idxs), max(covered_idxs)
    extra_cues: list[dict] = []
    extra_used: set[int] = set()
    extra_warns: list[dict] = list(warns1)

    tail_missing = lrc_lines[last_idx + 1 :]
    if len(tail_missing) >= 4 and (ceiling_time - cues1[-1]["end"]) >= 25.0:
        search_lo = cues1[-1]["end"] - 3.0
        sub_win = locate_song_window(tail_missing, asr_phon, char_to_w, words, search_lo, ceiling_time)
        if sub_win:
            sub_win["est_start"] = max(search_lo, sub_win["est_start"])
            sub_win["est_end"] = min(ceiling_time, sub_win["est_end"])
            c_tail, u_tail, w_tail = _align_single_stage(
                tail_missing, asr_phon, char_to_w, words, sub_win, synthetic_word_idxs=synthetic_word_idxs
            )
            if c_tail:
                for ct in c_tail:
                    ct["lrc_idx"] = ct.get("lrc_idx", 0) + (last_idx + 1)
                extra_cues.extend(c_tail)
                extra_used.update(u_tail)
                extra_warns.extend(w_tail)

    head_missing = lrc_lines[:first_idx]
    if len(head_missing) >= 4 and (cues1[0]["start"] - floor_time) >= 25.0:
        search_hi = cues1[0]["start"] + 3.0
        sub_win = locate_song_window(head_missing, asr_phon, char_to_w, words, floor_time, search_hi)
        if sub_win:
            sub_win["est_start"] = max(floor_time, sub_win["est_start"])
            sub_win["est_end"] = min(search_hi, sub_win["est_end"])
            c_head, u_head, w_head = _align_single_stage(
                head_missing, asr_phon, char_to_w, words, sub_win, synthetic_word_idxs=synthetic_word_idxs
            )
            if c_head:
                extra_cues.extend(c_head)
                extra_used.update(u_head)
                extra_warns.extend(w_head)

    all_c = sorted(cues1 + extra_cues, key=lambda x: (x["start"], x["end"]))
    for i in range(len(all_c) - 1):
        if all_c[i]["end"] > all_c[i + 1]["start"] - 0.02:
            all_c[i]["end"] = round(max(all_c[i]["start"] + 0.05, all_c[i + 1]["start"] - 0.02), 3)
    return all_c, (used1 | extra_used), extra_warns


def run_blind_setlist_alignment(
    words: list[dict],
    lrc_files: list[Path],
    total_dur: float,
) -> tuple[list[dict], set[int], list[dict]]:
    """
    严格顺序联动盲对齐（逐首定位 -> 对齐 -> 用本首真实结束时间作为下首硬下界），
    内置 Gemini 等步长伪时间戳识别、局部中位数离群锚点清洗与乐段保速插值。
    """
    asr_phon, char_to_w = build_asr_phonetic_stream(words, skip_collapsed=True)
    synthetic_idxs = detect_uniform_synthetic_indices(words)
    valid_lrcs = []
    for p in sorted(lrc_files):
        if p.name.startswith("00."):
            continue
        lns = parse_bilingual_lrc(p)
        if len(lns) >= 3:
            valid_lrcs.append((p, lns))

    all_song_cues: list[dict] = []
    all_used: set[int] = set()
    summaries: list[dict] = []
    prev_end = 0.0

    for idx, (lrc_p, lns) in enumerate(valid_lrcs):
        floor_t = max(0.0, prev_end - 2.0)
        smax = min(total_dur, floor_t + 1500.0) if idx > 0 else 1200.0
        win = locate_song_window(lns, asr_phon, char_to_w, words, floor_t, smax)
        if not win:
            fallback_win = locate_song_window(lns, asr_phon, char_to_w, words, floor_t, total_dur)
            if fallback_win:
                # 删曲防雪崩：若全片回退造成 >1200s 远跳，先交叉校验后续 1~2 首曲目是否落在中间空白区；
                # 若后续曲目明确出现在远跳之前，说明当前曲大概率现场删曲/未唱，宁可判 missed 也不卡死后续整场。
                if fallback_win["est_start"] - floor_t > 1200.0 and idx + 1 < len(valid_lrcs):
                    blocked_by_following = False
                    probe_hi = fallback_win["est_start"] - 60.0
                    for look_idx in range(idx + 1, min(len(valid_lrcs), idx + 3)):
                        look_win = locate_song_window(
                            valid_lrcs[look_idx][1], asr_phon, char_to_w, words, floor_t, probe_hi
                        )
                        if look_win and look_win["est_start"] < probe_hi:
                            blocked_by_following = True
                            break
                    if not blocked_by_following:
                        win = fallback_win
                else:
                    win = fallback_win
        if not win:
            summaries.append({"song": lrc_p.name, "status": "missed", "lrc_total": len(lns), "aligned_total": 0})
            continue

        lrc_span = lns[-1]["lrc_t"] - lns[0]["lrc_t"]
        # 下首搜索下界以实际可能的最短现场演唱跨度为准，不被超长独白版 LRC 跨度拉偏
        min_next_search = max(floor_t + 65.0, win["est_start"] + min(180.0, max(55.0, lrc_span * 0.40)))
        ceiling_t = total_dur
        if idx + 1 < len(valid_lrcs):
            next_lns = valid_lrcs[idx + 1][1]
            nxt_win = locate_song_window(
                next_lns,
                asr_phon,
                char_to_w,
                words,
                min_next_search,
                min(total_dur, min_next_search + 1200.0),
            )
            if nxt_win:
                nxt_anchor = nxt_win.get("earliest_inlier_t", nxt_win["est_start"])
                # 一旦下首曲目已通过多句读音投票定位到实唱锚点，本首严格不得跨入下首！
                # 彻底避免超长版 LRC（含独白空档）用 lrc_span*0.75 反超下首污染整段歌曲。
                if nxt_anchor > win["est_start"] + 50.0:
                    ceiling_t = nxt_anchor + 3.0
                else:
                    ceiling_t = max(win["est_start"] + 90.0, nxt_anchor + 3.0)

        win_clamped = dict(win)
        win_clamped["est_start"] = max(floor_t, win_clamped["est_start"])
        win_clamped["est_end"] = min(ceiling_t, max(win_clamped["est_end"], win_clamped["est_start"] + lrc_span + 35.0))

        cues, used, warns = align_song_multi_stage(
            lns,
            asr_phon,
            char_to_w,
            words,
            win_clamped,
            floor_time=floor_t,
            ceiling_time=ceiling_t,
            synthetic_word_idxs=synthetic_idxs,
        )
        # 硬边界防溢出：杜绝任何单句时间跨过下一首实唱起点
        if cues and ceiling_t < total_dur - 1.0:
            cues = [c for c in cues if c["start"] <= ceiling_t]
            if cues and cues[-1]["end"] > ceiling_t:
                cues[-1]["end"] = round(max(cues[-1]["start"] + 0.35, ceiling_t), 3)

        matched_cues = [c for c in cues if c["src"].startswith("matched")]
        matched_n = len(matched_cues)
        interp_n = len(cues) - matched_n
        matched_idxs = [c["lrc_idx"] for c in matched_cues if "lrc_idx" in c]
        first_m_idx = min(matched_idxs) if matched_idxs else 0
        last_m_idx = max(matched_idxs) if matched_idxs else max(0, len(lns) - 1)
        missing_head_lines = first_m_idx if matched_idxs else len(lns)
        missing_tail_lines = (len(lns) - 1 - last_m_idx) if matched_idxs else len(lns)
        missing_head_lrc_sec = (
            round(max(0.0, lns[first_m_idx]["lrc_t"] - lns[0]["lrc_t"]), 1) if matched_idxs else round(lrc_span, 1)
        )
        missing_tail_lrc_sec = (
            round(max(0.0, lns[-1]["lrc_t"] - lns[last_m_idx]["lrc_t"]), 1) if matched_idxs else round(lrc_span, 1)
        )
        # 防多米诺骨牌污染：若本首真实锚定数过低（< max(4, 15% 行数)），说明可能为强噪音下的假定位，
        # 绝不用其错误 s_ed 推高 prev_end，避免连锁把后续所有曲目推偏或判成 missed！
        reliable_match = matched_n >= max(4, int(len(lns) * 0.15))
        if cues and reliable_match:
            s_st, s_ed = cues[0]["start"], cues[-1]["end"]
            prev_end = max(prev_end, s_ed)
        else:
            if not reliable_match:
                summaries.append(
                    {
                        "song": lrc_p.name,
                        "status": "missed",
                        "lrc_total": len(lns),
                        "aligned_total": 0,
                        "matched": matched_n,
                        "matched_ratio": round(matched_n / max(1, len(lns)), 3),
                        "reason": f"unreliable_match({matched_n}/{len(lns)})",
                    }
                )
                continue
            s_st, s_ed = win_clamped["est_start"], win_clamped["est_end"]

        all_song_cues.extend(cues)
        all_used.update(used)
        summaries.append(
            {
                "song": lrc_p.name,
                "status": "ok",
                "start_sec": round(s_st, 2),
                "end_sec": round(s_ed, 2),
                "start": format_srt_time(s_st)[:8],
                "end": format_srt_time(s_ed)[:8],
                "lrc_total": len(lns),
                "aligned_total": len(cues),
                "matched": matched_n,
                "matched_ratio": round(matched_n / max(1, len(lns)), 3),
                "interpolated": interp_n,
                "first_matched_idx": first_m_idx,
                "last_matched_idx": last_m_idx,
                "missing_head_lines": missing_head_lines,
                "missing_tail_lines": missing_tail_lines,
                "missing_head_lrc_sec": missing_head_lrc_sec,
                "missing_tail_lrc_sec": missing_tail_lrc_sec,
                "lrc_span_sec": round(lrc_span, 1),
                "next_start_sec": round(ceiling_t, 2),
                "unanchored_drift_warnings": warns,
            }
        )
    return all_song_cues, all_used, summaries


def compute_fallback_windows(
    summaries: list[dict],
    total_dur: float,
    low_cov_threshold: float = 0.80,
    low_matched_threshold: float = 0.52,
    include_local_holes: bool = False,
) -> list[tuple[float, float, str]]:
    """
    自动根据盲对齐报告识别异常盲区（用于一级上下文 Gemini 补录与二级定向局部 GPU 兜底）：
    1. 未定位曲目 (missed) 的前后曲夹缝；
    2. 总覆盖率 < low_cov_threshold 的截断曲目及其首尾缺失延伸区间；
    3. 真实锚定率 < low_matched_threshold（杜绝“假插值凑高覆盖”骗过盲区触发器）；
    4. 曲头/曲尾成片无锚点漏段（>=6 句）或曲内大跨度/压缩无锚点告警区。
    """
    raw_wins: list[tuple[float, float, str]] = []
    n = len(summaries)

    def prev_ok_end(idx: int) -> float:
        for k in range(idx - 1, -1, -1):
            if summaries[k].get("status") == "ok" and "end_sec" in summaries[k]:
                return float(summaries[k]["end_sec"])
        return 0.0

    def next_ok_start(idx: int) -> float:
        for k in range(idx + 1, n):
            if summaries[k].get("status") == "ok" and "start_sec" in summaries[k]:
                return float(summaries[k]["start_sec"])
        return total_dur

    for i, s in enumerate(summaries):
        st = s.get("status")
        if st == "missed":
            lo = prev_ok_end(i)
            hi = next_ok_start(i)
            raw_wins.append((max(0.0, lo - 5.0), min(total_dur, hi + 5.0), f"missed:{s['song']}"))
            continue
        if st != "ok":
            continue

        lrc_total = max(1, int(s.get("lrc_total", 1)))
        aligned_total = int(s.get("aligned_total", 0))
        matched_n = int(s.get("matched", 0))
        cov = aligned_total / lrc_total
        matched_ratio = matched_n / lrc_total
        s_st = float(s["start_sec"])
        s_ed = float(s["end_sec"])
        p_end = prev_ok_end(i)
        n_start = next_ok_start(i)
        miss_head_n = int(s.get("missing_head_lines", 0))
        miss_tail_n = int(s.get("missing_tail_lines", 0))
        miss_head_sec = float(s.get("missing_head_lrc_sec", 0.0))
        miss_tail_sec = float(s.get("missing_tail_lrc_sec", 0.0))
        lrc_span = float(s.get("lrc_span_sec") or 220.0)

        reasons: list[str] = []
        lo_cand = s_st - 12.0
        hi_cand = s_ed + 12.0

        # 条件 A：总覆盖率低于阈值
        if cov < low_cov_threshold:
            reasons.append(f"low_cov({aligned_total}/{lrc_total})")
            lo_cand = min(lo_cand, s_st - max(35.0, min(140.0, miss_head_sec + 25.0)))
            est_full_end = max(s_ed + max(60.0, min(150.0, miss_tail_sec + 30.0)), s_st + min(lrc_span, 280.0) + 25.0)
            hi_cand = max(hi_cand, est_full_end)

        # 条件 B：真实锚定率偏低（识破“大量插值掩盖真实漏识别”）
        if lrc_total >= 12 and matched_ratio < low_matched_threshold:
            reasons.append(f"low_anchor({matched_n}/{lrc_total})")
            lo_cand = min(lo_cand, s_st - max(25.0, min(140.0, miss_head_sec + 25.0)))
            hi_cand = max(hi_cand, s_ed + max(25.0, min(140.0, miss_tail_sec + 25.0)))

        # 条件 C：曲头/曲尾成片无真实锚点漏段
        # 二级局部人声补扫模式下（include_local_holes=True），将曲头/曲尾漏句阈值放宽至 >=2 句
        # （精准抓回如曲尾 2 句高潮撕裂高音漏唱），并收紧为局部头/尾短窗以节省耗时与额度。
        ht_min_lines = 2 if include_local_holes else 6
        ht_min_gap = 12.0 if include_local_holes else 25.0
        if miss_head_n >= ht_min_lines and (s_st - p_end) >= ht_min_gap and (miss_head_n >= 6 or miss_head_sec >= 5.0):
            if miss_head_n >= 6:
                reasons.append(f"head_miss({miss_head_n}L)")
                lo_cand = min(lo_cand, s_st - min(150.0, max(45.0, miss_head_sec + 25.0)))
            else:
                h_lo = max(0.0, max(p_end - 3.0, s_st - min(45.0, max(18.0, miss_head_sec + 12.0))))
                h_hi = min(total_dur, s_st + 8.0)
                if h_hi - h_lo >= 10.0:
                    raw_wins.append((h_lo, h_hi, f"head_miss_short({miss_head_n}L):{s['song']}"))
        if miss_tail_n >= ht_min_lines and (n_start - s_ed) >= ht_min_gap and (miss_tail_n >= 6 or miss_tail_sec >= 5.0):
            if miss_tail_n >= 6:
                reasons.append(f"tail_miss({miss_tail_n}L)")
                hi_cand = max(hi_cand, s_ed + min(150.0, max(45.0, miss_tail_sec + 25.0)))
            else:
                t_lo = max(0.0, s_ed - 8.0)
                t_hi = min(total_dur, min(n_start + 3.0, s_ed + min(45.0, max(18.0, miss_tail_sec + 12.0))))
                if t_hi - t_lo >= 10.0:
                    raw_wins.append((t_lo, t_hi, f"tail_miss_short({miss_tail_n}L):{s['song']}"))

        if reasons:
            lo = max(0.0, max(p_end - 5.0, lo_cand))
            hi = min(total_dur, min(n_start + 5.0, hi_cand))
            if hi - lo >= 10.0:
                raw_wins.append((lo, hi, f"{'+'.join(reasons)}:{s['song']}"))

        # 条件 D：单曲内部大跨度、压缩无锚点告警段，或（二级人声补扫模式下）>=8s 局部零词空洞
        for w in s.get("unanchored_drift_warnings") or []:
            w_gap = float(w.get("gap_sec", 0.0))
            w_miss = int(w.get("missing_lines", 0))
            w_reason = w.get("reason", "unanchored_gap")
            hit_major = (w_reason == "compressed_gap" and w_miss >= 4) or (w_gap >= 22.0 and w_miss >= 4)
            hit_local_hole = include_local_holes and w_reason == "local_zero_hole" and w_gap >= 8.0 and w_miss >= 2
            if hit_major or hit_local_hole:
                w_st = float(w.get("start_sec", s_st))
                w_ed = float(w.get("end_sec", s_ed))
                pad = 8.0 if hit_local_hole and not hit_major else 12.0
                w_lo = max(0.0, max(p_end - 5.0, w_st - pad))
                w_hi = min(total_dur, min(n_start + 5.0, w_ed + pad))
                if w_hi - w_lo >= 10.0:
                    raw_wins.append((w_lo, w_hi, f"{w_reason}({w_miss}L,{int(w_gap)}s):{s['song']}"))

    if not raw_wins:
        return []
    raw_wins.sort(key=lambda x: x[0])
    merged: list[tuple[float, float, str]] = []
    for lo, hi, reason in raw_wins:
        if merged and lo <= merged[-1][1] + 8.0:
            p_lo, p_hi, p_r = merged[-1]
            merged[-1] = (p_lo, max(p_hi, hi), p_r + " + " + reason)
        else:
            merged.append((lo, hi, reason))
    return merged


def merge_local_fallback_cues(gem_words: list[dict], fallback_cues: list[dict]) -> tuple[list[dict], int]:
    """将局部 GPU 兜底产出的 Whisper cues 仅注入到 Gemini 空白/稀疏邻域，英文按完整单词切分防止黏连。"""
    gem_spans = [
        (float(w["start"]), len(norm_ja(str(w.get("text", "")))))
        for w in gem_words
    ]
    injected: list[dict] = []
    used_cues = 0

    for fc in fallback_cues:
        c_st = float(fc["start"])
        c_ed = max(float(fc["end"]), c_st + 0.2)
        txt = fc["text"].strip()
        if not txt:
            continue
        # 按已有词有效字符总长度（而非词数）判定是否稀疏，避免 Gemini 英文整词 token 被 Whisper 重复注入叠词
        gem_char_len = sum(ch_len for t, ch_len in gem_spans if c_st - 0.8 <= t <= c_ed + 0.8)
        if gem_char_len >= max(4, int(len(norm_ja(txt)) * 0.45)):
            continue

        # 英文/数字按完整词元保留（附带后续空格），中日字符按单字切分，彻底避免英文黏连
        tokens = re.findall(r"[A-Za-z0-9']+(?:\s+)?|[^\s]", txt)
        if not tokens:
            continue
        char_weights = [max(1, len(tok.strip())) for tok in tokens]
        total_w = sum(char_weights)
        dur = min(c_ed - c_st, max(0.4, total_w * 0.35))
        cur_t = c_st
        for tok, wgt in zip(tokens, char_weights):
            step = dur * (wgt / total_w)
            injected.append(
                {
                    "text": tok,
                    "start": round(cur_t, 3),
                    "end": round(cur_t + step, 3),
                    "source": fc.get("window_tag", "local_gpu_fallback"),
                }
            )
            cur_t += step
        used_cues += 1

    combined = sorted(gem_words + injected, key=lambda x: (x["start"], x["end"]))
    return combined, used_cues


def recover_live_reprise_tail(
    song_cues: list[dict],
    used_words: set[int],
    summaries: list[dict],
    words: list[dict],
    lrc_files: list[Path],
    total_dur: float,
) -> tuple[list[dict], set[int], list[dict]]:
    """
    Live 延长大合唱 / Reprise 尾声自动重接：
    当某曲对齐结束后 8s~120s 内（且在下首开始前）的未消费词中，存在连续 >=4 句与本曲 LRC 后半段
    （最后 45% 歌词）高度匹配的实唱时，将其作为现场延长尾声/复唱段重接为官方双语歌词，
    不再误甩入 MC 轨，并清理早插进大合唱互动段内的低置信重复插值句。
    """
    if not song_cues or not lrc_files or not words:
        return song_cues, used_words, []

    lrc_by_name = {p.name: parse_bilingual_lrc(p) for p in lrc_files if not p.name.startswith("00.")}
    asr_phon, char_to_w = build_asr_phonetic_stream(words, skip_collapsed=True)
    synthetic_idxs = detect_uniform_synthetic_indices(words)

    ok_sums = [s for s in summaries if s.get("status") == "ok" and "end_sec" in s]
    if not ok_sums:
        return song_cues, used_words, []

    new_cues = list(song_cues)
    new_used = set(used_words)
    recovered_events: list[dict] = []

    for idx, s in enumerate(ok_sums):
        song_name = s["song"]
        lns = lrc_by_name.get(song_name)
        if not lns or len(lns) < 12:
            continue
        s_ed = float(s["end_sec"])
        nxt_st = float(ok_sums[idx + 1]["start_sec"]) if (idx + 1 < len(ok_sums)) else total_dur
        search_lo = s_ed + 6.0
        search_hi = min(nxt_st - 2.0, s_ed + 130.0)
        if search_hi - search_lo < 22.0:
            continue

        # 统计该曲尾空隙内的未消费词数量
        unconsumed_cnt = sum(
            1 for wi, w in enumerate(words)
            if wi not in new_used and search_lo <= float(w["start"]) <= search_hi and norm_ja(str(w.get("text", "")))
        )
        if unconsumed_cnt < 18:
            continue

        tail_start_idx = max(0, int(len(lns) * 0.50))
        tail_lns = lns[tail_start_idx:]
        if len(tail_lns) < 6:
            continue

        sub_win = locate_song_window(tail_lns, asr_phon, char_to_w, words, search_lo, search_hi)
        if not sub_win:
            continue
        sub_win["est_start"] = max(search_lo, sub_win["est_start"])
        sub_win["est_end"] = min(search_hi, sub_win["est_end"])
        r_cues, r_used, _ = _align_single_stage(
            tail_lns, asr_phon, char_to_w, words, sub_win, synthetic_word_idxs=synthetic_idxs
        )
        matched_r = [c for c in r_cues if str(c.get("src", "")).startswith("matched")]
        if len(matched_r) < 4:
            continue

        rep_start = r_cues[0]["start"]
        rep_end = r_cues[-1]["end"]
        rep_orig_idxs = {int(c.get("lrc_idx", 0)) + tail_start_idx for c in r_cues}

        # 仅当重接区间确实位于原曲结束之后（不与原曲大面积重叠）才合入
        if rep_start < s_ed - 2.0:
            continue

        for rc in r_cues:
            rc["lrc_idx"] = int(rc.get("lrc_idx", 0)) + tail_start_idx
            rc["src"] = f"reprise_{rc['src']}"

        # 清理前面在大合唱互动中早插的低置信插值重复句（同 lrc_idx 且为 interp 且距 reprise 开头 <= 110s）
        cleaned: list[dict] = []
        removed_dup = 0
        for c in new_cues:
            c_idx = c.get("lrc_idx")
            if (
                c_idx in rep_orig_idxs
                and str(c.get("src", "")).startswith("interp")
                and (rep_start - 110.0) <= float(c["start"]) <= (rep_start - 8.0)
            ):
                removed_dup += 1
                continue
            cleaned.append(c)

        cleaned.extend(r_cues)
        new_cues = sorted(cleaned, key=lambda x: (float(x["start"]), float(x["end"])))
        new_used.update(r_used)
        s["end_sec"] = round(max(float(s["end_sec"]), rep_end), 2)
        s["end"] = format_srt_time(s["end_sec"])[:8]
        s["reprise_recovered_cues"] = len(r_cues)
        recovered_events.append(
            {
                "song": song_name,
                "start": format_srt_time(rep_start)[:8],
                "end": format_srt_time(rep_end)[:8],
                "cues": len(r_cues),
                "matched": len(matched_r),
                "removed_early_interp": removed_dup,
            }
        )
        print(
            f"  [Live延长/复唱重接] {song_name} 尾声 {format_srt_time(rep_start)[:8]}~{format_srt_time(rep_end)[:8]} "
            f"自动接回 {len(r_cues)} 句 (实唱锚定={len(matched_r)}, 清理早插={removed_dup})",
            flush=True,
        )

    return new_cues, new_used, recovered_events
