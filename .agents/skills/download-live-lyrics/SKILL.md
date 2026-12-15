---
name: download-live-lyrics
description: Search and download live concert track lyrics from NetEase Cloud Music using the workspace ./lyrics toolchain. Output bilingual Japanese/Chinese LRC lyric files into live/livename/歌词/ by concert track order and setlist, supporting dance medleys, special live versions, and batch processing.
---

# 演唱会歌词检索与下载 (Download Live Lyrics)

## 概述 (Overview)

本 Skill 用于处理演唱会（Live Album / Concert Recording）的曲目歌词检索与整理。基于工作区根目录的 `./lyrics` 工具链（`lyric_cli.py` / `NetEaseMusic`），自动搜索网易云音乐中的对应歌曲（含现场 Live Version 与录音室原版），下载原文与中文翻译歌词，并合并生成带标准时间戳的双语 LRC 歌词文件，存放到目标项目 `live/<livename>/歌词/` 中。

下载得到的歌词只能作为候选资源，不是最终事实源。网易云歌词可能缺 verse/bridge/reprise、匹配到错版本，或在元数据清洗时被误删。后续 ASR 对齐若发现连续歌词状 ASR 无法被本地 LRC 解释，必须联网搜索官方/可靠歌词重新确认完整结构。

## 适用场景 (Use Cases)

- 用户提供演唱会曲目列表（如 LiSA, ZUTOMAYO, Ado 等），要求批量下载双语歌词。
- 演唱会包含 Medley（舞蹈/歌曲串烧），需要分拆或独立生成各曲目的歌词文件。
- 需要为演唱会字幕工作流（`ja-zh-live-subtitle-workflow` / `gemini-hybrid-live-asr`）准备编号对齐的源歌词文本。

## 工作流程 (Workflow)

### 1. 解析曲目清单与清洗 (Parse & Clean Setlist)

- 整理曲目列表，为每首歌曲分配两位数编号前缀（如 `01.`, `02.` ...）。
- 替换特殊字符（如将 `ʼ` 统一替换为 `'`，处理文件名非法字符 `/`, `\`, `:`, `*`, `?`, `"`, `<`, `>`, `|`）。
- 识别串烧曲目（如 `～ダンスメドレー～` 或 `曲A/曲B/曲C`），将串烧拆解为独立子曲目或合并处理。

### 2. 检索歌曲 ID (Search Song ID)

- 首先尝试搜索现场专辑（Type 10）或现场歌单（Type 1000）。
- 若无整张现场专辑，遍历单曲列表，构建搜索关键词：`[歌手名] [曲名]`。
- 使用 `lyric_cli.py` 中的 `NetEaseMusic.search_songs(keyword, limit=10)` 取得候选列表；不得只接受第一个结果。按歌手、曲名、专辑/live 标记和歌词完整度遍历候选，旧的 `search_song()` 仅保留兼容用途。
- 优先选择带 `Live Version` 或 `i SCREAM Live` 等现场标记的匹配项；若无现场版，则回退至标准单曲版。

### 3. 获取、合并与清洗歌词 (Fetch, Merge & Clean Lyrics)

- 调用 `NetEaseMusic.get_song_lyric(song_id)` 提取：
  - `lrc`: 原文歌词 (Japanese/English)
  - `tlyric`: 译文歌词 (Chinese Translation)
- 使用 `merge_lyrics(lrc, tlyric, merge_type="both")` 将原文与译文按相同时间戳交替合并。
- **过滤元数据**：合并后必须过滤 LRC 头部元数据标签（如 `[ti:...]`、`[ar:...]`、`[by:...]` 等）以及带时间戳但包含词曲、制作、贡献、翻译等非歌词信息的行，只保留纯歌词和对应的时间戳。

### 4. 歌词完整性校验与自动重试 (Lyric Integrity Check & Auto Retry)

- **完整性校验标准**：
  - 检查歌词文本是否为空或过短（如带时间戳的有效歌词行数小于 5 行）。
  - 检查是否匹配到了非预期版本（如误匹配为 Cover 翻唱、八音盒 Orgel 等缺失真实歌词的版本，或仅包含“纯音乐，无歌词”等占位提示）。
  - 检查同名曲多个候选结果之间的有效歌词行数差异；若某个候选明显短于其它可信候选，标记 `possible-incomplete-lyrics`。
  - 清洗元数据前必须保留原始 `lrc`、`tlyric` 和合并后未清洗文本，或在报告中记录 raw 有效时间戳行数、清洗后有效行数、被过滤行数、`song_id`、匹配曲名、候选曲名，便于后续判断是下载缺漏还是清洗误删。
  - 若 raw 行数明显多于 cleaned 行数，或被过滤行中含疑似歌词而不是制作/翻译元数据，标记 `possible-cleaning-deleted-lyrics`，不要把 cleaned LRC 当作完整事实源。
- **自动重试机制**：
  - 若下载的歌词未通过完整性校验，自动回退并尝试备选关键词（例如去除 `live` 检索录音室原版，或遍历搜索结果中歌手匹配的其他 ID）。
  - 重新下载歌词并再次校验，确保最终保存的 LRC 文件歌词文本完整、对齐正确。
  - 若所有网易云候选都可疑，仍可保存最佳候选，但必须在汇总报告中标 `lyrics-version-risk` / `possible-incomplete-lyrics`，并提示后续 ASR 对齐阶段联网核查。

### 5. 文件写出与组织 (Write & Organize Files)

- **项目目录存放要求 (Project Placement)**：
  生成的歌词统一写入目标 live 项目下的 `歌词/`（例：`./live/[演唱会名称]/歌词/`）。如果项目目录不存在，先创建 `./live/[演唱会名称]/`；不要再把交付歌词写到工作区根目录或 `./lyrics/[演唱会名称]`。
- 输出格式：`01. 曲名.lrc`、`02. 曲名.lrc`
- 确保编码格式为 `UTF-8`。
- 每首歌把候选元数据、raw `lrc/tlyric/merged`、raw/cleaned 行数、过滤行和风险写入 `asr-analysis/reports/lyrics-source-review/*.source-review.json`；该报告是下载审计，不是歌词事实源。

---

## 自动化 Python 脚本模板 (Python Script Template)

可在执行任务时构建如下自动化脚本：

```python
import sys
import time
import re
import json
from pathlib import Path

# 引入 lyrics 工具链
sys.path.append(str(Path.cwd() / "lyrics"))
from lyric_cli import NetEaseMusic, artist_name_matches, merge_lyrics, select_best_lyric_candidate, song_title_match_score

# 1. 设定歌手与曲目清单
ARTIST_NAME = "LiSA"
CONCERT_NAME = "LiVE is Smile Always～i SCREAM～ at NIPPON BUDOKAN 2024"

track_list = [
    (1, "LOSER ～希望と未来に無縁のカタルシス～"),
    (2, "ROCK-mode'18"),
    (3, "ANTIHERO"),
    # ... 填入完整曲目
]

# 2. 歌词清洗与校验函数
def clean_lyric_metadata(lrc_text):
    """
    过滤掉 LRC 歌词的头部元数据标签以及带时间戳的词曲编等非歌词行。
    只保留带时间戳的纯歌词行。
    """
    if not lrc_text:
        return "", []

    metadata_keywords = [
        "作词", "作曲", "编曲", "制作人", "吉他", "贝斯", "鼓", "键盘", "和声",
        "收音", "混音", "母带", "录音", "Lyricist", "Composer", "Arranger",
        "Producer", "Contributors", "贡献者", "歌词提供", "翻译", "Translator",
        "歌词贡献者", "Lyrics by", "Music by", "Produced by"
    ]

    cleaned_lines = []
    removed_lines = []
    for line in lrc_text.splitlines():
        line_strip = line.strip()
        if not line_strip:
            continue

        # 匹配标准 LRC 时间戳，如 [00:00.00] 或 [00:00]
        # 同时也兼容多时间戳行，如 [00:10.00][01:20.00]歌词
        match = re.match(r'^((?:\[\d+:\d+(?:\.\d+)?\])+)(.*)', line_strip)
        if match:
            timestamps = match.group(1)
            content = match.group(2).strip()

            # 如果内容为空（仅时间戳）或包含元数据关键字，则过滤掉
            if not content:
                removed_lines.append(line_strip)
                continue

            is_metadata = False
            for kw in metadata_keywords:
                if kw in content or kw.lower() in content.lower():
                    is_metadata = True
                    break

            if not is_metadata:
                cleaned_lines.append(f"{timestamps}{content}")
            else:
                removed_lines.append(line_strip)
        # 非时间戳行（包括 [ar:xxx] 等头部标签以及空白行）直接过滤
        elif line_strip:
            removed_lines.append(line_strip)

    return "\n".join(cleaned_lines), removed_lines

def timestamped_line_count(text):
    return sum(1 for line in (text or "").splitlines() if re.match(r'^\[\d+:\d+(?:\.\d+)?\]', line.strip()))

def safe_filename_part(text):
    value = text.replace('ʼ', "'")
    value = re.sub(r'[<>:"/\\|?*]', '_', value).strip().rstrip('.')
    return value or "untitled"

def is_valid_lyric(lrc_text):
    if not lrc_text or not lrc_text.strip():
        return False
    # 统计有效行数
    lines = lrc_text.splitlines()
    if len(lines) < 5:  # 有效行数小于 5 认为不完整
        return False
    # 检查纯音乐或无歌词占位词
    if any(kw in lrc_text for kw in ["纯音乐，无歌词", "Instrumental"]):
        return False
    return True

# 3. 目标输出路径
# 从工作区根目录运行：./lyrics 是工具链，./live/<livename>/歌词 是项目歌词目录
project_dir = Path.cwd() / "live" / f"{ARTIST_NAME} - {CONCERT_NAME}"
output_dir = project_dir / "歌词"
output_dir.mkdir(parents=True, exist_ok=True)
review_dir = project_dir / "asr-analysis" / "reports" / "lyrics-source-review"
review_dir.mkdir(parents=True, exist_ok=True)

# 4. 循环检索、完整性校验与自动重试下载
for idx, title in track_list:
    clean_title = title.replace('ʼ', "'")

    # 构造多级备选搜索关键词（优先 Live 版，不完整时自动回退录音室版）
    search_keywords = [
        f"{ARTIST_NAME} {clean_title} live",
        f"{ARTIST_NAME} {clean_title}"
    ]

    candidates = []
    seen_ids = set()
    for kw in search_keywords:
        print(f"[{idx:02d}] 正在检索: {kw} ...")
        try:
            for candidate in NetEaseMusic.search_songs(kw, limit=10):
                if candidate["id"] not in seen_ids:
                    seen_ids.add(candidate["id"])
                    candidates.append({**candidate, "keyword": kw})
        except Exception as e:
            print(f"   ⚠️ 检索出现异常 ({kw}): {e}")
            time.sleep(1)

    reviews = []
    for candidate in candidates:
        artist_text = candidate.get("artist", "")
        if not artist_name_matches(ARTIST_NAME, artist_text):
            reviews.append({**candidate, "valid": False, "rejected": "artist-mismatch"})
            continue
        match_score = song_title_match_score(title, candidate.get("name", ""))
        if not match_score:
            reviews.append({**candidate, "valid": False, "rejected": "title-mismatch"})
            continue
        try:
            lrc, tlyric, yrc = NetEaseMusic.get_song_lyric(candidate["id"])
            merged_lrc = merge_lyrics(lrc, tlyric, merge_type="both")
            cleaned_lrc, removed_lines = clean_lyric_metadata(merged_lrc)
            reviews.append({
                **candidate,
                "raw_lrc": lrc,
                "raw_tlyric": tlyric,
                "raw_merged": merged_lrc,
                "cleaned": cleaned_lrc,
                "raw_timestamped_lines": timestamped_line_count(merged_lrc),
                "cleaned_lines": timestamped_line_count(cleaned_lrc),
                "filtered_lines": removed_lines,
                "valid": is_valid_lyric(cleaned_lrc),
                "title_match_score": match_score,
                "live_preferred": bool(re.search(r'\blive\b|ライブ', f"{candidate.get('name', '')} {candidate.get('album', '')}", re.I)),
            })
        except Exception as e:
            reviews.append({**candidate, "valid": False, "error": str(e)})

    valid_reviews = [item for item in reviews if item.get("valid")]
    best, max_lines = select_best_lyric_candidate(valid_reviews)
    safe_title = safe_filename_part(title)
    filename = f"{idx:02d}. {safe_title}.lrc"
    report = {
        "track": title,
        "artist": ARTIST_NAME,
        "selected_song_id": best.get("id") if best else None,
        "selected_name": best.get("name") if best else None,
        "risks": [],
        "candidates": reviews,
    }
    if best:
        if best["raw_timestamped_lines"] > best["cleaned_lines"] + max(5, best["cleaned_lines"] // 4):
            report["risks"].append("possible-cleaning-deleted-lyrics")
        if not best["live_preferred"]:
            report["risks"].append("lyrics-version-risk")
        if best["cleaned_lines"] < max_lines:
            report["risks"].append("possible-incomplete-lyrics")
        (output_dir / filename).write_text(best["cleaned"], encoding="utf-8")
        print(f"   ✅ 保存候选: {filename} (ID: {best['id']}, lines: {best['cleaned_lines']})")
    else:
        print(f"   ❌ 未能下载到完整有效的歌词: {title}")
        report["risks"].append("possible-incomplete-lyrics")
    (review_dir / f"{idx:02d}. {safe_title}.source-review.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    time.sleep(1) # 避免 API 限流
```

---

## 注意事项 (Precautions)

1. **API 限流保护**：连续请求网易云接口时，每首歌曲之间保留 1 秒以上的间隔，遇到 `API限流` 自动重试。
2. **特殊符号与串烧处理**：
   - 特殊撇号 `ʼ`（Unicode U+02BC）需替换为英文单引号 `'`（U+0027），否则搜索结果可能不匹配。
   - 对 Dance Medley 串烧，须将各单曲单独检索并生成各自的 `.lrc` 文件，方便后续字幕精确对齐。
3. **输出二次验证**：完成批量下载后，输出包含 `匹配曲名`、`Song ID` 和 `保存状态` 的汇总报告。
4. **歌词元数据过滤与完整性校验**：
   - **元数据清洗**：每次获取并合并歌词后，必须对歌词文本进行清洗，过滤掉头部元数据标签（如 `[ti:...]`、`[ar:...]` 等）以及带时间戳但包含词曲、制作、贡献、翻译等非歌词信息的行，仅保留带时间戳的纯歌词。
   - **原始备份**：清洗前保留 raw `lrc`、`tlyric`、merged 文本或等价统计报告，记录 raw/cleaned 有效行数和被过滤行数；后续 ASR 反证出现时先判断是下载缺漏、错 song_id，还是清洗误删。
   - **完整性校验**：对清洗后的纯歌词文本进行校验，检查有效时间戳行数是否充足、是否存在纯音乐占位符（如 "纯音乐，无歌词"）或八音盒/Cover 等非主唱版本。
   - **自动重试**：若校验未通过，必须自动切换备选搜索词（如去除 `live` 检索录音室原版）重试，确保输出的歌词文件完整无缺失。
   - **后续反证**：下载校验不能证明歌词完整。字幕 ASR 分析中一旦出现本地 LRC 无法解释的连续歌词状 ASR、弱/无 text hint 集中、或 `lyric_text_mismatch`，必须联网搜索官方/可靠歌词来源并记录 URL。
