# -*- coding: utf-8 -*-
"""
本地 GPU 音素级 CTC 强制对齐独立审计模块（基于 torchaudio.pipelines.MMS_FA）。

核心定位：
- 与 ASR（听音频猜文字）方向完全正交：输入已知的最终 ASS 歌词文本（英文保留、日文经 pykakasi 转 Hepburn 罗马音）
  与纯人声（优先复用 Kim_Vocal_2 FLAC，否则回退原混音），用 Meta MMS_FA 在声学帧上执行 Viterbi CTC 强制对齐，
  以 ±50ms 物理精度测出每句歌词真实发声起止时间，专杀：
    1. 连续多句集体偏移 1~2s（连局部邻域检查都能骗过）；
    2. Live 现场改 BPM / 加速 / 减速 / 现场即兴改词（不依赖官方 LRC 节拍）；
    3. words.json 0 词或旧 Whisper 脏词误导导致的主观读秒偏差。
- 通过独立子进程调用仓库内 `audio_separator/.venv/Scripts/python.exe`（原生具备 CUDA + PyTorch + torchaudio），
  主 Python 环境无需安装 PyTorch，零环境冲突。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if __name__ != "__main__":
    from .aligner import _get_kakasi
    from .audio_ops import (
        _utf8_subprocess_env,
        find_existing_preseparated_vocal,
        find_ffmpeg_tools,
        find_local_gpu_python,
        probe_stream_start_time,
        repo_root,
    )

_VOCAL_FILLER_RE = re.compile(r"^(oh|oo+h?|ah+|uh+|la+|da+|na+|yeah|hey|wo+h?|mm+|hm+|sing\s+it|da\s+da)(\s+\1|\s+(oh|ah|la|da|na|yeah|hey))*$", re.I)
_DIGIT_OR_PCT_RE = re.compile(r"[0-9０-９%％]")


def text_to_mms_words(text: str) -> tuple[list[str], bool]:
    """
    将日英混唱歌词转换为 MMS_FA 词表兼容的小写罗马音单词列表 (a-z 和 ')。
    同时返回 is_vocal_filler（是否为纯语气词/吟唱，如 Oh, oh, oh，此类行允许较大声学自由度）。
    """
    clean = re.sub(r"[（）()\[\]「」『』♪♫~〜…・、。,.!?;:：\"“”\-]+", " ", text).strip()
    clean = clean.replace("’", "'").replace("‘", "'")
    if not clean:
        return [], True

    is_filler = bool(_VOCAL_FILLER_RE.match(re.sub(r"\s+", " ", clean)))

    kks = _get_kakasi()
    raw_tokens: list[str] = []
    for part in clean.split():
        # 纯英文单词直接保留
        if re.fullmatch(r"[A-Za-z']+", part):
            raw_tokens.append(part.lower())
        else:
            for item in kks.convert(part):
                hep = (item.get("hepburn") or item.get("orig") or "").lower()
                hep = hep.replace("’", "'").replace("‘", "'")
                # 拆掉非 a-z/' 符号
                for sub in re.sub(r"[^a-z']+", " ", hep).split():
                    if re.search(r"[a-z]", sub):
                        raw_tokens.append(sub)

    words = [w.strip("'") for w in raw_tokens if re.search(r"[a-z]", w)]
    words = [w for w in words if w]
    total_chars = sum(len(w) for w in words)
    if total_chars < 4:
        is_filler = True
    return words, is_filler


def build_alignment_blocks(
    cues: list[dict],
    gap_split_sec: float = 6.0,
    max_block_dur: float = 58.0,
    max_block_cues: int = 22,
    pad_sec: float = 5.0,
) -> list[dict]:
    """
    将排序后的字幕按自然间奏（>= gap_split_sec）与时长上限切分为适合 CTC 对齐的紧凑块，
    每块前后预留 pad_sec 搜索缓冲，确保既不 OOM 又能吸收 ±5s 以内的偏移。
    """
    blocks: list[dict] = []
    cur_items: list[dict] = []

    def _flush() -> None:
        if not cur_items:
            return
        # 仅保留有有效 MMS 词元的块
        if not any(it["mms_words"] for it in cur_items):
            return
        lo = max(0.0, cur_items[0]["start"] - pad_sec)
        hi = cur_items[-1]["end"] + pad_sec
        blocks.append(
            {
                "block_idx": len(blocks),
                "audio_start": round(lo, 3),
                "audio_end": round(hi, 3),
                "items": list(cur_items),
            }
        )

    for c in cues:
        mms_ws, is_filler = text_to_mms_words(c["text"])
        if not mms_ws:
            continue
        item = {
            "lineno": c["lineno"],
            "track": c.get("track", "Main"),
            "start": round(float(c["start"]), 3),
            "end": round(float(c["end"]), 3),
            "text": c["text"],
            "mms_words": mms_ws,
            "is_filler": is_filler,
            "has_stripped_digits": bool(_DIGIT_OR_PCT_RE.search(c["text"])),
        }
        if cur_items:
            gap = item["start"] - cur_items[-1]["end"]
            span = item["end"] - cur_items[0]["start"]
            if gap >= gap_split_sec or span >= max_block_dur or len(cur_items) >= max_block_cues:
                _flush()
                cur_items = []
        cur_items.append(item)
    _flush()
    return blocks


def run_mms_ctc_alignment(
    cues: list[dict],
    source_media: Path,
    audio_stream_spec: str = "0:a:0",
    prefer_vocal_track: bool = True,
    pad_sec: float = 5.0,
    explicit_vocal_media: Path | None = None,
) -> dict[str, Any]:
    """
    通过子进程调用 CUDA GPU 上的 torchaudio.pipelines.MMS_FA 对全部字幕做音素级 CTC 强制对齐。
    返回每条字幕的物理起止时间、置信分与偏差统计。
    """
    root = repo_root()
    venv_py = find_local_gpu_python(root)
    py_exe = str(venv_py) if venv_py is not None else sys.executable
    ffmpeg_bin, ffprobe_bin = find_ffmpeg_tools()

    media_for_ctc = source_media
    used_vocal = False
    if prefer_vocal_track:
        if explicit_vocal_media is not None and explicit_vocal_media.exists():
            media_for_ctc = explicit_vocal_media
            used_vocal = True
            audio_stream_spec = "0:a:0"
        else:
            pre_vocal = find_existing_preseparated_vocal(source_media)
            if pre_vocal is not None and pre_vocal.exists():
                media_for_ctc = pre_vocal
                used_vocal = True
                audio_stream_spec = "0:a:0"

    stream_start_time = probe_stream_start_time(ffprobe_bin, media_for_ctc, audio_stream_spec)
    blocks = build_alignment_blocks(cues, pad_sec=pad_sec)
    if not blocks:
        return {"status": "empty", "used_vocal": used_vocal, "media": str(media_for_ctc), "results": []}

    worker_script = Path(__file__).resolve()
    with tempfile.TemporaryDirectory(prefix="mms-ctc-") as td:
        td_p = Path(td)
        in_json = td_p / "ctc_tasks.json"
        out_json = td_p / "ctc_results.json"
        payload = {
            "media": str(media_for_ctc),
            "ffmpeg": ffmpeg_bin,
            "audio_stream": audio_stream_spec,
            "stream_start_time": stream_start_time,
            "blocks": blocks,
        }
        in_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        cmd = [py_exe, str(worker_script), "--worker", str(in_json), str(out_json)]
        proc = subprocess.run(
            cmd,
            env=_utf8_subprocess_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not out_json.exists():
            raise RuntimeError(
                f"MMS_FA CTC 强制对齐子进程失败 (exit={proc.returncode}):\n"
                f"STDOUT: {proc.stdout[-800:]}\nSTDERR: {proc.stderr[-800:]}"
            )
        res = json.loads(out_json.read_text(encoding="utf-8"))
        res["used_vocal"] = used_vocal
        res["media"] = str(media_for_ctc)
        return res


def _run_worker(in_json: Path, out_json: Path) -> int:
    """在带 CUDA + torchaudio 的 Python 环境中运行批量 MMS_FA 推理。"""
    import time
    import numpy as np
    import torch
    import torchaudio

    t0 = time.time()
    cfg = json.loads(in_json.read_text(encoding="utf-8"))
    media = cfg["media"]
    ffmpeg_bin = cfg["ffmpeg"]
    audio_stream = cfg.get("audio_stream", "0:a:0")
    stream_start_time = float(cfg.get("stream_start_time", 0.0) or 0.0)
    blocks = cfg["blocks"]

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    bundle = torchaudio.pipelines.MMS_FA
    # 启用 star 通配符吸收每块首尾与句间多余器乐/伴唱/未标和声，防止边缘词被拉偏
    try:
        model = bundle.get_model(with_star=True).to(device)
    except Exception:
        device = torch.device("cpu")
        model = bundle.get_model(with_star=True).to(device)
    model.eval()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()
    sr = bundle.sample_rate

    all_results: list[dict] = []
    failed_blocks = 0

    for blk in blocks:
        lo = float(blk["audio_start"])
        hi = float(blk["audio_end"])
        dur = max(1.0, hi - lo)
        items = blk["items"]
        seek_t = max(0.0, lo + stream_start_time) if abs(stream_start_time) > 0.01 else max(0.0, lo)

        cmd = [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-ss",
            f"{seek_t:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            media,
            "-map",
            audio_stream,
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "-",
        ]
        try:
            raw = subprocess.check_output(cmd)
        except Exception:
            failed_blocks += 1
            continue
        # 严格 4 字节对齐，防止截断流在 np.frombuffer(f32) 抛 ValueError
        valid_bytes = (len(raw) // 4) * 4
        raw = raw[:valid_bytes]
        if len(raw) < sr * 2:  # 小于 0.5s 跳过
            failed_blocks += 1
            continue
        pcm = np.frombuffer(raw, dtype=np.float32).copy()
        waveform = torch.from_numpy(pcm).unsqueeze(0).to(device)

        try:
            with torch.inference_mode():
                emission, _ = model(waveform)
            emission_cpu = emission[0].cpu()
            n_samples = waveform.size(1)
        except Exception:
            failed_blocks += 1
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue
        finally:
            del waveform
            if "emission" in locals():
                del emission
            if device.type == "cuda":
                torch.cuda.empty_cache()

        num_frames = emission_cpu.size(0)
        ratio = n_samples / max(1, num_frames) / sr
        actual_hi = lo + (n_samples / sr)

        # 在块首、块尾以及相邻句间隔 >= 1.2s 处插入 '*' 通配符吸收非目标声部/器乐（避免过密 '*' 导致重复副歌跨句漂移）
        flat_words: list[str] = ["*"]
        item_word_ranges: list[tuple[int, int]] = []
        for idx_it, it in enumerate(items):
            if idx_it > 0 and (it["start"] - items[idx_it - 1]["end"]) >= 1.2:
                flat_words.append("*")
            w_st = len(flat_words)
            flat_words.extend(it["mms_words"])
            item_word_ranges.append((w_st, len(flat_words)))
        flat_words.append("*")

        try:
            tokens = tokenizer(flat_words)
            word_spans = aligner(emission_cpu, tokens)
        except Exception:
            failed_blocks += 1
            continue

        for it, (w0, w1) in zip(items, item_word_ranges):
            spans = [sp for w_sp in word_spans[w0:w1] for sp in w_sp]
            if not spans:
                continue
            ctc_st = round(lo + spans[0].start * ratio, 3)
            ctc_ed = round(lo + spans[-1].end * ratio, 3)
            score = round(sum(sp.score for sp in spans) / len(spans), 3)
            delta_st = round(it["start"] - ctc_st, 3)
            boundary_clipped = (ctc_st <= lo + 0.15) or (ctc_ed >= actual_hi - 0.15)
            all_results.append(
                {
                    "lineno": it["lineno"],
                    "track": it["track"],
                    "text": it["text"],
                    "is_filler": it["is_filler"],
                    "has_stripped_digits": bool(it.get("has_stripped_digits", False)),
                    "boundary_clipped": boundary_clipped,
                    "ass_start": it["start"],
                    "ass_end": it["end"],
                    "ctc_start": ctc_st,
                    "ctc_end": ctc_ed,
                    "delta_start": delta_st,
                    "ctc_score": score,
                }
            )

    out_payload = {
        "status": "ok",
        "device": str(device),
        "elapsed_sec": round(time.time() - t0, 2),
        "blocks_total": len(blocks),
        "blocks_failed": failed_blocks,
        "aligned_count": len(all_results),
        "results": all_results,
    }
    out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        raise SystemExit(_run_worker(Path(sys.argv[2]), Path(sys.argv[3])))
    raise SystemExit("Usage: python forced_aligner.py --worker <in.json> <out.json>")
