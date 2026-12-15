# -*- coding: utf-8 -*-
"""
端到端混合 Live ASR 与读音字级预对齐编排流水线。
"""

import concurrent.futures
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .aligner import (
    compute_fallback_windows,
    extract_non_overlapping_mc_cues,
    merge_local_fallback_cues,
    recover_live_reprise_tail,
    run_blind_setlist_alignment,
)
from .api_client import (
    DEFAULT_MODEL,
    DEFAULT_POLYPHONY_MODEL,
    GeminiTranscribeClient,
    extract_word_infos,
    inspect_word_health,
)
from .ass_export import write_bilingual_ass
from .audio_ops import (
    cut_mp3_clip,
    find_ffmpeg_tools,
    measure_clip_volume_db,
    prepare_full_vocal_for_ctc,
    prepare_light_mp3,
    probe_media_chapters,
    run_local_gpu_fallback_windows,
    separate_vocal_clip_with_kim,
)
from .merger import (
    build_live_cues,
    format_srt_time,
    merge_overlapping_chunks,
    norm_ja,
    write_bilingual_srt,
    write_srt,
)
from .polyphony import (
    detect_polyphony_candidates,
    prepare_polyphony_local_tasks,
    run_polyphony_l2_review,
)
from .refiner import (
    refine_song_cues_with_ctc_and_rms,
    scan_mc_internal_speech_gaps,
)


@dataclass
class PipelineConfig:
    source_media: Path
    work_dir: Path
    output_stem: str
    lyrics_dir: Path | None = None
    audio_stream_spec: str = "0:a:0"
    model: str = DEFAULT_MODEL
    language_code: str = "ja-JP"
    stride_sec: float = 300.0
    overlap_sec: float = 15.0
    workers: int = 2
    enable_local_fallback: bool = True
    enable_vocal_gemini_fallback: bool = True
    fallback_whisper_model: str = "large-v2"
    fallback_low_cov_threshold: float = 0.80
    onset_shift_sec: float = -0.12
    polyphony_l2_mode: str = "local"  # "local"（默认：本地切立体声MP3供Agent直听，零额外API）| "api" | "off"
    polyphony_model: str = DEFAULT_POLYPHONY_MODEL
    polyphony_max_windows: int = 6
    enable_ctc_refine: bool = True
    prepare_ctc_vocal: bool = True
    export_ass: bool = True
    clean_remote_files: bool = True
    dry_run: bool = False


def _ensure_cache_manifest(cfg: PipelineConfig, light_mp3: Path) -> None:
    """
    校验 work_dir 运行参数指纹，防止修改音轨/语言/模型/分片步长后静默复用脏缓存：
    - 源媒体或音轨变化：清理轻量化 MP3、分片与各级缓存，确保完全重抽；
    - 仅模型/语言/步长/重叠变化：清理受影响的 Gemini 响应缓存（保留耗时重抽的 light_mp3 与人声 FLAC）。
    """
    manifest_path = cfg.work_dir / "cache_manifest.json"
    current = {
        "source_media": str(cfg.source_media.resolve()),
        "audio_stream_spec": cfg.audio_stream_spec,
        "model": cfg.model,
        "language_code": cfg.language_code,
        "stride_sec": round(float(cfg.stride_sec), 3),
        "overlap_sec": round(float(cfg.overlap_sec), 3),
    }
    if manifest_path.exists():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
        changed = [k for k, v in current.items() if prev.get(k) != v]
        if changed:
            print(f"[缓存隔离] 检测到关键参数变更 {changed}，自动清理失效缓存...", flush=True)
            media_changed = ("source_media" in changed) or ("audio_stream_spec" in changed)
            chunk_grid_changed = media_changed or ("stride_sec" in changed) or ("overlap_sec" in changed)
            if media_changed and light_mp3.exists():
                light_mp3.unlink()
            chunk_dir = cfg.work_dir / "chunks"
            if chunk_dir.is_dir():
                for f in chunk_dir.glob("*.resp.json"):
                    f.unlink()
                if chunk_grid_changed:
                    for f in chunk_dir.glob("*.mp3"):
                        f.unlink()
            for sub in ("gemini_ctx_backfill", "vocal_gemini_backfill"):
                sdir = cfg.work_dir / sub
                if sdir.is_dir():
                    for f in sdir.glob("*.resp.json"):
                        f.unlink()
                    if media_changed:
                        for f in list(sdir.glob("*.mp3")) + list(sdir.glob("*.flac")):
                            f.unlink()
            if media_changed or ("language_code" in changed):
                fb_dir = cfg.work_dir / "local_fallback"
                if fb_dir.is_dir():
                    for f in fb_dir.rglob("*.srt"):
                        f.unlink()
                    if media_changed:
                        for f in fb_dir.rglob("*.flac"):
                            f.unlink()
    manifest_path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")


def _transcribe_one_chunk(
    client: GeminiTranscribeClient,
    ffmpeg_bin: str,
    src_mp3: Path,
    spec: dict,
    clean_remote: bool,
) -> dict:
    """上传并转录单个 5 分钟滑窗分片；遇到 incomplete/零时长异常/时间倒退自动二分降级重跑。"""
    resp_path = spec["mp3"].with_suffix(".resp.json")
    if resp_path.exists():
        resp = json.loads(resp_path.read_text(encoding="utf-8"))
        if resp.get("status") == "completed":
            ws = extract_word_infos(resp)
            qc = inspect_word_health(ws)
            print(
                f"  [缓存] chunk_{spec['idx']:02d} ({format_srt_time(spec['start'])[:8]}~{format_srt_time(spec['end'])[:8]}) words={qc['total']:4d} zero={qc['zero']}",
                flush=True,
            )
            return {"spec": spec, "resp": resp, "words": ws, "qc": qc, "cached": True}

    t0 = time.time()
    file_info = client.upload_audio(spec["mp3"], mime_type="audio/mpeg")
    try:
        resp = client.transcribe_file_uri(
            file_info["uri"],
            mime_type=file_info.get("mimeType") or "audio/mpeg",
            tag=f"chunk_{spec['idx']:02d}",
        )
    finally:
        if clean_remote and file_info.get("name"):
            client.delete_file_quiet(file_info["name"])

    ws = extract_word_infos(resp)
    qc = inspect_word_health(ws)
    bad = (
        (resp.get("status") != "completed")
        or (qc["back"] > 0)
        or (qc["total"] > 30 and qc["zero"] / qc["total"] > 0.05)
    )
    if bad and spec["dur"] > 90.0:
        print(
            f"  [二分降级] chunk_{spec['idx']:02d} status={resp.get('status')} zero={qc['zero']} back={qc['back']} -> 拆半重跑",
            flush=True,
        )
        half = spec["dur"] / 2.0
        sub_res = []
        for si, (s_st, s_ed) in enumerate(
            [
                (spec["start"], spec["start"] + half + 8.0),
                (spec["start"] + half, spec["end"]),
            ]
        ):
            s_mp3 = spec["mp3"].with_name(spec["mp3"].stem + f"_sub{si}.mp3")
            cut_mp3_clip(ffmpeg_bin, src_mp3, s_st, s_ed - s_st, s_mp3)
            fi2 = client.upload_audio(s_mp3, mime_type="audio/mpeg")
            try:
                r2 = client.transcribe_file_uri(
                    fi2["uri"],
                    mime_type=fi2.get("mimeType") or "audio/mpeg",
                    tag=f"chunk_{spec['idx']:02d}_sub{si}",
                )
            finally:
                if clean_remote and fi2.get("name"):
                    client.delete_file_quiet(fi2["name"])
            sub_res.append({"spec": {"idx": si, "start": s_st, "end": s_ed}, "resp": r2, "words": extract_word_infos(r2)})

        merged_abs = merge_overlapping_chunks(sub_res)
        rel_words = [
            {
                "text": w["text"],
                "start": round(w["start"] - spec["start"], 3),
                "end": round(w["end"] - spec["start"], 3),
            }
            for w in merged_abs
        ]
        in_tok = sum((r["resp"].get("usage") or {}).get("total_input_tokens", 0) for r in sub_res)
        out_tok = sum((r["resp"].get("usage") or {}).get("total_output_tokens", 0) for r in sub_res)
        sub_statuses = [r["resp"].get("status") for r in sub_res]
        all_sub_ok = all(st == "completed" for st in sub_statuses)
        any_sub_ok = any(st == "completed" for st in sub_statuses)
        resp = {
            "status": "completed" if all_sub_ok else ("partial" if any_sub_ok else "failed"),
            "subchunk_fallback": True,
            "subchunk_statuses": sub_statuses,
            "usage": {"total_input_tokens": in_tok, "total_output_tokens": out_tok},
            "steps": [
                {
                    "type": "model_output",
                    "content": [
                        {
                            "type": "text",
                            "annotations": [
                                {
                                    "type": "word_info",
                                    "text": w["text"],
                                    "start_offset": f"{w['start']:.3f}s",
                                    "end_offset": f"{w['end']:.3f}s",
                                }
                                for w in rel_words
                            ],
                        }
                    ],
                }
            ],
        }
        ws = rel_words
        qc = inspect_word_health(ws)

    # 仅在 status == completed 时落盘缓存，防止失败/不完整二分结果永久锁死为缓存
    if resp.get("status") == "completed":
        resp_path.write_text(json.dumps(resp, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(
            f"  [警告] chunk_{spec['idx']:02d} 状态={resp.get('status')}，跳过写入缓存以便下次重试",
            flush=True,
        )
    print(
        f"  [完成] chunk_{spec['idx']:02d} ({format_srt_time(spec['start'])[:8]}~{format_srt_time(spec['end'])[:8]}) "
        f"{time.time()-t0:4.1f}s words={qc['total']:4d} zero={qc['zero']} back={qc['back']}",
        flush=True,
    )
    return {"spec": spec, "resp": resp, "words": ws, "qc": qc, "cached": False}


def _merge_time_windows(
    windows: list[tuple[float, float, str]],
    merge_gap_sec: float = 8.0,
) -> list[tuple[float, float, str]]:
    """合并相邻或重叠的时间窗。"""
    if not windows:
        return []
    ordered = sorted(windows, key=lambda x: (x[0], x[1]))
    merged: list[tuple[float, float, str]] = []
    for lo, hi, reason in ordered:
        if hi <= lo + 1.0:
            continue
        if merged and lo <= merged[-1][1] + merge_gap_sec:
            p_lo, p_hi, p_r = merged[-1]
            new_r = p_r if reason in p_r else (p_r + " + " + reason)
            merged[-1] = (p_lo, max(p_hi, hi), new_r)
        else:
            merged.append((lo, hi, reason))
    return merged


def _scan_voiced_zero_word_gaps(
    ffmpeg_bin: str,
    light_mp3: Path,
    words: list[dict],
    total_dur: float,
    min_gap_sec: float = 42.0,
    min_mean_db: float = -40.0,
    min_max_db: float = -22.0,
) -> list[tuple[float, float, str]]:
    """
    全片扫描“有声零词空洞”（不依赖 LRC 曲目列表，可覆盖隐藏特典曲、长 MC 与跨曲联合吞声）：
    先找 >= min_gap_sec 的零词间隙，再用 ffmpeg volumedetect 过滤静音/极低底噪，
    仅保留存在明显声音能量的候选盲区。
    """
    raw_gaps: list[tuple[float, float]] = []
    if not words:
        if total_dur >= min_gap_sec:
            raw_gaps.append((0.0, total_dur))
    else:
        if float(words[0]["start"]) >= min_gap_sec:
            raw_gaps.append((0.0, float(words[0]["start"])))
        for i in range(len(words) - 1):
            g_st = float(words[i]["end"])
            g_ed = float(words[i + 1]["start"])
            if g_ed - g_st >= min_gap_sec:
                raw_gaps.append((g_st, g_ed))
        tail_st = float(words[-1]["end"])
        if total_dur - tail_st >= max(min_gap_sec, 50.0):
            raw_gaps.append((tail_st, total_dur))

    voiced_wins: list[tuple[float, float, str]] = []
    for g_st, g_ed in raw_gaps:
        dur = g_ed - g_st
        # 避开首尾各 2s 残响做能量采样
        sample_st = g_st + min(2.0, dur * 0.1)
        sample_dur = max(1.0, dur - min(4.0, dur * 0.2))
        mean_db, max_db = measure_clip_volume_db(ffmpeg_bin, light_mp3, sample_st, sample_dur)
        if mean_db >= min_mean_db and max_db >= min_max_db:
            lo = max(0.0, g_st - 5.0)
            hi = min(total_dur, g_ed + 5.0)
            voiced_wins.append((lo, hi, f"voiced_gap({int(dur)}s,{mean_db:.0f}dB)"))
    return voiced_wins


def _run_gemini_context_backfill(
    client: GeminiTranscribeClient,
    ffmpeg_bin: str,
    light_mp3: Path,
    total_dur: float,
    words: list[dict],
    windows: list[tuple[float, float, str]],
    ctx_dir: Path,
    clean_remote: bool,
) -> tuple[list[dict], int]:
    """
    一级低成本兜底：对异常盲区往前多借 45 秒“已唱人声上下文”切短片重跑 Gemini Transcribe 1，
    若窗口超过 220 秒则自动分片补录（绝不截断丢弃后半段），优先填补静默吞声段。
    """
    if not windows:
        return words, 0
    ctx_dir.mkdir(parents=True, exist_ok=True)
    added: list[dict] = []
    existing_times = [float(w["start"]) for w in words]

    # 将超长窗口（>220s）拆成多个带重叠的 <=220s 子窗，确保覆盖完整盲区
    sub_windows: list[tuple[float, float, str]] = []
    for lo, hi, reason in windows:
        if hi - lo <= 220.0:
            sub_windows.append((lo, hi, reason))
        else:
            cur = lo
            part = 0
            while cur < hi - 5.0:
                nxt = min(hi, cur + 210.0)
                sub_windows.append((cur, nxt, f"{reason}#p{part}"))
                if nxt >= hi:
                    break
                cur = nxt - 10.0
                part += 1

    for idx, (lo, hi, reason) in enumerate(sub_windows):
        # 向前多借 45 秒已唱上下文，总片长控制在 <= 270 秒
        req_lo = max(0.0, lo - 45.0)
        req_hi = min(total_dur, hi)
        if req_hi - req_lo > 270.0:
            req_lo = max(0.0, req_hi - 270.0)
        tag = f"gemini_ctx_{idx:02d}"
        mp3 = ctx_dir / f"{tag}_{int(req_lo):05d}_{int(req_hi):05d}.mp3"
        resp_path = mp3.with_suffix(".resp.json")
        cut_mp3_clip(ffmpeg_bin, light_mp3, req_lo, req_hi - req_lo, mp3)

        if resp_path.exists():
            resp = json.loads(resp_path.read_text(encoding="utf-8"))
        else:
            fi = client.upload_audio(mp3, mime_type="audio/mpeg")
            try:
                resp = client.transcribe_file_uri(
                    fi["uri"], mime_type=fi.get("mimeType") or "audio/mpeg", tag=tag
                )
            finally:
                if clean_remote and fi.get("name"):
                    client.delete_file_quiet(fi["name"])
            if resp.get("status") == "completed":
                resp_path.write_text(json.dumps(resp, ensure_ascii=False, indent=2), encoding="utf-8")

        new_ws = extract_word_infos(resp)
        # 冻结查重基线：仅与调用前及先前子窗的已有词比对，严禁同窗内紧邻单字自相残杀！
        win_added: list[dict] = []
        for w in new_ws:
            if w.get("start") is None or w.get("end") is None:
                continue
            abs_st = round(float(w["start"]) + req_lo, 3)
            abs_ed = round(float(w["end"]) + req_lo, 3)
            if lo <= abs_st <= hi:
                if not any(abs(et - abs_st) < 1.2 for et in existing_times):
                    win_added.append({"text": w["text"], "start": abs_st, "end": abs_ed, "source": tag})
        if win_added:
            added.extend(win_added)
            existing_times.extend(w["start"] for w in win_added)
        kept = len(win_added)
        print(
            f"  [一级上下文补录] {tag} ({format_srt_time(req_lo)[:8]}~{format_srt_time(req_hi)[:8]}) 净补回 {kept} 词 | {reason}",
            flush=True,
        )

    if not added:
        return words, 0
    return sorted(words + added, key=lambda x: (x["start"], x["end"])), len(added)


def merge_vocal_gemini_words(
    base_words: list[dict],
    vocal_words: list[dict],
    win_lo: float,
    win_hi: float,
    bucket_sec: float = 4.0,
) -> tuple[list[dict], int, int]:
    """
    将局部 Kim_Vocal_2 分离人声 + 短窗 Gemini 的精准单字词流智能合流进 base_words：
    按每 4 秒时间桶对比有效字符密度：
      - 若某桶内分离人声有效字符数 >= 原混音 * 1.5 + 3（说明原混音被强伴奏隔字吞词），
        直接用清晰完整的分离人声词段整体替换该桶内的原混音碎渣；
      - 否则仅对原混音空隙（±1.0s 无既有词）做无冲突补漏。
    返回 (merged_words, added_count, replaced_count)。
    """
    if not vocal_words:
        return base_words, 0, 0

    def _eff_len(ws: list[dict]) -> int:
        return sum(len(norm_ja(str(w.get("text", "")))) for w in ws)

    def _is_repetitive_hallucination(ws: list[dict]) -> bool:
        """拦截模型在短桶内疯狂循环单字/双词的幻觉，防止以幻觉覆盖原本正常的原混音词段。"""
        toks = [norm_ja(str(w.get("text", ""))) for w in ws]
        toks = [t for t in toks if t]
        if len(toks) < 8:
            return False
        uniq = len(set(toks))
        if uniq <= 2:
            return True
        max_freq = max(toks.count(t) for t in set(toks))
        return (max_freq / len(toks)) >= 0.70

    cur = float(win_lo)
    replace_spans: list[tuple[float, float]] = []
    injected: list[dict] = []

    while cur < win_hi:
        nxt = min(win_hi, cur + bucket_sec)
        b_base = [w for w in base_words if cur <= float(w["start"]) < nxt]
        b_voc = [w for w in vocal_words if cur <= float(w["start"]) < nxt]
        if b_voc and not _is_repetitive_hallucination(b_voc) and _eff_len(b_voc) >= max(4, int(_eff_len(b_base) * 1.5) + 3):
            replace_spans.append((cur, nxt))
            injected.extend(b_voc)
        elif b_voc and not _is_repetitive_hallucination(b_voc):
            # 跨桶边界保护（±1.0s）且冻结已有基线，严禁在循环内往 b_times 追加导致同桶单字自相残杀
            b_times = [float(w["start"]) for w in base_words if (cur - 1.0) <= float(w["start"]) <= (nxt + 1.0)]
            for vw in b_voc:
                vst = float(vw["start"])
                if not any(abs(bt - vst) < 1.0 for bt in b_times):
                    injected.append(vw)
        cur = nxt

    if not injected:
        return base_words, 0, 0

    kept_base: list[dict] = []
    replaced = 0
    for w in base_words:
        st = float(w["start"])
        if any(lo <= st < hi for lo, hi in replace_spans):
            replaced += 1
            continue
        kept_base.append(w)

    merged = sorted(kept_base + injected, key=lambda x: (float(x["start"]), float(x["end"])))
    return merged, len(injected), replaced


def _run_vocal_gemini_backfill(
    client: GeminiTranscribeClient,
    ffmpeg_bin: str,
    source_media: Path,
    total_dur: float,
    words: list[dict],
    windows: list[tuple[float, float, str]],
    vocal_dir: Path,
    audio_stream_spec: str = "0:a:0",
    clean_remote: bool = True,
) -> tuple[list[dict], int, int, int]:
    """
    新二级兜底（局部 Kim_Vocal_2 分离人声 → 短窗 <=150s Gemini Transcribe 1 优先）：
    - 避免整场人声分离与长片倒退，仅对顽固盲区切出 <=150s 短窗人声片段喂 Gemini；
    - 保留原生英日混唱逐字毫秒时间戳（绝不发生 Whisper --language ja 英文意译成日语）；
    - 若某短窗触发 back>0 或零时长异常则自动折半重跑；全链路断点缓存。
    返回 (merged_words, total_added, total_replaced, subwindow_count)。
    """
    if not windows:
        return words, 0, 0, 0

    vocal_dir.mkdir(parents=True, exist_ok=True)
    # 拆成 <=150s 短窗（实测 90~150s 甜点窗 zero=0, back=0）
    sub_windows: list[tuple[float, float, str]] = []
    for lo, hi, reason in windows:
        if hi - lo <= 150.0:
            sub_windows.append((lo, hi, reason))
        else:
            cur = lo
            part = 0
            while cur < hi - 5.0:
                nxt = min(hi, cur + 145.0)
                sub_windows.append((cur, nxt, f"{reason}#v{part}"))
                if nxt >= hi:
                    break
                cur = nxt - 10.0
                part += 1

    cur_words = words
    total_added = 0
    total_replaced = 0

    for idx, (lo, hi, reason) in enumerate(sub_windows):
        dur = hi - lo
        if dur < 5.0:
            continue
        tag = f"vocal_gem_{idx:02d}_{int(lo):05d}_{int(hi):05d}"
        vocal_flac = vocal_dir / f"{tag}.flac"
        vocal_mp3 = vocal_dir / f"{tag}.mp3"
        resp_path = vocal_dir / f"{tag}.resp.json"

        if resp_path.exists():
            resp = json.loads(resp_path.read_text(encoding="utf-8"))
            cached = True
        else:
            cached = False
            separate_vocal_clip_with_kim(
                ffmpeg_bin=ffmpeg_bin,
                source_media=source_media,
                start_sec=lo,
                dur_sec=dur,
                out_vocal_flac=vocal_flac,
                sep_work_dir=vocal_dir / "sep_tmp",
                audio_stream_spec=audio_stream_spec,
            )
            cut_mp3_clip(ffmpeg_bin, vocal_flac, 0.0, dur, vocal_mp3)
            fi = client.upload_audio(vocal_mp3, mime_type="audio/mpeg")
            try:
                resp = client.transcribe_file_uri(
                    fi["uri"], mime_type=fi.get("mimeType") or "audio/mpeg", tag=tag
                )
            finally:
                if clean_remote and fi.get("name"):
                    client.delete_file_quiet(fi["name"])

        raw_ws = extract_word_infos(resp)
        qc = inspect_word_health(raw_ws)
        bad_vocal = (
            (resp.get("status") != "completed")
            or (qc["back"] > 0)
            or (qc["total"] > 20 and qc["zero"] / max(1, qc["total"]) > 0.10)
        )
        # 若长短窗(>80s)出现倒退或高零时长，对同一 vocal_flac 折半重跑一次再体检
        if bad_vocal and (not cached) and dur > 80.0 and vocal_flac.exists():
            print(
                f"  [二级人声Gemini折半重跑] {tag} status={resp.get('status')} zero={qc['zero']} back={qc['back']} -> 拆半重试",
                flush=True,
            )
            half = dur / 2.0
            sub_res = []
            for si, (s_st, s_ed) in enumerate([(0.0, half + 6.0), (half, dur)]):
                s_mp3 = vocal_dir / f"{tag}_sub{si}.mp3"
                cut_mp3_clip(ffmpeg_bin, vocal_flac, s_st, s_ed - s_st, s_mp3)
                fi2 = client.upload_audio(s_mp3, mime_type="audio/mpeg")
                try:
                    r2 = client.transcribe_file_uri(
                        fi2["uri"], mime_type=fi2.get("mimeType") or "audio/mpeg", tag=f"{tag}_sub{si}"
                    )
                finally:
                    if clean_remote and fi2.get("name"):
                        client.delete_file_quiet(fi2["name"])
                sub_res.append({"spec": {"idx": si, "start": s_st, "end": s_ed}, "resp": r2, "words": extract_word_infos(r2)})
            if all(r["resp"].get("status") == "completed" for r in sub_res):
                merged_sub = merge_overlapping_chunks(sub_res)
                qc_sub = inspect_word_health(merged_sub)
                if qc_sub["back"] == 0 and (qc_sub["total"] <= 20 or qc_sub["zero"] / max(1, qc_sub["total"]) <= 0.10):
                    raw_ws = merged_sub
                    qc = qc_sub
                    bad_vocal = False
                    resp = {
                        "status": "completed",
                        "subchunk_fallback": True,
                        "steps": [
                            {
                                "type": "model_output",
                                "content": [
                                    {
                                        "type": "text",
                                        "annotations": [
                                            {
                                                "type": "word_info",
                                                "text": w["text"],
                                                "start_offset": f"{w['start']:.3f}s",
                                                "end_offset": f"{w['end']:.3f}s",
                                            }
                                            for w in merged_sub
                                        ],
                                    }
                                ],
                            }
                        ],
                    }

        if bad_vocal:
            print(
                f"  [二级人声Gemini跳过] {tag} ({format_srt_time(lo)[:8]}~{format_srt_time(hi)[:8]}) "
                f"健康度异常(status={resp.get('status')}, zero={qc['zero']}, back={qc['back']}) -> 不落盘缓存，留交 Whisper 兜底",
                flush=True,
            )
            continue

        # 体检通过后再落盘缓存，彻底避免写入带毒响应缓存
        if not cached:
            resp_path.write_text(json.dumps(resp, ensure_ascii=False, indent=2), encoding="utf-8")

        abs_ws = [
            {
                "text": w["text"],
                "start": round(float(w["start"]) + lo, 3),
                "end": round(float(w["end"]) + lo, 3),
                "source": tag,
            }
            for w in raw_ws
            if w.get("start") is not None and w.get("end") is not None and float(w["end"]) > float(w["start"])
        ]
        cur_words, add_n, rep_n = merge_vocal_gemini_words(cur_words, abs_ws, lo, hi)
        total_added += add_n
        total_replaced += rep_n
        c_tag = "缓存" if cached else "实测"
        print(
            f"  [二级人声Gemini-{c_tag}] {tag} ({format_srt_time(lo)[:8]}~{format_srt_time(hi)[:8]}) "
            f"words={qc['total']:3d} zero={qc['zero']} back={qc['back']} -> 注入={add_n} 替换碎渣={rep_n}",
            flush=True,
        )

    return cur_words, total_added, total_replaced, len(sub_windows)


def run_hybrid_pipeline(cfg: PipelineConfig) -> dict:
    """运行完整的端到端混合 Live 转录与读音字级预对齐流水线，返回完整统计报告字典。"""
    t_start = time.time()
    ffmpeg_bin, ffprobe_bin = find_ffmpeg_tools()
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = cfg.work_dir / "chunks"
    fallback_dir = cfg.work_dir / "local_fallback"
    light_mp3 = cfg.work_dir / f"{cfg.output_stem}.mono64k.mp3"
    if not cfg.dry_run:
        _ensure_cache_manifest(cfg, light_mp3)

    # 1. 单次准备轻量化原混音音频
    t_prep = time.time()
    total_dur = prepare_light_mp3(
        ffmpeg_bin,
        ffprobe_bin,
        cfg.source_media,
        light_mp3,
        audio_stream_spec=cfg.audio_stream_spec,
    )
    prep_sec = round(time.time() - t_prep, 2)

    # 2. 生成 5 分钟固定步长 + 15 秒重叠分片清单（覆盖至片尾即终止，避免多余尾部重叠片）
    specs = []
    idx = 0
    pos = 0.0
    while pos < total_dur - 1.0:
        dur = min(cfg.stride_sec + cfg.overlap_sec, total_dur - pos)
        mp3 = chunk_dir / f"chunk_{idx:02d}_{int(pos):05d}.mp3"
        specs.append({"idx": idx, "start": pos, "end": pos + dur, "dur": dur, "mp3": mp3})
        if pos + dur >= total_dur - 0.5:
            break
        idx += 1
        pos += cfg.stride_sec

    print(
        f"[管线] 源媒体={cfg.source_media.name} | 时长={total_dur/60:.1f}m | 固定滑窗 {cfg.stride_sec:.0f}s+{cfg.overlap_sec:.0f}s 共 {len(specs)} 片",
        flush=True,
    )
    if cfg.dry_run:
        return {
            "status": "dry_run",
            "total_duration_seconds": total_dur,
            "chunk_count": len(specs),
            "light_mp3": str(light_mp3),
            "lyrics_dir": str(cfg.lyrics_dir) if cfg.lyrics_dir else None,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda sp: cut_mp3_clip(ffmpeg_bin, light_mp3, sp["start"], sp["dur"], sp["mp3"]), specs))

    # 3. 并发调用 Gemini Transcribe 1
    client = GeminiTranscribeClient(model=cfg.model, language_code=cfg.language_code)
    t_gem = time.time()
    chunk_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.workers)) as ex:
        futs = [
            ex.submit(_transcribe_one_chunk, client, ffmpeg_bin, light_mp3, sp, cfg.clean_remote_files)
            for sp in specs
        ]
        for fut in concurrent.futures.as_completed(futs):
            chunk_results.append(fut.result())
    gemini_sec = round(time.time() - t_gem, 2)

    in_tokens = sum((r["resp"].get("usage") or {}).get("total_input_tokens", 0) for r in chunk_results)
    out_tokens = sum((r["resp"].get("usage") or {}).get("total_output_tokens", 0) for r in chunk_results)

    words_gem = merge_overlapping_chunks(chunk_results)
    print(f"[Gemini 阶段] 耗时={gemini_sec:.1f}s | words={len(words_gem)} | tokens(in={in_tokens:,}, out={out_tokens:,})", flush=True)

    # 4. 第一遍盲对齐（若有歌词目录）+ MKV 蓝光章节先验 + 全片有声零词空洞声学扫描 + MC 内部微空洞 VAD 扫描
    chapters = probe_media_chapters(ffprobe_bin, cfg.source_media)
    if chapters:
        print(f"[章节先验] 检测到源媒体自带 {len(chapters)} 个蓝光章节边界，已纳入结构核验。", flush=True)
    lrc_files = sorted(cfg.lyrics_dir.glob("*.lrc")) if (cfg.lyrics_dir and cfg.lyrics_dir.exists()) else []
    summaries_pass1 = []
    lrc_fallback_wins: list[tuple[float, float, str]] = []
    mc_speech_gap_wins: list[tuple[float, float, str]] = []
    if lrc_files:
        p1_song_cues, p1_used, summaries_pass1 = run_blind_setlist_alignment(words_gem, lrc_files, total_dur)
        lrc_fallback_wins = compute_fallback_windows(
            summaries_pass1,
            total_dur,
            low_cov_threshold=cfg.fallback_low_cov_threshold,
        )
        p1_leftover = [w for wi, w in enumerate(words_gem) if wi not in p1_used]
        p1_mc_raw = build_live_cues(p1_leftover, onset_shift=0.0)
        p1_mc_cues = extract_non_overlapping_mc_cues(p1_song_cues, p1_mc_raw)
        mc_speech_gap_wins = scan_mc_internal_speech_gaps(
            song_cues=p1_song_cues,
            mc_cues=p1_mc_cues,
            words=words_gem,
            audio_media=light_mp3,
            ffmpeg_bin=ffmpeg_bin,
        )
        if mc_speech_gap_wins:
            print(f"[MC微空洞扫描] 检出 {len(mc_speech_gap_wins)} 处 MC 内部轻声人声空洞，纳入一级短窗补录。", flush=True)
    voiced_gap_wins_pass1 = _scan_voiced_zero_word_gaps(
        ffmpeg_bin=ffmpeg_bin,
        light_mp3=light_mp3,
        words=words_gem,
        total_dur=total_dur,
        min_gap_sec=42.0 if lrc_files else 60.0,
    )
    ctx_windows = _merge_time_windows(lrc_fallback_wins + voiced_gap_wins_pass1 + mc_speech_gap_wins)

    # 4.5 一级低成本兜底：带 45s 已唱上下文补跑 Gemini，补完后重新评估剩余盲区
    words_after_ctx = words_gem
    ctx_added_words = 0
    if ctx_windows:
        print(
            f"[一级兜底] 发现 {len(ctx_windows)} 个异常盲区（LRC={len(lrc_fallback_wins)}, 有声空洞={len(voiced_gap_wins_pass1)}），执行带 45s 上下文 Gemini 快速补录...",
            flush=True,
        )
        words_after_ctx, ctx_added_words = _run_gemini_context_backfill(
            client=client,
            ffmpeg_bin=ffmpeg_bin,
            light_mp3=light_mp3,
            total_dur=total_dur,
            words=words_gem,
            windows=ctx_windows,
            ctx_dir=cfg.work_dir / "gemini_ctx_backfill",
            clean_remote=cfg.clean_remote_files,
        )

    # 一级补录后重新评估进入二级局部人声 Gemini 的顽固盲区与局部零词空洞（门槛更敏锐：锚定 <72% 或 >=8s 局部零词洞）
    fallback_windows: list[tuple[float, float, str]] = []
    if lrc_files:
        if ctx_added_words > 0:
            _, _, summaries_pass1 = run_blind_setlist_alignment(words_after_ctx, lrc_files, total_dur)
        lrc_rem = compute_fallback_windows(
            summaries_pass1,
            total_dur,
            low_cov_threshold=cfg.fallback_low_cov_threshold,
            low_matched_threshold=0.72 if cfg.enable_vocal_gemini_fallback else 0.52,
            include_local_holes=cfg.enable_vocal_gemini_fallback,
        )
        # 一级补录后仍顽固存在 >=55s 高能量有声空洞（如未收录进 LRC 的隐藏曲或强吞声）也送二级兜底
        gap_rem = _scan_voiced_zero_word_gaps(
            ffmpeg_bin=ffmpeg_bin,
            light_mp3=light_mp3,
            words=words_after_ctx,
            total_dur=total_dur,
            min_gap_sec=55.0,
            min_mean_db=-34.0,
            min_max_db=-18.0,
        )
        fallback_windows = _merge_time_windows(lrc_rem + gap_rem)
    else:
        fallback_windows = _scan_voiced_zero_word_gaps(
            ffmpeg_bin=ffmpeg_bin,
            light_mp3=light_mp3,
            words=words_after_ctx,
            total_dur=total_dur,
            min_gap_sec=65.0,
            min_mean_db=-34.0,
            min_max_db=-18.0,
        )

    # 4.8 新二级兜底：局部 Kim_Vocal_2 分离人声 → 短窗 Gemini Transcribe 1 优先消化重伴奏/重混响盲区
    vocal_gem_sec = 0.0
    vocal_gem_added = 0
    vocal_gem_replaced = 0
    vocal_gem_subwins = 0
    words_after_vocal_gem = words_after_ctx
    if cfg.enable_vocal_gemini_fallback and fallback_windows:
        t_vg = time.time()
        print(
            f"[二级人声Gemini兜底] 对 {len(fallback_windows)} 个顽固盲区优先执行局部 Kim_Vocal_2 分离 + 短窗 Gemini 补录...",
            flush=True,
        )
        words_after_vocal_gem, vocal_gem_added, vocal_gem_replaced, vocal_gem_subwins = _run_vocal_gemini_backfill(
            client=client,
            ffmpeg_bin=ffmpeg_bin,
            source_media=cfg.source_media,
            total_dur=total_dur,
            words=words_after_ctx,
            windows=fallback_windows,
            vocal_dir=cfg.work_dir / "vocal_gemini_backfill",
            audio_stream_spec=cfg.audio_stream_spec,
            clean_remote=cfg.clean_remote_files,
        )
        vocal_gem_sec = round(time.time() - t_vg, 2)
        print(
            f"[二级人声Gemini完成] 耗时={vocal_gem_sec:.1f}s | 注入={vocal_gem_added} 词 (替换原混音碎渣 {vocal_gem_replaced} 词) | 词数 {len(words_after_ctx)} -> {len(words_after_vocal_gem)}",
            flush=True,
        )
        # 重评仍未解决的极少数硬骨头（仅严格阈值 <0.52 / >=22s 大空洞再交由三级 Whisper 兜底）
        if vocal_gem_added > 0 or cfg.enable_vocal_gemini_fallback:
            if lrc_files:
                if vocal_gem_added > 0:
                    _, _, summaries_pass1 = run_blind_setlist_alignment(words_after_vocal_gem, lrc_files, total_dur)
                lrc_rem2 = compute_fallback_windows(
                    summaries_pass1,
                    total_dur,
                    low_cov_threshold=cfg.fallback_low_cov_threshold,
                    low_matched_threshold=0.52,
                    include_local_holes=False,
                )
                gap_rem2 = _scan_voiced_zero_word_gaps(
                    ffmpeg_bin=ffmpeg_bin,
                    light_mp3=light_mp3,
                    words=words_after_vocal_gem,
                    total_dur=total_dur,
                    min_gap_sec=55.0,
                    min_mean_db=-34.0,
                    min_max_db=-18.0,
                )
                fallback_windows = _merge_time_windows(lrc_rem2 + gap_rem2)
            else:
                fallback_windows = _scan_voiced_zero_word_gaps(
                    ffmpeg_bin=ffmpeg_bin,
                    light_mp3=light_mp3,
                    words=words_after_vocal_gem,
                    total_dur=total_dur,
                    min_gap_sec=65.0,
                    min_mean_db=-34.0,
                    min_max_db=-18.0,
                )

    # 5. 三级最终兜底（Faster-Whisper-XXL，仅对分离人声 Gemini 仍拒识的极少数极端硬骨头触发）
    fallback_sec = 0.0
    fallback_cues_used = 0
    fallback_dur = sum(hi - lo for lo, hi, _ in fallback_windows)
    words_final = words_after_vocal_gem
    if cfg.enable_local_fallback and fallback_windows:
        print(
            f"[三级局部GPU兜底] 剩余 {len(fallback_windows)} 个极端盲区，共 {fallback_dur/60:.1f}m (占整场 {fallback_dur/total_dur*100:.1f}%)，启动 Whisper 最终兜底...",
            flush=True,
        )
        t_fb = time.time()
        fb_cues = run_local_gpu_fallback_windows(
            ffmpeg_bin=ffmpeg_bin,
            source_media=cfg.source_media,
            windows=fallback_windows,
            fallback_dir=fallback_dir,
            whisper_model=cfg.fallback_whisper_model,
            audio_stream_spec=cfg.audio_stream_spec,
            vocal_cache_dir=cfg.work_dir / "vocal_gemini_backfill",
            language_code=cfg.language_code,
        )
        words_final, fallback_cues_used = merge_local_fallback_cues(words_after_vocal_gem, fb_cues)
        fallback_sec = round(time.time() - t_fb, 2)
        print(
            f"[三级局部GPU完成] 耗时={fallback_sec:.1f}s | 净注入 Whisper cue={fallback_cues_used} 条 | 词数 {len(words_after_vocal_gem)} -> {len(words_final)}",
            flush=True,
        )

    # 6. 写出标准混合源 ASR 产物 (.words.json & .asr.srt)
    out_words = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.words.json"
    out_asr_srt = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.asr.srt"
    out_words.write_text(json.dumps(words_final, ensure_ascii=False, indent=2), encoding="utf-8")
    asr_cues = build_live_cues(words_final, onset_shift=cfg.onset_shift_sec)
    write_srt(asr_cues, out_asr_srt)

    # 7. 若提供歌词目录，执行最终通用盲对齐并写出预对齐双语候选（SRT + L1/L2 多轨 ASS）
    out_pre_bi = None
    out_pre_ja = None
    out_pre_ass = None
    out_poly_json = None
    summaries_final = []
    song_cues_count = 0
    mc_cues_count = 0
    poly_candidates: list[dict] = []
    poly_tasks: list[dict] = []
    poly_results: list[dict] = []
    poly_sec = 0.0
    ctc_refine_sec = 0.0
    ctc_refine_stats: dict = {"enabled": False}
    reprise_events: list[dict] = []
    ass_stats: dict = {}
    if lrc_files:
        song_cues, used_words, summaries_final = run_blind_setlist_alignment(words_final, lrc_files, total_dur)
        # 7.1 Live 延长大合唱 / Reprise 尾声自动重接
        song_cues, used_words, reprise_events = recover_live_reprise_tail(
            song_cues=song_cues,
            used_words=used_words,
            summaries=summaries_final,
            words=words_final,
            lrc_files=lrc_files,
            total_dur=total_dur,
        )
        leftover = [w for wi, w in enumerate(words_final) if wi not in used_words]
        mc_raw = build_live_cues(leftover, onset_shift=0.0)
        mc_cues = extract_non_overlapping_mc_cues(song_cues, mc_raw)

        # 7.2 纯人声前置 CTC 物理起止精校 + 50ms RMS 能量尾音定界
        if cfg.enable_ctc_refine and song_cues:
            t_cr = time.time()
            ctc_vocal_path: Path | None = None
            if cfg.prepare_ctc_vocal:
                ctc_vocal_path = prepare_full_vocal_for_ctc(
                    ffmpeg_bin=ffmpeg_bin,
                    source_media=cfg.source_media,
                    out_vocal_flac=cfg.work_dir / "ctc_vocal.flac",
                    sep_work_dir=cfg.work_dir / "ctc_vocal_sep",
                    audio_stream_spec=cfg.audio_stream_spec,
                )
            song_cues, ctc_refine_stats = refine_song_cues_with_ctc_and_rms(
                song_cues=song_cues,
                mc_cues=mc_cues,
                source_media=cfg.source_media,
                ffmpeg_bin=ffmpeg_bin,
                audio_stream_spec=cfg.audio_stream_spec,
                vocal_media=ctc_vocal_path,
            )
            ctc_refine_sec = round(time.time() - t_cr, 2)
            if ctc_refine_stats.get("enabled"):
                print(
                    f"[前置CTC+RMS精校] 耗时={ctc_refine_sec:.1f}s | 模式={'纯人声' if ctc_refine_stats.get('used_vocal') else '原混音'} | "
                    f"起唱精校={ctc_refine_stats['start_adjusted']} 句 | CTC尾音补足={ctc_refine_stats['end_ctc_extended']} 句 | "
                    f"RMS拖音延长={ctc_refine_stats['end_rms_extended']} 句 | RMS挂屏收束={ctc_refine_stats['end_rms_trimmed']} 句",
                    flush=True,
                )

        # 先对歌曲轨应用 onset_shift（已经由纯人声 CTC 精确吸附的不再二次偏移），
        # 再以精校后的最终 song_cues 重新过滤 mc_raw，彻底避免 CTC 前移后撞上旧 MC 残词导致歌曲被压扁成 0.30s。
        for c in song_cues:
            shift = 0.0 if c.get("ctc_refined_start") else cfg.onset_shift_sec
            c["start"] = round(max(0.0, c["start"] + shift), 3)
            c["end"] = round(min(c["start"] + 12.0, max(c["start"] + 0.30, c["end"] + shift * 0.5)), 3)
        mc_raw_shifted = []
        for m in mc_raw:
            ms = round(max(0.0, float(m["start"]) + cfg.onset_shift_sec), 3)
            me = round(min(ms + 12.0, max(ms + 0.30, float(m["end"]) + cfg.onset_shift_sec * 0.5)), 3)
            mc_raw_shifted.append({**m, "start": ms, "end": me})
        mc_cues = extract_non_overlapping_mc_cues(song_cues, mc_raw_shifted)

        final_cues = sorted(song_cues + mc_cues, key=lambda x: (x["start"], x["end"]))
        # 严格单调防重叠门禁：与 ASS 导出/格式审计一致（最小持续 >=0.30s，最小间隙 >=0.02s）
        for i in range(len(final_cues) - 1):
            cur_c, nxt_c = final_cues[i], final_cues[i + 1]
            if cur_c["end"] > nxt_c["start"] - 0.02:
                target = round(nxt_c["start"] - 0.02, 3)
                if target - cur_c["start"] >= 0.30:
                    cur_c["end"] = target
                else:
                    cur_c["end"] = round(cur_c["start"] + 0.30, 3)
                    nxt_c["start"] = round(cur_c["end"] + 0.02, 3)
                    if nxt_c["end"] - nxt_c["start"] < 0.30:
                        nxt_c["end"] = round(nxt_c["start"] + 0.30, 3)

        out_pre_bi = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.prealigned.ja-zh.srt"
        out_pre_ja = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.prealigned.ja.srt"
        write_bilingual_srt(final_cues, out_pre_bi, out_pre_ja)
        song_cues_count = len(song_cues)
        mc_cues_count = len(mc_cues)

        # 7.5 L1 复调/漏主音高风险自动检出 + L2 复核（默认 local：零额外 API，自动切立体声 MP3 待 Agent 直听）
        poly_candidates = detect_polyphony_candidates(
            final_cues=final_cues,
            summaries_final=summaries_final,
            leftover_words=leftover,
            total_dur=total_dur,
            max_windows=cfg.polyphony_max_windows,
        )
        if poly_candidates:
            print(
                f"[L1复调检测] 锁定 {len(poly_candidates)} 个高风险复调/漏主音短段"
                f"（合计 {sum(c['duration_sec'] for c in poly_candidates):.1f}s，L2模式={cfg.polyphony_l2_mode}）",
                flush=True,
            )
            poly_dir = cfg.work_dir / "polyphony_review"
            if cfg.polyphony_l2_mode == "local":
                t_poly = time.time()
                poly_tasks, poly_results = prepare_polyphony_local_tasks(
                    ffmpeg_bin=ffmpeg_bin,
                    source_media=cfg.source_media,
                    candidates=poly_candidates,
                    final_cues=final_cues,
                    words_final=words_final,
                    review_dir=poly_dir,
                    audio_stream_spec=cfg.audio_stream_spec,
                )
                poly_sec = round(time.time() - t_poly, 2)
                out_poly_json = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.polyphony.tasks.json"
                out_poly_json.write_text(json.dumps(poly_tasks, ensure_ascii=False, indent=2), encoding="utf-8")
                pending_n = sum(1 for t in poly_tasks if t["status"] != "resolved")
                print(
                    f"  [L2本地切片] 耗时={poly_sec:.1f}s | 已切出 {len(poly_tasks)} 段 192k 立体声 MP3"
                    f"（待 Agent 直听={pending_n}，已复核复用={len(poly_results)}）-> {out_poly_json.name}",
                    flush=True,
                )
            elif cfg.polyphony_l2_mode == "api":
                t_poly = time.time()
                poly_results = run_polyphony_l2_review(
                    ffmpeg_bin=ffmpeg_bin,
                    source_media=cfg.source_media,
                    candidates=poly_candidates,
                    final_cues=final_cues,
                    words_final=words_final,
                    review_dir=poly_dir,
                    client=client,
                    polyphony_model=cfg.polyphony_model,
                    audio_stream_spec=cfg.audio_stream_spec,
                    clean_remote_files=cfg.clean_remote_files,
                )
                poly_sec = round(time.time() - t_poly, 2)
                out_poly_json = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.polyphony.json"
                out_poly_json.write_text(json.dumps(poly_results, ensure_ascii=False, indent=2), encoding="utf-8")

        # 7.6 L1+L2 原生多轨 ASS 输出（自动括号拆和声轨 + 合流 L2 双声部复核结果）
        if cfg.export_ass:
            out_pre_ass = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.prealigned.ja-zh.ass"
            ass_stats = write_bilingual_ass(
                cues=final_cues,
                out_ass=out_pre_ass,
                title=f"{cfg.output_stem} (Prealigned Bilingual + Harmony)",
                polyphony_overlays=poly_results,
                split_brackets=True,
            )
            print(
                f"[多轨ASS导出] {out_pre_ass.name} | 事件={ass_stats['total_events']} | "
                f"括号拆和声={ass_stats['inline_harmony_splits']} | L2双声部融合窗={ass_stats['l2_applied_windows']}",
                flush=True,
            )

    report = {
        "status": "ok",
        "source_media": str(cfg.source_media),
        "audio_stream_spec": cfg.audio_stream_spec,
        "language_code": cfg.language_code,
        "total_duration_seconds": round(total_dur, 2),
        "timings_seconds": {
            "total": round(time.time() - t_start, 2),
            "prepare_mp3": prep_sec,
            "gemini_asr": gemini_sec,
            "vocal_gemini_fallback": vocal_gem_sec,
            "local_gpu_fallback": fallback_sec,
            "ctc_refinement": ctc_refine_sec,
            "polyphony_l2_review": poly_sec,
        },
        "chapters_prior": {
            "count": len(chapters),
            "chapters": chapters,
        },
        "ctc_refinement": ctc_refine_stats,
        "reprise_recoveries": reprise_events,
        "gemini_stats": {
            "model": cfg.model,
            "chunks": len(specs),
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "words_before_fallback": len(words_gem),
            "words_after_fallback": len(words_final),
            "zero_duration_words": sum(1 for w in words_final if w["end"] <= w["start"]),
        },
        "gemini_context_backfill": {
            "windows_count": len(ctx_windows),
            "voiced_gaps_detected": len(voiced_gap_wins_pass1),
            "added_words": ctx_added_words,
        },
        "vocal_gemini_fallback": {
            "enabled": cfg.enable_vocal_gemini_fallback,
            "subwindows_count": vocal_gem_subwins,
            "added_words": vocal_gem_added,
            "replaced_sparse_words": vocal_gem_replaced,
        },
        "local_fallback": {
            "enabled": cfg.enable_local_fallback,
            "windows": [
                {
                    "start": format_srt_time(lo)[:8],
                    "end": format_srt_time(hi)[:8],
                    "duration_sec": round(hi - lo, 1),
                    "reason": reason,
                }
                for lo, hi, reason in fallback_windows
            ],
            "total_duration_sec": round(fallback_dur, 1),
            "ratio_of_show_pct": round(fallback_dur / max(1.0, total_dur) * 100.0, 2),
            "injected_whisper_cues": fallback_cues_used,
        },
        "polyphony_review": {
            "mode": cfg.polyphony_l2_mode,
            "model": cfg.polyphony_model if cfg.polyphony_l2_mode == "api" else "agent_local_listen",
            "l1_candidates": poly_candidates,
            "l2_tasks_count": len(poly_tasks),
            "l2_reviewed_count": len(poly_results),
            "l2_confirmed_polyphony": sum(1 for r in poly_results if r.get("has_polyphony")),
        },
        "ass_export": ass_stats,
        "outputs": {
            "words_json": str(out_words),
            "asr_srt": str(out_asr_srt),
            "prealigned_bi_srt": str(out_pre_bi) if out_pre_bi else None,
            "prealigned_ja_srt": str(out_pre_ja) if out_pre_ja else None,
            "prealigned_bi_ass": str(out_pre_ass) if out_pre_ass else None,
            "polyphony_json": str(out_poly_json) if out_poly_json else None,
        },
        "alignment": {
            "song_cues": song_cues_count,
            "mc_or_other_cues": mc_cues_count,
            "songs_pass1": summaries_pass1,
            "songs_final": summaries_final,
        },
    }
    out_report = cfg.work_dir / f"{cfg.output_stem}.gemini-hybrid.report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["outputs"]["report_json"] = str(out_report)
    print(f"[完成] 全部产物落盘至: {cfg.work_dir} | 总耗时={report['timings_seconds']['total']:.1f}s", flush=True)
    return report
