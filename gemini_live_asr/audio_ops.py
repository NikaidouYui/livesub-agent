# -*- coding: utf-8 -*-
"""
音视频处理与局部 GPU 兜底模块：
- 自动定位 ffmpeg / ffprobe 与项目 venv；
- 从源 MKV/FLAC/MP3 单次提取轻量化 24kHz mono 64k MP3（保持 0 时间偏移）；
- 精准时间切片；
- 真实局部 GPU 兜底：仅对异常盲区切出 FLAC -> 调用现有 auto_separate_and_asr.py (Kim_Vocal_2 + Faster-Whisper-XXL)
  做局部人声分离与二次转录，避免整场跑 GPU。
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .merger import parse_srt

# 过滤 Whisper 在纯音乐/拍手间奏常见模板幻觉与水印（不误杀常见安可谢幕 MC）
WHISPER_HALLUCINATION_RE = re.compile(
    r"(ご視聴ありがとう|次の動画でお会い|チャンネル登録|サブタイトル|翻訳|字幕|"
    r"Sound\s*Hodori|사운드\s*호돌이|サウンドホドリ|Instagram|Twitter|Facebook|私はあなたを愛しています)",
    re.IGNORECASE,
)

_STREAM_START_CACHE: dict[tuple[str, str], float] = {}


def _utf8_subprocess_env() -> dict[str, str]:
    """为 Windows 子进程强制启用 UTF-8 标准流，避免含非 GBK 路径字符时抛 UnicodeEncodeError。"""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def probe_stream_start_time(ffprobe_bin: str, media_path: Path, audio_stream_spec: str = "0:a:0") -> float:
    """探测目标音轨起始 PTS 偏移（秒），用于与主线 -start_at_zero first_pts=0 对齐时间基准。"""
    key = (str(media_path.resolve()), audio_stream_spec)
    if key in _STREAM_START_CACHE:
        return _STREAM_START_CACHE[key]
    # 将 0:a:2 转为 ffprobe -select_streams a:2
    sel = audio_stream_spec.split(":", 1)[1] if audio_stream_spec.startswith("0:") else audio_stream_spec
    st = 0.0
    try:
        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            sel,
            "-show_entries",
            "stream=start_time",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip().splitlines()
        if out and out[0] not in ("", "N/A"):
            st = float(out[0])
    except Exception:
        st = 0.0
    _STREAM_START_CACHE[key] = st
    return st


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_local_gpu_python(root: Path | None = None) -> Path | None:
    """
    跨平台定位可选本地 GPU 虚拟环境 Python 解释器：
    1. 优先读取环境变量 LOCAL_GPU_PYTHON；
    2. 自动检测 Windows (audio_separator/.venv/Scripts/python.exe) 与
       macOS/Linux (audio_separator/.venv/bin/python 或 python3)。
    """
    env_py = os.environ.get("LOCAL_GPU_PYTHON", "").strip()
    if env_py:
        p = Path(env_py).expanduser()
        if p.is_file():
            return p
    base = root if root is not None else repo_root()
    venv_dir = base / "audio_separator" / ".venv"
    candidates = (
        [venv_dir / "Scripts" / "python.exe", venv_dir / "bin" / "python", venv_dir / "bin" / "python3"]
        if sys.platform == "win32"
        else [venv_dir / "bin" / "python", venv_dir / "bin" / "python3", venv_dir / "Scripts" / "python.exe"]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def find_ffmpeg_tools() -> tuple[str, str]:
    """跨平台定位 ffmpeg 与 ffprobe（支持环境变量、Windows 常用目录、macOS Homebrew 及系统 PATH）。"""
    env_ff = os.environ.get("FFMPEG_BIN", "").strip()
    env_fp = os.environ.get("FFPROBE_BIN", "").strip()
    if env_ff and env_fp and Path(env_ff).is_file() and Path(env_fp).is_file():
        return env_ff, env_fp

    ff_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    fp_name = "ffprobe.exe" if sys.platform == "win32" else "ffprobe"
    candidates: list[Path] = []
    if sys.platform == "win32":
        vc_env = os.environ.get("VIDEOCAPTIONER_DIR", "").strip()
        if vc_env:
            candidates.append(Path(vc_env) / "resource" / "bin")
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            candidates.append(Path(local_app) / "VideoCaptioner" / "resource" / "bin")
    else:
        candidates.extend([Path("/opt/homebrew/bin"), Path("/usr/local/bin"), Path("/usr/bin")])

    for d in candidates:
        ff = d / ff_name
        fp = d / fp_name
        if ff.is_file() and fp.is_file():
            return str(ff), str(fp)

    ff_path = shutil.which("ffmpeg") or "ffmpeg"
    fp_path = shutil.which("ffprobe") or "ffprobe"
    return ff_path, fp_path


def probe_duration(ffprobe_bin: str, media_path: Path) -> float:
    """使用 ffprobe 获取音频/视频精确总时长（秒）。"""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def prepare_light_mp3(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    source_media: Path,
    out_mp3: Path,
    audio_stream_spec: str = "0:a:0",
) -> float:
    """
    将任意源视频/无损音频一次性转为轻量化 24kHz mono 64kbps MP3（保持零偏移时间轴）。
    若目标已存在且有效则直接复用并返回精确时长。
    """
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    if out_mp3.exists() and out_mp3.stat().st_size > 100_000:
        return probe_duration(ffprobe_bin, out_mp3)

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "warning",
        "-y",
        "-nostdin",
        "-copyts",
        "-start_at_zero",
        "-i",
        str(source_media),
        "-map",
        audio_stream_spec,
        "-vn",
        "-sn",
        "-dn",
        "-af",
        "aresample=async=1:first_pts=0",
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        "-map_metadata",
        "-1",
        str(out_mp3),
    ]
    subprocess.run(cmd, check=True)
    return probe_duration(ffprobe_bin, out_mp3)


def cut_mp3_clip(ffmpeg_bin: str, src_mp3: Path, start: float, duration: float, out_mp3: Path) -> None:
    """从整场轻量化 MP3 中精准切出分片 MP3。"""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    if out_mp3.exists() and out_mp3.stat().st_size > 2000:
        return
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-nostdin",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{max(0.5, duration):.3f}",
        "-i",
        str(src_mp3),
        "-ac",
        "1",
        "-ar",
        "24000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        "-map_metadata",
        "-1",
        str(out_mp3),
    ]
    subprocess.run(cmd, check=True)


def is_preseparated_vocal_media(media_path: Path) -> bool:
    """判断输入媒体文件名是否已经过预人声分离（避免二级兜底重复做 Kim_Vocal_2 洗烂人声）。"""
    name = media_path.name.lower()
    return any(
        token in name
        for token in (
            "(vocals)",
            "_vocals",
            "kim_vocal",
            "mdx_extra",
            "bs_roformer",
            "mel_band_roformer",
            "htdemucs_vocals",
        )
    )


def find_existing_preseparated_vocal(source_media: Path) -> Path | None:
    """若源音频本身或同级目录已存在对应的 Kim_Vocal_2 预分离人声 FLAC，严格匹配同主干文件名后复用。"""
    if is_preseparated_vocal_media(source_media):
        return source_media
    base_stem = source_media.stem.replace(".audio.timeline", "").lower()
    parent = source_media.parent
    if not parent.exists():
        return None
    for cand in sorted(parent.glob("*.flac")):
        low = cand.name.lower()
        if not ("kim_vocal" in low or "(vocals)" in low):
            continue
        # 严格校验前缀边界，防止 Live_2024.mkv 误匹配 Live_2024_Bonus_(Vocals).flac
        if not low.startswith(base_stem):
            continue
        rest = low[len(base_stem) :]
        if re.match(r"^(\.audio\.timeline)?[\s._-]*(\(vocals\)|vocals|kim_vocal)", rest):
            return cand
    return None


def separate_vocal_clip_with_kim(
    ffmpeg_bin: str,
    source_media: Path,
    start_sec: float,
    dur_sec: float,
    out_vocal_flac: Path,
    sep_work_dir: Path,
    audio_stream_spec: str = "0:a:0",
) -> Path:
    """
    为局部盲区准备 Kim_Vocal_2 纯人声短 FLAC（全缓存、免重复分离）：
    1. 若目标 out_vocal_flac 已存在直接复用；
    2. 若源音频本身或同级目录已存在整场预分离 Kim_Vocal_2 FLAC，直接秒切无损片段；
    3. 否则切出原混音短 FLAC 并调用 auto_separate_and_asr.py --skip-timeline-audio --skip-asr 仅做人声分离。
    """
    if out_vocal_flac.exists() and out_vocal_flac.stat().st_size > 10_000:
        return out_vocal_flac

    out_vocal_flac.parent.mkdir(parents=True, exist_ok=True)
    existing_full_vocal = find_existing_preseparated_vocal(source_media)
    if existing_full_vocal is not None:
        cut_lossless_flac_clip(
            ffmpeg_bin, existing_full_vocal, start_sec, dur_sec, out_vocal_flac, audio_stream_spec="0:a:0"
        )
        return out_vocal_flac

    sep_work_dir.mkdir(parents=True, exist_ok=True)
    raw_clip = sep_work_dir / f"{out_vocal_flac.stem}_raw.flac"
    cut_lossless_flac_clip(ffmpeg_bin, source_media, start_sec, dur_sec, raw_clip, audio_stream_spec=audio_stream_spec)

    root = repo_root()
    auto_script = root / "auto_separate_and_asr.py"
    venv_py = find_local_gpu_python(root)
    py_exe = str(venv_py) if venv_py is not None else sys.executable
    out_root = sep_work_dir / "sep_runs"
    cmd = [
        py_exe,
        str(auto_script),
        str(raw_clip),
        "--output-root",
        str(out_root),
        "--skip-timeline-audio",
        "--skip-asr",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=_utf8_subprocess_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    cand_dir = out_root / raw_clip.stem / "音频"
    vocals = sorted(cand_dir.glob("*Kim_Vocal*.flac")) if cand_dir.exists() else []
    if not vocals:
        vocals = sorted(cand_dir.glob("*Vocals*.flac")) if cand_dir.exists() else []
    if not vocals:
        raise RuntimeError(
            f"局部 Kim_Vocal_2 人声分离失败 ({out_vocal_flac.stem}, exit={proc.returncode}):\n"
            f"{proc.stdout[-600:]}\n{proc.stderr[-600:]}"
        )
    vocals[0].replace(out_vocal_flac)
    return out_vocal_flac


def measure_clip_volume_db(
    ffmpeg_bin: str,
    media_path: Path,
    start: float,
    duration: float,
) -> tuple[float, float]:
    """
    快速测量音频指定时间段的 (mean_volume_db, max_volume_db)，
    用于区分纯静音间奏与包含未识别人声的“有声零词空洞”。
    """
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-ss",
        f"{max(0.0, start):.3f}",
        "-t",
        f"{max(0.5, duration):.3f}",
        "-i",
        str(media_path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "NUL" if os.name == "nt" else "/dev/null",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    stderr = proc.stderr or ""
    m_mean = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    m_max = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", stderr)
    mean_db = float(m_mean.group(1)) if m_mean else -91.0
    max_db = float(m_max.group(1)) if m_max else -91.0
    return mean_db, max_db


def cut_lossless_flac_clip(
    ffmpeg_bin: str,
    source_media: Path,
    start: float,
    duration: float,
    out_flac: Path,
    audio_stream_spec: str = "0:a:0",
) -> None:
    """为局部 GPU 人声分离切出立体声无损 FLAC 片段（自动补偿非零起始 PTS，保持与主线 0 偏移一致）。"""
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    if out_flac.exists() and out_flac.stat().st_size > 10_000:
        return
    _, ffprobe_bin = find_ffmpeg_tools()
    st0 = probe_stream_start_time(ffprobe_bin, source_media, audio_stream_spec)
    seek_t = max(0.0, start + st0) if abs(st0) > 0.01 else max(0.0, start)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-nostdin",
        "-ss",
        f"{seek_t:.3f}",
        "-t",
        f"{max(1.0, duration):.3f}",
        "-i",
        str(source_media),
        "-map",
        audio_stream_spec,
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "flac",
        str(out_flac),
    ]
    subprocess.run(cmd, check=True)


def cut_stereo_mp3_clip(
    ffmpeg_bin: str,
    source_media: Path,
    start_sec: float,
    dur_sec: float,
    out_mp3: Path,
    audio_stream_spec: str = "0:a:0",
    bitrate: str = "192k",
) -> None:
    """切出保留立体声声场的 192kbps MP3 短片段（自动补偿非零起始 PTS，保持与主线 0 偏移一致）。"""
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    _, ffprobe_bin = find_ffmpeg_tools()
    st0 = probe_stream_start_time(ffprobe_bin, source_media, audio_stream_spec)
    seek_t = max(0.0, start_sec + st0) if abs(st0) > 0.01 else max(0.0, start_sec)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-nostdin",
        "-ss",
        f"{seek_t:.3f}",
        "-t",
        f"{max(1.0, dur_sec):.3f}",
        "-i",
        str(source_media),
        "-map",
        audio_stream_spec,
        "-vn",
        "-sn",
        "-dn",
        "-c:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(out_mp3),
    ]
    subprocess.run(cmd, check=True)


def _find_cached_vocal_clip(vocal_cache_dir: Path | None, lo: float, hi: float) -> Path | None:
    """若二级局部人声 Gemini 已对完全一致（±1s）窗口做过 Kim_Vocal_2 分离，直接复用避免重复分离。"""
    if vocal_cache_dir is None or not vocal_cache_dir.is_dir():
        return None
    for cand in sorted(vocal_cache_dir.glob("vocal_gem_*.flac")):
        m = re.search(r"_(\d{5})_(\d{5})\.flac$", cand.name)
        if not m:
            continue
        c_lo, c_hi = float(m.group(1)), float(m.group(2))
        if abs(c_lo - lo) <= 1.5 and abs(c_hi - hi) <= 1.5 and cand.stat().st_size > 10_000:
            return cand
    return None


def _whisper_lang_from_bcp47(language_code: str) -> str:
    code = (language_code or "").strip()
    if not code or code.lower() == "auto":
        return "auto"
    return code.split("-")[0].lower()


def run_local_gpu_fallback_windows(
    ffmpeg_bin: str,
    source_media: Path,
    windows: list[tuple[float, float, str]],
    fallback_dir: Path,
    whisper_model: str = "large-v2",
    audio_stream_spec: str = "0:a:0",
    vocal_cache_dir: Path | None = None,
    language_code: str = "ja-JP",
) -> list[dict]:
    """
    真实执行局部 GPU 兜底：
    仅切出异常盲区立体声 FLAC（优先复用整场预分离或二级已分离 FLAC）
    -> 调用仓库现有 auto_separate_and_asr.py 执行 Kim_Vocal_2 人声分离 + Faster-Whisper-XXL 转录
    -> 过滤模板幻觉并平移回全局时间轴，返回标准 cue 列表 [{start, end, text, window_tag}]。
    """
    if not windows:
        return []

    fallback_dir.mkdir(parents=True, exist_ok=True)
    root = repo_root()
    auto_script = root / "auto_separate_and_asr.py"
    venv_py = find_local_gpu_python(root)
    py_exe = str(venv_py) if venv_py is not None else sys.executable

    existing_full_vocal = find_existing_preseparated_vocal(source_media)
    preseparated = existing_full_vocal is not None
    media_for_cut = existing_full_vocal if existing_full_vocal is not None else source_media
    stream_for_cut = "0:a:0" if existing_full_vocal is not None else audio_stream_spec
    whisper_lang = _whisper_lang_from_bcp47(language_code)
    all_cues: list[dict] = []
    for idx, (lo, hi, reason) in enumerate(windows):
        dur = hi - lo
        if dur < 5.0:
            continue
        clip_name = f"fallback_{idx:02d}_{int(lo):05d}_{int(hi):05d}"
        clip_flac = fallback_dir / f"{clip_name}.flac"
        out_root = fallback_dir / "asr_runs"
        clip_out_dir = out_root / clip_name
        expected_srt = clip_out_dir / f"{clip_name}.srt"

        if not expected_srt.exists():
            cached_vocal = None if preseparated else _find_cached_vocal_clip(vocal_cache_dir, lo, hi)
            if cached_vocal is not None:
                mode_tag = f"直出Whisper(复用二级人声:{cached_vocal.name}, lang={whisper_lang})"
                print(f"  [局部GPU兜底] {clip_name} ({dur/60:.1f}m, {mode_tag}) | {reason}", flush=True)
                clip_out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached_vocal, clip_flac)
                cmd = [
                    py_exe,
                    str(auto_script),
                    str(clip_flac),
                    "--asr-only",
                    "--asr-output-dir",
                    str(clip_out_dir),
                    "--whisper-model",
                    whisper_model,
                    "--whisper-language",
                    whisper_lang,
                ]
            elif preseparated:
                mode_tag = f"直出Whisper(复用预分离人声, lang={whisper_lang})"
                print(f"  [局部GPU兜底] 切出 {clip_name} ({dur/60:.1f}m, {mode_tag}) | {reason}", flush=True)
                cut_lossless_flac_clip(ffmpeg_bin, media_for_cut, lo, dur, clip_flac, audio_stream_spec=stream_for_cut)
                clip_out_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    py_exe,
                    str(auto_script),
                    str(clip_flac),
                    "--asr-only",
                    "--asr-output-dir",
                    str(clip_out_dir),
                    "--whisper-model",
                    whisper_model,
                    "--whisper-language",
                    whisper_lang,
                ]
            else:
                mode_tag = f"Kim_Vocal_2+Whisper(lang={whisper_lang})"
                print(f"  [局部GPU兜底] 切出 {clip_name} ({dur/60:.1f}m, {mode_tag}) | {reason}", flush=True)
                cut_lossless_flac_clip(ffmpeg_bin, media_for_cut, lo, dur, clip_flac, audio_stream_spec=stream_for_cut)
                cmd = [
                    py_exe,
                    str(auto_script),
                    str(clip_flac),
                    "--output-root",
                    str(out_root),
                    "--skip-timeline-audio",
                    "--whisper-model",
                    whisper_model,
                    "--whisper-language",
                    whisper_lang,
                ]
            # 必须在仓库根 cwd 下运行以正确加载 audio_separator/models 持久缓存
            proc = subprocess.run(
                cmd,
                cwd=str(root),
                env=_utf8_subprocess_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if not expected_srt.exists():
                # 兼容带 _(Vocals)_Kim_Vocal_2 后缀产物
                alt_srts = list(clip_out_dir.glob("*.srt")) if clip_out_dir.exists() else []
                if alt_srts:
                    expected_srt = alt_srts[0]
                elif "no fresh non-empty SRT was produced" in (proc.stdout + proc.stderr):
                    # 纯音乐开场/过场无人声段，写入空 SRT 占位缓存并安全继续，不中断整场流程
                    clip_out_dir.mkdir(parents=True, exist_ok=True)
                    expected_srt.write_text("", encoding="utf-8")
                    print(f"    -> [空人声跳过] {clip_name} 经人声分离后无人声输出，已缓存空 SRT", flush=True)
                else:
                    raise RuntimeError(
                        f"局部 GPU 兜底失败 ({clip_name}, exit={proc.returncode}):\n{proc.stdout[-800:]}\n{proc.stderr[-800:]}"
                    )
        else:
            print(f"  [局部GPU缓存] 复用 {expected_srt.name}", flush=True)

        cues = parse_srt(expected_srt)
        kept = 0
        dropped_stall = 0
        for c in cues:
            txt = c["text"].strip()
            if not txt or WHISPER_HALLUCINATION_RE.search(txt):
                continue
            c_dur = max(0.01, c["end"] - c["start"])
            c_len = len(re.sub(r"\s+", "", txt))
            # 拦截 Whisper 在强音乐段经典“超长低字密卡死幻觉”（如 30.6s 仅 14 字的 彼女はとてもとても素敵です。）
            if (c_dur > 10.0 and c_len < 20) or (c_dur > 8.0 and (c_len / c_dur) < 1.0):
                dropped_stall += 1
                continue
            all_cues.append(
                {
                    "start": round(c["start"] + lo, 3),
                    "end": round(c["end"] + lo, 3),
                    "text": txt,
                    "window_tag": clip_name,
                }
            )
            kept += 1
        print(f"    -> 局部 GPU 兜底完成: 产出有效 cue {kept} 条 (拦截超长卡死幻觉 {dropped_stall} 条)", flush=True)

    return all_cues


def probe_media_chapters(ffprobe_bin: str, source_media: Path) -> list[dict]:
    """
    解析 MKV/MP4 蓝光章节表作为曲目与 MC 结构先验。
    返回按时间排序的章节列表: [{"index", "start", "end", "duration", "title"}]。
    """
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_chapters",
        "-of",
        "json",
        str(source_media),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        raw = json.loads(proc.stdout)
        chapters = []
        for idx, ch in enumerate(raw.get("chapters") or [], 1):
            st = float(ch.get("start_time", 0.0))
            ed = float(ch.get("end_time", st))
            if ed <= st + 0.5:
                continue
            tags = ch.get("tags") or {}
            title = str(tags.get("title") or f"Chapter {idx:02d}").strip()
            chapters.append(
                {
                    "index": idx,
                    "start": round(st, 3),
                    "end": round(ed, 3),
                    "duration": round(ed - st, 2),
                    "title": title,
                }
            )
        return chapters
    except Exception:
        return []


def measure_speech_activity(
    ffmpeg_bin: str,
    audio_path: Path,
    start_sec: float,
    dur_sec: float,
    audio_stream_spec: str = "0:a:0",
    active_db_threshold: float = -34.0,
) -> dict[str, float]:
    """
    通过语音带通滤波 (220Hz~3400Hz) 按 100ms 帧检测短音频窗内的有效人声活动，
    用于精准捕获 MC 段落内部 6s~25s 轻声独白空洞（如钢琴伴奏下的柔声独白）。
    """
    import math
    import struct

    if dur_sec <= 0.3:
        return {"active_sec": 0.0, "active_ratio": 0.0, "mean_db": -90.0, "max_db": -90.0}

    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.3f}",
        "-t",
        f"{dur_sec:.3f}",
        "-i",
        str(audio_path),
        "-map",
        audio_stream_spec,
        "-af",
        "highpass=f=220,lowpass=f=3400",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or len(proc.stdout) < 1600:
        return {"active_sec": 0.0, "active_ratio": 0.0, "mean_db": -90.0, "max_db": -90.0}

    raw = proc.stdout
    frame_samples = 800  # 100ms @ 8kHz
    frame_bytes = frame_samples * 2
    n_frames = len(raw) // frame_bytes
    if n_frames <= 0:
        return {"active_sec": 0.0, "active_ratio": 0.0, "mean_db": -90.0, "max_db": -90.0}

    frame_dbs: list[float] = []
    for i in range(n_frames):
        chunk = raw[i * frame_bytes : (i + 1) * frame_bytes]
        vals = struct.unpack(f"<{frame_samples}h", chunk)
        mean_sq = sum(v * v for v in vals) / (frame_samples * 32768.0 * 32768.0)
        db = 10.0 * math.log10(mean_sq + 1e-12)
        frame_dbs.append(db)

    sorted_dbs = sorted(frame_dbs)
    floor_db = sorted_dbs[max(0, int(n_frames * 0.15))]
    dyn_thr = max(active_db_threshold, floor_db + 6.0)
    active_frames = sum(1 for d in frame_dbs if d >= dyn_thr)
    return {
        "active_sec": round(active_frames * 0.1, 2),
        "active_ratio": round(active_frames / n_frames, 3),
        "mean_db": round(sum(frame_dbs) / n_frames, 1),
        "max_db": round(max(frame_dbs), 1),
        "floor_db": round(floor_db, 1),
    }


def prepare_full_vocal_for_ctc(
    ffmpeg_bin: str,
    source_media: Path,
    out_vocal_flac: Path,
    sep_work_dir: Path,
    audio_stream_spec: str = "0:a:0",
) -> Path | None:
    """
    为纯人声前置 CTC 精校、RMS 尾音定界、MC 空洞 VAD 与事后纯人声 CTC 审计准备整场 Kim_Vocal_2 纯人声 FLAC。
    全缓存机制：
    1. 优先复用已有 out_vocal_flac 或源媒体同级预分离人声；
    2. 仅当本地 GPU 虚拟环境可用时执行一次分离并缓存落盘（绝不喂给 Gemini 整场转录，专供物理对齐与声学能量分析）。
    """
    if out_vocal_flac.exists() and out_vocal_flac.stat().st_size > 100_000:
        return out_vocal_flac

    existing = find_existing_preseparated_vocal(source_media)
    if existing is not None and existing.exists():
        return existing

    root = repo_root()
    venv_py = find_local_gpu_python(root)
    auto_script = root / "auto_separate_and_asr.py"
    if venv_py is None or not auto_script.exists():
        return None

    out_vocal_flac.parent.mkdir(parents=True, exist_ok=True)
    sep_work_dir.mkdir(parents=True, exist_ok=True)
    raw_audio = sep_work_dir / "full_timeline_raw.flac"
    if not raw_audio.exists() or raw_audio.stat().st_size < 100_000:
        cmd_ext = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-i",
            str(source_media),
            "-map",
            audio_stream_spec,
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "flac",
            str(raw_audio),
        ]
        subprocess.run(cmd_ext, check=True)

    out_root = sep_work_dir / "sep_full"
    cmd = [
        str(venv_py),
        str(auto_script),
        str(raw_audio),
        "--output-root",
        str(out_root),
        "--skip-timeline-audio",
        "--skip-asr",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(root),
        env=_utf8_subprocess_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    cand_dir = out_root / raw_audio.stem / "音频"
    vocals = sorted(cand_dir.glob("*Kim_Vocal*.flac")) if cand_dir.exists() else []
    if not vocals:
        vocals = sorted(cand_dir.glob("*Vocals*.flac")) if cand_dir.exists() else []
    if not vocals:
        print(
            f"  [纯人声CTC跳过] 整场 Kim_Vocal_2 分离未成功 (exit={proc.returncode})，自动降级为原混音 CTC。",
            flush=True,
        )
        return None
    vocals[0].replace(out_vocal_flac)
    # 清理庞大的临时 raw_audio 释放磁盘空间
    try:
        raw_audio.unlink(missing_ok=True)
    except OSError:
        pass
    return out_vocal_flac
