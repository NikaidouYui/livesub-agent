#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全平台（Windows / macOS / Linux）时间码精确 FLAC 提取与短采样切片脚本。

核心特性：
1. 零外部第三方依赖（仅 Python 标准库 + ffmpeg/ffprobe）。
2. 全轨提取模式：使用 `-copyts -start_at_zero -af aresample=async=1:first_pts=0` 保留原始视频时间轴，
   并自动校验时长一致性，写出 `.audio.timeline.flac` + `.audio.timeline.json` + `.audio.timeline.ffmpeg.log` 证据三件套。
3. 短采样切片模式（`--start` / `--end` / `--duration`）：精确切出用于听辨复核的片段并记录 `timeline_offset_seconds`。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def find_ffmpeg_pair() -> tuple[str, str]:
    """跨平台定位 ffmpeg 与 ffprobe。"""
    env_ff = os.environ.get("FFMPEG_BIN", "").strip()
    env_fp = os.environ.get("FFPROBE_BIN", "").strip()
    if env_ff and env_fp and Path(env_ff).is_file() and Path(env_fp).is_file():
        return env_ff, env_fp

    ff_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    fp_name = "ffprobe.exe" if sys.platform == "win32" else "ffprobe"
    candidates: list[Path] = []
    if sys.platform == "win32":
        vc = os.environ.get("VIDEOCAPTIONER_DIR", "").strip()
        if vc:
            candidates.append(Path(vc) / "resource" / "bin")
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

    ff = shutil.which("ffmpeg")
    fp = shutil.which("ffprobe")
    if not ff or not fp:
        raise FileNotFoundError("未找到 ffmpeg/ffprobe，请安装 ffmpeg 并加入 PATH，或设置 FFMPEG_BIN/FFPROBE_BIN。")
    return ff, fp


def parse_timestamp(val: str) -> float:
    """将 HH:MM:SS(.mmm) / MM:SS(.mmm) / 秒数 解析为浮点秒。"""
    s = val.strip().replace(",", ".")
    parts = s.split(":")
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"无法解析时间格式: {val}")


def probe_duration(ffprobe: str, path: Path) -> float | None:
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    try:
        return float(out)
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="全平台时间码精确 FLAC 提取与短切片工具。")
    parser.add_argument("inputs", nargs="*", type=Path, help="源视频或音频文件路径。")
    parser.add_argument("--output-dir", "-o", type=Path, default=None, help="输出目录（默认与源文件同目录）。")
    parser.add_argument("--audio-stream", default="0:a:0", help="音轨选择器，默认 0:a:0。")
    parser.add_argument("--start", default=None, help="切片起点（如 00:38:38 或秒数）。")
    parser.add_argument("--end", default=None, help="切片终点（如 00:44:30 或秒数）。")
    parser.add_argument("--duration", type=float, default=None, help="切片时长（秒），与 --end 二选一。")
    parser.add_argument("--force", action="store_true", help="覆盖已存在输出。")
    parser.add_argument("--self-check", action="store_true", help="运行跨平台快速自检并退出。")
    args = parser.parse_args()

    if args.self_check:
        assert abs(parse_timestamp("01:02:03.500") - 3723.5) < 1e-6
        assert abs(parse_timestamp("05:10,250") - 310.25) < 1e-6
        assert abs(parse_timestamp("42.5") - 42.5) < 1e-6
        ff, fp = find_ffmpeg_pair()
        print(f"[SelfCheck] ok (ffmpeg={ff}, ffprobe={fp})")
        return 0

    if not args.inputs:
        parser.error("至少需要提供一个输入音视频文件路径（或传入 --self-check）。")

    ffmpeg, ffprobe = find_ffmpeg_pair()
    is_clip = args.start is not None or args.end is not None or args.duration is not None
    start_sec = parse_timestamp(args.start) if args.start else 0.0
    end_sec = parse_timestamp(args.end) if args.end else None
    dur_sec = args.duration
    if is_clip and end_sec is not None:
        dur_sec = max(0.5, end_sec - start_sec)

    for src in args.inputs:
        src_abs = src.resolve()
        if not src_abs.is_file():
            print(f"[Error] 源文件不存在: {src}", file=sys.stderr)
            return 2

        out_dir = (args.output_dir or src_abs.parent).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        if is_clip:
            tag_st = f"{int(start_sec):05d}"
            tag_ed = f"{int(start_sec + (dur_sec or 0)):05d}" if dur_sec else "end"
            stem = f"{src_abs.stem}.clip_{tag_st}_{tag_ed}.timeline"
        else:
            stem = f"{src_abs.stem}.audio.timeline"

        out_flac = out_dir / f"{stem}.flac"
        out_json = out_dir / f"{stem}.json"
        out_log = out_dir / f"{stem}.ffmpeg.log"

        if out_flac.exists() and not args.force:
            print(f"[Skip] 已存在: {out_flac}")
            continue

        cmd = [ffmpeg, "-hide_banner", "-y", "-nostdin"]
        if is_clip:
            cmd.extend(["-ss", f"{max(0.0, start_sec):.3f}"])
            if dur_sec is not None:
                cmd.extend(["-t", f"{dur_sec:.3f}"])
            cmd.extend(["-i", str(src_abs), "-map", args.audio_stream, "-vn", "-sn", "-dn", "-c:a", "flac", str(out_flac)])
        else:
            cmd.extend(
                [
                    "-copyts",
                    "-start_at_zero",
                    "-i",
                    str(src_abs),
                    "-map",
                    args.audio_stream,
                    "-vn",
                    "-sn",
                    "-dn",
                    "-af",
                    "aresample=async=1:first_pts=0",
                    "-c:a",
                    "flac",
                    str(out_flac),
                ]
            )

        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out_log.write_text((proc.stdout or "") + "\n" + (proc.stderr or ""), encoding="utf-8")
        if proc.returncode != 0 or not out_flac.is_file():
            print(f"[Error] ffmpeg 提取失败 (exit={proc.returncode})，详见 {out_log}", file=sys.stderr)
            return proc.returncode or 1

        src_dur = probe_duration(ffprobe, src_abs)
        out_dur = probe_duration(ffprobe, out_flac)
        status = "ok"
        if not is_clip and src_dur and out_dur and abs(src_dur - out_dur) > 2.0:
            status = "warning"

        record = {
            "mode": "clip" if is_clip else "full",
            "status": status,
            "source": str(src_abs),
            "output_flac": str(out_flac),
            "audio_stream": args.audio_stream,
            "timeline_offset_seconds": round(start_sec, 3) if is_clip else 0.0,
            "source_duration_seconds": round(src_dur, 3) if src_dur is not None else None,
            "output_duration_seconds": round(out_dur, 3) if out_dur is not None else None,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        out_json.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] {out_flac} (status={status}, dur={out_dur}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
