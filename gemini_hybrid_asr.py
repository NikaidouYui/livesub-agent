# -*- coding: utf-8 -*-
"""
Gemini Transcribe 1 + 局部 GPU 兜底 + 日语读音字级歌词预对齐统一 CLI 入口。

典型用法：
  python gemini_hybrid_asr.py --check-env
  python gemini_hybrid_asr.py --self-check
  python gemini_hybrid_asr.py "live/<livename>/音频/<file>.audio.timeline.flac" \
    --lyrics-dir "live/<livename>/歌词" \
    --work-dir "scratch/<task-slug>"
"""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

from gemini_live_asr.api_client import DEFAULT_MODEL, DEFAULT_POLYPHONY_MODEL, get_api_key_count, has_api_key
from gemini_live_asr.audio_ops import find_ffmpeg_tools, find_local_gpu_python, repo_root
from gemini_live_asr.auditor import audit_final_ass, format_audit_report_text
from gemini_live_asr.pipeline import PipelineConfig, run_hybrid_pipeline

ENV_CHECK_CACHE_FILENAME = ".env-check.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Live 混合转录与读音字级预对齐流水线："
            "固定 5 分钟滑窗原混音走 Gemini Transcribe 1，仅对自动识别的异常盲区触发局部 GPU "
            "(Kim_Vocal_2 + Faster-Whisper-XXL) 兜底，最后结合 Setlist LRC 输出逐字时间戳与双语预对齐候选。"
        )
    )
    parser.add_argument("input_media", nargs="?", type=Path, help="源音频或视频路径（推荐原混音 timeline FLAC / MKV）。")
    parser.add_argument("--work-dir", type=Path, help="唯一输出与缓存工作目录（默认在 scratch/<stem>-hybrid）。")
    parser.add_argument("--output-stem", type=str, help="输出文件名前缀（默认取输入文件名去后缀）。")
    parser.add_argument(
        "--lyrics-dir",
        type=Path,
        help="官方/网易云 Setlist LRC 歌词目录；若未显式指定且输入位于 live/<name>/音频/ 下会自动探测同级 歌词/ 目录。",
    )
    parser.add_argument(
        "--audio-stream",
        default=None,
        help="从多音轨 MKV 提取时的音轨选择器（主流程默认 0:a:0；--audit-ass 模式未指定时自动继承 report.json 记录）。",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini 转录模型名，默认 {DEFAULT_MODEL}。")
    parser.add_argument("--language", default="ja-JP", help="BCP-47 主语言提示，默认 ja-JP（英日混唱可传空串 '' 启用多语种自动切换）。")
    parser.add_argument("--stride", type=float, default=300.0, help="滑动分片步长（秒），默认 300s (5 分钟)。")
    parser.add_argument("--overlap", type=float, default=15.0, help="相邻分片重叠时长（秒），默认 15s。")
    parser.add_argument("--workers", type=int, default=2, help="Gemini API 并发数（Free Tier 推荐 2，Paid 可设 4–6）。")
    parser.add_argument("--skip-vocal-gemini", action="store_true", help="关闭二级局部 Kim_Vocal_2 分离人声 + 短窗 Gemini 兜底。")
    parser.add_argument("--skip-local-fallback", action="store_true", help="关闭三级局部 GPU Whisper 最终盲区兜底。")
    parser.add_argument("--fallback-whisper-model", default="large-v2", help="局部 GPU 兜底使用的 Whisper 模型，默认 large-v2。")
    parser.add_argument("--fallback-low-cov", type=float, default=0.80, help="触发局部兜底的单曲覆盖率阈值，默认 0.80。")
    parser.add_argument("--onset-shift", type=float, default=-0.12, help="声学起音补偿（秒），默认 -0.12s。")
    parser.add_argument(
        "--l2-mode",
        choices=("local", "api", "off"),
        default="local",
        help="L2 高风险复调段复核模式：local（默认，零额外API，仅本地切192k立体声MP3供Agent直听）| api（无人值守调Gemini API）| off。",
    )
    parser.add_argument(
        "--polyphony-model",
        default=DEFAULT_POLYPHONY_MODEL,
        help=f"仅 --l2-mode api 时使用的 Gemini 多模态模型名，默认 {DEFAULT_POLYPHONY_MODEL}。",
    )
    parser.add_argument("--polyphony-max-windows", type=int, default=6, help="单场最多检出的高风险复调窗口数，默认 6。")
    parser.add_argument("--skip-ctc-refine", action="store_true", help="关闭预对齐后的本地 GPU CTC 起止自动精校与 RMS 尾音定界。")
    parser.add_argument("--skip-ctc-vocal", action="store_true", help="前置 CTC 精校时不做整场 Kim_Vocal_2 纯人声分离，直接降级使用原混音。")
    parser.add_argument("--skip-ass", action="store_true", help="不生成多轨预对齐 ASS（.prealigned.ja-zh.ass）。")
    parser.add_argument("--keep-remote-files", action="store_true", help="转录完成后不删除 Files API 远端临时音频。")
    parser.add_argument("--dry-run", action="store_true", help="仅做音频探测与分片规划，不上传不调用 API。")
    parser.add_argument("--check-env", action="store_true", help="检查 API Key、ffmpeg、pykakasi 与本地 GPU 兜底环境。")
    parser.add_argument("--self-check", action="store_true", help="运行快速本地逻辑自检（不发网络请求、不碰 GPU）。")
    parser.add_argument(
        "--audit-ass",
        type=Path,
        help="对最终多轨 ASS 执行双门禁深度审计（15项格式硬门禁 + 孤儿词/逆序/节拍/宽基线漂移/漏段检测 + 可选 GPU CTC 独立裁判），存在 P0 阻断缺陷返回非零。",
    )
    parser.add_argument("--words-json", type=Path, help="--audit-ass 模式下显式指定 .words.json（默认自动探测同项目目录）。")
    parser.add_argument("--report-json", type=Path, help="--audit-ass 模式下显式指定 .report.json（默认自动探测同项目目录）。")
    parser.add_argument("--audit-cut-dir", type=Path, help="--audit-ass 模式下自动将 P0/P1 高危窗口切为 192k 立体声 MP3 的目录。")
    parser.add_argument("--audit-out-json", type=Path, help="--audit-ass 模式下将完整结构化审计结果落盘为 JSON。")
    parser.add_argument(
        "--ctc-audit",
        action="store_true",
        help="--audit-ass 模式下启用本地 GPU MMS_FA 音素级 CTC 强制对齐独立裁判（±50ms 物理精度校验每句起唱时间）。",
    )
    return parser


def probe_local_gpu_packages(venv_py: Path | None) -> dict:
    """探测本地 GPU 虚拟环境中的 torch / torchaudio 及加速后端状态。"""
    result = {
        "local_gpu_torch_ok": False,
        "local_gpu_torchaudio_ok": False,
        "local_gpu_cuda_available": False,
        "local_gpu_mps_available": False,
        "local_gpu_device": "none",
    }
    if venv_py is None or not venv_py.is_file():
        return result

    probe_code = (
        "import json; "
        "res = {'torch': False, 'torchaudio': False, 'cuda': False, 'mps': False}; "
        "\ntry:\n"
        "    import torch\n"
        "    res['torch'] = True\n"
        "    res['cuda'] = bool(torch.cuda.is_available())\n"
        "    mps = getattr(getattr(torch, 'backends', None), 'mps', None)\n"
        "    res['mps'] = bool(mps and mps.is_available())\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    import torchaudio\n"
        "    res['torchaudio'] = True\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(res))"
    )
    try:
        proc = subprocess.run(
            [str(venv_py), "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if lines:
                data = json.loads(lines[-1])
                result["local_gpu_torch_ok"] = bool(data.get("torch"))
                result["local_gpu_torchaudio_ok"] = bool(data.get("torchaudio"))
                result["local_gpu_cuda_available"] = bool(data.get("cuda"))
                result["local_gpu_mps_available"] = bool(data.get("mps"))
                if result["local_gpu_cuda_available"]:
                    result["local_gpu_device"] = "cuda"
                elif result["local_gpu_mps_available"]:
                    result["local_gpu_device"] = "mps"
                elif result["local_gpu_torch_ok"]:
                    result["local_gpu_device"] = "cpu"
    except Exception:
        pass
    return result


def build_env_check_info(root: Path | None = None) -> dict:
    """收集当前机器的基础与本地 GPU/CTC 环境状态。"""
    import platform
    import shutil

    base_root = root if root is not None else repo_root()
    ff, fp = find_ffmpeg_tools()
    venv_py = find_local_gpu_python(base_root)
    auto_script = base_root / "auto_separate_and_asr.py"
    ff_ok = Path(ff).is_file() or bool(shutil.which(ff))
    fp_ok = Path(fp).is_file() or bool(shutil.which(fp))
    gpu_probe = probe_local_gpu_packages(venv_py)

    api_ok = has_api_key()
    kakasi_ok = bool(importlib.util.find_spec("pykakasi"))
    base_ready = bool(api_ok and kakasi_ok and ff_ok and fp_ok)
    gpu_ctc_ready = bool(
        venv_py is not None
        and gpu_probe["local_gpu_torch_ok"]
        and gpu_probe["local_gpu_torchaudio_ok"]
    )
    all_ready = bool(base_ready and gpu_ctc_ready)

    return {
        "checked_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "platform": f"{platform.system()} ({platform.machine()})",
        "python": sys.executable,
        "gemini_api_key_set": api_ok,
        "gemini_api_key_count": get_api_key_count(),
        "pykakasi_installed": kakasi_ok,
        "ffmpeg": ff,
        "ffmpeg_available": ff_ok,
        "ffprobe": fp,
        "ffprobe_available": fp_ok,
        "local_gpu_venv_exists": venv_py is not None,
        "local_gpu_python": str(venv_py) if venv_py is not None else None,
        **gpu_probe,
        "auto_separate_and_asr_exists": auto_script.exists(),
        "base_ready": base_ready,
        "gpu_ctc_ready": gpu_ctc_ready,
        "all_ready": all_ready,
    }


def write_env_check_cache(info: dict, cache_path: Path | None = None) -> Path | None:
    """将环境检查结果写入本机缓存标记文件（.env-check.json），供后续会话免重复重检。"""
    target = cache_path if cache_path is not None else (repo_root() / ENV_CHECK_CACHE_FILENAME)
    try:
        target.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return target
    except OSError:
        return None


def run_check_env() -> int:
    root = repo_root()
    info = build_env_check_info(root)
    cache_path = write_env_check_cache(info, root / ENV_CHECK_CACHE_FILENAME)
    if cache_path is not None:
        info["env_check_cache"] = str(cache_path)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0 if info["base_ready"] else 1


def run_self_check() -> int:
    """委托运行 tests/test_gemini_hybrid_asr.py 中的独立核心单元测试。"""
    import unittest

    tests_dir = Path(__file__).resolve().parent / "tests"
    suite = unittest.defaultTestLoader.discover(start_dir=str(tests_dir), pattern="test_gemini_hybrid_asr.py")
    if suite.countTestCases() == 0:
        print(f"[self-check] FAIL: 未在 {tests_dir} 找到核心单元测试。", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        return 1
    print(f"[self-check] OK: {result.testsRun} 组核心单元测试全部通过。")
    return 0


def infer_project_dir(media_path: Path) -> Path | None:
    """
    严格推断 live/<livename>/ 项目根目录：
    仅当候选目录是 <repo_root>/live/ 的直接子目录时才认定为本项目，
    彻底避免输入位于仓库根或外部 PT/NAS 目录（恰好含 README.md）时把缓存写到错误位置。
    """
    live_root = (repo_root() / "live").resolve()
    resolved = media_path.resolve()
    for cand in (resolved.parent, resolved.parent.parent):
        try:
            if cand.parent.resolve() == live_root:
                return cand
        except OSError:
            continue
    return None


def _pick_best_matching_file(directory: Path, pattern: str, prefer_stem: str) -> Path | None:
    """当目录内存在多个同后缀文件时，优先匹配与目标 ASS 主干同名/前缀一致的文件。"""
    if not directory.is_dir():
        return None
    cands = sorted(directory.glob(pattern))
    if not cands:
        return None
    base = re.sub(r"(\.ja-zh|\.gemini-hybrid(\.prealigned)?)$", "", prefer_stem, flags=re.I).lower()
    if base:
        exact = [p for p in cands if p.name.lower().startswith(base + ".")]
        if exact:
            return exact[0]
        contains = [p for p in cands if base in p.name.lower()]
        if contains:
            return contains[0]
    return cands[0]


def infer_lyrics_dir(media_path: Path) -> Path | None:
    """若输入音频位于 live/<name>/音频/ 下，自动探测同级 歌词/ 目录。"""
    proj = infer_project_dir(media_path)
    if proj is not None:
        cand = proj / "歌词"
        if cand.is_dir() and any(cand.glob("*.lrc")):
            return cand
    for parent in (media_path.parent, media_path.parent.parent):
        cand = parent / "歌词"
        if cand.is_dir() and any(cand.glob("*.lrc")):
            return cand
    return None


def default_work_dir(media_path: Path, stem: str) -> Path:
    """
    遵循仓库目录规范：
    - 若输入属于某个 live/<livename>/ 项目，默认落盘至 <project>/asr-analysis/gemini-hybrid/；
    - 否则落盘至工作区 scratch/<stem>-hybrid/，绝不污染工作区根或项目根。
    """
    proj = infer_project_dir(media_path)
    if proj is not None:
        return proj / "asr-analysis" / "gemini-hybrid"
    return repo_root() / "scratch" / f"{stem}-hybrid"


def run_audit_ass_cli(args: argparse.Namespace) -> int:
    ass_path = args.audit_ass.resolve()
    if not ass_path.exists():
        raise SystemExit(f"待审计 ASS 不存在: {ass_path}")

    proj_dir = infer_project_dir(ass_path) or ass_path.parent
    hybrid_dir = proj_dir / "asr-analysis" / "gemini-hybrid"

    words_path = args.words_json.resolve() if args.words_json else _pick_best_matching_file(
        hybrid_dir, "*.words.json", ass_path.stem
    )
    if words_path is None or not words_path.exists():
        raise SystemExit("未找到 .words.json，请通过 --words-json 显式指定")

    report_path = args.report_json.resolve() if args.report_json else _pick_best_matching_file(
        hybrid_dir, "*.report.json", ass_path.stem
    )

    rep_data = {}
    if report_path and report_path.exists():
        try:
            rep_data = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            rep_data = {}

    lyrics_dir = args.lyrics_dir.resolve() if args.lyrics_dir else (proj_dir / "歌词" if (proj_dir / "歌词").is_dir() else None)
    source_media = args.input_media.resolve() if args.input_media else None
    if source_media is None:
        rep_src = rep_data.get("source_media")
        if rep_src and Path(rep_src).exists():
            source_media = Path(rep_src)

    # 未显式指定 --audio-stream 时自动继承 report.json 记录的源音轨，杜绝静默切错为 0:a:0
    audio_stream = args.audio_stream or rep_data.get("audio_stream_spec") or "0:a:0"

    ff, _ = find_ffmpeg_tools() if (args.audit_cut_dir or args.ctc_audit or lyrics_dir) else (None, None)
    res = audit_final_ass(
        ass_path=ass_path,
        words_path=words_path,
        lyrics_dir=lyrics_dir,
        report_path=report_path,
        source_media=source_media,
        ffmpeg_bin=ff,
        cut_review_dir=args.audit_cut_dir.resolve() if args.audit_cut_dir else None,
        audio_stream_spec=audio_stream,
        enable_ctc_audit=args.ctc_audit,
    )
    print(format_audit_report_text(res))
    if args.audit_out_json:
        out_p = args.audit_out_json.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[审计 JSON 已保存] {out_p}")
    return 0 if res["summary"]["release_ready"] else 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.check_env:
        return run_check_env()
    if args.self_check:
        return run_self_check()
    if args.audit_ass:
        return run_audit_ass_cli(args)
    if not args.input_media:
        parser.error("请提供 input_media 路径，或使用 --check-env / --self-check / --audit-ass")

    media_path = args.input_media.resolve()
    if not media_path.exists():
        raise SystemExit(f"输入文件不存在: {media_path}")

    stem = args.output_stem or media_path.stem.replace(".audio.timeline", "")
    work_dir = args.work_dir.resolve() if args.work_dir else default_work_dir(media_path, stem)
    lyrics_dir = args.lyrics_dir.resolve() if args.lyrics_dir else infer_lyrics_dir(media_path)

    cfg = PipelineConfig(
        source_media=media_path,
        work_dir=work_dir,
        output_stem=stem,
        lyrics_dir=lyrics_dir,
        audio_stream_spec=args.audio_stream or "0:a:0",
        model=args.model,
        language_code=args.language,
        stride_sec=args.stride,
        overlap_sec=args.overlap,
        workers=args.workers,
        enable_local_fallback=not args.skip_local_fallback,
        enable_vocal_gemini_fallback=not args.skip_vocal_gemini,
        fallback_whisper_model=args.fallback_whisper_model,
        fallback_low_cov_threshold=args.fallback_low_cov,
        onset_shift_sec=args.onset_shift,
        polyphony_l2_mode=args.l2_mode,
        polyphony_model=args.polyphony_model,
        polyphony_max_windows=args.polyphony_max_windows,
        enable_ctc_refine=not args.skip_ctc_refine,
        prepare_ctc_vocal=not args.skip_ctc_vocal,
        export_ass=not args.skip_ass,
        clean_remote_files=not args.keep_remote_files,
        dry_run=args.dry_run,
    )
    report = run_hybrid_pipeline(cfg)
    print(json.dumps(report.get("outputs", report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
