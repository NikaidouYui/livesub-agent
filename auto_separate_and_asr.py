import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def default_videocaptioner_dir() -> Path:
    env_override = os.environ.get("VIDEOCAPTIONER_DIR", "").strip()
    if env_override:
        return Path(env_override)
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data) / "VideoCaptioner"
    return Path.home() / "AppData" / "Local" / "VideoCaptioner"


def default_whisper_exe() -> Path:
    """跨平台探测 Faster-Whisper-XXL 可执行文件（支持环境变量 WHISPER_EXE、PATH 与 Windows VideoCaptioner）。"""
    env_exe = os.environ.get("WHISPER_EXE", "").strip()
    if env_exe:
        return Path(env_exe).expanduser()
    for name in ("faster-whisper-xxl", "faster-whisper-xxl.exe"):
        found = shutil.which(name)
        if found:
            return Path(found)
    exe_name = "faster-whisper-xxl.exe" if sys.platform == "win32" else "faster-whisper-xxl"
    return default_videocaptioner_dir() / "resource" / "bin" / "Faster-Whisper-XXL" / exe_name


MODEL_FILENAME = "Kim_Vocal_2.onnx"
VOCAL_STEM = "Vocals"
VIDEOCAPTIONER_DIR = default_videocaptioner_dir()
WHISPER_EXE = default_whisper_exe()
WHISPER_MODEL_DIR = VIDEOCAPTIONER_DIR / "AppData" / "models"
WHISPER_MODEL = "large-v2"
WINDOWS_INVALID_NAME_CHARS = '<>:"/\\|?*'


def project_root() -> Path:
    return Path(__file__).resolve().parent


def preferred_python() -> Path:
    venv_dir = project_root() / "audio_separator" / ".venv"
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    cand = venv_dir / "bin" / "python"
    return cand if cand.exists() else (venv_dir / "bin" / "python3")


def same_file(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return os.path.normcase(str(left)) == os.path.normcase(str(right))


def maybe_reexec_with_project_python(no_reexec: bool) -> None:
    venv_python = preferred_python()
    current_python = Path(sys.executable)
    if no_reexec or not venv_python.exists() or same_file(current_python, venv_python):
        return

    print(f"[Info] Re-running with project Python: {venv_python}", flush=True)
    # Do NOT use os.execv on Windows: it re-joins argv into a command line and
    # can split paths that contain spaces/brackets (e.g. "tuki. - NIPPON ... [date]").
    # subprocess.run keeps each argv entry intact.
    completed = subprocess.run(
        [str(venv_python), str(Path(__file__).resolve()), "--no-reexec", *sys.argv[1:]],
        check=False,
    )
    raise SystemExit(completed.returncode)


def add_torch_dll_directory() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    try:
        import torch

        lib_path = Path(torch.__file__).resolve().parent / "lib"
        if lib_path.exists():
            os.add_dll_directory(str(lib_path))
    except Exception as exc:
        print(f"[Warning] Could not add PyTorch DLL directory: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract full-program timeline audio once, separate vocals from that local FLAC "
            "(avoids re-reading NAS/source media), then transcribe with Faster-Whisper-XXL."
        ),
    )
    parser.add_argument("inputs", nargs="*", help="Input audio/video file paths.")
    parser.add_argument(
        "--input-list",
        type=Path,
        action="append",
        default=[],
        help="Text file containing one input path per line. Can be used multiple times.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root() / "live",
        help="Root directory for generated live archives. Default: ./live",
    )
    parser.add_argument("--model-filename", default=MODEL_FILENAME, help="audio-separator model filename.")
    parser.add_argument(
        "--separator-model-dir",
        type=Path,
        default=project_root() / "audio_separator" / "models",
        help="Persistent audio-separator model cache directory.",
    )
    parser.add_argument("--whisper-exe", type=Path, default=WHISPER_EXE, help="Path to faster-whisper-xxl.exe.")
    parser.add_argument("--whisper-model-dir", type=Path, default=WHISPER_MODEL_DIR, help="Whisper model directory.")
    parser.add_argument(
        "--asr-batch-size",
        type=int,
        default=8,
        help="--asr-only: clips per whisper process (model loads once per batch, bottleneck report P1-6). "
        "1 disables batching; failed clips retry individually. --jobs parallelizes whole batches.",
    )
    parser.add_argument(
        "--whisper-model",
        default=WHISPER_MODEL,
        help="Faster-Whisper model name (e.g. large-v2, medium, small). "
        "Short 20-30s sample clips can use a smaller model for a large wall-clock win (bottleneck report P1-5); "
        "keep large-v2 for full-show source ASR.",
    )
    parser.add_argument(
        "--whisper-language",
        default="ja",
        help="Faster-Whisper language code (default: ja; pass 'auto' or empty string to enable multilingual auto-detect).",
    )
    parser.add_argument("--skip-separation", action="store_true", help="Require an existing vocal FLAC and skip separation.")
    parser.add_argument("--skip-asr", action="store_true", help="Skip ASR after separation and timeline-audio handling.")
    parser.add_argument("--asr-only", action="store_true", help="Transcribe each input audio directly without separation or timeline extraction.")
    parser.add_argument(
        "--asr-output-dir",
        type=Path,
        help="Output directory for --asr-only SRT files. Defaults beside each input.",
    )
    parser.add_argument(
        "--skip-timeline-audio",
        action="store_true",
        help=(
            "Skip creation/validation of the full-program timeline FLAC/JSON/log evidence trio. "
            "Separation then reads the original input again (slower on NAS)."
        ),
    )
    parser.add_argument("--force-separation", action="store_true", help="Regenerate vocal FLAC even when it already exists.")
    parser.add_argument("--force-asr", action="store_true", help="Regenerate SRT even when it already exists.")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Parallel workers for multi-input batches (especially --asr-only sample transcription). "
        "Default 1 (serial). For large-v2 on ~16GB VRAM (4070 Ti class): prefer 3, fall back to 2 on OOM, "
        "avoid 4+ unless the GPU is otherwise idle. prepare_alignment_work --sample-asr-jobs passes this through.",
    )
    parser.add_argument("--check-env", action="store_true", help="Print Python/CUDA/ONNX/Whisper environment checks and exit.")
    parser.add_argument("--self-check", action="store_true", help="Run fast path/evidence safety checks and exit.")
    parser.add_argument("--log-commands", action="store_true", help="Print subprocess commands before running them.")
    parser.add_argument("--no-reexec", action="store_true", help="Do not re-run under audio_separator/.venv Python.")
    return parser


def collect_inputs(cli_inputs: list[str], input_lists: list[Path]) -> list[str]:
    inputs = list(cli_inputs)
    for list_path in input_lists:
        if not list_path.exists():
            raise FileNotFoundError(f"Input list not found: {list_path}")
        for line in list_path.read_text(encoding="utf-8-sig").splitlines():
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            inputs.append(value.strip("\"'"))
    return inputs


def check_environment(whisper_exe: Path) -> int:
    print(f"[Env] python={sys.executable}")
    status = 0

    try:
        import torch

        print(f"[Env] torch={torch.__version__}")
        print(f"[Env] torch_cuda_available={torch.cuda.is_available()}")
        print(f"[Env] torch_cuda_version={torch.version.cuda}")
        if not torch.cuda.is_available():
            status = 1
    except Exception as exc:
        print(f"[Env][Error] torch import failed: {exc}")
        status = 1

    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        print(f"[Env] onnxruntime={ort.__version__}")
        print(f"[Env] onnxruntime_providers={providers}")
        if "CUDAExecutionProvider" not in providers:
            status = 1
    except Exception as exc:
        print(f"[Env][Error] onnxruntime import failed: {exc}")
        status = 1

    print(f"[Env] whisper_exe={whisper_exe}")
    print(f"[Env] whisper_exe_exists={whisper_exe.exists()}")
    if not whisper_exe.exists():
        status = 1

    return status


def safe_archive_name(name: str) -> str:
    cleaned = "".join("_" if char in WINDOWS_INVALID_NAME_CHARS or ord(char) < 32 else char for char in name)
    cleaned = cleaned.rstrip(" .")
    return cleaned or "untitled"


def live_dir_for_input(input_path: Path, output_root: Path) -> Path:
    base_name = safe_archive_name(input_path.stem)
    try:
        relative = input_path.relative_to(output_root)
    except ValueError:
        return output_root / base_name
    return output_root / relative.parts[0] if len(relative.parts) > 1 else output_root / base_name


def output_paths(input_path: Path, output_root: Path, model_filename: str) -> dict[str, Path]:
    base_name = safe_archive_name(input_path.stem)
    model_stem = Path(model_filename).stem
    live_dir = live_dir_for_input(input_path, output_root)
    audio_dir = live_dir / "音频"
    return {
        "base_name": Path(base_name),
        "live_dir": live_dir,
        "audio_dir": audio_dir,
        "vocals": audio_dir / f"{base_name}_({VOCAL_STEM})_{model_stem}.flac",
        "final_srt": live_dir / f"{base_name}.srt",
        "raw_srt": live_dir / f"{base_name}_({VOCAL_STEM})_{model_stem}.srt",
        "timeline_flac": audio_dir / f"{base_name}.audio.timeline.flac",
        "timeline_json": audio_dir / f"{base_name}.audio.timeline.json",
        "timeline_log": audio_dir / f"{base_name}.audio.timeline.ffmpeg.log",
    }


def run_command(command: list[str], log_commands: bool) -> bool:
    if log_commands:
        print(f"[Command] {subprocess.list2cmdline(command)}")
    try:
        subprocess.run(command, check=True)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"[Error] Command failed with exit code {exc.returncode}")
        return False


def run_command_for_return_code(command: list[str], log_commands: bool) -> int:
    if log_commands:
        print(f"[Command] {subprocess.list2cmdline(command)}")
    return subprocess.run(command, check=False).returncode


def powershell_executable() -> str | None:
    return shutil.which("powershell") or shutil.which("pwsh")


def validate_timeline_evidence(paths: dict[str, Path], input_path: Path) -> tuple[bool, str]:
    required = (paths["timeline_flac"], paths["timeline_json"], paths["timeline_log"])
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        return False, f"missing or empty: {', '.join(missing)}"

    try:
        record = json.loads(paths["timeline_json"].read_text(encoding="utf-8-sig"))
        source_matches = same_file(Path(record["source"]), input_path)
        output_matches = same_file(Path(record["output_flac"]), paths["timeline_flac"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return False, f"invalid timeline JSON: {exc}"

    if record.get("mode") != "full" or record.get("status") not in {"ok", "warning"}:
        return False, f"unexpected mode/status: {record.get('mode')}/{record.get('status')}"
    if not source_matches or not output_matches:
        return False, "timeline JSON paths do not match this input/output"
    return True, "ok"


def ensure_timeline_audio(input_path: Path, paths: dict[str, Path], log_commands: bool) -> bool:
    valid, reason = validate_timeline_evidence(paths, input_path)
    if valid:
        print(f"[Timeline] Existing evidence found: {paths['timeline_json']}")
        return True
    if any(path.exists() for path in (paths["timeline_flac"], paths["timeline_json"], paths["timeline_log"])):
        print(f"[Timeline][Error] Existing evidence is incomplete or stale ({reason}).")
        print("[Timeline][Error] Move the trio to asr-analysis/audio/quarantine or remove it before regenerating.")
        return False

    py_extractor = project_root() / ".agents" / "skills" / "live-audio-processing" / "scripts" / "extract_audio_flac.py"
    ps_extractor = project_root() / ".agents" / "skills" / "live-audio-processing" / "scripts" / "extract_audio_flac.ps1"

    print("[Timeline] Extracting timestamp-preserving full audio evidence")
    paths["audio_dir"].mkdir(parents=True, exist_ok=True)
    if py_extractor.is_file():
        command = [
            sys.executable,
            str(py_extractor),
            str(input_path),
            "--output-dir",
            str(paths["audio_dir"]),
        ]
    else:
        shell = powershell_executable()
        if not shell:
            print("[Timeline][Error] Neither extract_audio_flac.py nor powershell/pwsh was found.")
            return False
        if not ps_extractor.is_file():
            print(f"[Timeline][Error] Audio extraction script not found: {ps_extractor}")
            return False
        command = [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_extractor),
            str(input_path),
            "-OutputDir",
            str(paths["audio_dir"]),
        ]
    if not run_command(command, log_commands):
        print("[Timeline][Error] Timeline extraction failed.")
        return False

    valid, reason = validate_timeline_evidence(paths, input_path)
    if not valid:
        print(f"[Timeline][Error] Extraction completed without valid evidence: {reason}")
        return False
    print(f"[Timeline] Done: {paths['timeline_json']}")
    return True


def next_srt_backup_path(srt: Path) -> Path:
    candidate = srt.with_name(f"{srt.stem}.before-force-asr{srt.suffix}")
    index = 2
    while candidate.exists():
        candidate = srt.with_name(f"{srt.stem}.before-force-asr.{index}{srt.suffix}")
        index += 1
    return candidate


def separator_output_path(source_audio: Path, output_dir: Path, model_filename: str) -> Path:
    """audio-separator names stems from the *input* file stem."""
    model_stem = Path(model_filename).stem
    return output_dir / f"{source_audio.stem}_({VOCAL_STEM})_{model_stem}.flac"


def run_separation(
    source_audio: Path,
    paths: dict[str, Path],
    model_filename: str,
    model_dir: Path,
    log_commands: bool,
) -> bool:
    runner = project_root() / "audio_separator" / "run_separator.py"
    if not runner.exists():
        print(f"[Error] audio-separator runner not found: {runner}")
        return False
    if not source_audio.is_file():
        print(f"[Error] Separation source not found: {source_audio}")
        return False

    paths["audio_dir"].mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(runner),
        str(source_audio),
        "--model_filename",
        model_filename,
        "--model_file_dir",
        str(model_dir),
        "--single_stem",
        VOCAL_STEM,
        "--output_dir",
        str(paths["audio_dir"]),
    ]
    if not run_command(command, log_commands):
        return False

    produced = separator_output_path(source_audio, paths["audio_dir"], model_filename)
    target = paths["vocals"]
    if produced.is_file():
        if not same_file(produced, target):
            if target.exists():
                target.unlink()
            produced.replace(target)
            print(f"[Separation] Normalized vocal name: {target.name}")
        return target.is_file()

    # Input stem already matched archive base name (e.g. separated from original media).
    if target.is_file():
        return True

    print(f"[Error] Expected vocal FLAC not found after separation: {produced} or {target}")
    return False


def whisper_asr_flags(
    whisper_model: str,
    whisper_model_dir: Path,
    output_dir: Path,
    whisper_language: str = "ja",
) -> list[str]:
    flags = [
        "--model",
        whisper_model or WHISPER_MODEL,
        "--model_dir",
        str(whisper_model_dir),
        "--device",
        "cuda",
        "--vad_filter",
        "True",
        "--word_timestamps",
        "True",
        "--condition_on_previous_text",
        "False",
        "--no_speech_threshold",
        "0.60",
        "--initial_prompt",
        "None",
        "--reprompt",
        "False",
        "--temperature",
        "0",
        "--beam_size",
        "5",
        "--output_format",
        "srt",
    ]
    lang = (whisper_language or "").strip()
    if lang and lang.lower() != "auto":
        flags.extend(["--language", lang])
    flags.extend(["--output_dir", str(output_dir)])
    return flags


def run_asr_batch(
    pairs: list[tuple[Path, Path]],
    whisper_exe: Path,
    whisper_model_dir: Path,
    log_commands: bool,
    whisper_model: str = WHISPER_MODEL,
    whisper_language: str = "ja",
) -> dict[Path, bool]:
    """Transcribe many clips in ONE Faster-Whisper process so the model loads once.

    Returns per-input success; callers retry failed inputs with run_asr to keep
    the per-file crash-recovery path (bottleneck report P1-6).
    """
    results: dict[Path, bool] = {audio: False for audio, _ in pairs}
    if not pairs:
        return results
    if not whisper_exe.exists():
        print(f"[Error] Whisper executable not found: {whisper_exe}")
        return results
    with tempfile.TemporaryDirectory(prefix="asr-batch-") as temp_dir:
        temp_root = Path(temp_dir)
        temp_out = temp_root / "out"
        temp_out.mkdir(parents=True, exist_ok=True)
        staged: list[tuple[Path, Path, Path]] = []
        for index, (audio_path, output_srt) in enumerate(pairs):
            if not audio_path.exists():
                print(f"[Error] ASR audio not found: {audio_path}")
                continue
            temp_audio = temp_root / f"in{index:03d}{audio_path.suffix.lower() or '.flac'}"
            shutil.copy2(audio_path, temp_audio)
            staged.append((audio_path, temp_audio, output_srt))
        if not staged:
            return results
        command = [
            str(whisper_exe),
            *[str(temp_audio) for _, temp_audio, _ in staged],
            *whisper_asr_flags(whisper_model, whisper_model_dir, temp_out, whisper_language),
        ]
        return_code = run_command_for_return_code(command, log_commands)
        if return_code != 0:
            print(f"[Warning] Batch ASR exit code {return_code}; collecting whatever SRT output exists.")
        for audio_path, temp_audio, output_srt in staged:
            candidates = [
                path
                for path in temp_out.rglob(f"{temp_audio.stem}*.srt")
                if path.is_file() and path.stat().st_size > 0
            ]
            if not candidates:
                continue
            candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
            output_srt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidates[0], output_srt)
            results[audio_path] = True
    return results


def _format_srt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms_rem = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms_rem:03d}"


def _run_asr_python_faster_whisper(
    audio_path: Path,
    output_srt: Path,
    whisper_model: str,
    whisper_language: str,
) -> bool:
    """跨平台回退：当系统无 faster-whisper-xxl 可执行文件时，自动尝试使用 Python faster-whisper 库转录。"""
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return False

    device = "cpu"
    compute_type = "int8"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
    except Exception:
        pass

    print(f"[ASR][Python faster-whisper] model={whisper_model} device={device} compute={compute_type}", flush=True)
    model = WhisperModel(whisper_model or WHISPER_MODEL, device=device, compute_type=compute_type)
    lang = (whisper_language or "").strip()
    lang_arg = None if (not lang or lang.lower() == "auto") else lang
    segments, _ = model.transcribe(
        str(audio_path),
        language=lang_arg,
        vad_filter=True,
        beam_size=5,
        temperature=0.0,
        condition_on_previous_text=False,
    )
    lines: list[str] = []
    idx = 0
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt:
            continue
        idx += 1
        lines.append(f"{idx}\n{_format_srt_ts(seg.start)} --> {_format_srt_ts(seg.end)}\n{txt}\n")
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    output_srt.write_text("\n".join(lines), encoding="utf-8")
    return True


def run_asr(
    audio_path: Path,
    output_srt: Path,
    whisper_exe: Path,
    whisper_model_dir: Path,
    log_commands: bool,
    whisper_model: str = WHISPER_MODEL,
    whisper_language: str = "ja",
) -> bool:
    if not audio_path.exists():
        print(f"[Error] ASR audio not found: {audio_path}")
        return False
    if not whisper_exe.exists():
        if _run_asr_python_faster_whisper(audio_path, output_srt, whisper_model, whisper_language):
            return True
        print(
            f"[Error] Whisper executable not found ({whisper_exe}) and Python package 'faster-whisper' is not installed.\n"
            "  Tip: On macOS/Linux install 'pip install faster-whisper', or pass '--skip-local-fallback' to gemini_hybrid_asr.py."
        )
        return False

    output_srt.parent.mkdir(parents=True, exist_ok=True)
    # Faster-Whisper-XXL and Windows temp dirs under project paths with spaces /
    # brackets (e.g. "tuki. - NIPPON ... [2026.06.24]") can truncate or mis-parse
    # argv. Always stage I/O under a short ASCII system temp path.
    with tempfile.TemporaryDirectory(prefix="asr-sample-") as temp_dir:
        temp_root = Path(temp_dir)
        temp_audio = temp_root / f"input{audio_path.suffix.lower() or '.flac'}"
        temp_out = temp_root / "out"
        temp_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(audio_path, temp_audio)
        fresh_srt = temp_out / f"{temp_audio.stem}.srt"
        command = [
            str(whisper_exe),
            str(temp_audio),
            *whisper_asr_flags(whisper_model, whisper_model_dir, temp_out, whisper_language),
        ]

        return_code = run_command_for_return_code(command, log_commands)

        def _pick_srt() -> Path | None:
            preferred = temp_out / f"{temp_audio.stem}.srt"
            if preferred.is_file() and preferred.stat().st_size > 0:
                return preferred
            # Faster-Whisper-XXL may crash after writing (exit 3221226505) or use
            # a nested/alternate stem; accept any non-empty SRT under temp_out.
            candidates = [
                path
                for path in temp_out.rglob("*.srt")
                if path.is_file() and path.stat().st_size > 0
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
            return candidates[0]

        chosen = _pick_srt()
        if chosen is None and return_code != 0:
            # Brief settle for crash-after-write races on Windows/CUDA.
            import time

            time.sleep(0.35)
            chosen = _pick_srt()
        if chosen is None:
            if return_code != 0:
                print(f"[Error] ASR command failed with exit code {return_code}")
            listing = ", ".join(str(path.relative_to(temp_out)) for path in temp_out.rglob("*") if path.is_file()) or "(empty)"
            print(f"[Error] ASR finished but no fresh non-empty SRT was produced; temp_out files: {listing}")
            return False
        shutil.copy2(chosen, output_srt)

    if return_code != 0:
        print(f"[Warning] ASR command returned exit code {return_code}, but expected SRT output exists.")

    return True


def process_asr_only(input_path: Path, args: argparse.Namespace) -> bool:
    output_dir = args.asr_output_dir.resolve() if args.asr_output_dir else input_path.parent
    output_srt = output_dir / input_path.with_suffix(".srt").name
    if output_srt.exists() and not args.force_asr:
        print(f"[ASR] Existing output found: {output_srt}")
        return True
    if args.force_asr and output_srt.exists():
        backup = next_srt_backup_path(output_srt)
        try:
            shutil.copy2(output_srt, backup)
        except OSError as exc:
            print(f"[ASR][Error] Could not protect existing SRT before --force-asr: {exc}")
            return False
        print(f"[ASR] Existing SRT preserved: {backup}")
    print(f"[ASR] Direct sample transcription: {input_path}")
    if not run_asr(
        input_path,
        output_srt,
        args.whisper_exe,
        args.whisper_model_dir,
        args.log_commands,
        args.whisper_model,
        getattr(args, "whisper_language", "ja"),
    ):
        return False
    print(f"[Done] {output_srt}")
    return True


def asr_only_output_srt(input_path: Path, args: argparse.Namespace) -> Path:
    output_dir = args.asr_output_dir.resolve() if args.asr_output_dir else input_path.parent
    return output_dir / input_path.with_suffix(".srt").name


def process_asr_only_batched(inputs: list[str], args: argparse.Namespace) -> list[bool]:
    """--asr-only with --asr-batch-size>1: N clips per whisper process, model loads once per batch.

    Skip/backup semantics match process_asr_only; failed clips fall back to the
    per-file run_asr crash-recovery path. --jobs parallelizes whole batches.
    """
    batch_size = max(1, int(args.asr_batch_size or 1))
    results = [False] * len(inputs)
    todo: list[tuple[int, Path, Path]] = []
    for index, input_value in enumerate(inputs):
        input_path = Path(input_value.strip("\"'")).expanduser()
        if not input_path.exists():
            print(f"[Error] Input file not found: {input_path}")
            continue
        input_path = input_path.resolve()
        output_srt = asr_only_output_srt(input_path, args)
        if output_srt.exists() and not args.force_asr:
            print(f"[ASR] Existing output found: {output_srt}")
            results[index] = True
            continue
        if args.force_asr and output_srt.exists():
            backup = next_srt_backup_path(output_srt)
            try:
                shutil.copy2(output_srt, backup)
            except OSError as exc:
                print(f"[ASR][Error] Could not protect existing SRT before --force-asr: {exc}")
                continue
            print(f"[ASR] Existing SRT preserved: {backup}")
        todo.append((index, input_path, output_srt))

    batches = [todo[offset : offset + batch_size] for offset in range(0, len(todo), batch_size)]

    def run_batch(batch: list[tuple[int, Path, Path]]) -> dict[Path, bool]:
        pairs = [(audio, srt) for _, audio, srt in batch]
        print(f"[ASR][Batch] Transcribing {len(pairs)} clip(s) in one whisper process", flush=True)
        return run_asr_batch(
            pairs,
            args.whisper_exe,
            args.whisper_model_dir,
            args.log_commands,
            args.whisper_model,
            getattr(args, "whisper_language", "ja"),
        )

    jobs = max(1, int(args.jobs or 1))
    batch_results: list[dict[Path, bool]] = [dict() for _ in batches]
    if jobs == 1 or len(batches) == 1:
        batch_results = [run_batch(batch) for batch in batches]
    else:
        print(f"[Batch] Parallel batch workers: {jobs} for {len(batches)} batch(es)", flush=True)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            future_map = {pool.submit(run_batch, batch): position for position, batch in enumerate(batches)}
            for future in as_completed(future_map):
                position = future_map[future]
                try:
                    batch_results[position] = future.result()
                except Exception as exc:
                    print(f"[Error] Batch worker failed: {exc}", flush=True)
                    batch_results[position] = {}

    for batch, batch_result in zip(batches, batch_results):
        for index, audio_path, output_srt in batch:
            ok = batch_result.get(audio_path, False)
            if not ok:
                print(f"[ASR][Batch] Falling back to single-file retry: {audio_path.name}")
                ok = run_asr(audio_path, output_srt, args.whisper_exe, args.whisper_model_dir, args.log_commands, args.whisper_model)
            results[index] = ok
            if ok:
                print(f"[Done] {output_srt}")
    return results


def process_file(input_value: str, args: argparse.Namespace) -> bool:
    input_path = Path(input_value.strip("\"'")).expanduser()
    if not input_path.exists():
        print(f"[Error] Input file not found: {input_path}")
        return False

    input_path = input_path.resolve()
    if args.asr_only:
        return process_asr_only(input_path, args)
    paths = output_paths(input_path, args.output_root.resolve(), args.model_filename)
    base_name = safe_archive_name(input_path.stem)

    print("=" * 60)
    print(f"[Task] {base_name}")
    print(f"[Input] {input_path}")
    print(f"[Output] {paths['live_dir']}")

    # Timeline first: one read of source/NAS media, then local separation + ASR.
    if args.skip_timeline_audio:
        print("[Timeline] Skipped by --skip-timeline-audio; no source-timeline evidence was verified.")
        separation_source = input_path
    else:
        if not ensure_timeline_audio(input_path, paths, args.log_commands):
            return False
        separation_source = paths["timeline_flac"]

    if args.skip_separation:
        print("[Separation] Skipped by --skip-separation")
        if not paths["vocals"].is_file():
            print(f"[Separation][Error] --skip-separation requires: {paths['vocals']}")
            return False
    elif paths["vocals"].exists() and not args.force_separation:
        print(f"[Separation] Existing vocal FLAC found: {paths['vocals']}")
    else:
        if args.skip_timeline_audio:
            print("[Separation] Running audio-separator on original input (timeline skipped)")
        else:
            print(f"[Separation] Running audio-separator on local timeline (single source read): {separation_source}")
        if not run_separation(
            separation_source,
            paths,
            args.model_filename,
            args.separator_model_dir.resolve(),
            args.log_commands,
        ):
            print("[Separation] Failed")
            return False
        print(f"[Separation] Done: {paths['vocals']}")

    if args.skip_asr:
        print("[ASR] Skipped by --skip-asr")
        return True

    if paths["final_srt"].exists() and not args.force_asr:
        print(f"[ASR] Existing output found: {paths['final_srt']}")
        return True

    if args.force_asr and paths["final_srt"].exists():
        backup = next_srt_backup_path(paths["final_srt"])
        try:
            shutil.copy2(paths["final_srt"], backup)
        except OSError as exc:
            print(f"[ASR][Error] Could not protect existing SRT before --force-asr: {exc}")
            return False
        print(f"[ASR] Existing SRT preserved: {backup}")

    print("[ASR] Running Faster-Whisper-XXL")
    if not run_asr(
        paths["vocals"],
        paths["final_srt"],
        args.whisper_exe,
        args.whisper_model_dir,
        args.log_commands,
        args.whisper_model,
        getattr(args, "whisper_language", "ja"),
    ):
        print("[ASR] Failed")
        return False

    print(f"[Done] {paths['final_srt']}")
    return True


def self_check() -> int:
    """委托运行独立单元测试并校验跨平台 FLAC 提取脚本。"""
    import unittest

    tests_dir = project_root() / "tests"
    suite = unittest.defaultTestLoader.discover(start_dir=str(tests_dir), pattern="test_auto_separate_and_asr.py")
    if suite.countTestCases() == 0:
        print(f"[SelfCheck][Error] No unit tests found in {tests_dir}.")
        return 1
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        return 1

    py_extractor = project_root() / ".agents" / "skills" / "live-audio-processing" / "scripts" / "extract_audio_flac.py"
    if not py_extractor.is_file() or subprocess.run(
        [sys.executable, str(py_extractor), "--self-check"],
        stdin=subprocess.DEVNULL,
        check=False,
    ).returncode != 0:
        print("[SelfCheck][Error] live-audio-processing cross-platform self-check failed.")
        return 1
    print("[SelfCheck] ok")
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.self_check:
        return self_check()

    maybe_reexec_with_project_python(args.no_reexec)
    add_torch_dll_directory()

    if args.check_env:
        return check_environment(args.whisper_exe)

    try:
        inputs = collect_inputs(args.inputs, args.input_list)
    except FileNotFoundError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2

    if not inputs:
        parser.print_help(sys.stderr)
        print("\n[Error] Provide at least one input file path or --input-list file.", file=sys.stderr)
        return 2

    jobs = max(1, int(args.jobs or 1))
    if args.asr_only and max(1, int(args.asr_batch_size or 1)) > 1 and len(inputs) > 1:
        results = process_asr_only_batched(inputs, args)
    elif jobs == 1 or len(inputs) == 1:
        results = [process_file(input_value, args) for input_value in inputs]
    else:
        print(f"[Batch] Parallel workers: {jobs} for {len(inputs)} input(s)", flush=True)
        results = [False] * len(inputs)
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            future_map = {
                pool.submit(process_file, input_value, args): index
                for index, input_value in enumerate(inputs)
            }
            finished = 0
            for future in as_completed(future_map):
                index = future_map[future]
                try:
                    results[index] = bool(future.result())
                except Exception as exc:
                    print(f"[Error] Worker failed for input[{index}]: {exc}", flush=True)
                    results[index] = False
                finished += 1
                print(f"[Batch] progress {finished}/{len(inputs)}", flush=True)

    if all(results):
        print("=" * 60)
        print("[Batch] All tasks completed successfully.")
        return 0

    print("=" * 60)
    print(f"[Batch] One or more tasks failed ({sum(1 for ok in results if not ok)}/{len(results)}).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
