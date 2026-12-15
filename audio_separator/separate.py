import argparse
import os
from pathlib import Path
import subprocess
import sys


MODEL_FILENAME = "Kim_Vocal_2.onnx"
VOCAL_STEM = "Vocals"
WINDOWS_INVALID_NAME_CHARS = '<>:"/\\|?*'


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def preferred_python() -> Path:
    venv_dir = Path(__file__).resolve().parent / ".venv"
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

    print(f"[Info] Re-running with audio_separator venv Python: {venv_python}", flush=True)
    os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])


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
    parser = argparse.ArgumentParser(description="Extract vocal FLAC files with audio-separator.")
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
        help="Root directory for generated live archives. Default: ../live",
    )
    parser.add_argument("--model-filename", default=MODEL_FILENAME, help="audio-separator model filename.")
    parser.add_argument(
        "--separator-model-dir",
        type=Path,
        default=project_root() / "audio_separator" / "models",
        help="Persistent audio-separator model cache directory.",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate output even when the vocal FLAC already exists.")
    parser.add_argument("--check-env", action="store_true", help="Print Python/CUDA/ONNX environment checks and exit.")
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


def check_environment() -> int:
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

    return status


def safe_archive_name(name: str) -> str:
    cleaned = "".join("_" if char in WINDOWS_INVALID_NAME_CHARS or ord(char) < 32 else char for char in name)
    cleaned = cleaned.rstrip(" .")
    return cleaned or "untitled"


def output_paths(input_path: Path, output_root: Path, model_filename: str) -> dict[str, Path]:
    base_name = safe_archive_name(input_path.stem)
    model_stem = Path(model_filename).stem
    live_dir = output_root / base_name
    audio_dir = live_dir / "音频"
    return {
        "live_dir": live_dir,
        "audio_dir": audio_dir,
        "vocals": audio_dir / f"{base_name}_({VOCAL_STEM})_{model_stem}.flac",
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


def process_file(input_value: str, args: argparse.Namespace) -> bool:
    input_path = Path(input_value.strip("\"'")).expanduser()
    if not input_path.exists():
        print(f"[Error] Input file not found: {input_path}")
        return False

    input_path = input_path.resolve()
    paths = output_paths(input_path, args.output_root.resolve(), args.model_filename)

    print("=" * 54)
    print(f"[Input] {input_path}")
    print(f"[Output] {paths['audio_dir']}")

    if paths["vocals"].exists() and not args.force:
        print(f"[Skip] Vocal FLAC already exists: {paths['vocals']}")
        return True

    runner = Path(__file__).resolve().parent / "run_separator.py"
    if not runner.exists():
        print(f"[Error] audio-separator runner not found: {runner}")
        return False

    paths["audio_dir"].mkdir(parents=True, exist_ok=True)
    args.separator_model_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(runner),
        str(input_path),
        "--model_filename",
        args.model_filename,
        "--model_file_dir",
        str(args.separator_model_dir.resolve()),
        "--single_stem",
        VOCAL_STEM,
        "--output_dir",
        str(paths["audio_dir"]),
    ]
    if not run_command(command, args.log_commands):
        return False

    if not paths["vocals"].exists():
        print(f"[Error] Expected vocal FLAC not found: {paths['vocals']}")
        return False

    print(f"[Done] {paths['vocals']}")
    return True


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    maybe_reexec_with_project_python(args.no_reexec)
    add_torch_dll_directory()

    if args.check_env:
        return check_environment()

    try:
        inputs = collect_inputs(args.inputs, args.input_list)
    except FileNotFoundError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 2

    if not inputs:
        parser.print_help(sys.stderr)
        print("\n[Error] Provide at least one input file path or --input-list file.", file=sys.stderr)
        return 2

    results = [process_file(input_value, args) for input_value in inputs]
    if all(results):
        print("=" * 54)
        print("[Batch] All separation tasks completed successfully.")
        return 0

    print("=" * 54)
    print("[Batch] One or more separation tasks failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
