import os
from pathlib import Path
import sys


def add_runtime_paths():
    extra_dirs: list[Path] = []
    if sys.platform == "win32":
        vc_roots: list[Path] = []
        env_override = os.environ.get("VIDEOCAPTIONER_DIR", "").strip()
        if env_override:
            vc_roots.append(Path(env_override))
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            vc_roots.append(Path(local_app_data) / "VideoCaptioner")
        for root in vc_roots:
            extra_dirs.append(root / "resource" / "bin")
            extra_dirs.append(root / "resource" / "bin" / "Faster-Whisper-XXL")
    else:
        extra_dirs.extend([Path("/opt/homebrew/bin"), Path("/usr/local/bin")])

    ff_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    existing_dirs = []
    for path in extra_dirs:
        text = str(path)
        try:
            has_ffmpeg = (path / ff_name).exists()
        except OSError:
            has_ffmpeg = False
        if has_ffmpeg and text not in existing_dirs:
            existing_dirs.append(text)
    if existing_dirs:
        os.environ["PATH"] = os.pathsep.join([*existing_dirs, os.environ.get("PATH", "")])

# Windows 下将 PyTorch 自带 CUDA/CuDNN 动态库加入 DLL 搜索路径，免去单独安装 CUDA Toolkit
if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    try:
        import torch
        lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.exists(lib_path):
            os.add_dll_directory(lib_path)
    except Exception:
        pass

add_runtime_paths()

from audio_separator.utils.cli import main

if __name__ == '__main__':
    # 为了防止命令行传入的参数不对，直接把 sys.argv 透传过去
    main()
