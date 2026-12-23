---
name: auto-separate-asr
description: 用户告诉 Agent 需要提取人声并进行 ASR 转录的视频/音频路径时，Agent 自动调用统合脚本进行人声抽离+转录。
---

# 目标

当用户提出“帮我分离并转录某个文件”或类似需求时，将用户提供的一个或多个音视频路径传给工作区根目录的 `auto_separate_and_asr.py`，执行完整的“人声分离 + Faster-Whisper-XXL ASR”流程。

# Agent 调用方式

1. 提取并验证用户给出的文件路径。
   - 优先使用绝对路径。
   - 路径包含空格、括号、日文或中文时，命令里必须用引号包裹。
   - 不要修改任何脚本里的批处理列表；本工作流只通过命令行参数传入文件。

2. 首次环境检查（仅在首次于当前机器运行或排查环境异常时执行；若仓库根目录 `.env-check.json` 中 `gpu_ctc_ready=true` 或本机已验证通过，后续会话可直接跳过）。
   - 推荐命令：
     ```bash
     # macOS / Linux
     ./audio_separator/.venv/bin/python auto_separate_and_asr.py --check-env
     # Windows
     .\audio_separator\.venv\Scripts\python.exe .\auto_separate_and_asr.py --check-env
     ```
   - CUDA 环境需确认 `torch_cuda_available=True` 与 `CUDAExecutionProvider`；macOS Apple Silicon 环境可走 CoreML / MPS / CPU。
   - `audio_separator/run_separator.py` 会自动探测系统 `PATH`、macOS Homebrew（`/opt/homebrew/bin`）及 Windows `VIDEOCAPTIONER_DIR` 中的 `ffmpeg`。
   - audio-separator 模型默认缓存到 `audio_separator/models`，避免重复下载 `Kim_Vocal_2.onnx`。

3. 启动工作流。
   - 推荐命令：
     ```bash
     python auto_separate_and_asr.py "/path/to/media1.mkv" "/path/to/media2.mkv"
     ```
   - 大批量文件推荐先写路径清单，再用 `--input-list`：
     ```bash
     python auto_separate_and_asr.py --input-list "./batch-inputs.txt"
     ```
   - 路径清单格式为 UTF-8 文本，一行一个文件路径；空行和 `#` 开头的注释行会被忽略。
   - 直接用系统 `python` 启动时，若检测到 `audio_separator/.venv` 存在，脚本会自动跨平台重新拉起项目 venv Python 执行。
   - ASR 后端自动适配：Windows 优先调用 `Faster-Whisper-XXL`（或 `WHISPER_EXE`），macOS / Linux 无可执行文件时自动回退至 Python `faster-whisper` 库。
   - 长任务应放入后台或使用异步命令能力，不要阻塞等待整场 live 分离和转录完成。

4. 向用户汇报。
   - 告知任务已启动，以及使用的输入文件路径。
   - 告知产物目录：默认是 `live/<输入文件名>/音频/<输入文件名>_(Vocals)_Kim_Vocal_2.flac`、`live/<输入文件名>/<输入文件名>.srt`；以及同目录的 `<输入文件名>.audio.timeline.flac/.json/.ffmpeg.log`（完整源时间轴证据）。**默认顺序是先 timeline、再从本地 timeline 分离人声、再 ASR**，源媒体（含 NAS）只读一次。如果输入文件已经位于 `live/<livename>/...` 下，则复用该项目目录。
   - 输出文件名会自动做 Windows 安全化处理：去掉末尾空格/点，并替换路径非法字符。
   - 如果命令失败但 `live/<输入文件名>/` 下已经生成带 `_(Vocals)_Kim_Vocal_2` 后缀的 `.srt`，优先确认产物完整性；当前脚本会自动整理文件名，旧日志中可能仍出现 Faster-Whisper 非零退出但产物可用的情况。
   - 如果命令立即失败且没有产物，报告退出码和关键错误行。

# 可用参数

- `--check-env`：只检查 Python、torch CUDA、ONNX Runtime provider、Whisper exe 是否可用。
- `--input-list <txt>`：从文本清单读取批量输入路径，一行一个；可重复传入多个清单。
- `--separator-model-dir <dir>`：指定 audio-separator 持久模型缓存目录，默认 `audio_separator\models`。
- `--skip-separation`：跳过人声分离，要求目标 vocal FLAC 已存在。
- `--skip-asr`：不跑 ASR；默认仍会补齐 timeline audio，若只要人声分离需同时传 `--skip-timeline-audio`。
- `--skip-timeline-audio`：明确跳过源时间轴 FLAC/JSON/log 的生成和验证；分离会改回直接读原始输入（NAS 上更慢）。输出会提示本次没有验证时间轴证据。
- `--asr-only`：跳过人声分离与 timeline 提取，直接转录输入音频（常用于短 sample 二次 ASR）。
- `--asr-output-dir <dir>`：配合 `--asr-only` 指定输出 SRT 目录（默认与输入同目录）。
- `--whisper-model <name>`：指定 Faster-Whisper 模型名（默认 `large-v2`；20–30s 短 sample 可按需降级为 `medium`/`small` 提速，整场源 ASR 保持 `large-v2`）。
- `--asr-batch-size <N>`：`--asr-only` 模式下单次 Whisper 进程合并转录的 clip 数量（默认 `8`，模型每批只加载一次；失败 clip 自动单文件重试）。
- `--jobs <N>`：多输入并行 worker 数（默认 `1`；16GB 显存 + `large-v2` 推荐 `2–3`，OOM 时降为 `2`）。
- `--force-separation`：即使 vocal FLAC 已存在也重新分离。
- `--force-asr`：即使 SRT 已存在也重新转录；运行前复制为 `.before-force-asr[.N].srt`，新 SRT 未成功生成时保留原文件。
- `--log-commands`：打印将要执行的子命令，便于审计。
- `--self-check`：只运行快速路径、证据和覆盖保护自检，不执行分离、ffmpeg 或 ASR 长任务。

# 规则

- 不要手写 Python 代码处理音视频。
- 不要编辑 `BATCH_FILES` 或类似硬编码列表；这些入口已废弃。
- 不要优先调用 `.bat`；`.bat` 只保留给人工拖拽使用。
- 执行命令的 cwd 必须是 `auto_separate_and_asr.py` 所在的工作区根目录。
- 默认不得跳过 timeline audio；若证据 trio 不完整或 JSON 指向其他源文件，脚本会清晰失败，不会把残缺产物当作成功。
- 默认管线为 **源 → timeline（本地）→ 人声 → ASR**。禁止为省事改回「分离与 timeline 各读一遍 NAS」。

# 与 `gemini-hybrid-live-asr` 主线的分工

- **优先用 `$gemini-hybrid-live-asr`（`gemini_hybrid_asr.py`）**：已配置 `GEMINI_API_KEY` 且已有原混音 timeline FLAC/MKV 时，优先走 5 分钟滑窗原混音 Gemini Transcribe 1 + 两级自动盲区兜底（仅 15%–23% 极端盲区自动回调本脚本跑局部 GPU），可大幅压缩整场 GPU 耗时并获得单字级 `.words.json` 与高精度预对齐底稿。
- **继续用本技能（`auto_separate_and_asr.py`）**：完全离线/无 API Key 环境、需要整场独立 Vocals FLAC 音频档、批量短 sample 二次转录（`--asr-only`），或作为 `gemini_hybrid_asr.py` 二级局部 GPU 盲区兜底的底层执行引擎。
