# Agent 全局工作流、硬性交付门禁与路径约束（全平台通用）

> 本文件是本仓库面向 AI Agent 的**唯一规范真相源**，完整支持 **Windows / macOS / Linux**。
> 本工作流**基于 Gemini 生态**设计，默认推荐使用 **Antigravity（反重力）+ Gemini 4**；若使用其他模型，需确保其支持**原生音频流输入**以完成本地切片直听复核（**GPT 6.3a** 理论上亦支持，但尚未经过实测）。
> 工作区根（`./`）≠ 单场 Live 项目根（`live/<livename>/`）。

| 名称 | 典型路径 | 用途 |
|------|----------|------|
| 工作区根 | 仓库根（`./`） | 工具包 `gemini_live_asr/` / `.agents/skills/` / `lyrics/` / `scratch/` |
| live 项目根 | `live/<livename>/` | 单场演唱会全套正式产物与最终成品字幕 |

---

## 一、首次环境硬检与禁止静默降级（仅首次执行，免每次重检）

本工作流的全部增强能力（**二级局部 `Kim_Vocal_2` 人声分离兜底、三级局部 GPU Whisper 兜底、前置 CTC+RMS 物理起止精校、交付前 `--ctc-audit` 独立物理裁判**）**均为默认启用项，禁止被当作“可选项”静默跳过**。

**首次执行与免重检规则（基于本机 `.env-check.json` 标记，已加入 `.gitignore`）**：
1. **已通过一次即直接跳过**：启动任务前，先查看仓库根目录的 `.env-check.json`；若该文件已存在且 `"all_ready": true`，说明本机全量依赖已校验通过，**直接跳过 `--check-env` 与 `--self-check`**，立即进入下游工作流，**不要在每次新会话重复执行环境检查**。
2. **仅在首次或异常时触发检查**：
   - 仓库根不存在 `.env-check.json`，或其中 `"all_ready"` 不为 `true`（首次在当前机器运行，或上次检查未通过）时，执行一次：
     ```bash
     python gemini_hybrid_asr.py --check-env
     python gemini_hybrid_asr.py --self-check
     ```
     `--check-env` 会自动探测基础依赖与本地 GPU/CTC 环境并刷新 `.env-check.json`，全部通过（`all_ready=true`）后后续所有新会话自动免检。
   - 当用户明确要求重检、刚修改过 `.env` / 虚拟环境 / CUDA / `ffmpeg` 配置，或流水线运行出现环境/依赖类报错时，再重新执行 `--check-env` 刷新标记。
   - 仅当修改了核心引擎代码（`gemini_hybrid_asr.py` / `gemini_live_asr/*.py`）后，再运行 `--self-check` 做回归验证。

首次（或异常重检）需校验以下全部就绪条件（对应 `.env-check.json` 中 `all_ready=true`）：
1. 基础依赖（`base_ready=true`）：`gemini_api_key_set=true`、`pykakasi_installed=true`、`ffmpeg_available=true`、`ffprobe_available=true`；
2. 本地 GPU / CTC 依赖（`gpu_ctc_ready=true`）：`local_gpu_venv_exists=true`、`local_gpu_torch_ok=true`、`local_gpu_torchaudio_ok=true`（可用 CUDA/MPS 加速为佳）。

**强制提示与禁止静默降级规则**：
- 若首次检查或异常重检发现任意依赖缺失、环境配置不足（如 `local_gpu_venv_exists=false`、缺少 `torchaudio`、未启用 CUDA、或 `LOCAL_GPU_PYTHON` 未指向已有虚拟环境），**严禁私自附加 `--skip-ctc-refine` / `--skip-vocal-gemini` / `--skip-local-fallback` 或省略 `--ctc-audit` 静默降级跑完**；
- **必须第一时间向用户明确提示说明**：指出当前缺失的具体环境/配置、对最终精度可能带来的具体影响（如无 CTC 会导致 0.5~1.0s 级起唱吞首字与尾音早切、无局部人声兜底会导致密集编曲段覆盖下降），并给出补装/配置方案（如设置 `LOCAL_GPU_PYTHON`、建立 `audio_separator/.venv` 或安装 `requirements-gpu.txt`）；
- **只有在用户明确确认接受降级方案后**，才允许显式传入 `--skip-*` 参数或省略 `--ctc-audit` 继续执行。

---

## 二、Live 字幕一键全自动默认工作流（任意路径直入）

确认本机 `.env-check.json` 已就绪（`all_ready=true`）或首次环境检查通过后，用户给出**任意本地路径 / 外接硬盘 / NAS 视频或音频路径**（如 `/media/live/concert.mkv`、`~/Movies/concert.mkv` 或 `D:\Concerts\concert.mkv`）要求生成该场演唱会的中日双语字幕时，**默认直接按以下 6 步端到端全自动执行**（无需先暂停询问是否迁移路径，也无需用户手动提取 FLAC）：

1. **自动建档（原视频原地只读）**：
   - 严禁拷贝大体积源视频到工作区；直接在 `live/<livename>/` 创建或复用规范项目目录。
   - 搜索官方 Blu-ray/DVD/演出信息与 Setlist，写入 `live/<livename>/README.md`（记录源视频绝对路径、音轨信息、艺人/场次/日期/Setlist）。
2. **自动准备双语歌词**：
   - 使用 `$download-live-lyrics` 或核验本地 `live/<livename>/歌词/`，确保按 Setlist 编号（`01. 曲名.lrc` 等）的官方双语 LRC 完整落盘。
3. **自动运行 Gemini Hybrid 混合底座（`$gemini-hybrid-live-asr`）**：
   - 先用 `ffprobe` 探测源视频音轨（多音轨时优先选立体声原混音轨，传 `--audio-stream`）；若演出含大量纯英文或英日混唱，开启多语种无缝切换：
     - **macOS / Linux (bash/zsh)**：`--language ""`
     - **Windows PowerShell 5.1**：`'--language='`
   - **默认全功能运行**（不加任何 `--skip-*`，完整启用三级兜底 + 前置纯人声 CTC+RMS 物理精校；仅在用户明确授权降级时才可加 `--skip-vocal-gemini` / `--skip-local-fallback` / `--skip-ctc-refine`）：
     ```bash
     python gemini_hybrid_asr.py "<源视频绝对路径>" \
       --lyrics-dir "live/<livename>/歌词" \
       --work-dir "live/<livename>/asr-analysis/gemini-hybrid" \
       --output-stem "<livename>" \
       --workers 2
     ```
   - 所有中间分片缓存、单字毫秒时间戳 `.words.json`、纯 ASR `.asr.srt`、预对齐底稿 `.prealigned.ja-zh.srt` / 多轨 `.prealigned.ja-zh.ass`、L1+L2 本地复调待审包 `.polyphony.tasks.json` 与 `.report.json` 统一落盘在轻量级缓存目录 `live/<livename>/asr-analysis/gemini-hybrid/`。
4. **严格 `source-only` 语义精修、L2 本地音频直听复调与 100% MC 手工精翻**：
   - **严禁调用任何在线机翻/外部翻译 API**；**严禁读取** `reference-only`、`human-reference`、`ground-truth`、`old-agent` 等任何参考答案或污染源。
   - 基于 `README.md`、`歌词/*.lrc`、`.words.json`、`.report.json`、`.polyphony.tasks.json` 与 `.prealigned.ja-zh.ass/.srt`，完成：
     - **L2 复调/漏主音本地直听**：直接听 `.polyphony.tasks.json` 中流水线已切好的 192k 立体声短 MP3（零额外 API 费用），准确拆分主唱 (`Main`) 与叠加和声 (`Harmony`)；
     - 100% MC / 互动喊话 / 独白 / 乐队介绍 / 单语英文歌词 / 同文双语的手工精翻；
     - 高置信专名空耳纠偏（艺人名、嘉宾、曲名、场馆、乐手）；
     - 核查 `.report.json` 全部告警段、低锚定曲目、现场删段/加唱与正篇之外的隐藏特典曲；
     - 合并碎句、剔除纯噪音/水印/元数据，并依据 `.words.json` 毫秒锚点精准修整边界；
     - **严禁未听辨盲猜硬编码**：对任何超过 2 秒的时间轴大改动或零词空洞区间，必须依据 `.words.json` 真实锚点或本地切片亲耳听辨后再写入。
5. **双门禁 + 本地 CTC 强制对齐独立审计（默认必开）& 正式成品落盘**：
   - 成品交付前**默认必须运行含 `--ctc-audit` 的统一审计命令**（CUDA / Apple Silicon MPS / CPU 均可运行；若环境缺少 `torchaudio` 必须先向用户提示说明，仅在用户明确确认后才可省略 `--ctc-audit`）：
     ```bash
     python gemini_hybrid_asr.py --audit-ass "live/<livename>/<livename>.ja-zh.ass" \
       --ctc-audit \
       --audit-cut-dir "live/<livename>/asr-analysis/gemini-hybrid/audit_review"
     ```
   - **硬性交付门禁（全项必须为 0 违规，否则不得交付成品）**：
     1. **绝不直接交预对齐底稿**：`*.prealigned.ja-zh.ass/.srt` 仅为机械参考底稿，严禁冒充最终成品；
     2. **17 项格式硬门禁（0 违规）**：UTF-8 BOM、非空文件、0 未知样式、成对双语（中文在上、原文在下）、100% 翻译覆盖（0 缺失、0 占位符、0 同文双语、0 中文行假名）、同轨与底部视觉区 `0` 重叠/`0` `<10ms` 紧邻间隙、`0` `<0.30s` 闪现条、`0` `>12.0s` 超长条、`0` 水印/译者署名/作词作曲元数据；
     3. **语义/节拍/宽基线 + `MMS_FA` CTC 独立裁判（P0 = 0 阻断放行）**：`ORPHAN_ASR_IN_GAP`（空白期孤儿词）= 0、`ORDER_INVERSION`（词序倒置）= 0、`OFFSET_JUMP` / `WIDE_BASELINE_DRIFT`（局部与宽基线稳态漂移）= 0、`PHYSICAL_COMPRESSION`（物理不可能压缩）= 0、`MISSING_LRC_BLOCK`（有纯人声证据的曲头/曲尾成片漏句）= 0、`CTC_TIME_MISMATCH`（物理开口偏差 ≥1.1s）= 0；对单窗 `<=18s` 切片直听核销全部 `P1` 后方可交付。
   - 最终可直接播放的双语成品**默认统一输出多轨 ASS** 写入项目根：**`live/<livename>/<livename>.ja-zh.ass`**（1080p 蓝光标准，UTF-8 BOM，支持底部主唱 + 顶部和声叠唱 + MC 暖色分轨；仅在用户明确要求时额外导出 `.ja-zh.srt`）；精修报告与可复现脚本保留在 `live/<livename>/asr-analysis/gemini-hybrid/`。
6. **后续人工校对与局部微调**：
   - 一旦用户开始播放核对、手动修改或反馈局部问题，立即切入 `$live-subtitle-human-review`：以磁盘上当前 `live/<livename>/<livename>.ja-zh.ass`（或用户指定的 `.srt`）为唯一真相源，结合 `asr-analysis/gemini-hybrid/*.words.json` 与本地音频直听做局部补丁，严禁整场重新生成覆盖。

### 标准项目目录布局
```text
live/<livename>/
├── <livename>.ja-zh.ass          # 默认最终成品多轨双语字幕（底部主唱+顶部和声+MC暖色）
├── README.md                     # 演出资料、Setlist 与源视频路径
├── 歌词/                          # 按 Setlist 编号的官方双语 LRC
└── asr-analysis/
    └── gemini-hybrid/            # 轻量级中间缓存、.words.json、复调待审包、报告与精修脚本
```

---

## 三、路径与临时产物硬性约束（防污染工作区根）

### 禁止
1. **禁止**在工作区根创建或写入 `tmp_*`、`tmp-*`、`temp_*`、`*.tmp.py`、一次性 `fill_*.py` / `fix_*.py`。
2. **禁止**把 live 中间产物（辅助脚本、草稿、sample 清单、中间 TSV）写到工作区根、`lyrics/` 工具链根、或其他 live 项目。
3. **禁止**子 Agent / 并行 Agent 依赖相对路径 `tmp_xxx/` 落盘（cwd 通常是工作区根，会污染顶层目录）。

### 允许的落盘位置
1. **本场正式成品**：`live/<livename>/<livename>.ja-zh.ass`（默认；仅用户明确要求时另出 `.ja-zh.srt`）、`README.md`、`歌词/`。
2. **本场中间缓存与精修产物**：`live/<livename>/asr-analysis/gemini-hybrid/`。
3. **一次性调试脚本**：
   - 仓库级：`scratch/<task-slug>/`（已 gitignore）
   - 本场级：`live/<livename>/asr-analysis/scratch/<task-slug>/`

### 派发子 Agent 时必写
- `project` 绝对路径
- 唯一可写 `workdir`
- 原文约束：`禁止在工作区根创建 tmp_*；临时脚本只许 scratch/`

### 收工自检
任务结束前务必检查工作区根不得残留 `tmp_*` / `temp_*` / 一次性 `fill_*.py` / `fix_*.py`；若有立即删除或移入 `scratch/`。

更多细节见 `.agents/skills/gemini-hybrid-live-asr/SKILL.md`。
