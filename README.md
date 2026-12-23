# LiveSub Agent

一套**基于 Gemini 生态**打造的**全平台（Windows / macOS / Linux）日语与英日混唱演唱会（Live）全自动多轨双语字幕制作工作流与工具链**。

只需将任意路径的演唱会视频（MKV / MP4 / FLAC）交给具备原生音频理解能力的 AI Agent，即可全自动完成：
**联网建档与 Setlist 整理 → 双语 LRC 歌词抓取 → Gemini Transcribe 1 混合转录与三级盲区兜底 → 日语读音字级防漂移预对齐 → L1/L2 复调和声本地直听拆轨 → 100% MC 手工精翻与专名纠偏 → 17 项格式门禁 + 本地 `MMS_FA` 音素级 CTC 强制对齐独立审计 → 1080p 蓝光级多轨 ASS 成品交付**。

> **🤖 模型与 Agent 前置要求（必读）**
> - 本项目是一套**基于 Gemini 的工作流**，其中 L2 复调和声拆轨、P1 风险切片复核与盲区听辨环节均依赖 Agent 直接读取本地音频片段进行听辨。
> - **默认推荐**：使用 **Antigravity（反重力）+ Gemini 4** 运行完整工作流（全链路实测通过）。
> - **其他模型兼容性**：如需切换其他模型/Agent 运行，**目标模型及客户端必须支持原生音频流输入**；**GPT 6.3a** 理论上也支持该能力，但目前**尚未经过实测**，请自行验证。

---

## 🌐 全平台兼容性矩阵

| 平台 | 纯云端 Gemini 主线 | 多轨 ASS & 17 项审计 | 可选本地人声分离 (`Kim_Vocal_2`) | 可选 `MMS_FA` CTC 独立审计 |
|---|---|---|---|---|
| **Windows 10 / 11** | ✅ 原生支持 | ✅ 原生支持 | ✅ CUDA / CPU | ✅ CUDA / CPU |
| **macOS (Apple Silicon / Intel)** | ✅ 原生支持 | ✅ 原生支持 | ✅ CoreML / MPS / CPU | ✅ Apple MPS / CPU |
| **Linux (Ubuntu / Debian / Arch 等)** | ✅ 原生支持 | ✅ 原生支持 | ✅ CUDA / CPU | ✅ CUDA / CPU |

> **零门槛起步**：即使没有独立显卡，也可以用**纯云端 Gemini 模式**（仅需 Python 3.10+、`ffmpeg` 和 `GEMINI_API_KEY`）在任意一台笔记本上完整跑通全流程！

---

## ✨ 核心特性

- **⚡ 高速高精度混合转录引擎（`gemini_hybrid_asr.py`）**
  - 原混音固定 5 分钟滑窗（+15 秒重叠）调用 Google `gemini-transcribe-1`，获取原生单字/词级毫秒时间戳（`.words.json`），支持英日混唱多语种无缝切换。
  - **三级渐进盲区兜底**：
    1. **一级（全平台云端）**：原混音前借 45 秒上下文补跑 Gemini（修复分片边界静默吞声）；
    2. **二级（可选本地分离）**：局部 `Kim_Vocal_2` 人声分离 + 短窗（≤150s）Gemini 密度择优替换（解决重摇滚/户外强低音吞声，同时避免 Whisper 把英文错译成日文）；
    3. **三级（可选本地兜底）**：仅对仍拒识的极端硬骨头复用已分离人声直出 Faster-Whisper（Windows 支持 `faster-whisper-xxl`，macOS/Linux 自动回退 Python `faster-whisper`），并硬拦截超长低字密卡死幻觉与模板水印。
- **🎯 日语读音字级防漂移盲对齐（`aligner.py`）**
  - 基于 `pykakasi` 日语假名读音归一 + 单调 Viterbi DP，严格按 Setlist 顺序联动定位全部曲目。
  - 内置 6 项通用防漂移/防漏保护：Gemini 等步长伪插值识别与降级、乐段保速插值（伸缩差全由 `>5.5s` 间奏吸收）、实唱锚点硬上界（防止长版独白 LRC 跨曲污染）、压缩空洞下限保护、防多米诺骨牌低置信过滤、全片 `volumedetect` 有声零词空洞自动探测（可自动救回正篇 Setlist 之外的隐藏特典曲）。
- **🎼 L1+L2 复调和声拆轨 & 1080p 蓝光多轨 ASS（`polyphony.py` + `ass_export.py`）**
  - 原生导出 1080p 蓝光规范 UTF-8 BOM 多轨 `.ja-zh.ass`：底部主唱（`Main`）+ 顶部和声叠唱（`Harmony`）+ 暖色口播（`MC`），支持通过 `ASS_FONT_NAME` 环境变量自由切换字体（如 `Noto Sans CJK SC` / `PingFang SC` / `Microsoft YaHei`）。
  - 自动检测高风险复调/叠唱短段并切出 192kbps 立体声短 MP3 待审包（`.polyphony.tasks.json`），Agent 零额外 API 费用本地亲耳直听拆轨。
- **🛡️ 双门禁 + `MMS_FA` CTC 强制对齐独立裁判（`auditor.py` + `forced_aligner.py`）**
  - `python gemini_hybrid_asr.py --audit-ass <final.ass> [--ctc-audit]` 同时执行：
    1. **17 项格式硬门禁**（成对双语、100% 翻译覆盖、0 同文双语、0 中文行假名、0 重叠、0 `<10ms` 紧邻、0 `<0.30s` 闪现、0 `>12.0s` 超长条、0 水印元数据）；
    2. **语义/节拍/宽基线漂移检测 + Meta `MMS_FA` 音素级 CTC 强制对齐**（自动选择 CUDA / Apple MPS / CPU，以 ±50ms 物理精度校验每句起唱时间），硬阻断空白期孤儿词、词序倒置、偏移跳变、物理压缩与漏唱段，并自动为 P1 风险窗切出 `<=18s` 立体声短片供直听复核。
- **🤖 单一真相源 `AGENTS.md` + 6 个全平台 Agent Skills**
  - 所有全局路由与交付红线已统一合并至 [AGENTS.md](AGENTS.md)（无重复文档维护负担；Claude Code 用户如需自动加载，可按需建 1 行 `@AGENTS.md` 的 `CLAUDE.md`）。

---

## 🏗️ 整体工作流架构

```mermaid
flowchart LR
    A["任意路径源视频/音频<br/>(原地只读不拷贝)"] --> B["1. 建档 README & Setlist<br/>2. 下载双语歌词 歌词/*.lrc"]
    B --> C["3. Gemini Hybrid 混合底座<br/>5m 滑窗原混音 + 三级渐进兜底"]
    C --> D["4. 日语读音防漂移盲对齐<br/>words.json + L1/L2 复调待审包"]
    D --> E["5. Agent 语义精修<br/>L2 本地直听 + 100% MC 手工精翻"]
    E --> F["6. 双门禁 + MMS_FA CTC 独立审计<br/>P0 = 0 阻断放行"]
    F --> G["live/&lt;livename&gt;/&lt;livename&gt;.ja-zh.ass<br/>1080p 多轨蓝光双语成品"]
```

---

## 📦 目录结构

```text
.
├── AGENTS.md                        # 全平台唯一 Agent 路由总纲与硬性交付门禁
├── gemini_hybrid_asr.py             # 统一 CLI 入口（转录 / 预对齐 / 多轨 ASS / 双门禁审计）
├── gemini_live_asr/                 # 核心引擎包（11 个跨平台生产模块）
│   ├── api_client.py                # Gemini Transcribe 1 客户端（支持环境变量与 .env）
│   ├── audio_ops.py                 # 跨平台 ffmpeg/ffprobe 定位、空洞探测与局部兜底
│   ├── merger.py                    # 重叠分片无损拼接、拖尾裁切与 Live 断句
│   ├── aligner.py                   # pykakasi 读音防漂移对齐、保速插值与 4 维盲区判定
│   ├── polyphony.py                 # L1 括号和声识别与 L2 复调立体声切段待审包
│   ├── ass_export.py                # 1080p 多轨双语 ASS 导出器（支持 ASS_FONT_NAME 自定义字体）
│   ├── auditor.py                   # 17 项格式门禁 + 语义/节拍/宽基线漂移深度审计器
│   ├── forced_aligner.py            # Meta MMS_FA 音素级 CTC 独立裁判（CUDA / MPS / CPU）
│   ├── refiner.py                   # 纯人声前置 CTC 自动精校、RMS 尾音定界与 MC 微空洞扫描
│   ├── pipeline.py                  # 三级渐进兜底端到端编排流水线
│   └── evaluator.py                 # 独立客观对比评测器
├── lyrics/                          # 双语 LRC 检索与合并 CLI 工具链
├── tests/                           # 独立单元测试套件（unittest / pytest 通用）
├── auto_separate_and_asr.py         # 可选：跨平台本地人声分离与 Faster-Whisper 兜底脚本
├── audio_separator/                 # 可选：本地人声分离轻量封装脚本
├── live/                            # 单场演唱会产出目录
└── .agents/skills/                  # 6 个跨平台 Agent Skills
    ├── gemini-hybrid-live-asr/      # 主线：混合转录、预对齐、复调直听与双门禁交付
    ├── download-live-lyrics/        # Setlist 官方双语 LRC 检索下载与完整性核验
    ├── ja-zh-live-subtitle-workflow/# 前置建档、Setlist 整理、输入隔离与 ASR 清洗
    ├── live-subtitle-human-review/  # 人工校对后的局部精准修补（保护人工编辑）
    ├── live-audio-processing/       # 全平台时间码精确 FLAC 提取（extract_audio_flac.py）
    └── auto-separate-asr/           # 可选：本地人声分离与兜底排障指南
```

---

## 🚀 快速开始（Windows / macOS / Linux）

### 1. 安装 `ffmpeg` 与基础 Python 依赖（无 GPU 即可运行）

- **macOS**：`brew install ffmpeg`
- **Ubuntu / Debian**：`sudo apt update && sudo apt install -y ffmpeg`
- **Windows**：`winget install Gyan.FFmpeg`（或将 `ffmpeg` 加入 `PATH` / 设置 `FFMPEG_BIN`）

安装核心 Python 依赖（Python 3.10+）：

```bash
pip install -r requirements.txt
```

### 2. 获取并配置 Gemini 免费层级（Free Tier）API Key

本工作流默认调用 Google `gemini-transcribe-1`，使用 **Google AI Studio 免费层级（Free Tier）即可直接体验**（无需绑定信用卡）：

1. 打开 [Google AI Studio API Key 页面](https://aistudio.google.com/apikey) 并登录你的 Google 账号（部分地区需在支持的网络环境下访问）。
2. 点击页面上的 **Create API key（创建 API 密钥）**，选择新建项目或已有 Google Cloud 项目。
3. 复制生成的 `AIza...` 开头密钥（确认项目状态显示为 **Free tier / 免费层级** 即可直接调用）。
4. 在项目根目录复制模板 `.env.example` 为 `.env`，将密钥填入 `GEMINI_API_KEY`（程序会在 Windows / macOS / Linux 三端自动读取 `.env` 或系统环境变量）：

```bash
cp .env.example .env
# 编辑 .env，设置 GEMINI_API_KEY=你的密钥
```

> **Free Tier 免费层级实测贴士**：
> - **自动抗限流**：免费层级存在每分钟输入 Token 速率限制（TPM 约 100,000 input tokens/min）。本工具默认采用 `--workers 2` 并发，并在 `api_client.py` 中内置 **HTTP 429 自动退避重试** 与 **分片断点续跑缓存**，免费层级即可稳定跑完 2～3 小时整场演唱会；若已开通付费层级（Pay-as-you-go），可将 `--workers` 提升至 `4`–`6` 进一步提速。
> - **安全与条款提醒**：`.gitignore` 已默认忽略 `.env`，切勿将明文 API Key 提交到公开仓库；免费层级的请求数据适用 Google AI Studio 免费版条款，如有隐私合规需求请查阅官方条款或切换付费层级。

验证环境与本地自检（不发网络请求、不消耗额度；**仅首次部署或变更环境时执行一次**）：

```bash
python gemini_hybrid_asr.py --check-env
python -m unittest discover -s tests -v
```
确认输出中 `"gemini_api_key_set": true`（若已配置本地 GPU/CTC 环境则为 `"all_ready": true`）即可开始使用。`--check-env` 会在本地生成 `.env-check.json`（已默认 `.gitignore`），当 `"all_ready": true` 时后续 AI Agent 新会话会自动跳过重复环境检查。

### 3. 可选：启用本地人声分离兜底 & `MMS_FA` CTC 强制对齐审计

在仓库内创建独立隔离环境 `audio_separator/.venv`（脚本会自动跨平台识别 Windows `Scripts/python.exe` 与 macOS/Linux `bin/python`）：

```bash
python -m venv audio_separator/.venv
```

激活虚拟环境后按平台安装：
- **Windows / Linux (NVIDIA CUDA)**：
  ```bash
  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
  pip install -r requirements-gpu.txt
  ```
- **macOS (Apple Silicon M1/M2/M3/M4)**：
  ```bash
  pip install torch torchaudio
  pip install audio-separator faster-whisper
  ```

> 未安装本地 GPU 环境时，运行底座加 `--skip-vocal-gemini --skip-local-fallback`、运行审计省略 `--ctc-audit` 即可全平台零障碍使用！

---

## 💻 使用方式

### 方式 A：交给 AI Agent 全自动一条龙（推荐）

默认推荐使用 **Antigravity（反重力）+ Gemini 4** 打开本仓库（其他支持 `AGENTS.md` / `.agents/skills/` 且**支持原生音频流输入**的模型/Agent 也可接入；例如 **GPT 6.3a** 理论上支持但尚未实测），直接发送：

> 帮我生成 `/path/to/concert.mkv` 的中日双语字幕

Agent 会自动读取 [AGENTS.md](AGENTS.md) 全程完成：建档 → 下载双语歌词 → 运行混合底座 → 本地直听复调 + 100% 手工精翻 MC → 双门禁审计 → 交付 `live/<livename>/<livename>.ja-zh.ass`。

### 方式 B：命令行手动运行底座与独立审计

```bash
# 1. 标准运行（含三级渐进兜底与多轨 ASS 预对齐）
python gemini_hybrid_asr.py "/path/to/concert.mkv" \
  --lyrics-dir "live/MyConcert/歌词" \
  --work-dir "live/MyConcert/asr-analysis/gemini-hybrid" \
  --output-stem "MyConcert" \
  --workers 2

# 2. 英日混唱 / 大量英文歌演出（原生多语种无缝切换）
# macOS / Linux (bash/zsh):
python gemini_hybrid_asr.py "/path/to/concert.mkv" --language "" --workers 2
# Windows PowerShell 5.1:
python gemini_hybrid_asr.py "D:\Concerts\concert.mkv" '--language=' --workers 2

# 3. 纯云端 Gemini 模式（全平台免本地 GPU）
python gemini_hybrid_asr.py "/path/to/concert.mkv" --skip-vocal-gemini --skip-local-fallback --workers 2

# 4. 成品多轨 ASS 双门禁 + MMS_FA CTC 独立审计
python gemini_hybrid_asr.py \
  --audit-ass "live/MyConcert/MyConcert.ja-zh.ass" \
  --ctc-audit \
  --audit-cut-dir "live/MyConcert/asr-analysis/gemini-hybrid/audit_review"
```

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。
使用本工具处理任何音视频与歌词数据时，请遵守相关版权法规与各服务商的使用条款，仅限个人学习、交流与合理使用。
